"""Selectable dual-budget experiments for prefix-truncatable compact KV."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compaction.algorithms.omp import OMPCompaction


METHOD_NAMES = {
    "M1": "independent_5pct_am_omp",
    "M2": "independent_10pct_am_omp",
    "M3": "omp_trajectory_prefix_reference",
    "M4": "10pct_direct_truncation",
    "M5": "joint_beta_independent_value",
    "M6": "joint_beta_joint_value",
    "M7": "per_budget_beta_joint_value",
    "M8": "high_budget_beta_prefix_joint_value",
}

ORIGINAL_SIX_METHOD_IDS = ("M1", "M2", "M3", "M4", "M5", "M6")
DEFAULT_METHOD_IDS = ORIGINAL_SIX_METHOD_IDS + ("M7", "M8")


@dataclass(frozen=True)
class DualBudgetConfig:
    """Numerical configuration for one layer/KV-head fitting problem."""

    low_budget: int
    high_budget: int
    ridge: float = 1e-3
    lambda_low: float = 1.0
    lambda_high: float = 1.0
    joint_nnls_iters: int = 100
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if self.low_budget <= 0:
            raise ValueError("low_budget must be positive")
        if self.high_budget <= self.low_budget:
            raise ValueError("high_budget must be larger than low_budget")
        if self.ridge < 0:
            raise ValueError("ridge must be non-negative")
        if self.lambda_low <= 0 or self.lambda_high <= 0:
            raise ValueError("lambda weights must be positive")
        if self.joint_nnls_iters < 0:
            raise ValueError("joint_nnls_iters must be non-negative")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")


@dataclass
class TestQueryGroup:
    """Question-local, held-out queries for the query heads of one KV head."""

    question_id: str
    queries: torch.Tensor
    query_head_indices: Sequence[int]
    last_question_token_index: Optional[int] = None

    def __post_init__(self) -> None:
        self.question_id = str(self.question_id)
        self.queries = _fp32(self.queries, "queries")
        if self.queries.ndim != 3:
            raise ValueError(
                "queries must have shape [query_heads, question_tokens, head_dim]"
            )
        self.query_head_indices = tuple(int(index) for index in self.query_head_indices)
        if len(self.query_head_indices) != self.queries.shape[0]:
            raise ValueError("query_head_indices must match the query-head dimension")
        if self.last_question_token_index is None:
            self.last_question_token_index = self.queries.shape[1] - 1
        if not 0 <= self.last_question_token_index < self.queries.shape[1]:
            raise ValueError("last_question_token_index is outside the query sequence")


@dataclass
class DualBudgetProblem:
    """One detached per-article/per-layer/per-KV-head experiment problem."""

    sample_id: str
    layer_id: int
    kv_head_id: int
    full_k: torch.Tensor
    full_v: torch.Tensor
    q_fit: torch.Tensor
    test_query_groups: Sequence[TestQueryGroup] = field(default_factory=tuple)
    attention_bias_fit: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        self.sample_id = str(self.sample_id)
        self.layer_id = int(self.layer_id)
        self.kv_head_id = int(self.kv_head_id)
        self.full_k = _fp32(self.full_k, "full_k")
        self.full_v = _fp32(self.full_v, "full_v")
        self.q_fit = _fp32(self.q_fit, "q_fit")
        self.test_query_groups = tuple(self.test_query_groups)
        if self.attention_bias_fit is not None:
            self.attention_bias_fit = _fp32(
                self.attention_bias_fit, "attention_bias_fit"
            )
        if self.full_k.ndim != 2 or self.full_v.ndim != 2 or self.q_fit.ndim != 2:
            raise ValueError("full_k, full_v, and q_fit must all be rank-2")
        if self.full_k.shape[0] != self.full_v.shape[0]:
            raise ValueError("full_k and full_v must contain the same token count")
        if self.full_k.shape[1] != self.q_fit.shape[1]:
            raise ValueError("q_fit and full_k must have the same head dimension")
        for group in self.test_query_groups:
            if group.queries.shape[-1] != self.full_k.shape[1]:
                raise ValueError("Q_test and full_k must have the same head dimension")


@dataclass
class CompactCache:
    """One method/budget compact cache."""

    method_id: str
    budget_label: str
    indices: List[int]
    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    beta_source: str
    value_source: str

    def prefix(self, width: int, budget_label: str) -> "CompactCache":
        return CompactCache(
            method_id=self.method_id,
            budget_label=budget_label,
            indices=list(self.indices[:width]),
            keys=self.keys[:width].clone(),
            beta=self.beta[:width].clone(),
            values=self.values[:width].clone(),
            beta_source=self.beta_source,
            value_source=self.value_source,
        )


@dataclass
class DualBudgetResult:
    """Tensor artifacts and JSON-safe metrics for one fitting problem."""

    caches: Dict[Tuple[str, str], CompactCache]
    fit_records: List[Dict]
    test_records: List[Dict]
    diagnostics: Dict
    omp_checkpoints: Dict


# Backward-compatible type name for callers of the original six-method API.
SixMethodResult = DualBudgetResult


def _fp32(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    result = tensor.detach().to(dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(result).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")
    return result


def teacher_output(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute FullKV attention output in FP32."""
    logits = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    return torch.softmax(logits, dim=-1, dtype=torch.float32) @ full_v.float()


def compact_design(
    queries: torch.Tensor,
    keys: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Compute a compact-cache attention matrix with its own normalization."""
    logits = queries.float() @ keys.float().T / math.sqrt(keys.shape[1])
    logits = logits + beta.float()
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def pad_design(design: torch.Tensor, width: int) -> torch.Tensor:
    if design.shape[1] > width:
        raise ValueError("design is wider than requested padded width")
    return F.pad(design, (0, width - design.shape[1]))


def solve_value_lsq(
    design: torch.Tensor,
    target: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Solve fixed-routing Value regression using an augmented FP32 LS system."""
    design = design.float()
    target = target.float()
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    if ridge:
        width = design.shape[1]
        design = torch.cat(
            (
                design,
                math.sqrt(ridge)
                * torch.eye(width, device=design.device, dtype=design.dtype),
            ),
            dim=0,
        )
        target = torch.cat(
            (
                target,
                torch.zeros(
                    width,
                    target.shape[1],
                    device=target.device,
                    dtype=target.dtype,
                ),
            ),
            dim=0,
        )
    solution = torch.linalg.lstsq(design, target).solution
    if not bool(torch.isfinite(solution).all().item()):
        raise RuntimeError("Value least-squares solution contains NaN or Inf")
    return solution


def solve_joint_beta(
    omp: OMPCompaction,
    problem: DualBudgetProblem,
    ordered_indices: Sequence[int],
    config: DualBudgetConfig,
) -> Tuple[torch.Tensor, Dict]:
    """Fit one non-negative beta vector against both Key-prefix budgets."""
    q = problem.q_fit
    logits = q @ problem.full_k.T / math.sqrt(problem.full_k.shape[1])
    if problem.attention_bias_fit is not None:
        logits = logits + torch.broadcast_to(
            problem.attention_bias_fit.float(), logits.shape
        )
    row_max = logits.max(dim=1, keepdim=True).values
    exp_full = torch.exp(logits - row_max)
    target = exp_full.sum(dim=1)
    index_tensor = torch.tensor(
        list(ordered_indices), device=problem.full_k.device, dtype=torch.long
    )
    design_high = exp_full[:, index_tensor]
    design_low = pad_design(design_high[:, : config.low_budget], config.high_budget)
    stacked_design = torch.cat(
        (
            math.sqrt(config.lambda_low) * design_low,
            math.sqrt(config.lambda_high) * design_high,
        ),
        dim=0,
    )
    stacked_target = torch.cat(
        (
            math.sqrt(config.lambda_low) * target,
            math.sqrt(config.lambda_high) * target,
        ),
        dim=0,
    )
    weights = omp._nnls_pg(
        stacked_design,
        stacked_target,
        config.joint_nnls_iters,
        omp.nnls_lower_bound,
        omp.nnls_upper_bound,
    )
    weights = weights.float().clamp_min(1e-12)
    beta = torch.log(weights)
    residual = stacked_design @ weights - stacked_target
    diagnostics = {
        "joint_beta_residual_frobenius_squared": float(
            residual.double().square().sum().item()
        ),
        "joint_beta_min_weight": float(weights.min().item()),
        "joint_beta_max_weight": float(weights.max().item()),
        "joint_beta_finite": bool(torch.isfinite(beta).all().item()),
    }
    return beta, diagnostics


def relative_frobenius_squared(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> float:
    residual = prediction.double() - target.double()
    numerator = residual.square().sum()
    denominator = target.double().square().sum() + epsilon
    return float((numerator / denominator).item())


def _fit_record(
    problem: DualBudgetProblem,
    cache: CompactCache,
    y_fit: torch.Tensor,
    epsilon: float,
) -> Dict:
    design = compact_design(problem.q_fit, cache.keys, cache.beta)
    prediction = design @ cache.values
    residual = prediction.double() - y_fit.double()
    return {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "method_id": cache.method_id,
        "method": METHOD_NAMES[cache.method_id],
        "budget": cache.budget_label,
        "num_keys": len(cache.indices),
        "fit_frobenius_squared": float(residual.square().sum().item()),
        "fit_relative_frobenius_squared": relative_frobenius_squared(
            prediction, y_fit, epsilon
        ),
        "beta_source": cache.beta_source,
        "value_source": cache.value_source,
    }


def _test_records(
    problem: DualBudgetProblem,
    cache: CompactCache,
    epsilon: float,
) -> List[Dict]:
    records = []
    for group in problem.test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head]
            target = teacher_output(queries, problem.full_k, problem.full_v)
            prediction = compact_design(queries, cache.keys, cache.beta) @ cache.values
            residual = prediction.double() - target.double()
            per_query = residual.square().sum(dim=1) / (
                target.double().square().sum(dim=1) + epsilon
            )
            cosine = F.cosine_similarity(
                prediction.float(), target.float(), dim=1, eps=1e-8
            )
            last_index = int(group.last_question_token_index)
            records.append(
                {
                    "sample_id": problem.sample_id,
                    "question_id": group.question_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "query_head_id": int(query_head_id),
                    "method_id": cache.method_id,
                    "method": METHOD_NAMES[cache.method_id],
                    "budget": cache.budget_label,
                    "num_test_queries": int(queries.shape[0]),
                    "global_relative_frobenius_squared": (
                        relative_frobenius_squared(prediction, target, epsilon)
                    ),
                    "mean_per_query_relative_squared_error": float(
                        per_query.mean().item()
                    ),
                    "median_per_query_relative_squared_error": float(
                        per_query.median().item()
                    ),
                    "p90_per_query_relative_squared_error": float(
                        torch.quantile(per_query.float(), 0.9).item()
                    ),
                    "max_per_query_relative_squared_error": float(
                        per_query.max().item()
                    ),
                    "last_question_token_error": float(per_query[last_index].item()),
                    "first_answer_position_error": None,
                    "output_cosine_similarity": float(cosine.mean().item()),
                }
            )
    return records


def _fit_value(
    problem: DualBudgetProblem,
    keys: torch.Tensor,
    beta: torch.Tensor,
    y_fit: torch.Tensor,
    config: DualBudgetConfig,
) -> torch.Tensor:
    return solve_value_lsq(
        compact_design(problem.q_fit, keys, beta), y_fit, config.ridge
    )


def _fit_joint_value(
    design_low: torch.Tensor,
    design_high: torch.Tensor,
    y_fit: torch.Tensor,
    config: DualBudgetConfig,
) -> torch.Tensor:
    stacked_design = torch.cat(
        (
            math.sqrt(config.lambda_low)
            * pad_design(design_low, config.high_budget),
            math.sqrt(config.lambda_high) * design_high,
        ),
        dim=0,
    )
    stacked_target = torch.cat(
        (
            math.sqrt(config.lambda_low) * y_fit,
            math.sqrt(config.lambda_high) * y_fit,
        ),
        dim=0,
    )
    return solve_value_lsq(stacked_design, stacked_target, config.ridge)


def _normalize_method_ids(method_ids: Optional[Sequence[str]]) -> Tuple[str, ...]:
    requested = DEFAULT_METHOD_IDS if method_ids is None else tuple(method_ids)
    if not requested:
        raise ValueError("method_ids must contain at least one method")
    normalized = tuple(str(method_id).upper() for method_id in requested)
    invalid = sorted(set(normalized) - set(METHOD_NAMES))
    if invalid:
        raise ValueError(
            f"unknown method_ids {invalid}; available methods are {sorted(METHOD_NAMES)}"
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError("method_ids must not contain duplicates")
    return normalized


def run_dual_budget_experiment(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: DualBudgetConfig,
    method_ids: Optional[Sequence[str]] = None,
) -> DualBudgetResult:
    """Fit selected methods without allowing Q_test to influence fitted parameters."""
    requested = _normalize_method_ids(method_ids)
    requested_set = set(requested)
    if config.high_budget > problem.full_k.shape[0]:
        raise ValueError("high budget exceeds the FullKV token count")
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("the dual-budget experiment requires OMP key dropping disabled")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )

    independent_low = None
    if "M1" in requested_set:
        independent_low = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            [config.low_budget],
            problem.attention_bias_fit,
        )[config.low_budget]

    independent_high = None
    if requested_set.intersection(("M2", "M4")):
        independent_high = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            [config.high_budget],
            problem.attention_bias_fit,
        )[config.high_budget]

    trajectory = None
    low_checkpoint = None
    high_checkpoint = None
    trajectory_methods = requested_set.intersection(("M3", "M5", "M6", "M7", "M8"))
    if trajectory_methods:
        trajectory_budgets = (
            [config.low_budget, config.high_budget]
            if trajectory_methods.intersection(("M3", "M5", "M6", "M7"))
            else [config.high_budget]
        )
        trajectory = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            trajectory_budgets,
            problem.attention_bias_fit,
        )
        low_checkpoint = trajectory.get(config.low_budget)
        high_checkpoint = trajectory[config.high_budget]

    def cache_from_checkpoint(
        method_id: str,
        budget_label: str,
        checkpoint: Mapping,
        beta_source: str,
        value_source: str,
    ) -> CompactCache:
        keys = checkpoint["keys"].float()
        beta = checkpoint["beta"].float()
        values = _fit_value(problem, keys, beta, y_fit, config)
        return CompactCache(
            method_id=method_id,
            budget_label=budget_label,
            indices=list(checkpoint["indices"]),
            keys=keys,
            beta=beta,
            values=values,
            beta_source=beta_source,
            value_source=value_source,
        )

    caches: Dict[Tuple[str, str], CompactCache] = {}
    if "M1" in requested_set:
        caches[("M1", "low")] = cache_from_checkpoint(
            "M1", "low", independent_low, "independent_low_omp", "independent_low_lsq"
        )
    if "M2" in requested_set:
        caches[("M2", "high")] = cache_from_checkpoint(
            "M2", "high", independent_high, "independent_high_omp", "independent_high_lsq"
        )
    if "M3" in requested_set:
        caches[("M3", "low")] = cache_from_checkpoint(
            "M3", "low", low_checkpoint, "trajectory_low_checkpoint", "independent_low_lsq"
        )
        caches[("M3", "high")] = cache_from_checkpoint(
            "M3", "high", high_checkpoint, "trajectory_high_checkpoint", "independent_high_lsq"
        )

    if "M4" in requested_set:
        if ("M2", "high") in caches:
            m2_high = caches[("M2", "high")]
            m4_high = CompactCache(
                method_id="M4",
                budget_label="high",
                indices=list(m2_high.indices),
                keys=m2_high.keys.clone(),
                beta=m2_high.beta.clone(),
                values=m2_high.values.clone(),
                beta_source="independent_high_omp",
                value_source="independent_high_lsq",
            )
        else:
            m4_high = cache_from_checkpoint(
                "M4",
                "high",
                independent_high,
                "independent_high_omp",
                "independent_high_lsq",
            )
        caches[("M4", "high")] = m4_high
        caches[("M4", "low")] = m4_high.prefix(config.low_budget, "low")
        caches[("M4", "low")].beta_source = "truncated_high_beta"
        caches[("M4", "low")].value_source = "truncated_high_value"

    ordered_indices = (
        list(high_checkpoint["indices"]) if high_checkpoint is not None else None
    )
    ordered_keys = (
        high_checkpoint["keys"].float() if high_checkpoint is not None else None
    )
    joint_beta = None
    joint_beta_diagnostics: Dict = {}
    if requested_set.intersection(("M5", "M6")):
        joint_beta, joint_beta_diagnostics = solve_joint_beta(
            omp, problem, ordered_indices, config
        )
        joint_beta_low = joint_beta[: config.low_budget]

        if "M5" in requested_set:
            m5_low_value = _fit_value(
                problem,
                ordered_keys[: config.low_budget],
                joint_beta_low,
                y_fit,
                config,
            )
            m5_high_value = _fit_value(
                problem, ordered_keys, joint_beta, y_fit, config
            )
            caches[("M5", "low")] = CompactCache(
                "M5",
                "low",
                ordered_indices[: config.low_budget],
                ordered_keys[: config.low_budget].clone(),
                joint_beta_low.clone(),
                m5_low_value,
                "joint_beta_prefix",
                "independent_low_lsq",
            )
            caches[("M5", "high")] = CompactCache(
                "M5",
                "high",
                ordered_indices,
                ordered_keys.clone(),
                joint_beta.clone(),
                m5_high_value,
                "joint_beta",
                "independent_high_lsq",
            )

        if "M6" in requested_set:
            design_low = compact_design(
                problem.q_fit, ordered_keys[: config.low_budget], joint_beta_low
            )
            design_high = compact_design(problem.q_fit, ordered_keys, joint_beta)
            joint_value = _fit_joint_value(
                design_low, design_high, y_fit, config
            )
            caches[("M6", "low")] = CompactCache(
                "M6",
                "low",
                ordered_indices[: config.low_budget],
                ordered_keys[: config.low_budget].clone(),
                joint_beta_low.clone(),
                joint_value[: config.low_budget].clone(),
                "joint_beta_prefix",
                "joint_value_prefix",
            )
            caches[("M6", "high")] = CompactCache(
                "M6",
                "high",
                ordered_indices,
                ordered_keys.clone(),
                joint_beta.clone(),
                joint_value,
                "joint_beta",
                "joint_value",
            )

    if "M7" in requested_set:
        beta_low = low_checkpoint["beta"].float()
        beta_high = high_checkpoint["beta"].float()
        design_low = compact_design(
            problem.q_fit, ordered_keys[: config.low_budget], beta_low
        )
        design_high = compact_design(problem.q_fit, ordered_keys, beta_high)
        joint_value = _fit_joint_value(design_low, design_high, y_fit, config)
        caches[("M7", "low")] = CompactCache(
            "M7",
            "low",
            ordered_indices[: config.low_budget],
            ordered_keys[: config.low_budget].clone(),
            beta_low.clone(),
            joint_value[: config.low_budget].clone(),
            "trajectory_low_checkpoint",
            "joint_value_independent_beta_prefix",
        )
        caches[("M7", "high")] = CompactCache(
            "M7",
            "high",
            ordered_indices,
            ordered_keys.clone(),
            beta_high.clone(),
            joint_value,
            "trajectory_high_checkpoint",
            "joint_value_independent_beta",
        )

    if "M8" in requested_set:
        beta_high = high_checkpoint["beta"].float()
        beta_low = beta_high[: config.low_budget]
        design_low = compact_design(
            problem.q_fit, ordered_keys[: config.low_budget], beta_low
        )
        design_high = compact_design(problem.q_fit, ordered_keys, beta_high)
        joint_value = _fit_joint_value(design_low, design_high, y_fit, config)
        caches[("M8", "low")] = CompactCache(
            "M8",
            "low",
            ordered_indices[: config.low_budget],
            ordered_keys[: config.low_budget].clone(),
            beta_low.clone(),
            joint_value[: config.low_budget].clone(),
            "trajectory_high_beta_prefix",
            "joint_value_high_beta_prefix",
        )
        caches[("M8", "high")] = CompactCache(
            "M8",
            "high",
            ordered_indices,
            ordered_keys.clone(),
            beta_high.clone(),
            joint_value,
            "trajectory_high_checkpoint",
            "joint_value_high_beta",
        )

    fit_records = [
        _fit_record(problem, cache, y_fit, config.epsilon)
        for cache in caches.values()
    ]
    test_records = [
        record
        for cache in caches.values()
        for record in _test_records(problem, cache, config.epsilon)
    ]

    diagnostics = dict(joint_beta_diagnostics)
    if low_checkpoint is not None and high_checkpoint is not None:
        beta_low = low_checkpoint["beta"].float()
        beta_high_prefix = high_checkpoint["beta"][: config.low_budget].float()
        low_keys = low_checkpoint["keys"].float()
        low_logits = (
            problem.q_fit @ low_keys.T / math.sqrt(low_keys.shape[1])
        )
        checkpoint_lse = torch.logsumexp(low_logits + beta_low, dim=1)
        truncated_lse = torch.logsumexp(low_logits + beta_high_prefix, dim=1)
        lse_delta = truncated_lse - checkpoint_lse
        mass_relative_change = torch.abs(
            torch.exp(lse_delta.clamp(min=-80.0, max=80.0)) - 1.0
        )
        diagnostics.update(
            {
                "trajectory_prefix_is_exact": (
                    list(low_checkpoint["indices"])
                    == list(high_checkpoint["indices"])[: config.low_budget]
                ),
                "checkpoint_beta_vs_high_prefix_l2": float(
                    torch.linalg.vector_norm(beta_low - beta_high_prefix).item()
                ),
                "checkpoint_beta_vs_high_prefix_max_abs": float(
                    (beta_low - beta_high_prefix).abs().max().item()
                ),
                "checkpoint_beta_vs_high_prefix_cosine": float(
                    F.cosine_similarity(
                        beta_low.unsqueeze(0), beta_high_prefix.unsqueeze(0), dim=1
                    ).item()
                ),
                "checkpoint_vs_truncated_beta_mean_abs_lse_delta": float(
                    lse_delta.abs().mean().item()
                ),
                "checkpoint_vs_truncated_beta_p90_abs_lse_delta": float(
                    torch.quantile(lse_delta.abs(), 0.9).item()
                ),
                "checkpoint_vs_truncated_beta_mean_mass_relative_change": float(
                    mass_relative_change.mean().item()
                ),
                "checkpoint_vs_truncated_beta_max_mass_relative_change": float(
                    mass_relative_change.max().item()
                ),
            }
        )
    if independent_low is not None and low_checkpoint is not None:
        diagnostics["independent_low_matches_trajectory_low"] = (
            list(independent_low["indices"]) == list(low_checkpoint["indices"])
        )
    if independent_high is not None and high_checkpoint is not None:
        diagnostics["independent_high_matches_trajectory_high"] = (
            list(independent_high["indices"]) == list(high_checkpoint["indices"])
        )

    checkpoint_records = {}
    if independent_low is not None:
        checkpoint_records["independent_low"] = {
            "indices": list(independent_low["indices"]),
            "beta": independent_low["beta"].float(),
        }
    if independent_high is not None:
        checkpoint_records["independent_high"] = {
            "indices": list(independent_high["indices"]),
            "beta": independent_high["beta"].float(),
        }
    if low_checkpoint is not None:
        checkpoint_records["trajectory_low"] = {
            "indices": list(low_checkpoint["indices"]),
            "beta": low_checkpoint["beta"].float(),
        }
    if high_checkpoint is not None:
        checkpoint_records["trajectory_high"] = {
            "indices": list(high_checkpoint["indices"]),
            "beta": high_checkpoint["beta"].float(),
        }
    if joint_beta is not None:
        checkpoint_records["joint_beta"] = {
            "indices": ordered_indices,
            "beta": joint_beta,
        }

    return DualBudgetResult(
        caches=caches,
        fit_records=fit_records,
        test_records=test_records,
        diagnostics=diagnostics,
        omp_checkpoints=checkpoint_records,
    )


def run_six_method_experiment(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: DualBudgetConfig,
) -> DualBudgetResult:
    """Backward-compatible wrapper that fits the original M1--M6 suite."""
    return run_dual_budget_experiment(
        problem, omp, config, ORIGINAL_SIX_METHOD_IDS
    )


def summarize_test_records(
    records: Iterable[Mapping],
    metric: str = "global_relative_frobenius_squared",
) -> List[Dict]:
    """Summarize article-level metrics without weighting long questions more."""
    grouped: Dict[Tuple[str, str], List[float]] = {}
    for record in records:
        key = (str(record["method_id"]), str(record["budget"]))
        grouped.setdefault(key, []).append(float(record[metric]))
    rows = []
    for (method_id, budget), values in sorted(grouped.items()):
        tensor = torch.tensor(values, dtype=torch.float64)
        rows.append(
            {
                "method_id": method_id,
                "method": METHOD_NAMES[method_id],
                "budget": budget,
                "metric": metric,
                "count": len(values),
                "mean": float(tensor.mean().item()),
                "std": float(tensor.std(unbiased=False).item()),
                "median": float(tensor.median().item()),
                "p90": float(torch.quantile(tensor, 0.9).item()),
            }
        )
    return rows
