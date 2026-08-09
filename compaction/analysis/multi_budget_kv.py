"""Selectable multi-budget experiments for prefix-truncatable compact KV."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compaction.algorithms.omp import OMPCompaction


DEFAULT_BUDGET_RATIOS = (0.05, 0.0625, 0.075, 0.0875, 0.10)
DEFAULT_METHOD_IDS = ("M1", "M7", "M10")
METHOD_NAMES = {
    "M1": "independent_per_budget_am_omp",
    "M3": "omp_trajectory_per_budget_reference",
    "M4": "max_budget_direct_truncation",
    "M5": "joint_beta_independent_value",
    "M6": "joint_beta_joint_value",
    "M7": "per_budget_beta_joint_value",
    "M8": "max_budget_beta_prefix_joint_value",
    "M10": "per_budget_beta_residual_value",
}


@dataclass(frozen=True)
class MultiBudgetConfig:
    """Numerical configuration shared by all budgets for one fitting problem."""

    budget_ratios: Tuple[float, ...] = DEFAULT_BUDGET_RATIOS
    budget_weights: Tuple[float, ...] = (1.0,) * len(DEFAULT_BUDGET_RATIOS)
    ridge: float = 1e-3
    joint_nnls_iters: int = 100
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        ratios = tuple(float(value) for value in self.budget_ratios)
        weights = tuple(float(value) for value in self.budget_weights)
        object.__setattr__(self, "budget_ratios", ratios)
        object.__setattr__(self, "budget_weights", weights)
        if len(ratios) < 2:
            raise ValueError("budget_ratios must contain at least two entries")
        if any(not 0 < ratio <= 1 for ratio in ratios):
            raise ValueError("budget_ratios must lie in (0, 1]")
        if any(right <= left for left, right in zip(ratios, ratios[1:])):
            raise ValueError("budget_ratios must be strictly increasing")
        if len(weights) != len(ratios):
            raise ValueError("budget_weights must match budget_ratios")
        if any(weight <= 0 for weight in weights):
            raise ValueError("budget_weights must be positive")
        if self.ridge < 0:
            raise ValueError("ridge must be non-negative")
        if self.joint_nnls_iters < 0:
            raise ValueError("joint_nnls_iters must be non-negative")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

    def budget_counts(self, token_count: int) -> Tuple[int, ...]:
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        counts = tuple(max(1, int(round(token_count * ratio))) for ratio in self.budget_ratios)
        if any(right <= left for left, right in zip(counts, counts[1:])):
            pairs = ", ".join(
                f"{ratio:g}->{count}"
                for ratio, count in zip(self.budget_ratios, counts)
            )
            raise ValueError(
                "budget ratios map to duplicate or non-increasing key counts: " + pairs
            )
        if counts[-1] > token_count:
            raise ValueError("maximum budget exceeds the FullKV token count")
        return counts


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
class MultiBudgetProblem:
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
    """One method/budget compact cache kept in memory for evaluation."""

    method_id: str
    budget_index: int
    budget_ratio: float
    indices: List[int]
    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    beta_source: str
    value_source: str

    def prefix(
        self,
        width: int,
        budget_index: int,
        budget_ratio: float,
        *,
        beta_source: Optional[str] = None,
        value_source: Optional[str] = None,
    ) -> "CompactCache":
        return CompactCache(
            method_id=self.method_id,
            budget_index=budget_index,
            budget_ratio=budget_ratio,
            indices=list(self.indices[:width]),
            keys=self.keys[:width].clone(),
            beta=self.beta[:width].clone(),
            values=self.values[:width].clone(),
            beta_source=beta_source or self.beta_source,
            value_source=value_source or self.value_source,
        )


@dataclass
class MultiBudgetResult:
    """Tensor caches plus JSON-safe records for one fitting problem."""

    caches: Dict[Tuple[str, int], CompactCache]
    fit_records: List[Dict]
    test_records: List[Dict]
    diagnostics: Dict
    stage_diagnostics: List[Dict]
    omp_checkpoints: Dict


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


def _partition_system(problem: MultiBudgetProblem) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1])
    if problem.attention_bias_fit is not None:
        logits = logits + torch.broadcast_to(
            problem.attention_bias_fit.float(), logits.shape
        )
    exp_full = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    return exp_full, exp_full.sum(dim=1)


def solve_joint_beta(
    omp: OMPCompaction,
    problem: MultiBudgetProblem,
    ordered_indices: Sequence[int],
    budgets: Sequence[int],
    config: MultiBudgetConfig,
) -> Tuple[torch.Tensor, Dict]:
    """Fit one non-negative beta vector jointly across every Key prefix."""
    exp_full, target = _partition_system(problem)
    index_tensor = torch.as_tensor(
        ordered_indices, device=problem.full_k.device, dtype=torch.long
    )
    design_max = exp_full.index_select(1, index_tensor)
    max_budget = budgets[-1]
    stacked_design = torch.cat(
        [
            math.sqrt(weight) * pad_design(design_max[:, :budget], max_budget)
            for budget, weight in zip(budgets, config.budget_weights)
        ],
        dim=0,
    )
    stacked_target = torch.cat(
        [math.sqrt(weight) * target for weight in config.budget_weights], dim=0
    )
    weights = omp._nnls_pg(
        stacked_design,
        stacked_target,
        config.joint_nnls_iters,
        omp.nnls_lower_bound,
        omp.nnls_upper_bound,
    ).float().clamp_min(1e-12)
    beta = torch.log(weights)
    residual = stacked_design @ weights - stacked_target
    return beta, {
        "joint_beta_residual_frobenius_squared": float(
            residual.double().square().sum().item()
        ),
        "joint_beta_min_weight": float(weights.min().item()),
        "joint_beta_max_weight": float(weights.max().item()),
        "joint_beta_finite": bool(torch.isfinite(beta).all().item()),
    }


def relative_frobenius_squared(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> float:
    residual = prediction.double() - target.double()
    numerator = residual.square().sum()
    denominator = target.double().square().sum() + epsilon
    return float((numerator / denominator).item())


def _record_budget_fields(problem: MultiBudgetProblem, cache: CompactCache) -> Dict:
    num_keys = len(cache.indices)
    return {
        "budget_index": cache.budget_index,
        "budget_ratio": cache.budget_ratio,
        "num_keys": num_keys,
        "actual_budget_ratio": num_keys / int(problem.full_k.shape[0]),
    }


def _fit_record(
    problem: MultiBudgetProblem,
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
        **_record_budget_fields(problem, cache),
        "fit_frobenius_squared": float(residual.square().sum().item()),
        "fit_relative_frobenius_squared": relative_frobenius_squared(
            prediction, y_fit, epsilon
        ),
        "beta_source": cache.beta_source,
        "value_source": cache.value_source,
    }


def _test_records(
    problem: MultiBudgetProblem,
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
                    **_record_budget_fields(problem, cache),
                    "num_test_queries": int(queries.shape[0]),
                    "global_relative_frobenius_squared": relative_frobenius_squared(
                        prediction, target, epsilon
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
                    "beta_source": cache.beta_source,
                    "value_source": cache.value_source,
                }
            )
    return records


def _fit_value(
    problem: MultiBudgetProblem,
    keys: torch.Tensor,
    beta: torch.Tensor,
    y_fit: torch.Tensor,
    config: MultiBudgetConfig,
) -> torch.Tensor:
    return solve_value_lsq(
        compact_design(problem.q_fit, keys, beta), y_fit, config.ridge
    )


def _fit_joint_value(
    designs: Sequence[torch.Tensor],
    y_fit: torch.Tensor,
    budgets: Sequence[int],
    config: MultiBudgetConfig,
) -> torch.Tensor:
    max_budget = budgets[-1]
    stacked_design = torch.cat(
        [
            math.sqrt(weight) * pad_design(design, max_budget)
            for design, weight in zip(designs, config.budget_weights)
        ],
        dim=0,
    )
    stacked_target = torch.cat(
        [math.sqrt(weight) * y_fit for weight in config.budget_weights], dim=0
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


def _trajectory_diagnostics(
    trajectory: Mapping[int, Mapping],
    budgets: Sequence[int],
    ratios: Sequence[float],
) -> List[Dict]:
    rows = []
    for index in range(1, len(budgets)):
        previous_budget = budgets[index - 1]
        current_budget = budgets[index]
        if previous_budget not in trajectory or current_budget not in trajectory:
            continue
        previous = trajectory[previous_budget]
        current = trajectory[current_budget]
        previous_beta = previous["beta"].float()
        current_prefix = current["beta"][:previous_budget].float()
        delta = current_prefix - previous_beta
        rows.append(
            {
                "previous_budget_index": index - 1,
                "budget_index": index,
                "previous_budget_ratio": float(ratios[index - 1]),
                "budget_ratio": float(ratios[index]),
                "previous_num_keys": previous_budget,
                "num_keys": current_budget,
                "key_prefix_is_exact": (
                    list(previous["indices"])
                    == list(current["indices"])[:previous_budget]
                ),
                "beta_prefix_l2": float(torch.linalg.vector_norm(delta).item()),
                "beta_prefix_max_abs": float(delta.abs().max().item()),
                "beta_prefix_cosine": float(
                    F.cosine_similarity(
                        previous_beta.unsqueeze(0), current_prefix.unsqueeze(0), dim=1
                    ).item()
                ),
            }
        )
    return rows


def run_multi_budget_experiment(
    problem: MultiBudgetProblem,
    omp: OMPCompaction,
    config: MultiBudgetConfig,
    method_ids: Optional[Sequence[str]] = None,
) -> MultiBudgetResult:
    """Fit selected methods without allowing held-out queries to affect caches."""
    requested = _normalize_method_ids(method_ids)
    requested_set = set(requested)
    budgets = config.budget_counts(int(problem.full_k.shape[0]))
    if problem.q_fit.shape[0] < budgets[-1]:
        raise ValueError(
            f"q_fit has {problem.q_fit.shape[0]} queries but maximum budget is "
            f"{budgets[-1]}"
        )
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("the multi-budget experiment requires OMP key dropping disabled")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )

    independent: Dict[int, Mapping] = {}
    if "M1" in requested_set:
        for budget in budgets:
            independent[budget] = omp.compute_prefix_checkpoints(
                problem.full_k,
                problem.q_fit,
                [budget],
                problem.attention_bias_fit,
            )[budget]

    if "M4" in requested_set and budgets[-1] not in independent:
        independent[budgets[-1]] = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            [budgets[-1]],
            problem.attention_bias_fit,
        )[budgets[-1]]

    trajectory: Dict[int, Mapping] = {}
    trajectory_methods = requested_set.intersection(
        ("M3", "M5", "M6", "M7", "M8", "M10")
    )
    if trajectory_methods:
        needs_every_checkpoint = bool(
            trajectory_methods.intersection(("M3", "M7", "M10"))
        )
        requested_budgets = budgets if needs_every_checkpoint else (budgets[-1],)
        trajectory = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            requested_budgets,
            problem.attention_bias_fit,
        )

    max_checkpoint = trajectory.get(budgets[-1])
    ordered_indices = (
        list(max_checkpoint["indices"]) if max_checkpoint is not None else None
    )
    ordered_keys = (
        max_checkpoint["keys"].float() if max_checkpoint is not None else None
    )

    caches: Dict[Tuple[str, int], CompactCache] = {}

    def add_cache(
        method_id: str,
        budget_index: int,
        checkpoint: Mapping,
        beta_source: str,
        value_source: str,
        values: Optional[torch.Tensor] = None,
    ) -> CompactCache:
        keys = checkpoint["keys"].float()
        beta = checkpoint["beta"].float()
        fitted_values = (
            _fit_value(problem, keys, beta, y_fit, config)
            if values is None
            else values
        )
        cache = CompactCache(
            method_id=method_id,
            budget_index=budget_index,
            budget_ratio=config.budget_ratios[budget_index],
            indices=list(checkpoint["indices"]),
            keys=keys,
            beta=beta,
            values=fitted_values,
            beta_source=beta_source,
            value_source=value_source,
        )
        caches[(method_id, budget_index)] = cache
        return cache

    if "M1" in requested_set:
        for index, budget in enumerate(budgets):
            add_cache(
                "M1",
                index,
                independent[budget],
                "independent_per_budget_omp",
                "independent_per_budget_lsq",
            )

    if "M3" in requested_set:
        for index, budget in enumerate(budgets):
            add_cache(
                "M3",
                index,
                trajectory[budget],
                "trajectory_per_budget_checkpoint",
                "independent_per_budget_lsq",
            )

    if "M4" in requested_set:
        max_index = len(budgets) - 1
        max_cache = add_cache(
            "M4",
            max_index,
            independent[budgets[-1]],
            "independent_max_budget_omp",
            "independent_max_budget_lsq",
        )
        for index, budget in enumerate(budgets[:-1]):
            caches[("M4", index)] = max_cache.prefix(
                budget,
                index,
                config.budget_ratios[index],
                beta_source="truncated_max_budget_beta",
                value_source="truncated_max_budget_value",
            )

    diagnostics: Dict = {}
    joint_beta = None
    if requested_set.intersection(("M5", "M6")):
        joint_beta, joint_diagnostics = solve_joint_beta(
            omp, problem, ordered_indices, budgets, config
        )
        diagnostics.update(joint_diagnostics)

    if "M5" in requested_set:
        for index, budget in enumerate(budgets):
            beta = joint_beta[:budget]
            keys = ordered_keys[:budget]
            values = _fit_value(problem, keys, beta, y_fit, config)
            caches[("M5", index)] = CompactCache(
                "M5",
                index,
                config.budget_ratios[index],
                ordered_indices[:budget],
                keys.clone(),
                beta.clone(),
                values,
                "joint_beta_prefix",
                "independent_per_budget_lsq",
            )

    if "M6" in requested_set:
        designs = [
            compact_design(problem.q_fit, ordered_keys[:budget], joint_beta[:budget])
            for budget in budgets
        ]
        joint_value = _fit_joint_value(designs, y_fit, budgets, config)
        for index, budget in enumerate(budgets):
            caches[("M6", index)] = CompactCache(
                "M6",
                index,
                config.budget_ratios[index],
                ordered_indices[:budget],
                ordered_keys[:budget].clone(),
                joint_beta[:budget].clone(),
                joint_value[:budget].clone(),
                "joint_beta_prefix",
                "joint_value_prefix",
            )

    if "M7" in requested_set:
        per_budget_beta = [trajectory[budget]["beta"].float() for budget in budgets]
        designs = [
            compact_design(problem.q_fit, ordered_keys[:budget], beta)
            for budget, beta in zip(budgets, per_budget_beta)
        ]
        joint_value = _fit_joint_value(designs, y_fit, budgets, config)
        for index, (budget, beta) in enumerate(zip(budgets, per_budget_beta)):
            caches[("M7", index)] = CompactCache(
                "M7",
                index,
                config.budget_ratios[index],
                ordered_indices[:budget],
                ordered_keys[:budget].clone(),
                beta.clone(),
                joint_value[:budget].clone(),
                "trajectory_per_budget_checkpoint",
                "joint_value_prefix_per_budget_beta",
            )

    if "M8" in requested_set:
        beta_max = max_checkpoint["beta"].float()
        designs = [
            compact_design(problem.q_fit, ordered_keys[:budget], beta_max[:budget])
            for budget in budgets
        ]
        joint_value = _fit_joint_value(designs, y_fit, budgets, config)
        for index, budget in enumerate(budgets):
            caches[("M8", index)] = CompactCache(
                "M8",
                index,
                config.budget_ratios[index],
                ordered_indices[:budget],
                ordered_keys[:budget].clone(),
                beta_max[:budget].clone(),
                joint_value[:budget].clone(),
                "max_budget_beta_prefix",
                "joint_value_max_beta_prefix",
            )

    stage_diagnostics: List[Dict] = []
    if "M10" in requested_set:
        value_prefix: Optional[torch.Tensor] = None
        previous_budget = 0
        for index, budget in enumerate(budgets):
            checkpoint = trajectory[budget]
            beta = checkpoint["beta"].float()
            keys = ordered_keys[:budget]
            design = compact_design(problem.q_fit, keys, beta)
            if index == 0:
                value_prefix = solve_value_lsq(design, y_fit, config.ridge)
                value_source = "initial_budget_lsq"
            else:
                frozen_prefix = value_prefix
                residual_before = y_fit - design[:, :previous_budget] @ frozen_prefix
                new_design = design[:, previous_budget:budget]
                new_values = solve_value_lsq(
                    new_design, residual_before, config.ridge
                )
                value_prefix = torch.cat((frozen_prefix, new_values), dim=0)
                residual_after = y_fit - design @ value_prefix
                before_squared = residual_before.double().square().sum()
                after_squared = residual_after.double().square().sum()
                reduction = before_squared - after_squared
                stage_diagnostics.append(
                    {
                        "method_id": "M10",
                        "previous_budget_index": index - 1,
                        "budget_index": index,
                        "previous_budget_ratio": config.budget_ratios[index - 1],
                        "budget_ratio": config.budget_ratios[index],
                        "previous_num_keys": previous_budget,
                        "num_keys": budget,
                        "added_num_keys": budget - previous_budget,
                        "residual_before_frobenius_squared": float(
                            before_squared.item()
                        ),
                        "residual_after_frobenius_squared": float(
                            after_squared.item()
                        ),
                        "residual_reduction": float(reduction.item()),
                        "residual_reduction_fraction": float(
                            (reduction / before_squared.clamp_min(config.epsilon)).item()
                        ),
                        "value_prefix_is_exact": bool(
                            torch.equal(frozen_prefix, value_prefix[:previous_budget])
                        ),
                    }
                )
                value_source = "frozen_prefix_plus_residual_block_lsq"
            caches[("M10", index)] = CompactCache(
                "M10",
                index,
                config.budget_ratios[index],
                ordered_indices[:budget],
                keys.clone(),
                beta.clone(),
                value_prefix.clone(),
                "trajectory_per_budget_checkpoint",
                value_source,
            )
            previous_budget = budget

    diagnostics["trajectory_transitions"] = _trajectory_diagnostics(
        trajectory, budgets, config.budget_ratios
    )
    diagnostics["m10_stages"] = stage_diagnostics

    fit_records = [
        _fit_record(problem, cache, y_fit, config.epsilon)
        for _, cache in sorted(caches.items())
    ]
    test_records = [
        record
        for _, cache in sorted(caches.items())
        for record in _test_records(problem, cache, config.epsilon)
    ]

    checkpoint_records: Dict = {}
    if independent:
        checkpoint_records["independent"] = {
            index: independent[budget] for index, budget in enumerate(budgets)
            if budget in independent
        }
    if trajectory:
        checkpoint_records["trajectory"] = {
            index: trajectory[budget] for index, budget in enumerate(budgets)
            if budget in trajectory
        }
    if joint_beta is not None:
        checkpoint_records["joint_beta"] = {
            "indices": ordered_indices,
            "beta": joint_beta,
        }

    return MultiBudgetResult(
        caches=caches,
        fit_records=fit_records,
        test_records=test_records,
        diagnostics=diagnostics,
        stage_diagnostics=stage_diagnostics,
        omp_checkpoints=checkpoint_records,
    )


def summarize_test_records(
    records: Iterable[Mapping],
    metric: str = "global_relative_frobenius_squared",
) -> List[Dict]:
    """Summarize records by method and requested budget ratio."""
    grouped: Dict[Tuple[str, int, float], List[float]] = {}
    for record in records:
        key = (
            str(record["method_id"]),
            int(record["budget_index"]),
            float(record["budget_ratio"]),
        )
        grouped.setdefault(key, []).append(float(record[metric]))
    rows = []
    for (method_id, budget_index, budget_ratio), values in sorted(grouped.items()):
        tensor = torch.tensor(values, dtype=torch.float64)
        rows.append(
            {
                "method_id": method_id,
                "method": METHOD_NAMES[method_id],
                "budget_index": budget_index,
                "budget_ratio": budget_ratio,
                "metric": metric,
                "count": len(values),
                "mean": float(tensor.mean().item()),
                "std": float(tensor.std(unbiased=False).item()),
                "median": float(tensor.median().item()),
                "p90": float(torch.quantile(tensor, 0.9).item()),
            }
        )
    return rows
