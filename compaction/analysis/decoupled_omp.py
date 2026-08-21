"""Controlled Original-OMP versus fully staged Decoupled-OMP experiment.

``Decoupled-OMP`` is the experiment label used by the runner.  Its selector is
not classical orthogonal matching pursuit: it is a unit-weight residual greedy
rule.  In particular, neither beta nor Value is fitted while the Key order is
being selected.  Once the entire maximum-budget order is frozen, beta and
Value are fitted independently at every requested budget.

Held-out queries are consumed only after both methods' caches are frozen.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    relative_frobenius_squared,
    solve_value_lsq,
    teacher_output,
)


ORIGINAL_METHOD_ID = "original_omp"
DECOUPLED_METHOD_ID = "decoupled_omp"
METHOD_NAMES = {
    ORIGINAL_METHOD_ID: "Original-OMP",
    DECOUPLED_METHOD_ID: "Decoupled-OMP",
}

ROUTING_SUMMARY_METRICS = {
    "relative_mass_sse": "lower_is_better",
    "mean_log_mass_ratio": "signed_descriptive",
    "std_log_mass_ratio": "lower_is_better",
    "p90_abs_centered_log_mass_ratio": "lower_is_better",
    "l_p_b": "lower_is_better",
    "l_p_a": "lower_is_better",
    "d_dist_l1_mean": "lower_is_better",
    "d_dist_l1_median": "lower_is_better",
    "d_dist_l1_p90": "lower_is_better",
    "g_norm_p": "higher_is_better",
    "d_sub": "descriptive_only",
    "rank_bc": "descriptive_only",
    "rank_ac": "descriptive_only",
    "l_y_b": "lower_is_better",
    "l_y_a": "lower_is_better",
    "g_norm_y": "higher_is_better",
}

DecoupledOMPProblem = DualBudgetProblem


@dataclass(frozen=True)
class DecoupledOMPConfig:
    """Numerical configuration for one layer/KV-head comparison."""

    budgets: Tuple[int, ...]
    budget_ratios: Tuple[float, ...]
    ridge: float = 0.0
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        ratios = tuple(float(value) for value in self.budget_ratios)
        if len(budgets) < 2:
            raise ValueError("at least two budgets are required")
        if any(value <= 0 for value in budgets):
            raise ValueError("budgets must be positive")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing and unique")
        if len(ratios) != len(budgets):
            raise ValueError("budget_ratios must contain one value per budget")
        if any(value <= 0 or value > 1 for value in ratios):
            raise ValueError("budget_ratios must lie in (0, 1]")
        if any(left >= right for left, right in zip(ratios, ratios[1:])):
            raise ValueError("budget_ratios must be strictly increasing")
        if self.ridge != 0:
            raise ValueError("the controlled Value fit requires ridge=0")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "budget_ratios", ratios)


@dataclass
class DecoupledSelection:
    """One maximum-budget unit-weight Key order and its scalar diagnostics."""

    order: List[int]
    unit_residual_relative_by_budget: Dict[int, float]
    elapsed_seconds: float


@dataclass
class FittedCache:
    """Runtime-only compact cache for one method and one budget."""

    method_id: str
    budget_index: int
    budget_ratio: float
    budget_tokens: int
    indices: List[int]
    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    beta_source: str
    value_source: str
    selection_seconds: float
    beta_fit_seconds: Optional[float]
    value_fit_seconds: float


@dataclass
class DecoupledOMPResult:
    """Runtime caches plus JSON-safe scalar records for one fitting unit."""

    caches: Dict[Tuple[str, int], FittedCache]
    fit_records: List[Dict]
    test_records: List[Dict]
    support_diagnostics: List[Dict]
    routing_diagnostics: List[Dict]
    diagnostics: Dict


def compute_budgets(
    token_count: int, budget_ratios: Sequence[float]
) -> Tuple[int, ...]:
    """Round ratios to token budgets without silently repairing collisions."""

    if token_count <= 0:
        raise ValueError("token_count must be positive")
    ratios = tuple(float(value) for value in budget_ratios)
    if len(ratios) < 2:
        raise ValueError("at least two budget ratios are required")
    if any(value <= 0 or value > 1 for value in ratios):
        raise ValueError("budget ratios must lie in (0, 1]")
    if any(left >= right for left, right in zip(ratios, ratios[1:])):
        raise ValueError("budget ratios must be strictly increasing")
    budgets = tuple(max(1, int(round(token_count * ratio))) for ratio in ratios)
    if any(left >= right for left, right in zip(budgets, budgets[1:])):
        raise ValueError(
            "budget ratios do not yield strictly increasing token budgets: "
            f"token_count={token_count}, ratios={list(ratios)}, "
            f"budgets={list(budgets)}"
        )
    return budgets


def _partition_mass_problem(
    full_k: torch.Tensor,
    q_fit: torch.Tensor,
    attention_bias: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the same row-shifted partition dictionary used by AM-OMP."""

    if full_k.ndim != 2 or q_fit.ndim != 2:
        raise ValueError("full_k and q_fit must both be rank-2")
    if full_k.shape[0] == 0 or full_k.shape[1] == 0 or q_fit.shape[0] == 0:
        raise ValueError("full_k and q_fit must be non-empty")
    if full_k.shape[1] != q_fit.shape[1]:
        raise ValueError("full_k and q_fit must share their head dimension")
    if not bool(torch.isfinite(full_k).all().item()):
        raise ValueError("full_k contains NaN or Inf")
    if not bool(torch.isfinite(q_fit).all().item()):
        raise ValueError("q_fit contains NaN or Inf")

    scores = q_fit @ full_k.T
    scores = scores.to(torch.float32) / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        try:
            scores = scores + torch.broadcast_to(
                attention_bias.to(device=scores.device, dtype=torch.float32),
                scores.shape,
            )
        except Exception as exc:
            raise ValueError(
                f"attention_bias must be broadcastable to {tuple(scores.shape)}, "
                f"got {tuple(attention_bias.shape)}"
            ) from exc
    row_max = scores.max(dim=1, keepdim=True).values
    dictionary = torch.exp(scores - row_max)
    target = dictionary.sum(dim=1)
    if not bool(torch.isfinite(dictionary).all().item()):
        raise ValueError("partition dictionary contains NaN or Inf")
    return dictionary, target


def select_unit_weight_order(
    full_k: torch.Tensor,
    q_fit: torch.Tensor,
    budgets: Sequence[int],
    attention_bias: Optional[torch.Tensor] = None,
) -> DecoupledSelection:
    """Select a Key order with beta fixed to zero throughout selection.

    This function intentionally has no OMP/NNLS solver argument.  Its residual
    is ``target - sum(selected_dictionary_columns)`` at every step.  Post-hoc
    beta fitting therefore cannot affect this order or any of its prefixes.
    """

    normalized = tuple(int(value) for value in budgets)
    if len(normalized) < 2:
        raise ValueError("at least two budgets are required")
    if any(value <= 0 for value in normalized):
        raise ValueError("budgets must be positive")
    if any(left >= right for left, right in zip(normalized, normalized[1:])):
        raise ValueError("budgets must be strictly increasing and unique")
    if normalized[-1] > full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")

    started = time.perf_counter()
    dictionary, target = _partition_mass_problem(full_k, q_fit, attention_bias)
    token_count = dictionary.shape[1]
    selected = torch.empty(
        normalized[-1], dtype=torch.long, device=dictionary.device
    )
    selected_mask = torch.zeros(
        token_count, dtype=torch.bool, device=dictionary.device
    )
    current = torch.zeros_like(target)
    checkpoint_set = set(normalized)
    residual_by_budget: Dict[int, float] = {}
    denominator = target.double().square().sum().clamp_min(1e-30)

    for position in range(normalized[-1]):
        residual = target - current
        correlation = dictionary.transpose(0, 1) @ residual
        correlation[selected_mask] = -float("inf")
        index = int(torch.argmax(correlation).item())
        if not bool(torch.isfinite(correlation[index]).item()):
            raise RuntimeError("unit-weight selection ran out of finite candidates")
        selected[position] = index
        selected_mask[index] = True
        current = current + dictionary[:, index]
        width = position + 1
        if width in checkpoint_set:
            checkpoint_residual = current.double() - target.double()
            residual_by_budget[width] = float(
                (checkpoint_residual.square().sum() / denominator).item()
            )

    return DecoupledSelection(
        order=selected.cpu().tolist(),
        unit_residual_relative_by_budget=residual_by_budget,
        elapsed_seconds=time.perf_counter() - started,
    )


def _fit_cache(
    problem: DecoupledOMPProblem,
    method_id: str,
    budget_index: int,
    budget_ratio: float,
    indices: Sequence[int],
    beta: torch.Tensor,
    y_fit: torch.Tensor,
    config: DecoupledOMPConfig,
    selection_seconds: float,
    beta_fit_seconds: Optional[float],
    beta_source: str,
) -> FittedCache:
    index_list = [int(value) for value in indices]
    index_tensor = torch.tensor(
        index_list, dtype=torch.long, device=problem.full_k.device
    )
    keys = problem.full_k[index_tensor].float()
    beta = beta.detach().float().clone()
    design = compact_design(problem.q_fit, keys, beta)
    value_started = time.perf_counter()
    values = solve_value_lsq(design, y_fit, config.ridge)
    value_seconds = time.perf_counter() - value_started
    return FittedCache(
        method_id=method_id,
        budget_index=budget_index,
        budget_ratio=float(budget_ratio),
        budget_tokens=len(index_list),
        indices=index_list,
        keys=keys,
        beta=beta,
        values=values,
        beta_source=beta_source,
        value_source="per_budget_lsq",
        selection_seconds=float(selection_seconds),
        beta_fit_seconds=(
            None if beta_fit_seconds is None else float(beta_fit_seconds)
        ),
        value_fit_seconds=float(value_seconds),
    )


def _fit_record(
    problem: DecoupledOMPProblem,
    cache: FittedCache,
    y_fit: torch.Tensor,
    epsilon: float,
) -> Dict:
    prediction = compact_design(problem.q_fit, cache.keys, cache.beta) @ cache.values
    residual = prediction.double() - y_fit.double()
    residual_sse = float(residual.square().sum().item())
    target_sse = float(y_fit.double().square().sum().item())
    return {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "method_id": cache.method_id,
        "method": METHOD_NAMES[cache.method_id],
        "budget_index": cache.budget_index,
        "budget_ratio": cache.budget_ratio,
        "budget_tokens": cache.budget_tokens,
        "num_fit_queries": int(problem.q_fit.shape[0]),
        "fit_frobenius_squared": residual_sse,
        "fit_target_frobenius_squared": target_sse,
        "fit_relative_frobenius_squared": relative_frobenius_squared(
            prediction, y_fit, epsilon
        ),
        "beta_source": cache.beta_source,
        "value_source": cache.value_source,
        "selection_seconds": cache.selection_seconds,
        "beta_fit_seconds": cache.beta_fit_seconds,
        "value_fit_seconds": cache.value_fit_seconds,
    }


def _test_records(
    problem: DecoupledOMPProblem,
    cache: FittedCache,
    epsilon: float,
) -> List[Dict]:
    records: List[Dict] = []
    for group in problem.test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head]
            target = teacher_output(queries, problem.full_k, problem.full_v)
            prediction = compact_design(queries, cache.keys, cache.beta) @ cache.values
            residual = prediction.double() - target.double()
            residual_sse = float(residual.square().sum().item())
            target_sse = float(target.double().square().sum().item())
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
                    "budget_index": cache.budget_index,
                    "budget_ratio": cache.budget_ratio,
                    "budget_tokens": cache.budget_tokens,
                    "num_test_queries": int(queries.shape[0]),
                    "test_frobenius_squared": residual_sse,
                    "test_target_frobenius_squared": target_sse,
                    "global_relative_frobenius_squared": (
                        residual_sse / (target_sse + epsilon)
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
                    "last_question_token_error": float(
                        per_query[last_index].item()
                    ),
                    "output_cosine_similarity": float(cosine.mean().item()),
                }
            )
    return records


def _mass_relative_residual(
    dictionary: torch.Tensor,
    target: torch.Tensor,
    indices: Sequence[int],
    beta: torch.Tensor,
    epsilon: float,
) -> float:
    index_tensor = torch.tensor(
        list(indices), dtype=torch.long, device=dictionary.device
    )
    prediction = dictionary[:, index_tensor] @ torch.exp(beta.float())
    residual = prediction.double() - target.double()
    return float(
        (
            residual.square().sum()
            / (target.double().square().sum() + epsilon)
        ).item()
    )


def _routing_distribution(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the row-shifted FullKV dictionary and its row sums in FP32."""

    scores = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        scores = scores + torch.broadcast_to(attention_bias.float(), scores.shape)
    row_max = scores.max(dim=1, keepdim=True).values
    dictionary = torch.exp(scores - row_max)
    normalizer = dictionary.sum(dim=1)
    if not bool(torch.isfinite(dictionary).all().item()):
        raise RuntimeError("held-out routing dictionary contains NaN or Inf")
    return dictionary, normalizer


def _quantile_tensor(values: torch.Tensor, probability: float) -> float:
    if values.numel() == 0:
        raise ValueError("cannot take a quantile of an empty tensor")
    return float(torch.quantile(values.float(), probability).item())


def _orthonormal_column_basis(matrix: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Return a thin SVD basis using the documented numerical-rank threshold."""

    if matrix.ndim != 2:
        raise ValueError("routing matrix must be rank-2")
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return matrix.new_zeros((rows, 0)), 0
    left, singular_values, _ = torch.linalg.svd(matrix.float(), full_matrices=False)
    if singular_values.numel() == 0 or float(singular_values[0].item()) == 0.0:
        return matrix.new_zeros((rows, 0)), 0
    threshold = (
        max(rows, columns)
        * torch.finfo(left.dtype).eps
        * singular_values[0]
    )
    rank = int((singular_values > threshold).sum().item())
    return left[:, :rank], rank


def _projection_residual_loss(
    basis: torch.Tensor, target: torch.Tensor, epsilon: float
) -> float:
    """Compute ||(I - QQ^T)Y||_F^2 / ||Y||_F^2 without materializing QQ^T."""

    if basis.shape[0] != target.shape[0]:
        raise ValueError("routing basis and target must have the same row count")
    if basis.shape[1]:
        residual = target.float() - basis @ (basis.T @ target.float())
    else:
        residual = target.float()
    numerator = residual.double().square().sum()
    denominator = target.double().square().sum() + epsilon
    return float((numerator / denominator).item())


def _routing_diagnostic_records(
    problem: DecoupledOMPProblem,
    cache: FittedCache,
    epsilon: float,
) -> List[Dict]:
    """Measure held-out distribution and oracle routing-space diagnostics.

    The current ``TestQueryGroup`` interface does not carry a held-out
    attention bias.  This intentionally matches ``_test_records``: support and
    beta used fit-time bias when supplied, while held-out routing is evaluated
    with the same unbiased attention semantics as held-out output loss.
    """

    index_tensor = torch.tensor(
        cache.indices, dtype=torch.long, device=problem.full_k.device
    )
    weights = torch.exp(cache.beta.float())
    if not bool(torch.isfinite(weights).all().item()):
        raise RuntimeError("compact beta produces non-finite routing weights")
    records: List[Dict] = []
    for group in problem.test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head]
            dictionary, full_normalizer = _routing_distribution(
                queries, problem.full_k
            )
            selected = dictionary[:, index_tensor]
            weighted = selected * weights.unsqueeze(0)
            compact_normalizer = weighted.sum(dim=1)
            if bool((compact_normalizer <= 0).any().item()):
                raise RuntimeError("compact routing normalizer must be positive")

            full_attention = dictionary / full_normalizer.unsqueeze(1)
            b_compact = weighted / full_normalizer.unsqueeze(1)
            a_compact = weighted / compact_normalizer.unsqueeze(1)
            full_on_support = full_attention[:, index_tensor]
            target_norm_squared = full_attention.double().square().sum()

            def distribution_loss(compact: torch.Tensor) -> float:
                # The compact matrix is conceptually embedded with zeros at all
                # non-support FullKV token coordinates.
                residual_squared = (
                    target_norm_squared
                    - 2 * (compact.double() * full_on_support.double()).sum()
                    + compact.double().square().sum()
                ).clamp_min(0)
                return float(
                    (residual_squared / (target_norm_squared + epsilon)).item()
                )

            log_mass_ratio = torch.log(compact_normalizer / full_normalizer)
            centered_log_mass_ratio = log_mass_ratio - log_mass_ratio.mean()
            distance_per_query = (a_compact - b_compact).abs().sum(dim=1)
            b_basis, rank_b = _orthonormal_column_basis(b_compact)
            a_basis, rank_a = _orthonormal_column_basis(a_compact)
            overlap_squared = (
                (a_basis.T @ b_basis).double().square().sum()
                if rank_a and rank_b
                else torch.zeros((), device=queries.device, dtype=torch.float64)
            )
            subspace_distance_squared = max(
                0.0, float(rank_a + rank_b - 2 * overlap_squared.item())
            )
            teacher = full_attention @ problem.full_v.float()
            loss_y_b = _projection_residual_loss(b_basis, teacher, epsilon)
            loss_y_a = _projection_residual_loss(a_basis, teacher, epsilon)
            loss_p_b = distribution_loss(b_compact)
            loss_p_a = distribution_loss(a_compact)
            mass_residual = compact_normalizer.double() - full_normalizer.double()
            mass_relative_sse = float(
                (
                    mass_residual.square().sum()
                    / (full_normalizer.double().square().sum() + epsilon)
                ).item()
            )
            records.append(
                {
                    "sample_id": problem.sample_id,
                    "question_id": group.question_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "query_head_id": int(query_head_id),
                    "method_id": cache.method_id,
                    "method": METHOD_NAMES[cache.method_id],
                    "budget_index": cache.budget_index,
                    "budget_ratio": cache.budget_ratio,
                    "budget_tokens": cache.budget_tokens,
                    "num_test_queries": int(queries.shape[0]),
                    "routing_only": True,
                    "oracle_routing_space": True,
                    "qtest_used_for_fitting": False,
                    "beta_source": cache.beta_source,
                    "relative_mass_sse": mass_relative_sse,
                    "mean_log_mass_ratio": float(log_mass_ratio.mean().item()),
                    "std_log_mass_ratio": float(
                        log_mass_ratio.std(unbiased=False).item()
                    ),
                    "p90_abs_centered_log_mass_ratio": _quantile_tensor(
                        centered_log_mass_ratio.abs(), 0.90
                    ),
                    "l_p_b": loss_p_b,
                    "l_p_a": loss_p_a,
                    "d_dist_l1_mean": float(distance_per_query.mean().item()),
                    "d_dist_l1_median": _quantile_tensor(distance_per_query, 0.50),
                    "d_dist_l1_p90": _quantile_tensor(distance_per_query, 0.90),
                    "g_norm_p": loss_p_b - loss_p_a,
                    "d_sub": math.sqrt(subspace_distance_squared),
                    "rank_bc": rank_b,
                    "rank_ac": rank_a,
                    "l_y_b": loss_y_b,
                    "l_y_a": loss_y_a,
                    "g_norm_y": loss_y_b - loss_y_a,
                }
            )
    return records


def _validate_controlled_omp(omp: OMPCompaction) -> None:
    if omp.nnls_iters != 0:
        raise ValueError("controlled beta fitting requires nnls_iters=0")
    if omp.k_choice != 1:
        raise ValueError("controlled Original-OMP requires k_choice=1")
    if omp.nnls_interval != 1:
        raise ValueError("controlled Original-OMP requires nnls_interval=1")
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("controlled Original-OMP requires key dropping disabled")
    if omp.progressive_schedule is not None:
        raise ValueError("controlled Original-OMP requires progressive schedule disabled")
    if omp.use_abs_corr:
        raise ValueError("controlled Original-OMP requires raw correlation")
    if omp.normalize_exp_scores:
        raise ValueError("controlled Original-OMP requires unnormalized columns")


def run_decoupled_omp_experiment(
    problem: DecoupledOMPProblem,
    omp: OMPCompaction,
    config: DecoupledOMPConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> DecoupledOMPResult:
    """Fit both methods before evaluating any held-out query."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    _validate_controlled_omp(omp)
    if config.budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    if problem.q_fit.shape[0] < config.budgets[-1]:
        raise ValueError(
            f"q_fit has {problem.q_fit.shape[0]} rows but maximum budget is "
            f"{config.budgets[-1]}"
        )
    if not problem.test_query_groups:
        raise ValueError("at least one held-out Q_test group is required")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )

    report(f"selecting Original-OMP checkpoints for budgets={list(config.budgets)}")
    original_started = time.perf_counter()
    original_checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(config.budgets),
        problem.attention_bias_fit,
    )
    original_selection_seconds = time.perf_counter() - original_started
    original_order = [
        int(value) for value in original_checkpoints[config.budgets[-1]]["indices"]
    ]
    for budget in config.budgets:
        if list(original_checkpoints[budget]["indices"]) != original_order[:budget]:
            raise RuntimeError("Original-OMP checkpoint is not an exact prefix")

    report("selecting Decoupled-OMP unit-weight order")
    decoupled_selection = select_unit_weight_order(
        problem.full_k,
        problem.q_fit,
        config.budgets,
        problem.attention_bias_fit,
    )
    if len(decoupled_selection.order) != config.budgets[-1]:
        raise RuntimeError("Decoupled-OMP did not return the maximum budget")

    # Freeze all supports before any post-hoc beta or Value fit.  This ordering
    # is what prevents a low-budget checkpoint from influencing later Keys.
    caches: Dict[Tuple[str, int], FittedCache] = {}
    decoupled_beta_fit_count = 0
    for budget_index, (budget, ratio) in enumerate(
        zip(config.budgets, config.budget_ratios)
    ):
        original_checkpoint = original_checkpoints[budget]
        caches[(ORIGINAL_METHOD_ID, budget)] = _fit_cache(
            problem=problem,
            method_id=ORIGINAL_METHOD_ID,
            budget_index=budget_index,
            budget_ratio=ratio,
            indices=original_checkpoint["indices"],
            beta=original_checkpoint["beta"],
            y_fit=y_fit,
            config=config,
            selection_seconds=original_selection_seconds,
            beta_fit_seconds=None,
            beta_source="interim_lstsq_clamp_with_exact_budget_checkpoint",
        )

        decoupled_indices = decoupled_selection.order[:budget]
        beta_started = time.perf_counter()
        decoupled_beta = omp.fit_beta_for_indices(
            problem.full_k,
            problem.q_fit,
            decoupled_indices,
            problem.attention_bias_fit,
        )
        beta_seconds = time.perf_counter() - beta_started
        decoupled_beta_fit_count += 1
        caches[(DECOUPLED_METHOD_ID, budget)] = _fit_cache(
            problem=problem,
            method_id=DECOUPLED_METHOD_ID,
            budget_index=budget_index,
            budget_ratio=ratio,
            indices=decoupled_indices,
            beta=decoupled_beta,
            y_fit=y_fit,
            config=config,
            selection_seconds=decoupled_selection.elapsed_seconds,
            beta_fit_seconds=beta_seconds,
            beta_source="posthoc_per_budget_lstsq_clamp_after_full_order_freeze",
        )

    # Both cache families are now frozen.  Q_test begins only below this line.
    fit_records = [
        _fit_record(problem, cache, y_fit, config.epsilon)
        for cache in caches.values()
    ]
    test_records = [
        row
        for cache in caches.values()
        for row in _test_records(problem, cache, config.epsilon)
    ]
    routing_diagnostics = [
        row
        for cache in caches.values()
        for row in _routing_diagnostic_records(problem, cache, config.epsilon)
    ]

    dictionary, mass_target = _partition_mass_problem(
        problem.full_k, problem.q_fit, problem.attention_bias_fit
    )
    support_diagnostics: List[Dict] = []
    for budget_index, (budget, ratio) in enumerate(
        zip(config.budgets, config.budget_ratios)
    ):
        original_cache = caches[(ORIGINAL_METHOD_ID, budget)]
        decoupled_cache = caches[(DECOUPLED_METHOD_ID, budget)]
        original_set = set(original_cache.indices)
        decoupled_set = set(decoupled_cache.indices)
        intersection = len(original_set & decoupled_set)
        union = len(original_set | decoupled_set)
        support_diagnostics.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "budget_index": budget_index,
                "budget_ratio": float(ratio),
                "budget_tokens": budget,
                "support_intersection": intersection,
                "support_union": union,
                "support_overlap_fraction": intersection / budget,
                "support_jaccard": intersection / union,
                "support_set_exact_match": original_set == decoupled_set,
                "support_order_exact_match": original_cache.indices
                == decoupled_cache.indices,
                "original_partition_mass_relative_squared_error": (
                    _mass_relative_residual(
                        dictionary,
                        mass_target,
                        original_cache.indices,
                        original_cache.beta,
                        config.epsilon,
                    )
                ),
                "decoupled_partition_mass_relative_squared_error": (
                    _mass_relative_residual(
                        dictionary,
                        mass_target,
                        decoupled_cache.indices,
                        decoupled_cache.beta,
                        config.epsilon,
                    )
                ),
                "decoupled_unit_weight_selection_relative_squared_error": (
                    decoupled_selection.unit_residual_relative_by_budget[budget]
                ),
                "original_selection_and_interim_beta_seconds": (
                    original_selection_seconds
                ),
                "decoupled_selection_seconds": (
                    decoupled_selection.elapsed_seconds
                ),
                "decoupled_posthoc_beta_fit_seconds": (
                    decoupled_cache.beta_fit_seconds
                ),
                "original_value_fit_seconds": original_cache.value_fit_seconds,
                "decoupled_value_fit_seconds": decoupled_cache.value_fit_seconds,
            }
        )

    diagnostics = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "budget_count": len(config.budgets),
        "budget_tokens": list(config.budgets),
        "budget_ratios": list(config.budget_ratios),
        "original_prefix_is_exact_all": True,
        "decoupled_prefix_is_exact_all": True,
        "decoupled_selector": "unit_weight_residual_greedy_not_classical_omp",
        "decoupled_selection_beta_fixed_zero": True,
        "decoupled_selection_beta_fit_count": 0,
        "decoupled_selection_value_fit_count": 0,
        "decoupled_posthoc_beta_fit_count": decoupled_beta_fit_count,
        "original_interim_beta_refits_enabled": True,
        "qtest_used_for_fitting": False,
        "beta_nnls_iters": int(omp.nnls_iters),
        "beta_nnls_lower_bound": omp.nnls_lower_bound,
        "beta_nnls_upper_bound": omp.nnls_upper_bound,
        "beta_solver": "torch_lstsq_then_box_clamp",
        "value_ridge": config.ridge,
        "routing_diagnostics_qtest_only": True,
        "routing_diagnostics_value_refit_count": 0,
        "routing_diagnostics_oracle_routing_space": True,
        "tensor_artifacts_saved": False,
    }
    report("fit and held-out evaluation complete")
    return DecoupledOMPResult(
        caches=caches,
        fit_records=fit_records,
        test_records=test_records,
        support_diagnostics=support_diagnostics,
        routing_diagnostics=routing_diagnostics,
        diagnostics=diagnostics,
    )


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _pair_key(row: Mapping[str, object]) -> Tuple:
    return (
        str(row["sample_id"]),
        int(row.get("fit_seed", 0)),
        int(row["layer_id"]),
        int(row["kv_head_id"]),
        int(row["budget_index"]),
        float(row["budget_ratio"]),
        int(row["budget_tokens"]),
    )


def _paired_fit_units(
    fit_records: Sequence[Mapping[str, object]], epsilon: float
) -> List[Dict]:
    grouped: Dict[Tuple, Dict[str, float]] = {}
    for row in fit_records:
        grouped.setdefault(_pair_key(row), {})[str(row["method_id"])] = float(
            row["fit_relative_frobenius_squared"]
        )
    return _finalize_pairs(grouped, epsilon)


def _paired_test_units(
    test_records: Sequence[Mapping[str, object]], epsilon: float
) -> List[Dict]:
    totals: Dict[Tuple, Dict[str, List[float]]] = {}
    for row in test_records:
        key = _pair_key(row)
        method = str(row["method_id"])
        entry = totals.setdefault(key, {}).setdefault(method, [0.0, 0.0])
        entry[0] += float(row["test_frobenius_squared"])
        entry[1] += float(row["test_target_frobenius_squared"])
    grouped: Dict[Tuple, Dict[str, float]] = {}
    for key, methods in totals.items():
        grouped[key] = {
            method: values[0] / (values[1] + epsilon)
            for method, values in methods.items()
        }
    return _finalize_pairs(grouped, epsilon)


def _finalize_pairs(
    grouped: Mapping[Tuple, Mapping[str, float]], epsilon: float
) -> List[Dict]:
    result: List[Dict] = []
    required = {ORIGINAL_METHOD_ID, DECOUPLED_METHOD_ID}
    for key, methods in grouped.items():
        missing = required - set(methods)
        if missing:
            raise ValueError(f"paired summary is missing methods {sorted(missing)}")
        original = float(methods[ORIGINAL_METHOD_ID])
        decoupled = float(methods[DECOUPLED_METHOD_ID])
        delta = decoupled - original
        result.append(
            {
                "sample_id": key[0],
                "fit_seed": key[1],
                "layer_id": key[2],
                "kv_head_id": key[3],
                "budget_index": key[4],
                "budget_ratio": key[5],
                "budget_tokens": key[6],
                "original": original,
                "decoupled": decoupled,
                "absolute_delta": delta,
                "relative_delta": delta / max(abs(original), epsilon),
            }
        )
    return result


def _cluster_bootstrap(
    pairs: Sequence[Mapping[str, object]],
    field: str,
    reps: int,
    seed: int,
) -> Tuple[Optional[float], Optional[float]]:
    if reps <= 0 or not pairs:
        return None, None
    by_article: Dict[str, List[float]] = {}
    for row in pairs:
        by_article.setdefault(str(row["sample_id"]), []).append(float(row[field]))
    articles = sorted(by_article)
    rng = random.Random(int(seed))
    estimates: List[float] = []
    for _ in range(reps):
        sampled_values: List[float] = []
        for _ in articles:
            sampled_values.extend(by_article[rng.choice(articles)])
        estimates.append(sum(sampled_values) / len(sampled_values))
    return _quantile(estimates, 0.025), _quantile(estimates, 0.975)


def build_paired_summary(
    fit_records: Sequence[Mapping[str, object]],
    test_records: Sequence[Mapping[str, object]],
    bootstrap_reps: int = 2000,
    bootstrap_seed: int = 29,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Summarize paired effects with article-cluster bootstrap intervals."""

    if bootstrap_reps < 0:
        raise ValueError("bootstrap_reps must be non-negative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    split_pairs = {
        "fit": _paired_fit_units(fit_records, epsilon),
        "test": _paired_test_units(test_records, epsilon),
    }
    rows: List[Dict] = []
    for split, pairs in split_pairs.items():
        # Token budgets vary with article length.  Aggregate by the controlled
        # ratio/index and retain the realized token range as provenance.
        budget_keys = sorted(
            {
                (int(row["budget_index"]), float(row["budget_ratio"]))
                for row in pairs
            }
        )
        for budget_index, budget_ratio in budget_keys:
            selected = [
                row
                for row in pairs
                if int(row["budget_index"]) == budget_index
                and float(row["budget_ratio"]) == budget_ratio
            ]
            realized_budgets = [int(row["budget_tokens"]) for row in selected]
            absolute = [float(row["absolute_delta"]) for row in selected]
            relative = [float(row["relative_delta"]) for row in selected]
            abs_lower, abs_upper = _cluster_bootstrap(
                selected,
                "absolute_delta",
                bootstrap_reps,
                bootstrap_seed + 1000 * budget_index + (0 if split == "fit" else 1),
            )
            rel_lower, rel_upper = _cluster_bootstrap(
                selected,
                "relative_delta",
                bootstrap_reps,
                bootstrap_seed + 1000 * budget_index + (10 if split == "fit" else 11),
            )
            rows.append(
                {
                    "metric_split": split,
                    "metric": "attention_output_relative_frobenius_squared",
                    "budget_index": budget_index,
                    "budget_ratio": budget_ratio,
                    "budget_tokens_min": min(realized_budgets),
                    "budget_tokens_max": max(realized_budgets),
                    "budget_tokens_mean": sum(realized_budgets)
                    / len(realized_budgets),
                    "paired_unit_count": len(selected),
                    "article_count": len(
                        {str(row["sample_id"]) for row in selected}
                    ),
                    "original_mean": sum(float(row["original"]) for row in selected)
                    / len(selected),
                    "decoupled_mean": sum(
                        float(row["decoupled"]) for row in selected
                    )
                    / len(selected),
                    "absolute_delta_mean": sum(absolute) / len(absolute),
                    "absolute_delta_ci95_lower": abs_lower,
                    "absolute_delta_ci95_upper": abs_upper,
                    "relative_delta_mean": sum(relative) / len(relative),
                    "relative_delta_ci95_lower": rel_lower,
                    "relative_delta_ci95_upper": rel_upper,
                    "decoupled_better_fraction": sum(value < 0 for value in absolute)
                    / len(absolute),
                    "bootstrap_cluster": "sample_id_article",
                    "bootstrap_reps": bootstrap_reps,
                }
            )
    return rows


def _routing_pair_key(row: Mapping[str, object]) -> Tuple:
    return _pair_key(row) + (
        str(row["question_id"]),
        int(row["query_head_id"]),
    )


def build_routing_paired_summary(
    routing_diagnostics: Sequence[Mapping[str, object]],
    bootstrap_reps: int = 2000,
    bootstrap_seed: int = 29,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Aggregate held-out routing metrics as paired Decoupled minus Original.

    A row is paired at article, fit-seed, layer, KV-head, budget, question, and
    query-head granularity.  ``metric_direction`` is deliberately descriptive:
    projector deformation has no inherent good/bad direction, whereas losses
    and signed normalization gains do.
    """

    if bootstrap_reps < 0:
        raise ValueError("bootstrap_reps must be non-negative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    required = {ORIGINAL_METHOD_ID, DECOUPLED_METHOD_ID}
    rows: List[Dict] = []
    for metric, direction in ROUTING_SUMMARY_METRICS.items():
        grouped: Dict[Tuple, Dict[str, float]] = {}
        provenance: Dict[Tuple, Mapping[str, object]] = {}
        for record in routing_diagnostics:
            key = _routing_pair_key(record)
            grouped.setdefault(key, {})[str(record["method_id"])] = float(
                record[metric]
            )
            provenance[key] = record
        pairs: List[Dict] = []
        for key, methods in grouped.items():
            missing = required - set(methods)
            if missing:
                raise ValueError(
                    f"routing paired summary is missing methods {sorted(missing)}"
                )
            record = provenance[key]
            original = methods[ORIGINAL_METHOD_ID]
            decoupled = methods[DECOUPLED_METHOD_ID]
            pairs.append(
                {
                    "sample_id": key[0],
                    "budget_index": int(record["budget_index"]),
                    "budget_ratio": float(record["budget_ratio"]),
                    "budget_tokens": int(record["budget_tokens"]),
                    "original": original,
                    "decoupled": decoupled,
                    "absolute_delta": decoupled - original,
                    "relative_delta": (decoupled - original)
                    / max(abs(original), epsilon),
                }
            )
        for budget_index, budget_ratio in sorted(
            {
                (int(pair["budget_index"]), float(pair["budget_ratio"]))
                for pair in pairs
            }
        ):
            selected = [
                pair
                for pair in pairs
                if int(pair["budget_index"]) == budget_index
                and float(pair["budget_ratio"]) == budget_ratio
            ]
            absolute = [float(pair["absolute_delta"]) for pair in selected]
            relative = [float(pair["relative_delta"]) for pair in selected]
            abs_lower, abs_upper = _cluster_bootstrap(
                selected,
                "absolute_delta",
                bootstrap_reps,
                bootstrap_seed + 1000 * budget_index + len(rows),
            )
            rel_lower, rel_upper = _cluster_bootstrap(
                selected,
                "relative_delta",
                bootstrap_reps,
                bootstrap_seed + 10000 + 1000 * budget_index + len(rows),
            )
            realized_budgets = [int(pair["budget_tokens"]) for pair in selected]
            rows.append(
                {
                    "metric_split": "heldout_routing",
                    "metric": metric,
                    "metric_direction": direction,
                    "delta_convention": "decoupled_minus_original",
                    "budget_index": budget_index,
                    "budget_ratio": budget_ratio,
                    "budget_tokens_min": min(realized_budgets),
                    "budget_tokens_max": max(realized_budgets),
                    "budget_tokens_mean": sum(realized_budgets)
                    / len(realized_budgets),
                    "paired_unit_count": len(selected),
                    "article_count": len(
                        {str(pair["sample_id"]) for pair in selected}
                    ),
                    "original_mean": sum(
                        float(pair["original"]) for pair in selected
                    )
                    / len(selected),
                    "decoupled_mean": sum(
                        float(pair["decoupled"]) for pair in selected
                    )
                    / len(selected),
                    "decoupled_minus_original_mean": sum(absolute) / len(absolute),
                    "decoupled_minus_original_ci95_lower": abs_lower,
                    "decoupled_minus_original_ci95_upper": abs_upper,
                    "relative_delta_mean": sum(relative) / len(relative),
                    "relative_delta_ci95_lower": rel_lower,
                    "relative_delta_ci95_upper": rel_upper,
                    "bootstrap_cluster": "sample_id_article",
                    "bootstrap_reps": bootstrap_reps,
                }
            )
    return rows


__all__ = [
    "DECOUPLED_METHOD_ID",
    "METHOD_NAMES",
    "ORIGINAL_METHOD_ID",
    "DecoupledOMPConfig",
    "DecoupledOMPProblem",
    "DecoupledOMPResult",
    "DecoupledSelection",
    "FittedCache",
    "TestQueryGroup",
    "build_paired_summary",
    "build_routing_paired_summary",
    "compute_budgets",
    "run_decoupled_omp_experiment",
    "select_unit_weight_order",
]
