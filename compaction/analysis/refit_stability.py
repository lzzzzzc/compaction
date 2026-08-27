"""Independent-refit stability diagnostics on one fixed OMP prefix trajectory.

This module measures whether independently refitted beta/Value solutions stop
rewriting an old OMP prefix as its budget grows.  It is intentionally a
mechanism audit: beta is fitted with the repository's current OMP checkpoint
solver and Values are independently fitted per budget.  It does *not* claim a
strict Elastic cache or a global per-budget optimum.

All returned records are scalar-only.  Runtime tensors remain local to the
call and are never serialized by this module.

The primary conditional-Value baseline is an FP64 machine-precision numerical
rank projection.  The repository's FP32 Value LSQ is preserved separately as
the current-fitter trajectory, never substituted into the C_A/C_V definition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    compact_design,
    solve_value_lsq,
    teacher_output,
)


# The pilot deliberately uses a dense low-budget region and a coarser high-
# budget region.  It is a *sampling grid*, not a claim that the high-budget
# points are local neighbours.
DEFAULT_REFIT_STABILITY_BUDGETS: Tuple[int, ...] = (
    *tuple(range(2, 33)),
    *tuple(range(36, 257, 4)),
)


@dataclass(frozen=True)
class RefitStabilityConfig:
    """Configuration for an OMP-conditioned refit-stability audit."""

    budgets: Tuple[int, ...] = DEFAULT_REFIT_STABILITY_BUDGETS
    # Safe denominator / probability-clamp floor only; never an SVD cutoff.
    epsilon: float = 1e-12
    # This is intentionally diagnostic-only.  The primary oracle uses the
    # FP64 machine-precision numerical rank below, never this modelling cutoff.
    modeling_rank_rtol: float = 1e-12
    clamp_tolerance: float = 5e-2
    oracle_dominance_rtol: float = 1e-9

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if len(budgets) < 2:
            raise ValueError("refit-stability audit needs at least two budgets")
        if budgets[0] < 2:
            raise ValueError("refit-stability budgets must start at two or larger")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("refit-stability budgets must be strictly increasing")
        if self.epsilon <= 0 or not math.isfinite(self.epsilon):
            raise ValueError("epsilon must be finite and positive")
        if self.modeling_rank_rtol <= 0 or not math.isfinite(self.modeling_rank_rtol):
            raise ValueError("modeling_rank_rtol must be finite and positive")
        if self.clamp_tolerance < 0 or not math.isfinite(self.clamp_tolerance):
            raise ValueError("clamp_tolerance must be finite and non-negative")
        if self.oracle_dominance_rtol <= 0 or not math.isfinite(self.oracle_dominance_rtol):
            raise ValueError("oracle_dominance_rtol must be finite and positive")
        object.__setattr__(self, "budgets", budgets)


@dataclass
class RefitStabilityResult:
    """Scalar audit records plus non-serializable, runtime-only diagnostics."""

    budget_records: List[Dict]
    routing_records: List[Dict]
    value_records: List[Dict]
    numerical_failures: List[Dict]
    diagnostics: Dict
    ordered_indices: Tuple[int, ...] = field(repr=False)


@dataclass(frozen=True)
class _ProjectionOracle:
    value: torch.Tensor = field(repr=False)
    loss_sse: float
    numerical_rank: int
    numerical_rank_cutoff: float
    sigma_max: float
    sigma_min_positive: float
    condition_number: Optional[float]
    full_column_rank: bool
    modeling_rank: int
    modeling_rank_cutoff: float
    modeling_sigma_min_positive: float
    modeling_condition_number: Optional[float]
    modeling_loss_sse: float
    singular_values: Tuple[float, ...] = field(repr=False)


class RefitStabilityNumericalError(RuntimeError):
    """Structured numerical-oracle failure safe to serialize in runner logs."""

    def __init__(self, failure_code: str, message: str, details: Mapping[str, object]):
        super().__init__(message)
        self.failure_code = str(failure_code)
        self.details = {"failure_code": self.failure_code, **dict(details)}


@dataclass(frozen=True)
class _TestTarget:
    question_id: str
    query_head_id: int
    queries: torch.Tensor = field(repr=False)
    target: torch.Tensor = field(repr=False)


def _relative_sse(prediction: torch.Tensor, target: torch.Tensor, epsilon: float) -> Tuple[float, float, float]:
    residual = prediction.double() - target.double()
    sse = float(residual.square().sum().item())
    target_sse = float(target.double().square().sum().item())
    return sse, target_sse, sse / max(target_sse, epsilon)


def _rank_stats_from_singular_values(
    singular_values: torch.Tensor,
    *,
    rows: int,
    columns: int,
    modeling_rank_rtol: float,
) -> Dict[str, object]:
    """Return primary FP64 numerical rank and a diagnostic modelling rank.

    The numerical rank is deliberately the standard machine-precision rank,
    not a paper modelling choice.  In particular, the target normalizer
    ``epsilon`` and the diagnostic 1e-12 relative threshold cannot affect it.
    """

    sigma_max = float(singular_values[0].item()) if singular_values.numel() else 0.0
    numerical_cutoff = (
        float(torch.finfo(torch.float64).eps)
        * float(max(int(rows), int(columns)))
        * sigma_max
    )
    numerical_rank = int((singular_values > numerical_cutoff).sum().item())
    sigma_min = (
        float(singular_values[numerical_rank - 1].item()) if numerical_rank else 0.0
    )
    modeling_cutoff = sigma_max * float(modeling_rank_rtol)
    modeling_rank = int((singular_values > modeling_cutoff).sum().item())
    modeling_sigma_min = (
        float(singular_values[modeling_rank - 1].item()) if modeling_rank else 0.0
    )
    return {
        "numerical_rank": numerical_rank,
        "numerical_rank_cutoff": numerical_cutoff,
        "sigma_max": sigma_max,
        "sigma_min_positive": sigma_min,
        "condition_number": None if numerical_rank == 0 else sigma_max / sigma_min,
        "full_column_rank": numerical_rank == int(columns),
        "modeling_rank": modeling_rank,
        "modeling_rank_cutoff": modeling_cutoff,
        "modeling_sigma_min_positive": modeling_sigma_min,
        "modeling_condition_number": (
            None if modeling_rank == 0 else sigma_max / modeling_sigma_min
        ),
    }


def _projection_oracle(
    design: torch.Tensor,
    target: torch.Tensor,
    *,
    modeling_rank_rtol: float,
) -> _ProjectionOracle:
    """FP64 numerical-rank projection and minimum-norm pseudoinverse Value.

    ``rank_rtol`` used to truncate the primary fit at 1e-12.  That was a
    modelling cutoff and could make a frozen candidate appear to beat the
    alleged oracle.  The primary retained space now uses only
    ``eps_fp64 * max(n, b) * sigma_max``.  The old relative cutoff is still
    calculated below solely to make sensitivity failures inspectable.
    """

    matrix = design.detach().double()
    target64 = target.detach().double()
    if matrix.ndim != 2 or target64.ndim != 2:
        raise ValueError("projection oracle expects rank-2 design and target")
    if matrix.shape[0] != target64.shape[0] or matrix.shape[1] <= 0:
        raise ValueError("projection oracle received incompatible or empty inputs")
    if not bool(torch.isfinite(matrix).all().item()) or not bool(torch.isfinite(target64).all().item()):
        raise RefitStabilityNumericalError(
            "oracle_nonfinite",
            "projection oracle received non-finite inputs",
            {"design_rows": int(matrix.shape[0]), "design_columns": int(matrix.shape[1])},
        )

    try:
        left, singular_values, right = torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError as error:
        raise RefitStabilityNumericalError(
            "oracle_svd_failure",
            "FP64 numerical-rank SVD failed",
            {
                "design_rows": int(matrix.shape[0]),
                "design_columns": int(matrix.shape[1]),
                "svd_error": str(error),
            },
        ) from error
    if not bool(torch.isfinite(singular_values).all().item()):
        raise RefitStabilityNumericalError(
            "oracle_nonfinite",
            "projection oracle produced non-finite singular values",
            {
                "design_rows": int(matrix.shape[0]),
                "design_columns": int(matrix.shape[1]),
                "singular_values": [float(value.item()) for value in singular_values],
            },
        )
    stats = _rank_stats_from_singular_values(
        singular_values,
        rows=matrix.shape[0],
        columns=matrix.shape[1],
        modeling_rank_rtol=modeling_rank_rtol,
    )
    numerical_rank = int(stats["numerical_rank"])
    modeling_rank = int(stats["modeling_rank"])

    def projected_solution(rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if rank:
            retained = singular_values[:rank]
            kept_left = left[:, :rank]
            kept_right = right[:rank, :]
            projected = kept_left @ (kept_left.T @ target64)
            value = kept_right.T @ ((kept_left.T @ target64) / retained.unsqueeze(1))
            return value, target64 - projected
        zero_value = torch.zeros(
            (matrix.shape[1], target64.shape[1]),
            device=matrix.device,
            dtype=torch.float64,
        )
        return zero_value, target64

    value, residual = projected_solution(numerical_rank)
    _, modeling_residual = projected_solution(modeling_rank)
    loss_sse = float(residual.square().sum().item())
    modeling_loss_sse = float(modeling_residual.square().sum().item())
    if (
        loss_sse < 0
        or not math.isfinite(loss_sse)
        or not math.isfinite(modeling_loss_sse)
        or not bool(torch.isfinite(value).all().item())
    ):
        raise RefitStabilityNumericalError(
            "oracle_nonfinite",
            "projection oracle returned a non-finite numerical-rank solution",
            {
                "design_rows": int(matrix.shape[0]),
                "design_columns": int(matrix.shape[1]),
                "tau_num": stats["numerical_rank_cutoff"],
                "numerical_rank": numerical_rank,
                "modeling_rank": modeling_rank,
                "modeling_rank_cutoff": stats["modeling_rank_cutoff"],
                "condition_number": stats["condition_number"],
                "modeling_condition_number": stats["modeling_condition_number"],
                "singular_values": [float(value.item()) for value in singular_values],
            },
        )
    return _ProjectionOracle(
        value=value.detach(),
        loss_sse=loss_sse,
        numerical_rank=numerical_rank,
        numerical_rank_cutoff=float(stats["numerical_rank_cutoff"]),
        sigma_max=float(stats["sigma_max"]),
        sigma_min_positive=float(stats["sigma_min_positive"]),
        condition_number=stats["condition_number"],
        full_column_rank=bool(stats["full_column_rank"]),
        modeling_rank=modeling_rank,
        modeling_rank_cutoff=float(stats["modeling_rank_cutoff"]),
        modeling_sigma_min_positive=float(stats["modeling_sigma_min_positive"]),
        modeling_condition_number=stats["modeling_condition_number"],
        modeling_loss_sse=modeling_loss_sse,
        singular_values=tuple(float(value.item()) for value in singular_values),
    )


def _matrix_svd_stats(
    matrix: torch.Tensor,
    *,
    modeling_rank_rtol: float,
) -> Dict[str, object]:
    try:
        values = torch.linalg.svdvals(matrix.detach().double())
    except RuntimeError as error:
        raise RefitStabilityNumericalError(
            "oracle_svd_failure",
            "FP64 numerical-rank singular-value diagnostic failed",
            {"design_rows": int(matrix.shape[0]), "design_columns": int(matrix.shape[1])},
        ) from error
    return _rank_stats_from_singular_values(
        values,
        rows=matrix.shape[0],
        columns=matrix.shape[1],
        modeling_rank_rtol=modeling_rank_rtol,
    )


def _beta_bounds(omp) -> Tuple[float, Optional[float]]:
    lower = getattr(omp, "nnls_lower_bound", None)
    upper = getattr(omp, "nnls_upper_bound", None)
    lower = 1e-12 if lower is None else float(lower)
    upper = None if upper is None else float(upper)
    if lower <= 0:
        raise ValueError("OMP beta lower bound must be positive")
    if upper is not None and upper <= lower:
        raise ValueError("OMP beta upper bound must exceed lower bound")
    return lower, upper


def _beta_activity(beta: torch.Tensor, *, lower: float, upper: Optional[float], tolerance: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    beta32 = beta.detach().float()
    if not bool(torch.isfinite(beta32).all().item()):
        raise FloatingPointError("non-finite independently refitted beta")
    lower_beta = math.log(lower)
    lower_clamped = beta32 <= lower_beta + tolerance
    if upper is None:
        upper_clamped = torch.zeros_like(lower_clamped)
    else:
        upper_clamped = beta32 >= math.log(upper) - tolerance
    return lower_clamped, upper_clamped, ~(lower_clamped | upper_clamped)


def _js_metrics(first: torch.Tensor, second: torch.Tensor, epsilon: float) -> Tuple[float, float]:
    first64 = first.detach().double().clamp_min(epsilon)
    second64 = second.detach().double().clamp_min(epsilon)
    midpoint = 0.5 * (first64 + second64)
    js = 0.5 * (
        (first64 * (first64.log() - midpoint.log())).sum(dim=1)
        + (second64 * (second64.log() - midpoint.log())).sum(dim=1)
    )
    return float(js.mean().item()), float(torch.quantile(js, 0.90).item())


def _routing_metrics(reference: torch.Tensor, conditional: torch.Tensor, epsilon: float) -> Dict[str, float]:
    difference = conditional.detach().double() - reference.detach().double()
    denominator = reference.detach().double().norm().clamp_min(epsilon)
    js_mean, js_p90 = _js_metrics(reference, conditional, epsilon)
    return {
        "d_a_relative_frobenius": float((difference.norm() / denominator).item()),
        "d_a_js_mean": js_mean,
        "d_a_js_p90": js_p90,
    }


def _test_targets(problem: DualBudgetProblem) -> Tuple[_TestTarget, ...]:
    """Materialize held-out teacher outputs after every Q-fit state is frozen."""

    result: List[_TestTarget] = []
    for group in problem.test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head]
            result.append(
                _TestTarget(
                    question_id=str(group.question_id),
                    query_head_id=int(query_head_id),
                    queries=queries.detach(),
                    target=teacher_output(queries, problem.full_k, problem.full_v).detach(),
                )
            )
    return tuple(result)


def _test_budget_loss(
    targets: Sequence[_TestTarget],
    keys: torch.Tensor,
    beta: torch.Tensor,
    value: torch.Tensor,
    epsilon: float,
) -> Dict[str, Optional[float]]:
    if not targets:
        return {
            "residual_e_test": None,
            "test_residual_sse": None,
            "test_target_sse": None,
            "num_test_queries": 0,
            "num_test_question_heads": 0,
        }
    residual_sse = 0.0
    target_sse = 0.0
    query_count = 0
    for item in targets:
        prediction = compact_design(item.queries, keys, beta) @ value
        sse, denominator, _ = _relative_sse(prediction, item.target, epsilon)
        residual_sse += sse
        target_sse += denominator
        query_count += int(item.queries.shape[0])
    return {
        "residual_e_test": residual_sse / max(target_sse, epsilon),
        "test_residual_sse": residual_sse,
        "test_target_sse": target_sse,
        "num_test_queries": query_count,
        "num_test_question_heads": len(targets),
    }


def _test_routing_metrics(
    targets: Sequence[_TestTarget],
    keys: torch.Tensor,
    beta_reference: torch.Tensor,
    beta_conditional: torch.Tensor,
    epsilon: float,
) -> Dict[str, Optional[float]]:
    if not targets:
        return {
            "d_a_test_relative_frobenius": None,
            "d_a_test_js_mean": None,
            "d_a_test_js_p90": None,
            "num_test_queries": 0,
        }
    numerator = 0.0
    denominator = 0.0
    js_values = []
    count = 0
    for item in targets:
        reference = compact_design(item.queries, keys, beta_reference)
        conditional = compact_design(item.queries, keys, beta_conditional)
        numerator += float((conditional.double() - reference.double()).square().sum().item())
        denominator += float(reference.double().square().sum().item())
        first64 = reference.double().clamp_min(epsilon)
        second64 = conditional.double().clamp_min(epsilon)
        midpoint = 0.5 * (first64 + second64)
        js_values.append(
            0.5
            * (
                (first64 * (first64.log() - midpoint.log())).sum(dim=1)
                + (second64 * (second64.log() - midpoint.log())).sum(dim=1)
            )
        )
        count += int(reference.shape[0])
    all_js = torch.cat(js_values)
    return {
        "d_a_test_relative_frobenius": math.sqrt(numerator / max(denominator, epsilon)),
        "d_a_test_js_mean": float(all_js.mean().item()),
        "d_a_test_js_p90": float(torch.quantile(all_js, 0.90).item()),
        "num_test_queries": count,
    }


def _conditional_equivalence(
    high_design: torch.Tensor,
    conditional: torch.Tensor,
    prefix_width: int,
    epsilon: float,
) -> float:
    old_mass = high_design[:, :prefix_width].sum(dim=1, keepdim=True)
    renormalized = high_design[:, :prefix_width] / old_mass.clamp_min(epsilon)
    return float(
        ((renormalized.double() - conditional.double()).norm()
        / conditional.double().norm().clamp_min(epsilon)).item()
    )


def _value_pair_metrics(
    *,
    low_design: torch.Tensor,
    conditional_design: torch.Tensor,
    high_old_value: torch.Tensor,
    low_numerical_oracle_loss_sse: float,
    low_value: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    modeling_rank_rtol: float,
    dominance_rtol: float,
    low_budget: Optional[int] = None,
    high_budget: Optional[int] = None,
) -> Tuple[Dict[str, object], _ProjectionOracle]:
    """Return the numerical-rank Q-fit routing/Value decomposition.

    The low-budget FP32 solver is recorded as the current fitter trajectory,
    but it is not allowed to redefine either C_A or C_prefix.  Those terms
    reference only FP64 numerical-rank projection losses.
    """

    try:
        conditional_oracle = _projection_oracle(
            conditional_design,
            target,
            modeling_rank_rtol=modeling_rank_rtol,
        )
    except RefitStabilityNumericalError as error:
        error.details.setdefault("from_budget", low_budget)
        error.details.setdefault("to_budget", high_budget)
        raise
    high_prediction = conditional_design.double() @ high_old_value.detach().double()
    high_sse, target_sse, _ = _relative_sse(high_prediction, target, epsilon)
    low_prediction = low_design.double() @ low_value.detach().double()
    low_current_fitter_sse, _, _ = _relative_sse(low_prediction, target, epsilon)
    raw_value_sse = high_sse - conditional_oracle.loss_sse
    tolerance = dominance_rtol * max(
        high_sse,
        conditional_oracle.loss_sse,
        conditional_oracle.modeling_loss_sse,
        target_sse,
        epsilon,
    )
    if raw_value_sse < -tolerance:
        raise RefitStabilityNumericalError(
            "numerically_unresolved",
            "frozen high-budget prefix Value outperformed the FP64 numerical-rank projection oracle",
            {
                "from_budget": low_budget,
                "to_budget": high_budget,
                "candidate_sse": high_sse,
                "free_sse": conditional_oracle.loss_sse,
                "truncated_sse": conditional_oracle.modeling_loss_sse,
                "truncated_vs_numerical_oracle_gap_sse": conditional_oracle.modeling_loss_sse
                - conditional_oracle.loss_sse,
                "tau_num": conditional_oracle.numerical_rank_cutoff,
                "numerical_rank": conditional_oracle.numerical_rank,
                "modeling_rank": conditional_oracle.modeling_rank,
                "modeling_rank_cutoff": conditional_oracle.modeling_rank_cutoff,
                "modeling_condition_number": conditional_oracle.modeling_condition_number,
                "sigma_max": conditional_oracle.sigma_max,
                "sigma_min_positive": conditional_oracle.sigma_min_positive,
                "condition_number": conditional_oracle.condition_number,
                "singular_values": list(conditional_oracle.singular_values),
                "dominance_tolerance_sse": tolerance,
            },
        )
    # Preserve the signed, within-machine-tolerance value rather than clamping
    # it to zero.  A material negative value has already become a structured
    # numerical failure above.
    value_sse = raw_value_sse
    routing_capacity_sse = conditional_oracle.loss_sse - low_numerical_oracle_loss_sse
    prefix_sse = high_sse - low_numerical_oracle_loss_sse
    closure_sse = prefix_sse - (routing_capacity_sse + value_sse)
    closure_relative = abs(closure_sse) / max(
        abs(prefix_sse), abs(routing_capacity_sse), abs(value_sse), target_sse, epsilon
    )
    low_fitter_gap_sse = low_current_fitter_sse - low_numerical_oracle_loss_sse
    return (
        {
            "c_v_sse": value_sse,
            "c_v_sse_raw": raw_value_sse,
            "c_v_fit_relative_target": value_sse / max(target_sse, epsilon),
            "c_v_numerical_tolerance_sse": tolerance,
            "c_v_numerical_tolerance_relative_target": tolerance
            / max(target_sse, epsilon),
            "c_a_sse": routing_capacity_sse,
            "c_a_fit_relative_target": routing_capacity_sse / max(target_sse, epsilon),
            "c_prefix_sse": prefix_sse,
            "c_prefix_fit_relative_target": prefix_sse / max(target_sse, epsilon),
            "decomposition_closure_sse": closure_sse,
            "decomposition_closure_relative": closure_relative,
            "conditional_high_old_value_loss_sse": high_sse,
            "conditional_free_value_numerical_oracle_loss_sse": conditional_oracle.loss_sse,
            "conditional_free_value_modeling_oracle_loss_sse": conditional_oracle.modeling_loss_sse,
            "low_numerical_oracle_loss_sse": low_numerical_oracle_loss_sse,
            "low_independent_value_current_fitter_loss_sse": low_current_fitter_sse,
            "low_current_fitter_oracle_gap_sse": low_fitter_gap_sse,
            "low_current_fitter_oracle_gap_relative_target": low_fitter_gap_sse
            / max(target_sse, epsilon),
            "target_sse_fit": target_sse,
        },
        conditional_oracle,
    )


def _numerically_unresolved_value_record(
    routing_row: Mapping[str, object],
    error: RefitStabilityNumericalError,
) -> Dict[str, object]:
    """Build a scalar-only status row without inventing Value metrics.

    A dominance violation makes the conditional Value decomposition
    uninterpretable for this pair.  Keep the pair identity, routing diagnostics,
    and the scalar oracle counterexample, but deliberately omit every C_V,
    C_A, C_prefix, decomposition, and Q-test Value field.
    """

    if error.failure_code != "numerically_unresolved":
        raise ValueError("status rows are reserved for numerically_unresolved Value pairs")
    details = error.details
    row: Dict[str, object] = {
        **routing_row,
        "value_metric_status": "numerically_unresolved",
        "value_failure_code": error.failure_code,
        "value_failure_message": str(error),
        "projection_solver": "unavailable_numerically_unresolved",
        "projection_numerical_rank_rule": "eps_fp64*max(n,b)*sigma_max",
        "qfit_value_refit_for_pair": False,
        "qtest_used_for_fitting": False,
    }
    # Keep a concise scalar diagnostic footprint in the pair-level CSV.  The
    # runner failure log retains the full structured payload (including the
    # singular-value list) for post-mortem inspection.
    for key in (
        "candidate_sse",
        "free_sse",
        "truncated_sse",
        "truncated_vs_numerical_oracle_gap_sse",
        "tau_num",
        "numerical_rank",
        "modeling_rank",
        "modeling_rank_cutoff",
        "modeling_condition_number",
        "sigma_max",
        "sigma_min_positive",
        "condition_number",
        "dominance_tolerance_sse",
    ):
        if key in details:
            row[f"value_failure_{key}"] = details[key]
    return row


def _test_value_pair_metrics(
    *,
    targets: Sequence[_TestTarget],
    keys: torch.Tensor,
    beta_low: torch.Tensor,
    beta_high_old: torch.Tensor,
    low_value: torch.Tensor,
    high_old_value: torch.Tensor,
    conditional_value: torch.Tensor,
    epsilon: float,
) -> Dict[str, Optional[float]]:
    """Evaluate frozen Q-fit Value states on Q-test without any refit."""

    if not targets:
        return {
            "c_v_test_signed_relative_target": None,
            "c_a_test_signed_relative_target": None,
            "c_prefix_test_signed_relative_target": None,
            "decomposition_closure_test_relative": None,
            "conditional_high_old_value_test_sse": None,
            "conditional_oracle_value_test_sse": None,
            "low_independent_value_test_sse": None,
            "target_sse_test": None,
        }
    high_sse = 0.0
    conditional_sse = 0.0
    low_sse = 0.0
    target_sse = 0.0
    for item in targets:
        low_design = compact_design(item.queries, keys, beta_low).double()
        conditional_design = compact_design(item.queries, keys, beta_high_old).double()
        high_sse += float(
            (conditional_design @ high_old_value.double() - item.target.double())
            .square()
            .sum()
            .item()
        )
        conditional_sse += float(
            (conditional_design @ conditional_value.double() - item.target.double())
            .square()
            .sum()
            .item()
        )
        low_sse += float(
            (low_design @ low_value.double() - item.target.double())
            .square()
            .sum()
            .item()
        )
        target_sse += float(item.target.double().square().sum().item())
    value = high_sse - conditional_sse
    routing = conditional_sse - low_sse
    prefix = high_sse - low_sse
    closure = prefix - value - routing
    return {
        "c_v_test_signed_relative_target": value / max(target_sse, epsilon),
        "c_a_test_signed_relative_target": routing / max(target_sse, epsilon),
        "c_prefix_test_signed_relative_target": prefix / max(target_sse, epsilon),
        "decomposition_closure_test_relative": abs(closure)
        / max(abs(prefix), abs(value), abs(routing), target_sse, epsilon),
        "conditional_high_old_value_test_sse": high_sse,
        "conditional_oracle_value_test_sse": conditional_sse,
        "low_independent_value_test_sse": low_sse,
        "target_sse_test": target_sse,
    }


def _pair_roles(
    low_budget: int,
    high_budget: int,
    maximum_budget: int,
) -> Dict[str, object]:
    """Return all pre-registered roles for an evaluated (b, B) pair."""

    # Local-1 is intentionally confined to the dense 2..32 study region.
    # A user-supplied dense tail must not silently become a new "local" scale.
    local1 = 2 <= low_budget <= 31 and high_budget == low_budget + 1
    fixed_h4 = high_budget == low_budget + 4
    dyadic = high_budget == 2 * low_budget
    anchor = high_budget == maximum_budget
    labels = []
    if local1:
        labels.append("local1")
    if fixed_h4:
        labels.append("fixed_h4")
    if dyadic:
        labels.append("dyadic")
    if anchor:
        labels.append("anchor")
    return {
        "pair_is_local1": local1,
        # Keep the old field as an explicit compatibility alias.  New analysis
        # only consumes pair_is_local1 so a coarse grid can never become local.
        "pair_is_local": local1,
        "pair_is_fixed_h4": fixed_h4,
        "pair_is_dyadic": dyadic,
        "pair_is_anchor": anchor,
        "pair_kind": "+".join(labels),
        "selected": bool(labels),
    }


def _selected_pairs(budgets: Sequence[int]) -> List[Tuple[int, int, Dict[str, object]]]:
    maximum_budget = int(budgets[-1])
    pairs: List[Tuple[int, int, Dict[str, object]]] = []
    for low_position, low_budget in enumerate(budgets[:-1]):
        for high_budget in budgets[low_position + 1 :]:
            roles = _pair_roles(int(low_budget), int(high_budget), maximum_budget)
            if bool(roles["selected"]):
                pairs.append((int(low_budget), int(high_budget), roles))
    return pairs


def run_refit_stability_audit(
    problem: DualBudgetProblem,
    omp,
    config: RefitStabilityConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> RefitStabilityResult:
    """Run the scalar-only independent-refit stability audit for one unit."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    if int(getattr(omp, "nnls_iters", -1)) != 0:
        raise ValueError("refit-stability audit requires nnls_iters=0 (lstsq + clamp)")
    if getattr(omp, "drop_key_beta_cutoff", None) is not None:
        raise ValueError("refit-stability audit requires OMP key dropping disabled")
    if config.budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("maximum refit-stability budget exceeds FullKV token count")
    if problem.q_fit.shape[0] < config.budgets[-1]:
        raise ValueError("Q_fit must contain at least maximum-budget rows")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    target_sse_fit = float(y_fit.double().square().sum().item())
    lower_bound, upper_bound = _beta_bounds(omp)

    report(f"selecting one OMP trajectory up to budget {config.budgets[-1]}")
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(config.budgets),
        problem.attention_bias_fit,
    )
    maximum_budget = config.budgets[-1]
    maximum_checkpoint = checkpoints[maximum_budget]
    ordered_indices = tuple(int(index) for index in maximum_checkpoint["indices"])
    ordered_keys = maximum_checkpoint["keys"].detach().float()
    if len(ordered_indices) != maximum_budget or ordered_keys.shape[0] != maximum_budget:
        raise RuntimeError("maximum OMP checkpoint has an unexpected width")

    beta_by_budget: Dict[int, torch.Tensor] = {}
    design_by_budget: Dict[int, torch.Tensor] = {}
    value_by_budget: Dict[int, torch.Tensor] = {}
    oracle_loss_by_budget: Dict[int, float] = {}
    design_stats_by_budget: Dict[int, Dict[str, object]] = {}
    activity_by_budget: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    support_prefix_exact = True
    for position, budget in enumerate(config.budgets, start=1):
        checkpoint = checkpoints[budget]
        indices = tuple(int(index) for index in checkpoint["indices"])
        if indices != ordered_indices[:budget]:
            support_prefix_exact = False
            raise RuntimeError(f"checkpoint at budget {budget} is not an exact maximum prefix")
        beta = checkpoint["beta"].detach().float()
        if beta.shape != (budget,) or not bool(torch.isfinite(beta).all().item()):
            raise FloatingPointError(f"invalid beta checkpoint at budget {budget}")
        design = compact_design(problem.q_fit, ordered_keys[:budget], beta)
        value = solve_value_lsq(design, y_fit, ridge=0.0)
        try:
            oracle = _projection_oracle(
                design,
                y_fit,
                modeling_rank_rtol=config.modeling_rank_rtol,
            )
        except RefitStabilityNumericalError as error:
            error.details.setdefault("budget", budget)
            raise
        beta_by_budget[budget] = beta
        design_by_budget[budget] = design
        value_by_budget[budget] = value
        oracle_loss_by_budget[budget] = oracle.loss_sse
        # Reuse the FP64 factorization already required for the Value oracle;
        # do not pay a second SVD merely to serialize scalar routing-spectrum
        # diagnostics for A_b.
        design_stats_by_budget[budget] = {
            "numerical_rank": oracle.numerical_rank,
            "numerical_rank_cutoff": oracle.numerical_rank_cutoff,
            "sigma_max": oracle.sigma_max,
            "sigma_min_positive": oracle.sigma_min_positive,
            "condition_number": oracle.condition_number,
            "full_column_rank": oracle.full_column_rank,
            "modeling_rank": oracle.modeling_rank,
            "modeling_rank_cutoff": oracle.modeling_rank_cutoff,
            "modeling_sigma_min_positive": oracle.modeling_sigma_min_positive,
            "modeling_condition_number": oracle.modeling_condition_number,
            "modeling_loss_sse": oracle.modeling_loss_sse,
        }
        activity_by_budget[budget] = _beta_activity(
            beta,
            lower=lower_bound,
            upper=upper_bound,
            tolerance=config.clamp_tolerance,
        )
        report(f"refit complete for budget {budget} ({position}/{len(config.budgets)})")

    # Held-out teacher outputs are intentionally created only after beta and
    # Value fitting have completely finished.
    heldout_targets = _test_targets(problem)
    budget_records: List[Dict] = []
    for budget in config.budgets:
        design = design_by_budget[budget]
        value = value_by_budget[budget]
        # The budget-level oracle's Value tensor is not retained: only its
        # scalar loss/statistics are needed after the per-budget diagnostics.
        oracle_loss_sse = oracle_loss_by_budget[budget]
        prediction = design @ value
        fit_sse, _, fit_relative = _relative_sse(prediction, y_fit, config.epsilon)
        current_fitter_oracle_gap_sse = fit_sse - oracle_loss_sse
        lower_clamped, upper_clamped, active = activity_by_budget[budget]
        design_stats = design_stats_by_budget[budget]
        test = _test_budget_loss(
            heldout_targets,
            ordered_keys[:budget],
            beta_by_budget[budget],
            value,
            config.epsilon,
        )
        budget_records.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "budget": budget,
                "maximum_budget": maximum_budget,
                "support_prefix_exact": True,
                "beta_finite": True,
                "beta_solver": "lstsq_clamp",
                "beta_nnls_iters": int(getattr(omp, "nnls_iters", 0)),
                "beta_lower_bound": lower_bound,
                "beta_upper_bound": upper_bound,
                "lower_clamped_fraction_estimate": float(lower_clamped.float().mean().item()),
                "upper_clamped_fraction_estimate": float(upper_clamped.float().mean().item()),
                "active_fraction_estimate": float(active.float().mean().item()),
                "routing_design_numerical_rank": design_stats["numerical_rank"],
                "routing_design_numerical_rank_cutoff": design_stats["numerical_rank_cutoff"],
                "routing_design_sigma_max": design_stats["sigma_max"],
                "routing_design_sigma_min_positive": design_stats["sigma_min_positive"],
                "routing_design_condition_number": design_stats["condition_number"],
                "routing_design_full_column_rank": design_stats["full_column_rank"],
                "routing_design_modeling_rank": design_stats["modeling_rank"],
                "routing_design_modeling_rank_cutoff": design_stats["modeling_rank_cutoff"],
                "routing_design_modeling_sigma_min_positive": design_stats[
                    "modeling_sigma_min_positive"
                ],
                "routing_design_modeling_condition_number": design_stats[
                    "modeling_condition_number"
                ],
                "residual_e_fit": fit_relative,
                "fit_residual_sse": fit_sse,
                "fit_numerical_oracle_loss_sse": oracle_loss_sse,
                "fit_modeling_oracle_loss_sse": design_stats["modeling_loss_sse"],
                "fit_modeling_vs_numerical_oracle_gap_sse": design_stats["modeling_loss_sse"]
                - oracle_loss_sse,
                "fit_current_fitter_oracle_gap_sse": current_fitter_oracle_gap_sse,
                "fit_current_fitter_oracle_gap_relative_target": current_fitter_oracle_gap_sse
                / max(target_sse_fit, config.epsilon),
                "target_sse_fit": target_sse_fit,
                **test,
                "qtest_used_for_fitting": False,
            }
        )

    routing_records: List[Dict] = []
    value_records: List[Dict] = []
    numerical_failures: List[Dict] = []
    maximum_equivalence_error = 0.0
    maximum_value_closure_error = 0.0
    minimum_value_relative_target = math.inf
    maximum_value_tolerance_relative_target = 0.0
    selected_pairs = _selected_pairs(config.budgets)
    for pair_position, (low_budget, high_budget, pair_roles) in enumerate(selected_pairs, start=1):
        low_beta = beta_by_budget[low_budget]
        low_design = design_by_budget[low_budget]
        low_oracle_loss_sse = oracle_loss_by_budget[low_budget]
        low_design_stats = design_stats_by_budget[low_budget]
        low_lower, low_upper, low_active = activity_by_budget[low_budget]
        low_keys = ordered_keys[:low_budget]
        high_beta = beta_by_budget[high_budget]
        high_design = design_by_budget[high_budget]
        conditional = compact_design(
            problem.q_fit,
            low_keys,
            high_beta[:low_budget],
        )
        routing = _routing_metrics(low_design, conditional, config.epsilon)
        equivalence_error = _conditional_equivalence(
            high_design,
            conditional,
            low_budget,
            config.epsilon,
        )
        maximum_equivalence_error = max(maximum_equivalence_error, equivalence_error)
        delta_beta = high_beta[:low_budget] - low_beta
        centered_delta = delta_beta - delta_beta.mean()
        high_lower, high_upper, high_active = activity_by_budget[high_budget]
        high_old_lower = high_lower[:low_budget]
        high_old_upper = high_upper[:low_budget]
        high_old_active = high_active[:low_budget]
        active_union = low_active | high_old_active
        active_overlap = low_active & high_old_active
        active_jaccard = (
            float(active_overlap.float().sum().item() / active_union.float().sum().item())
            if bool(active_union.any().item())
            else 1.0
        )
        suffix_mass = high_design[:, low_budget:high_budget].sum(dim=1)
        raw_old_delta = high_design[:, :low_budget] - low_design
        test_routing = _test_routing_metrics(
            heldout_targets,
            low_keys,
            low_beta,
            high_beta[:low_budget],
            config.epsilon,
        )
        routing_row = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "from_budget": low_budget,
            "to_budget": high_budget,
            "maximum_budget": maximum_budget,
            "step_tokens": high_budget - low_budget,
            **{key: value for key, value in pair_roles.items() if key != "selected"},
            "support_prefix_exact": True,
            "d_beta_centered_rms": float(
                (centered_delta.double().norm() / math.sqrt(low_budget)).item()
            ),
            "beta_mean_shift": float(delta_beta.mean().item()),
            "beta_delta_l2": float(delta_beta.double().norm().item()),
            "d_a_raw_old_relative_frobenius": float(
                raw_old_delta.double().norm().item()
                / low_design.double().norm().clamp_min(config.epsilon).item()
            ),
            "conditional_routing_equivalence_relative_error": equivalence_error,
            "suffix_mass_mean": float(suffix_mass.mean().item()),
            "suffix_mass_std": float(suffix_mass.std(unbiased=False).item()),
            "suffix_mass_max": float(suffix_mass.max().item()),
            "old_routing_numerical_rank": low_design_stats["numerical_rank"],
            "old_routing_numerical_rank_cutoff": low_design_stats["numerical_rank_cutoff"],
            "old_routing_sigma_max": low_design_stats["sigma_max"],
            "old_routing_sigma_min_positive": low_design_stats["sigma_min_positive"],
            "old_routing_condition_number": low_design_stats["condition_number"],
            "old_routing_full_column_rank": low_design_stats["full_column_rank"],
            "old_routing_modeling_rank": low_design_stats["modeling_rank"],
            "old_routing_modeling_rank_cutoff": low_design_stats["modeling_rank_cutoff"],
            "old_routing_modeling_sigma_min_positive": low_design_stats[
                "modeling_sigma_min_positive"
            ],
            "old_routing_modeling_condition_number": low_design_stats[
                "modeling_condition_number"
            ],
            "from_lower_clamped_fraction_estimate": float(low_lower.float().mean().item()),
            "to_old_lower_clamped_fraction_estimate": float(high_old_lower.float().mean().item()),
            "from_upper_clamped_fraction_estimate": float(low_upper.float().mean().item()),
            "to_old_upper_clamped_fraction_estimate": float(high_old_upper.float().mean().item()),
            "active_jaccard_old_prefix_estimate": active_jaccard,
            "active_set_changed_estimate": bool(not torch.equal(low_active, high_old_active)),
            "boundary_transition_estimate": bool(
                float((low_lower | low_upper | high_old_lower | high_old_upper).float().mean().item())
                > 0.10
                or not torch.equal(low_active, high_old_active)
            ),
            **routing,
            **test_routing,
            "qtest_used_for_fitting": False,
        }
        try:
            value_metrics, conditional_oracle = _value_pair_metrics(
                low_design=low_design,
                conditional_design=conditional,
                high_old_value=value_by_budget[high_budget][:low_budget],
                low_numerical_oracle_loss_sse=low_oracle_loss_sse,
                low_value=value_by_budget[low_budget],
                target=y_fit,
                epsilon=config.epsilon,
                modeling_rank_rtol=config.modeling_rank_rtol,
                dominance_rtol=config.oracle_dominance_rtol,
                low_budget=low_budget,
                high_budget=high_budget,
            )
        except RefitStabilityNumericalError as error:
            # A numerically unresolved projection comparison invalidates only
            # this Value pair.  Its routing diagnostics remain well-defined,
            # and later pairs must still be audited.  Other numerical errors
            # (e.g. non-finite inputs or an SVD failure) are unit-fatal.
            if error.failure_code != "numerically_unresolved":
                raise
            routing_row["value_metric_status"] = "numerically_unresolved"
            routing_row["value_failure_code"] = error.failure_code
            routing_records.append(routing_row)
            value_records.append(_numerically_unresolved_value_record(routing_row, error))
            numerical_failures.append(
                {
                    "phase": "refit_stability_value_pair",
                    "error": f"{type(error).__name__}: {error}",
                    **dict(error.details),
                }
            )
            report(
                f"Value pair {low_budget}->{high_budget} numerically unresolved; "
                "routing retained and audit continuing"
            )
            if pair_position % 16 == 0 or pair_position == len(selected_pairs):
                report(
                    f"stability pairs complete through {low_budget}->{high_budget} "
                    f"({pair_roles['pair_kind']}; {pair_position}/{len(selected_pairs)})"
                )
            continue

        routing_row["value_metric_status"] = "resolved"
        routing_records.append(routing_row)
        maximum_value_closure_error = max(
            maximum_value_closure_error,
            float(value_metrics["decomposition_closure_relative"]),
        )
        minimum_value_relative_target = min(
            minimum_value_relative_target,
            float(value_metrics["c_v_fit_relative_target"]),
        )
        maximum_value_tolerance_relative_target = max(
            maximum_value_tolerance_relative_target,
            float(value_metrics["c_v_numerical_tolerance_relative_target"]),
        )
        test_value = _test_value_pair_metrics(
            targets=heldout_targets,
            keys=low_keys,
            beta_low=low_beta,
            beta_high_old=high_beta[:low_budget],
            low_value=value_by_budget[low_budget],
            high_old_value=value_by_budget[high_budget][:low_budget],
            conditional_value=conditional_oracle.value,
            epsilon=config.epsilon,
        )
        value_records.append(
            {
                **routing_row,
                **value_metrics,
                "conditional_design_numerical_rank": conditional_oracle.numerical_rank,
                "conditional_design_numerical_rank_cutoff": conditional_oracle.numerical_rank_cutoff,
                "conditional_design_sigma_max": conditional_oracle.sigma_max,
                "conditional_design_sigma_min_positive": conditional_oracle.sigma_min_positive,
                "conditional_design_condition_number": conditional_oracle.condition_number,
                "conditional_design_full_column_rank": conditional_oracle.full_column_rank,
                "conditional_design_modeling_rank": conditional_oracle.modeling_rank,
                "conditional_design_modeling_rank_cutoff": conditional_oracle.modeling_rank_cutoff,
                "conditional_design_modeling_sigma_min_positive": conditional_oracle.modeling_sigma_min_positive,
                "conditional_design_modeling_condition_number": conditional_oracle.modeling_condition_number,
                "conditional_modeling_vs_numerical_oracle_gap_sse": conditional_oracle.modeling_loss_sse
                - conditional_oracle.loss_sse,
                **test_value,
                "projection_solver": "fp64_numerical_rank_svd",
                "projection_numerical_rank_rule": "eps_fp64*max(n,b)*sigma_max",
                "qfit_value_refit_for_pair": True,
                "qtest_used_for_fitting": False,
            }
        )
        if pair_position % 16 == 0 or pair_position == len(selected_pairs):
            report(
                f"stability pairs complete through {low_budget}->{high_budget} "
                f"({pair_roles['pair_kind']}; {pair_position}/{len(selected_pairs)})"
        )

    expected_routing_count = len(selected_pairs)
    expected_value_count = len(selected_pairs)
    resolved_value_pair_count = sum(
        1 for row in value_records if row.get("value_metric_status") == "resolved"
    )
    unresolved_value_pair_count = sum(
        1 for row in value_records if row.get("value_metric_status") == "numerically_unresolved"
    )
    if len(routing_records) != expected_routing_count:
        raise AssertionError("unexpected routing-pair record count")
    if len(value_records) != expected_value_count:
        raise AssertionError("unexpected selected Value-pair record count")
    if resolved_value_pair_count + unresolved_value_pair_count != expected_value_count:
        raise AssertionError("Value-pair status coverage is incomplete")
    if unresolved_value_pair_count != len(numerical_failures):
        raise AssertionError("unresolved Value-pair status/failure count mismatch")
    pair_role_counts = {
        role: sum(1 for _, _, roles in selected_pairs if bool(roles[role]))
        for role in ("pair_is_local1", "pair_is_fixed_h4", "pair_is_dyadic", "pair_is_anchor")
    }
    diagnostics = {
        "experiment": "omp_independent_refit_transition_stability",
        "claim_boundary": "OMP-conditioned current-fitter mechanism audit; not strict Elastic or global optimum.",
        "budgets": list(config.budgets),
        "maximum_budget": maximum_budget,
        "support_prefix_exact_all": support_prefix_exact,
        "beta_solver": "lstsq_clamp",
        "beta_nnls_iters": int(getattr(omp, "nnls_iters", 0)),
        "beta_lower_bound": lower_bound,
        "beta_upper_bound": upper_bound,
        "qtest_used_for_fitting": False,
        "heldout_teacher_targets_materialized_after_fit": True,
        "budget_record_count": len(budget_records),
        "routing_record_count": len(routing_records),
        "value_record_count": len(value_records),
        "expected_routing_record_count": expected_routing_count,
        "expected_value_record_count": expected_value_count,
        "resolved_value_pair_count": resolved_value_pair_count,
        "numerically_unresolved_value_pair_count": unresolved_value_pair_count,
        "value_numerically_complete": unresolved_value_pair_count == 0,
        "value_pair_status_counts": {
            "resolved": resolved_value_pair_count,
            "numerically_unresolved": unresolved_value_pair_count,
        },
        "pair_role_counts": pair_role_counts,
        "projection_numerical_rank_rule": "eps_fp64*max(n,b)*sigma_max",
        "modeling_rank_rtol_diagnostic_only": config.modeling_rank_rtol,
        "oracle_dominance_rtol": config.oracle_dominance_rtol,
        "maximum_conditional_routing_equivalence_relative_error": maximum_equivalence_error,
        "maximum_qfit_value_decomposition_closure_relative": (
            maximum_value_closure_error if resolved_value_pair_count else None
        ),
        "minimum_qfit_c_v_fit_relative_target": (
            None if not math.isfinite(minimum_value_relative_target) else minimum_value_relative_target
        ),
        "maximum_qfit_c_v_numerical_tolerance_relative_target": (
            maximum_value_tolerance_relative_target if resolved_value_pair_count else None
        ),
        "tensor_artifacts_saved": False,
    }
    report("refit-stability audit complete")
    return RefitStabilityResult(
        budget_records=budget_records,
        routing_records=routing_records,
        value_records=value_records,
        numerical_failures=numerical_failures,
        diagnostics=diagnostics,
        ordered_indices=ordered_indices,
    )


__all__ = [
    "DEFAULT_REFIT_STABILITY_BUDGETS",
    "RefitStabilityConfig",
    "RefitStabilityResult",
    "RefitStabilityNumericalError",
    "run_refit_stability_audit",
]
