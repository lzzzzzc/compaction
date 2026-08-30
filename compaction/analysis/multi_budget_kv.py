"""Multi-budget prefix KV experiments with budget-conditioned beta profiles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    pad_design,
    relative_frobenius_squared,
    solve_value_lsq,
    teacher_output,
)
from compaction.analysis.value_projection import (
    DEFAULT_RANK_RTOL,
    ProjectionOracle,
    projection_oracle,
)


METHOD_NAMES = {
    "M3K": "per_budget_beta_per_budget_value",
    "M6K": "shared_beta_joint_value",
    "M7K": "per_budget_beta_joint_value",
    "M7K-NS": "per_budget_beta_normalized_sum_joint_value",
    "M7K-MM": "per_budget_beta_normalized_minimax_joint_value",
    "M9": "joint_optimized_per_budget_beta_joint_value",
}
DEFAULT_METHOD_IDS = ("M3K", "M6K", "M7K")

# The multi-budget problem has the same tensors and held-out-query structure as
# the existing dual-budget problem.  Keep a public name without duplicating its
# validation or changing the old module.
MultiBudgetProblem = DualBudgetProblem


@dataclass(frozen=True)
class MultiBudgetConfig:
    """Numerical configuration for one multi-budget fitting problem."""

    budgets: Tuple[int, ...]
    budget_ratios: Tuple[float, ...]
    budget_weights: Optional[Tuple[float, ...]] = None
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
            raise ValueError("multi-budget oracle Value fitting requires ridge=0")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

        if self.budget_weights is None:
            weights = tuple(1.0 / len(budgets) for _ in budgets)
        else:
            raw_weights = tuple(float(value) for value in self.budget_weights)
            if len(raw_weights) != len(budgets):
                raise ValueError("budget_weights must contain one value per budget")
            if any(value <= 0 or not math.isfinite(value) for value in raw_weights):
                raise ValueError("budget_weights must be finite and positive")
            total = sum(raw_weights)
            weights = tuple(value / total for value in raw_weights)

        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "budget_ratios", ratios)
        object.__setattr__(self, "budget_weights", weights)


@dataclass(frozen=True)
class M9Config:
    """Alternating per-budget beta and shared-prefix Value configuration."""

    outer_iters: int = 5
    beta_max_iter: int = 5
    lbfgs_lr: float = 0.5
    lse_weight: float = 1.0
    relative_tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if self.outer_iters < 0:
            raise ValueError("M9 outer_iters must be non-negative")
        if self.beta_max_iter <= 0:
            raise ValueError("M9 beta_max_iter must be positive")
        if not math.isfinite(self.lbfgs_lr) or self.lbfgs_lr <= 0:
            raise ValueError("M9 lbfgs_lr must be finite and positive")
        if not math.isfinite(self.lse_weight) or self.lse_weight <= 0:
            raise ValueError("M9 lse_weight must be finite and positive")
        if (
            not math.isfinite(self.relative_tolerance)
            or self.relative_tolerance < 0
        ):
            raise ValueError(
                "M9 relative_tolerance must be finite and non-negative"
            )


@dataclass(frozen=True)
class ValueMinimaxConfig:
    """Numerical controls for normalized worst-prefix shared-Value fitting."""

    max_iters: int = 100
    relative_gap_tolerance: float = 1e-5
    initial_step: float = 1.0

    def __post_init__(self) -> None:
        if self.max_iters <= 0:
            raise ValueError("Value minimax max_iters must be positive")
        if (
            not math.isfinite(self.relative_gap_tolerance)
            or self.relative_gap_tolerance <= 0
        ):
            raise ValueError(
                "Value minimax relative_gap_tolerance must be finite and positive"
            )
        if not math.isfinite(self.initial_step) or self.initial_step <= 0:
            raise ValueError("Value minimax initial_step must be finite and positive")


@dataclass
class MultiBudgetCache:
    """One method at one concrete budget."""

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
    minimax_certified: Optional[bool] = None


@dataclass
class MultiBudgetResult:
    """Runtime-only tensors and JSON-safe metrics for one fitting problem."""

    caches: Dict[Tuple[str, int], MultiBudgetCache]
    fit_records: List[Dict]
    test_records: List[Dict]
    diagnostics: Dict
    omp_checkpoints: Dict[int, Dict[str, object]]
    value_factor_fit_records: List[Dict] = field(default_factory=list)
    value_factor_test_records: List[Dict] = field(default_factory=list)
    pairwise_value_tax_records: List[Dict] = field(default_factory=list)
    pairwise_normalized_value_tax_records: List[Dict] = field(
        default_factory=list
    )
    shared_beta: Optional[torch.Tensor] = None
    m9_initial_beta_by_budget: Optional[Dict[int, torch.Tensor]] = None
    m9_beta_by_budget: Optional[Dict[int, torch.Tensor]] = None
    m9_joint_value: Optional[torch.Tensor] = None
    m9_optimization_records: List[Dict] = field(default_factory=list)
    m9_converged: Optional[bool] = None
    m9_stop_reason: Optional[str] = None
    value_oracle_losses: Dict[int, float] = field(default_factory=dict)
    value_regret_scales: Dict[int, float] = field(default_factory=dict)
    normalized_sum_weights: Dict[int, float] = field(default_factory=dict)
    value_minimax_dual_weights: Dict[int, float] = field(default_factory=dict)
    value_minimax_certified: Optional[bool] = None
    value_minimax_diagnostics: Dict = field(default_factory=dict)


@dataclass
class M9OptimizationResult:
    """Best M9 state and its deterministic alternating-optimization trace."""

    initial_beta_by_budget: Dict[int, torch.Tensor]
    beta_by_budget: Dict[int, torch.Tensor]
    joint_value: torch.Tensor
    records: List[Dict]
    converged: bool
    stop_reason: str


@dataclass
class ValueMinimaxResult:
    """Best shared Value and scalar certificate for normalized minimax fitting."""

    joint_value: torch.Tensor
    dual_weights: Dict[int, float]
    certified: bool
    iterations: int
    primal: float
    dual: float
    gap: float
    relative_gap: float
    stop_reason: str


@dataclass
class _ReducedValueFactor:
    """Runtime-only reduced least-squares factor for one budget."""

    budget: int
    triangular_design: torch.Tensor
    projected_target: torch.Tensor
    orthogonal_loss: float


@dataclass
class _FP64ReducedValueFactor:
    """FP64 QR reduction used only by the pairwise Value-tax oracle."""

    budget: int
    triangular_design: torch.Tensor
    projected_target: torch.Tensor
    orthogonal_loss: float
    independent_oracle: ProjectionOracle
    independent_loss: float


def compute_budgets(
    token_count: int, budget_ratios: Sequence[float]
) -> Tuple[int, ...]:
    """Round ratios to token budgets without silently repairing collisions."""

    token_count = int(token_count)
    ratios = tuple(float(value) for value in budget_ratios)
    if token_count <= 0:
        raise ValueError("token_count must be positive")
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


def _normalize_method_ids(
    method_ids: Optional[Sequence[str]],
) -> Tuple[str, ...]:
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


def fit_joint_value(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    config: MultiBudgetConfig,
) -> torch.Tensor:
    """Fit one maximum-width Value against every weighted budget design."""

    return fit_joint_value_with_weights(
        designs,
        target,
        config.budgets,
        config.budget_weights,
        config.ridge,
    )


def fit_joint_value_with_weights(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    budgets: Sequence[int],
    weights: Sequence[float],
    ridge: float = 0.0,
) -> torch.Tensor:
    """Fit one shared-prefix Value for an explicit positive budget weighting."""

    normalized_budgets = tuple(int(budget) for budget in budgets)
    normalized_weights = tuple(float(weight) for weight in weights)
    if not normalized_budgets:
        raise ValueError("budgets must be non-empty")
    if len(normalized_budgets) != len(normalized_weights):
        raise ValueError("weights must contain one value per budget")
    if any(weight <= 0 or not math.isfinite(weight) for weight in normalized_weights):
        raise ValueError("weights must be finite and positive")
    weight_total = sum(normalized_weights)
    normalized_weights = tuple(weight / weight_total for weight in normalized_weights)
    maximum_budget = normalized_budgets[-1]
    stacked_design = torch.cat(
        [
            math.sqrt(weight) * pad_design(designs[budget], maximum_budget)
            for budget, weight in zip(normalized_budgets, normalized_weights)
        ],
        dim=0,
    )
    stacked_target = torch.cat(
        [math.sqrt(weight) * target for weight in normalized_weights], dim=0
    )
    return solve_value_lsq(stacked_design, stacked_target, ridge)


def fit_value_oracles(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    config: MultiBudgetConfig,
) -> Tuple[
    Dict[int, torch.Tensor],
    Dict[int, float],
    Dict[int, float],
    Dict[int, float],
]:
    """Fit M3K Values and derive finite normalized-regret scales and weights."""

    values: Dict[int, torch.Tensor] = {}
    losses: Dict[int, float] = {}
    target_norm_squared = float(target.double().square().sum().item())
    scale_floor = config.epsilon * max(target_norm_squared, 1.0)
    for budget in config.budgets:
        value = solve_value_lsq(designs[budget], target, config.ridge)
        residual = designs[budget].float() @ value.float() - target.float()
        loss = float(residual.double().square().sum().item())
        if not math.isfinite(loss) or loss < 0:
            raise FloatingPointError(
                f"non-finite M3K oracle loss at budget {budget}: {loss}"
            )
        values[budget] = value
        losses[budget] = loss
    scales = {
        budget: max(losses[budget], scale_floor) for budget in config.budgets
    }
    inverse_scales = {budget: 1.0 / scales[budget] for budget in config.budgets}
    inverse_total = sum(inverse_scales.values())
    weights = {
        budget: inverse_scales[budget] / inverse_total for budget in config.budgets
    }
    return values, losses, scales, weights


def _reduce_value_designs(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    budgets: Sequence[int],
) -> Dict[int, _ReducedValueFactor]:
    """Cache exact QR reductions so minimax iterations avoid full query matrices."""

    target_float = target.float()
    target_norm_squared = float(target_float.double().square().sum().item())
    factors: Dict[int, _ReducedValueFactor] = {}
    for budget in budgets:
        design = designs[budget].float()
        q_factor, r_factor = torch.linalg.qr(design, mode="reduced")
        projected = q_factor.transpose(0, 1) @ target_float
        projected_norm_squared = float(
            projected.double().square().sum().item()
        )
        factors[budget] = _ReducedValueFactor(
            budget=budget,
            triangular_design=r_factor,
            projected_target=projected,
            orthogonal_loss=max(0.0, target_norm_squared - projected_norm_squared),
        )
    return factors


def _fit_reduced_joint_value(
    factors: Mapping[int, _ReducedValueFactor],
    budgets: Sequence[int],
    weights: Sequence[float],
    maximum_budget: int,
) -> torch.Tensor:
    normalized_weights = torch.as_tensor(
        tuple(float(weight) for weight in weights), dtype=torch.float64
    )
    if normalized_weights.shape != (len(tuple(budgets)),):
        raise ValueError("reduced weights must contain one value per budget")
    if bool((normalized_weights < 0).any().item()) or not bool(
        torch.isfinite(normalized_weights).all().item()
    ):
        raise ValueError("reduced weights must be finite and non-negative")
    total = float(normalized_weights.sum().item())
    if total <= 0:
        raise ValueError("at least one reduced weight must be positive")
    normalized_weights = normalized_weights / total
    design_blocks = []
    target_blocks = []
    for budget, weight in zip(budgets, normalized_weights):
        weight_value = float(weight.item())
        if weight_value <= 0:
            continue
        factor = factors[budget]
        multiplier = math.sqrt(weight_value)
        design_blocks.append(
            multiplier * pad_design(factor.triangular_design, maximum_budget)
        )
        target_blocks.append(multiplier * factor.projected_target)
    return solve_value_lsq(
        torch.cat(design_blocks, dim=0),
        torch.cat(target_blocks, dim=0),
        0.0,
    )


def _reduced_losses(
    factors: Mapping[int, _ReducedValueFactor],
    budgets: Sequence[int],
    joint_value: torch.Tensor,
) -> Dict[int, float]:
    losses: Dict[int, float] = {}
    for budget in budgets:
        factor = factors[budget]
        residual = (
            factor.triangular_design.float() @ joint_value[:budget].float()
            - factor.projected_target.float()
        )
        losses[budget] = float(
            residual.double().square().sum().item() + factor.orthogonal_loss
        )
    return losses


def _fp64_reduce_pairwise_designs(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    budgets: Sequence[int],
    epsilon: float,
    rank_rtol: float,
) -> Dict[int, _FP64ReducedValueFactor]:
    """Reduce each full Q-fit routing once without squaring its condition number."""

    if not math.isfinite(float(rank_rtol)) or float(rank_rtol) <= 0.0:
        raise ValueError("pairwise Value-tax rank_rtol must be finite and positive")
    target64 = target.detach().double()
    target_norm_squared = float(target64.square().sum().item())
    factors: Dict[int, _FP64ReducedValueFactor] = {}
    for budget in budgets:
        design64 = designs[int(budget)].detach().double()
        q_factor, r_factor = torch.linalg.qr(design64, mode="reduced")
        projected = q_factor.transpose(0, 1) @ target64
        projected_norm_squared = float(projected.square().sum().item())
        orthogonal_loss = max(0.0, target_norm_squared - projected_norm_squared)
        independent_oracle = projection_oracle(
            r_factor,
            projected,
            epsilon,
            rank_rtol,
        )
        factors[int(budget)] = _FP64ReducedValueFactor(
            budget=int(budget),
            triangular_design=r_factor,
            projected_target=projected,
            orthogonal_loss=orthogonal_loss,
            independent_oracle=independent_oracle,
            independent_loss=float(independent_oracle.loss_sse + orthogonal_loss),
        )
    return factors


def _fit_fp64_reduced_shared_value(
    factors: Mapping[int, _FP64ReducedValueFactor],
    budgets: Sequence[int],
    maximum_budget: int,
    epsilon: float,
    rank_rtol: float,
) -> Tuple[ProjectionOracle, float]:
    """Solve one equal-raw-sum shared-prefix oracle on cached QR factors."""

    selected = tuple(int(budget) for budget in budgets)
    design = torch.cat(
        [
            pad_design(factors[budget].triangular_design, int(maximum_budget))
            for budget in selected
        ],
        dim=0,
    )
    target = torch.cat(
        [factors[budget].projected_target for budget in selected],
        dim=0,
    )
    oracle = projection_oracle(design, target, epsilon, rank_rtol)
    orthogonal_loss = sum(factors[budget].orthogonal_loss for budget in selected)
    return oracle, float(oracle.loss_sse + orthogonal_loss)


def _fp64_reduced_loss(
    factor: _FP64ReducedValueFactor,
    value: torch.Tensor,
) -> float:
    residual = factor.triangular_design @ value[: factor.budget]
    residual = residual - factor.projected_target
    return float(residual.square().sum().item() + factor.orthogonal_loss)


def _pairwise_value_tax_records(
    problem: MultiBudgetProblem,
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    config: MultiBudgetConfig,
    production_oracle_losses: Mapping[int, float],
    rank_rtol: float = DEFAULT_RANK_RTOL,
    factors: Optional[Mapping[int, _FP64ReducedValueFactor]] = None,
) -> Tuple[List[Dict], Dict[str, object]]:
    """Return all Q-fit-only fixed-routing pairwise shared-Value taxes."""

    budgets = tuple(int(budget) for budget in config.budgets)
    ratios = tuple(float(ratio) for ratio in config.budget_ratios)
    if factors is None:
        factors = _fp64_reduce_pairwise_designs(
            designs,
            target,
            budgets,
            config.epsilon,
            rank_rtol,
        )
    target_sse = float(target.detach().double().square().sum().item())
    scale = max(target_sse, float(config.epsilon))
    identity_tolerance = 1e-9 * scale
    tax_floor = 1e-12 * scale

    full_oracle, full_joint_loss = _fit_fp64_reduced_shared_value(
        factors,
        budgets,
        budgets[-1],
        config.epsilon,
        rank_rtol,
    )
    full_independent_loss = sum(
        factors[budget].independent_loss for budget in budgets
    )
    full_joint_loss_from_parts = sum(
        _fp64_reduced_loss(factors[budget], full_oracle.value)
        for budget in budgets
    )
    full_svd_identity_error = abs(
        full_joint_loss - full_joint_loss_from_parts
    )
    if full_svd_identity_error > identity_tolerance:
        raise RuntimeError("all-budget FP64 SVD loss identity failed")
    full_tax_raw = full_joint_loss - full_independent_loss
    if full_tax_raw < -identity_tolerance:
        raise RuntimeError("all-budget FP64 shared-Value tax is materially negative")
    full_tax = max(0.0, full_tax_raw)

    records: List[Dict] = []
    for from_index, from_budget in enumerate(budgets[:-1]):
        for to_index in range(from_index + 1, len(budgets)):
            to_budget = budgets[to_index]
            pair_oracle, pair_joint_loss = _fit_fp64_reduced_shared_value(
                factors,
                (from_budget, to_budget),
                to_budget,
                config.epsilon,
                rank_rtol,
            )
            shared_from_loss = _fp64_reduced_loss(
                factors[from_budget], pair_oracle.value
            )
            shared_to_loss = _fp64_reduced_loss(
                factors[to_budget], pair_oracle.value
            )
            from_tax_raw = (
                shared_from_loss - factors[from_budget].independent_loss
            )
            to_tax_raw = shared_to_loss - factors[to_budget].independent_loss
            pair_tax_raw = pair_joint_loss - (
                factors[from_budget].independent_loss
                + factors[to_budget].independent_loss
            )
            pair_svd_identity_error = abs(
                pair_joint_loss - shared_from_loss - shared_to_loss
            )
            if pair_svd_identity_error > identity_tolerance:
                raise RuntimeError("pairwise FP64 SVD loss identity failed")
            for label, value in (
                ("from-budget directional tax", from_tax_raw),
                ("to-budget directional tax", to_tax_raw),
                ("pairwise shared-Value tax", pair_tax_raw),
            ):
                if value < -identity_tolerance:
                    raise RuntimeError(f"{label} is materially negative")
            from_tax = max(0.0, from_tax_raw)
            to_tax = max(0.0, to_tax_raw)
            pair_tax = max(0.0, pair_tax_raw)
            closure_error = abs(pair_tax - from_tax - to_tax)
            if closure_error > identity_tolerance:
                raise RuntimeError("pairwise directional-tax closure failed")
            bound_error = max(0.0, pair_tax - full_tax)
            if bound_error > identity_tolerance:
                raise RuntimeError("pairwise tax exceeds the all-budget tax")
            independent_pair_loss = (
                factors[from_budget].independent_loss
                + factors[to_budget].independent_loss
            )
            ratio_to_all = (
                pair_tax / full_tax
                if full_tax > tax_floor
                else (0.0 if pair_tax <= tax_floor else None)
            )
            metrics_for_finiteness = (
                shared_from_loss,
                shared_to_loss,
                pair_joint_loss,
                from_tax,
                to_tax,
                pair_tax,
                full_tax,
                closure_error,
                bound_error,
                pair_svd_identity_error,
                full_svd_identity_error,
                float(production_oracle_losses[from_budget]),
                float(production_oracle_losses[to_budget]),
            )
            optional_condition_numbers = (
                pair_oracle.condition_number,
                factors[from_budget].independent_oracle.condition_number,
                factors[to_budget].independent_oracle.condition_number,
                full_oracle.condition_number,
            )
            records.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "split": "q_fit",
                    "from_budget_index": from_index,
                    "to_budget_index": to_index,
                    "from_budget_ratio": ratios[from_index],
                    "to_budget_ratio": ratios[to_index],
                    "from_budget_tokens": from_budget,
                    "to_budget_tokens": to_budget,
                    "is_adjacent": to_index == from_index + 1,
                    "is_min_anchor": from_index == 0,
                    "is_max_anchor": to_index == len(budgets) - 1,
                    "is_endpoint": from_index == 0 and to_index == len(budgets) - 1,
                    "routing_source": "per_budget_omp_beta_fixed",
                    "joint_objective": "equal_raw_sse_sum",
                    "projection_solver": "fp64_reduced_qr_truncated_svd",
                    "rank_rtol": float(rank_rtol),
                    "q_fit_row_count": int(target.shape[0]),
                    "target_output_sse": target_sse,
                    "l_from_star_sse": factors[from_budget].independent_loss,
                    "l_to_star_sse": factors[to_budget].independent_loss,
                    "production_l_from_star_sse": float(
                        production_oracle_losses[from_budget]
                    ),
                    "production_l_to_star_sse": float(
                        production_oracle_losses[to_budget]
                    ),
                    "production_from_solver_gap_sse": float(
                        production_oracle_losses[from_budget]
                        - factors[from_budget].independent_loss
                    ),
                    "production_to_solver_gap_sse": float(
                        production_oracle_losses[to_budget]
                        - factors[to_budget].independent_loss
                    ),
                    "l_shared_from_sse": shared_from_loss,
                    "l_shared_to_sse": shared_to_loss,
                    "l_pair_joint_star_sse": pair_joint_loss,
                    "from_directional_tax_sse": from_tax,
                    "to_directional_tax_sse": to_tax,
                    "from_directional_tax_relative_target": from_tax / scale,
                    "to_directional_tax_relative_target": to_tax / scale,
                    "t_obs_sse": pair_tax,
                    "t_norm": pair_tax / scale,
                    "t_rel": pair_tax
                    / max(independent_pair_loss, float(config.epsilon)),
                    "directional_closure_error_sse": closure_error,
                    "directional_closure_error_relative_target": closure_error
                    / scale,
                    "pair_svd_identity_error_sse": pair_svd_identity_error,
                    "pair_svd_identity_error_relative_target": (
                        pair_svd_identity_error / scale
                    ),
                    "pair_joint_numerical_rank": int(pair_oracle.numerical_rank),
                    "pair_joint_rank_cutoff": float(pair_oracle.rank_cutoff),
                    "pair_joint_sigma_max": float(pair_oracle.sigma_max),
                    "pair_joint_sigma_min_positive": float(
                        pair_oracle.sigma_min_positive
                    ),
                    "pair_joint_condition_number": pair_oracle.condition_number,
                    "from_numerical_rank": int(
                        factors[from_budget].independent_oracle.numerical_rank
                    ),
                    "from_condition_number": (
                        factors[from_budget]
                        .independent_oracle.condition_number
                    ),
                    "to_numerical_rank": int(
                        factors[to_budget].independent_oracle.numerical_rank
                    ),
                    "to_condition_number": (
                        factors[to_budget]
                        .independent_oracle.condition_number
                    ),
                    "all_budget_independent_loss_sse": full_independent_loss,
                    "all_budget_joint_loss_sse": full_joint_loss,
                    "all_budget_tax_sse": full_tax,
                    "all_budget_tax_relative_target": full_tax / scale,
                    "all_budget_joint_numerical_rank": int(
                        full_oracle.numerical_rank
                    ),
                    "all_budget_joint_condition_number": (
                        full_oracle.condition_number
                    ),
                    "pair_to_all_tax_ratio": ratio_to_all,
                    "all_budget_tax_bound_error_sse": bound_error,
                    "all_budget_tax_bound_error_relative_target": bound_error
                    / scale,
                    "all_budget_svd_identity_error_sse": (
                        full_svd_identity_error
                    ),
                    "all_budget_svd_identity_error_relative_target": (
                        full_svd_identity_error / scale
                    ),
                    "qfit_only": True,
                    "all_metrics_finite": all(
                        math.isfinite(float(value))
                        for value in metrics_for_finiteness
                    )
                    and (
                        ratio_to_all is None
                        or math.isfinite(float(ratio_to_all))
                    )
                    and all(
                        condition is None or math.isfinite(float(condition))
                        for condition in optional_condition_numbers
                    ),
                }
            )

    worst = max(records, key=lambda row: float(row["t_obs_sse"]))
    rho_max = (
        float(worst["t_obs_sse"]) / full_tax
        if full_tax > tax_floor
        else 0.0
    )
    for row in records:
        row["is_worst_pair"] = (
            int(row["from_budget_index"]) == int(worst["from_budget_index"])
            and int(row["to_budget_index"]) == int(worst["to_budget_index"])
        )
        row["rho_max"] = rho_max
        row["worst_from_budget_index"] = int(worst["from_budget_index"])
        row["worst_to_budget_index"] = int(worst["to_budget_index"])

    diagnostics = {
        "pairwise_value_tax_audit": True,
        "pairwise_value_tax_qfit_only": True,
        "pairwise_value_tax_pair_count": len(records),
        "pairwise_value_tax_expected_pair_count": len(budgets)
        * (len(budgets) - 1)
        // 2,
        "pairwise_value_tax_rank_rtol": float(rank_rtol),
        "pairwise_value_tax_projection_solver": (
            "fp64_reduced_qr_truncated_svd"
        ),
        "pairwise_value_tax_all_budget_tax_sse": full_tax,
        "pairwise_value_tax_rho_max": rho_max,
        "pairwise_value_tax_worst_from_budget_index": int(
            worst["from_budget_index"]
        ),
        "pairwise_value_tax_worst_to_budget_index": int(
            worst["to_budget_index"]
        ),
        "pairwise_value_tax_max_closure_error_relative_target": max(
            float(row["directional_closure_error_relative_target"])
            for row in records
        ),
        "pairwise_value_tax_max_bound_error_relative_target": max(
            float(row["all_budget_tax_bound_error_relative_target"])
            for row in records
        ),
        "pairwise_value_tax_max_svd_identity_error_relative_target": max(
            max(
                float(row["pair_svd_identity_error_relative_target"]),
                float(row["all_budget_svd_identity_error_relative_target"]),
            )
            for row in records
        ),
        "pairwise_value_tax_scalar_records_only": all(
            not isinstance(value, torch.Tensor)
            for row in records
            for value in row.values()
        ),
    }
    return records, diagnostics


def _fit_fp64_reduced_normalized_shared_value(
    factors: Mapping[int, _FP64ReducedValueFactor],
    budgets: Sequence[int],
    maximum_budget: int,
    normalization_scales: Mapping[int, float],
    epsilon: float,
    rank_rtol: float,
) -> Tuple[ProjectionOracle, float, Dict[int, float]]:
    """Solve one shared Value weighted by inverse FP64 independent loss."""

    selected = tuple(int(budget) for budget in budgets)
    inverse_scales = {
        budget: 1.0 / float(normalization_scales[budget])
        for budget in selected
    }
    inverse_total = sum(inverse_scales.values())
    weights = {
        budget: inverse_scales[budget] / inverse_total for budget in selected
    }
    design = torch.cat(
        [
            math.sqrt(weights[budget])
            * pad_design(
                factors[budget].triangular_design,
                int(maximum_budget),
            )
            for budget in selected
        ],
        dim=0,
    )
    target = torch.cat(
        [
            math.sqrt(weights[budget]) * factors[budget].projected_target
            for budget in selected
        ],
        dim=0,
    )
    oracle = projection_oracle(design, target, epsilon, rank_rtol)
    weighted_orthogonal_loss = sum(
        weights[budget] * factors[budget].orthogonal_loss
        for budget in selected
    )
    return (
        oracle,
        float(oracle.loss_sse + weighted_orthogonal_loss),
        weights,
    )


def _pairwise_normalized_value_tax_records(
    problem: MultiBudgetProblem,
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    config: MultiBudgetConfig,
    production_oracle_losses: Mapping[int, float],
    production_normalized_weights: Mapping[int, float],
    production_joint_value: Optional[torch.Tensor],
    rank_rtol: float = DEFAULT_RANK_RTOL,
    factors: Optional[Mapping[int, _FP64ReducedValueFactor]] = None,
) -> Tuple[List[Dict], Dict[str, object]]:
    """Return matched-FP64 normalized shared-Value taxes for every pair."""

    budgets = tuple(int(budget) for budget in config.budgets)
    ratios = tuple(float(ratio) for ratio in config.budget_ratios)
    if factors is None:
        factors = _fp64_reduce_pairwise_designs(
            designs,
            target,
            budgets,
            config.epsilon,
            rank_rtol,
        )
    target_sse = float(target.detach().double().square().sum().item())
    target_scale = max(target_sse, float(config.epsilon))
    raw_tolerance = 1e-9 * target_scale
    scale_floor = float(config.epsilon) * max(target_sse, 1.0)
    normalization_scales = {
        budget: max(float(factors[budget].independent_loss), scale_floor)
        for budget in budgets
    }

    (
        full_oracle,
        full_weighted_joint_loss,
        full_weights,
    ) = _fit_fp64_reduced_normalized_shared_value(
        factors,
        budgets,
        budgets[-1],
        normalization_scales,
        config.epsilon,
        rank_rtol,
    )
    full_shared_losses = {
        budget: _fp64_reduced_loss(factors[budget], full_oracle.value)
        for budget in budgets
    }
    full_weighted_loss_from_parts = sum(
        full_weights[budget] * full_shared_losses[budget]
        for budget in budgets
    )
    full_svd_identity_error = abs(
        full_weighted_joint_loss - full_weighted_loss_from_parts
    )
    if full_svd_identity_error > raw_tolerance:
        raise RuntimeError("normalized all-budget FP64 SVD loss identity failed")
    full_directional_raw = {
        budget: (
            full_shared_losses[budget] - factors[budget].independent_loss
        )
        for budget in budgets
    }
    for value in full_directional_raw.values():
        if value < -raw_tolerance:
            raise RuntimeError(
                "normalized all-budget directional tax is materially negative"
            )
    full_directional = {
        budget: max(0.0, value)
        for budget, value in full_directional_raw.items()
    }
    full_normalized_tax = sum(
        full_directional[budget] / normalization_scales[budget]
        for budget in budgets
    )
    full_weighted_independent_loss = sum(
        full_weights[budget] * factors[budget].independent_loss
        for budget in budgets
    )
    full_inverse_scale_total = sum(
        1.0 / normalization_scales[budget] for budget in budgets
    )
    full_tax_from_weighted_objective = max(
        0.0,
        full_weighted_joint_loss - full_weighted_independent_loss,
    ) * full_inverse_scale_total
    full_objective_identity_error = abs(
        full_normalized_tax - full_tax_from_weighted_objective
    )
    normalized_tolerance = 1e-9 * max(1.0, full_normalized_tax)
    if full_objective_identity_error > normalized_tolerance:
        raise RuntimeError("normalized all-budget objective identity failed")

    production_full_normalized_tax: Optional[float] = None
    production_vs_fp64_oracle_gap: Optional[float] = None
    if production_joint_value is not None:
        production_losses = {
            budget: _fp64_reduced_loss(
                factors[budget], production_joint_value.double()
            )
            for budget in budgets
        }
        production_full_normalized_tax = sum(
            (
                production_losses[budget]
                - factors[budget].independent_loss
            )
            / normalization_scales[budget]
            for budget in budgets
        )
        production_vs_fp64_oracle_gap = (
            production_full_normalized_tax - full_normalized_tax
        )
    production_weight_gap_max = max(
        abs(
            float(production_normalized_weights.get(budget, 0.0))
            - full_weights[budget]
        )
        for budget in budgets
    )

    records: List[Dict] = []
    for from_index, from_budget in enumerate(budgets[:-1]):
        for to_index in range(from_index + 1, len(budgets)):
            to_budget = budgets[to_index]
            pair_budgets = (from_budget, to_budget)
            (
                pair_oracle,
                pair_weighted_joint_loss,
                pair_weights,
            ) = _fit_fp64_reduced_normalized_shared_value(
                factors,
                pair_budgets,
                to_budget,
                normalization_scales,
                config.epsilon,
                rank_rtol,
            )
            shared_from_loss = _fp64_reduced_loss(
                factors[from_budget], pair_oracle.value
            )
            shared_to_loss = _fp64_reduced_loss(
                factors[to_budget], pair_oracle.value
            )
            from_raw = shared_from_loss - factors[from_budget].independent_loss
            to_raw = shared_to_loss - factors[to_budget].independent_loss
            for label, value in (
                ("from-budget normalized directional tax", from_raw),
                ("to-budget normalized directional tax", to_raw),
            ):
                if value < -raw_tolerance:
                    raise RuntimeError(f"{label} is materially negative")
            from_tax = max(0.0, from_raw)
            to_tax = max(0.0, to_raw)
            from_normalized = from_tax / normalization_scales[from_budget]
            to_normalized = to_tax / normalization_scales[to_budget]
            pair_normalized_tax = from_normalized + to_normalized
            pair_weighted_loss_from_parts = (
                pair_weights[from_budget] * shared_from_loss
                + pair_weights[to_budget] * shared_to_loss
            )
            pair_svd_identity_error = abs(
                pair_weighted_joint_loss - pair_weighted_loss_from_parts
            )
            if pair_svd_identity_error > raw_tolerance:
                raise RuntimeError("normalized pairwise FP64 SVD identity failed")
            pair_weighted_independent_loss = (
                pair_weights[from_budget]
                * factors[from_budget].independent_loss
                + pair_weights[to_budget]
                * factors[to_budget].independent_loss
            )
            pair_inverse_scale_total = (
                1.0 / normalization_scales[from_budget]
                + 1.0 / normalization_scales[to_budget]
            )
            pair_tax_from_weighted_objective = max(
                0.0,
                pair_weighted_joint_loss - pair_weighted_independent_loss,
            ) * pair_inverse_scale_total
            closure_error = abs(
                pair_normalized_tax - pair_tax_from_weighted_objective
            )
            closure_scale = max(1.0, pair_normalized_tax)
            closure_relative = closure_error / closure_scale
            if closure_relative > 1e-9:
                raise RuntimeError("normalized pairwise directional closure failed")
            bound_error = max(0.0, pair_normalized_tax - full_normalized_tax)
            bound_scale = max(1.0, full_normalized_tax)
            bound_relative = bound_error / bound_scale
            if bound_relative > 1e-9:
                raise RuntimeError(
                    "normalized pair tax exceeds the all-budget tax"
                )
            ratio_to_all = (
                pair_normalized_tax / full_normalized_tax
                if full_normalized_tax > 1e-12
                else (0.0 if pair_normalized_tax <= 1e-12 else None)
            )
            raw_pair_tax = from_tax + to_tax
            finite_values = (
                shared_from_loss,
                shared_to_loss,
                from_tax,
                to_tax,
                from_normalized,
                to_normalized,
                pair_normalized_tax,
                full_normalized_tax,
                pair_svd_identity_error,
                full_svd_identity_error,
                closure_relative,
                bound_relative,
                production_weight_gap_max,
            )
            optional_values = (
                ratio_to_all,
                production_full_normalized_tax,
                production_vs_fp64_oracle_gap,
                pair_oracle.condition_number,
                full_oracle.condition_number,
                factors[from_budget].independent_oracle.condition_number,
                factors[to_budget].independent_oracle.condition_number,
            )
            records.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "split": "q_fit",
                    "from_budget_index": from_index,
                    "to_budget_index": to_index,
                    "from_budget_ratio": ratios[from_index],
                    "to_budget_ratio": ratios[to_index],
                    "from_budget_tokens": from_budget,
                    "to_budget_tokens": to_budget,
                    "is_adjacent": to_index == from_index + 1,
                    "is_min_anchor": from_index == 0,
                    "is_max_anchor": to_index == len(budgets) - 1,
                    "is_endpoint": (
                        from_index == 0 and to_index == len(budgets) - 1
                    ),
                    "routing_source": "per_budget_omp_beta_fixed",
                    "joint_objective": "normalized_independent_loss",
                    "normalization_source": (
                        "matched_fp64_independent_oracle"
                    ),
                    "projection_solver": (
                        "fp64_reduced_qr_weighted_truncated_svd"
                    ),
                    "rank_rtol": float(rank_rtol),
                    "q_fit_row_count": int(target.shape[0]),
                    "target_output_sse": target_sse,
                    "normalization_scale_floor_sse": scale_floor,
                    "l_from_star_sse": factors[from_budget].independent_loss,
                    "l_to_star_sse": factors[to_budget].independent_loss,
                    "from_normalization_scale_sse": (
                        normalization_scales[from_budget]
                    ),
                    "to_normalization_scale_sse": (
                        normalization_scales[to_budget]
                    ),
                    "pair_from_normalized_weight": pair_weights[from_budget],
                    "pair_to_normalized_weight": pair_weights[to_budget],
                    "full_from_normalized_weight": full_weights[from_budget],
                    "full_to_normalized_weight": full_weights[to_budget],
                    "production_from_normalized_weight": float(
                        production_normalized_weights.get(from_budget, 0.0)
                    ),
                    "production_to_normalized_weight": float(
                        production_normalized_weights.get(to_budget, 0.0)
                    ),
                    "production_weight_gap_max": production_weight_gap_max,
                    "production_l_from_star_sse": float(
                        production_oracle_losses[from_budget]
                    ),
                    "production_l_to_star_sse": float(
                        production_oracle_losses[to_budget]
                    ),
                    "l_shared_from_sse": shared_from_loss,
                    "l_shared_to_sse": shared_to_loss,
                    "from_directional_tax_sse": from_tax,
                    "to_directional_tax_sse": to_tax,
                    "pair_raw_tax_sse": raw_pair_tax,
                    "pair_raw_tax_relative_target": raw_pair_tax
                    / target_scale,
                    "from_directional_normalized_regret": from_normalized,
                    "to_directional_normalized_regret": to_normalized,
                    "pair_normalized_tax": pair_normalized_tax,
                    "normalized_directional_closure_error": closure_error,
                    "normalized_directional_closure_error_relative_scale": (
                        closure_relative
                    ),
                    "pair_weighted_svd_identity_error_sse": (
                        pair_svd_identity_error
                    ),
                    "pair_weighted_svd_identity_error_relative_target": (
                        pair_svd_identity_error / target_scale
                    ),
                    "pair_joint_numerical_rank": int(
                        pair_oracle.numerical_rank
                    ),
                    "pair_joint_rank_cutoff": float(
                        pair_oracle.rank_cutoff
                    ),
                    "pair_joint_sigma_max": float(pair_oracle.sigma_max),
                    "pair_joint_sigma_min_positive": float(
                        pair_oracle.sigma_min_positive
                    ),
                    "pair_joint_condition_number": (
                        pair_oracle.condition_number
                    ),
                    "from_numerical_rank": int(
                        factors[from_budget].independent_oracle.numerical_rank
                    ),
                    "from_condition_number": (
                        factors[from_budget]
                        .independent_oracle.condition_number
                    ),
                    "to_numerical_rank": int(
                        factors[to_budget].independent_oracle.numerical_rank
                    ),
                    "to_condition_number": (
                        factors[to_budget]
                        .independent_oracle.condition_number
                    ),
                    "all_budget_normalized_tax": full_normalized_tax,
                    "pair_to_all_normalized_tax_ratio": ratio_to_all,
                    "all_budget_normalized_tax_bound_error": bound_error,
                    "all_budget_normalized_tax_bound_error_relative_scale": (
                        bound_relative
                    ),
                    "all_budget_weighted_svd_identity_error_sse": (
                        full_svd_identity_error
                    ),
                    "all_budget_weighted_svd_identity_error_relative_target": (
                        full_svd_identity_error / target_scale
                    ),
                    "all_budget_normalized_objective_identity_error": (
                        full_objective_identity_error
                    ),
                    "all_budget_joint_numerical_rank": int(
                        full_oracle.numerical_rank
                    ),
                    "all_budget_joint_rank_cutoff": float(
                        full_oracle.rank_cutoff
                    ),
                    "all_budget_joint_condition_number": (
                        full_oracle.condition_number
                    ),
                    "production_m7k_ns_full_normalized_tax": (
                        production_full_normalized_tax
                    ),
                    "production_m7k_ns_vs_fp64_oracle_gap": (
                        production_vs_fp64_oracle_gap
                    ),
                    "qfit_only": True,
                    "all_metrics_finite": all(
                        math.isfinite(float(value)) for value in finite_values
                    )
                    and all(
                        value is None or math.isfinite(float(value))
                        for value in optional_values
                    ),
                }
            )

    worst = max(records, key=lambda row: float(row["pair_normalized_tax"]))
    rho_max = (
        float(worst["pair_normalized_tax"]) / full_normalized_tax
        if full_normalized_tax > 1e-12
        else 0.0
    )
    for row in records:
        row["is_worst_pair"] = (
            int(row["from_budget_index"])
            == int(worst["from_budget_index"])
            and int(row["to_budget_index"])
            == int(worst["to_budget_index"])
        )
        row["rho_max"] = rho_max
        row["worst_from_budget_index"] = int(
            worst["from_budget_index"]
        )
        row["worst_to_budget_index"] = int(worst["to_budget_index"])

    diagnostics = {
        "pairwise_normalized_value_tax_audit": True,
        "pairwise_normalized_value_tax_qfit_only": True,
        "pairwise_normalized_value_tax_pair_count": len(records),
        "pairwise_normalized_value_tax_expected_pair_count": (
            len(budgets) * (len(budgets) - 1) // 2
        ),
        "pairwise_normalized_value_tax_rank_rtol": float(rank_rtol),
        "pairwise_normalized_value_tax_projection_solver": (
            "fp64_reduced_qr_weighted_truncated_svd"
        ),
        "pairwise_normalized_value_tax_normalization_source": (
            "matched_fp64_independent_oracle"
        ),
        "pairwise_normalized_value_tax_all_budget_tax": (
            full_normalized_tax
        ),
        "pairwise_normalized_value_tax_rho_max": rho_max,
        "pairwise_normalized_value_tax_worst_from_budget_index": int(
            worst["from_budget_index"]
        ),
        "pairwise_normalized_value_tax_worst_to_budget_index": int(
            worst["to_budget_index"]
        ),
        "pairwise_normalized_value_tax_max_closure_error": max(
            float(
                row[
                    "normalized_directional_closure_error_relative_scale"
                ]
            )
            for row in records
        ),
        "pairwise_normalized_value_tax_max_bound_error": max(
            float(
                row[
                    "all_budget_normalized_tax_bound_error_relative_scale"
                ]
            )
            for row in records
        ),
        "pairwise_normalized_value_tax_max_svd_identity_error": max(
            max(
                float(
                    row[
                        "pair_weighted_svd_identity_error_relative_target"
                    ]
                ),
                float(
                    row[
                        "all_budget_weighted_svd_identity_error_relative_target"
                    ]
                ),
            )
            for row in records
        ),
        "pairwise_normalized_value_tax_production_weight_gap_max": (
            production_weight_gap_max
        ),
        "pairwise_normalized_value_tax_production_oracle_gap": (
            production_vs_fp64_oracle_gap
        ),
        "pairwise_normalized_value_tax_scalar_records_only": all(
            not isinstance(value, torch.Tensor)
            for row in records
            for value in row.values()
        ),
    }
    return records, diagnostics


def fit_normalized_minimax_value(
    designs: Mapping[int, torch.Tensor],
    target: torch.Tensor,
    config: MultiBudgetConfig,
    oracle_losses: Mapping[int, float],
    scales: Mapping[int, float],
    minimax_config: Optional[ValueMinimaxConfig] = None,
) -> ValueMinimaxResult:
    """Fit normalized worst-prefix Value through the budget-simplex dual."""

    minimax_config = minimax_config or ValueMinimaxConfig()
    budgets = tuple(config.budgets)
    factors = _reduce_value_designs(designs, target, budgets)
    maximum_budget = budgets[-1]
    cached_x: Optional[torch.Tensor] = None
    cached_value: Optional[torch.Tensor] = None
    cached_regrets: Optional[torch.Tensor] = None

    def evaluate(dual_weights: torch.Tensor):
        nonlocal cached_x, cached_value, cached_regrets
        dual_weights = torch.as_tensor(dual_weights, dtype=torch.float64).cpu()
        if cached_x is not None and torch.equal(dual_weights, cached_x):
            return cached_value, cached_regrets
        raw_inner_weights = torch.tensor(
            [
                float(dual_weights[index].item()) / float(scales[budget])
                for index, budget in enumerate(budgets)
            ],
            dtype=torch.float64,
        )
        value = _fit_reduced_joint_value(
            factors,
            budgets,
            raw_inner_weights,
            maximum_budget,
        )
        losses = _reduced_losses(factors, budgets, value)
        regrets = torch.tensor(
            [
                (losses[budget] - float(oracle_losses[budget]))
                / float(scales[budget])
                for budget in budgets
            ],
            dtype=torch.float64,
        )
        cached_x = dual_weights.clone()
        cached_value = value
        cached_regrets = regrets
        return value, regrets

    def project_simplex(value: torch.Tensor) -> torch.Tensor:
        sorted_value, _ = torch.sort(value, descending=True)
        cumulative = torch.cumsum(sorted_value, dim=0) - 1.0
        positions = torch.arange(
            1, value.numel() + 1, dtype=value.dtype, device=value.device
        )
        positive = sorted_value - cumulative / positions > 0
        rho = int(torch.nonzero(positive, as_tuple=False)[-1].item())
        threshold = cumulative[rho] / positions[rho]
        return torch.clamp(value - threshold, min=0.0)

    dual_weights = torch.full(
        (len(budgets),), 1.0 / len(budgets), dtype=torch.float64
    )
    step = minimax_config.initial_step
    certified = False
    stop_reason = "max_iters"
    iterations = 0
    for iteration in range(minimax_config.max_iters):
        iterations = iteration + 1
        _, regrets = evaluate(dual_weights)
        dual_value = float(torch.dot(dual_weights, regrets).item())
        primal_value = float(regrets.max().item())
        current_gap = max(0.0, primal_value - dual_value)
        current_relative_gap = current_gap / max(
            1.0, abs(primal_value), abs(dual_value)
        )
        if current_relative_gap <= minimax_config.relative_gap_tolerance:
            certified = True
            stop_reason = "certified"
            break

        projected = project_simplex(dual_weights + step * regrets)
        direction = projected - dual_weights
        directional_gain = float(torch.dot(regrets, direction).item())
        if float(direction.abs().max().item()) <= 1e-14 or directional_gain <= 0:
            step *= 0.5
            if step <= 1e-12:
                stop_reason = "dual_step_underflow"
                break
            continue

        accepted = False
        alpha = 1.0
        for _ in range(20):
            candidate = dual_weights + alpha * direction
            _, candidate_regrets = evaluate(candidate)
            candidate_dual = float(torch.dot(candidate, candidate_regrets).item())
            if candidate_dual >= dual_value + 1e-4 * alpha * directional_gain:
                dual_weights = candidate
                accepted = True
                break
            alpha *= 0.5
        if accepted:
            step = min(step * 1.5, 1e6)
        else:
            step *= 0.5
            if step <= 1e-12:
                stop_reason = "dual_line_search_failed"
                break

    joint_value, regrets = evaluate(dual_weights)
    primal = float(regrets.max().item())
    dual = float(torch.dot(dual_weights, regrets).item())
    gap = max(0.0, primal - dual)
    relative_gap = gap / max(1.0, abs(primal), abs(dual))
    certified = bool(
        certified
        or (
            math.isfinite(relative_gap)
            and relative_gap <= minimax_config.relative_gap_tolerance
        )
    )
    if certified:
        stop_reason = "certified"
    return ValueMinimaxResult(
        joint_value=joint_value,
        dual_weights={
            budget: float(dual_weights[index].item())
            for index, budget in enumerate(budgets)
        },
        certified=certified,
        iterations=iterations,
        primal=primal,
        dual=dual,
        gap=gap,
        relative_gap=relative_gap,
        stop_reason=stop_reason,
    )


def teacher_lse(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the FullKV log-partition target in FP32."""

    logits = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    return torch.logsumexp(logits, dim=1)


def _m9_designs(
    queries: torch.Tensor,
    ordered_keys: torch.Tensor,
    beta_by_budget: Mapping[int, torch.Tensor],
    config: MultiBudgetConfig,
) -> Dict[int, torch.Tensor]:
    return {
        budget: compact_design(
            queries,
            ordered_keys[:budget],
            beta_by_budget[budget],
        )
        for budget in config.budgets
    }


def _m9_loss_components(
    problem: MultiBudgetProblem,
    ordered_keys: torch.Tensor,
    beta_by_budget: Mapping[int, torch.Tensor],
    joint_value: torch.Tensor,
    y_fit: torch.Tensor,
    full_lse: torch.Tensor,
    config: MultiBudgetConfig,
    m9_config: M9Config,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[int, Dict[str, torch.Tensor]]]:
    weighted_output = torch.zeros((), device=y_fit.device, dtype=torch.float32)
    weighted_lse = torch.zeros_like(weighted_output)
    per_budget: Dict[int, Dict[str, torch.Tensor]] = {}
    q_fit = problem.q_fit.float()
    scale = math.sqrt(problem.full_k.shape[1])

    for budget, weight in zip(config.budgets, config.budget_weights):
        logits = q_fit @ ordered_keys[:budget].float().T / scale
        logits = logits + beta_by_budget[budget].float()
        design = torch.softmax(logits, dim=-1, dtype=torch.float32)
        prediction = design @ joint_value[:budget].float()
        output_loss = (prediction - y_fit).square().mean()
        compact_lse = torch.logsumexp(logits, dim=1)
        lse_loss = (compact_lse - full_lse).square().mean()
        budget_total = output_loss + m9_config.lse_weight * lse_loss
        weighted_output = weighted_output + float(weight) * output_loss
        weighted_lse = weighted_lse + float(weight) * lse_loss
        per_budget[budget] = {
            "output_loss": output_loss,
            "lse_loss": lse_loss,
            "total_loss": budget_total,
        }

    total = weighted_output + m9_config.lse_weight * weighted_lse
    return total, weighted_output, weighted_lse, per_budget


def _m9_trace_record(
    cycle: int,
    total: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    per_budget: Mapping[int, Mapping[str, torch.Tensor]],
    config: MultiBudgetConfig,
    relative_improvement: Optional[float],
    function_evaluations: int,
    accepted: bool,
) -> Dict:
    record: Dict = {
        "cycle": int(cycle),
        "total_loss": float(total.detach().item()),
        "weighted_output_loss": float(output.detach().item()),
        "weighted_lse_loss": float(lse.detach().item()),
        "relative_improvement": relative_improvement,
        "lbfgs_function_evaluations": int(function_evaluations),
        "accepted": bool(accepted),
        "selected_as_best": False,
        "converged": False,
        "stop_reason": None,
    }
    for index, budget in enumerate(config.budgets):
        components = per_budget[budget]
        record[f"budget_{index}_tokens"] = int(budget)
        record[f"budget_{index}_output_loss"] = float(
            components["output_loss"].detach().item()
        )
        record[f"budget_{index}_lse_loss"] = float(
            components["lse_loss"].detach().item()
        )
        record[f"budget_{index}_total_loss"] = float(
            components["total_loss"].detach().item()
        )
    return record


def fit_m9_joint_beta_value(
    problem: MultiBudgetProblem,
    ordered_keys: torch.Tensor,
    initial_beta_by_budget: Mapping[int, torch.Tensor],
    config: MultiBudgetConfig,
    m9_config: Optional[M9Config] = None,
    initial_value: Optional[torch.Tensor] = None,
    y_fit: Optional[torch.Tensor] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> M9OptimizationResult:
    """Alternate joint beta updates with an exact shared-prefix Value solve."""

    m9_config = M9Config() if m9_config is None else m9_config
    maximum_budget = config.budgets[-1]
    if ordered_keys.shape[0] != maximum_budget:
        raise ValueError("M9 ordered_keys must have exactly the maximum budget rows")
    missing = sorted(set(config.budgets) - set(initial_beta_by_budget))
    if missing:
        raise ValueError(f"M9 is missing initial beta for budgets {missing}")

    initial_betas: Dict[int, torch.Tensor] = {}
    beta_parameters: Dict[int, torch.nn.Parameter] = {}
    for budget in config.budgets:
        beta = initial_beta_by_budget[budget].detach().float().clone()
        if beta.shape != (budget,):
            raise ValueError(
                f"M9 beta for budget {budget} must have shape ({budget},), "
                f"got {tuple(beta.shape)}"
            )
        if not bool(torch.isfinite(beta).all().item()):
            raise ValueError(f"M9 initial beta for budget {budget} is non-finite")
        initial_betas[budget] = beta.clone()
        beta_parameters[budget] = torch.nn.Parameter(beta)

    if y_fit is None:
        y_fit = teacher_output(
            problem.q_fit,
            problem.full_k,
            problem.full_v,
            problem.attention_bias_fit,
        )
    else:
        y_fit = y_fit.detach().float()
        expected_y_shape = (problem.q_fit.shape[0], problem.full_v.shape[1])
        if y_fit.shape != expected_y_shape:
            raise ValueError(
                f"M9 y_fit must have shape {expected_y_shape}, "
                f"got {tuple(y_fit.shape)}"
            )
        if not bool(torch.isfinite(y_fit).all().item()):
            raise ValueError("M9 y_fit is non-finite")
    full_lse = teacher_lse(
        problem.q_fit,
        problem.full_k,
        problem.attention_bias_fit,
    )

    def detached_betas() -> Dict[int, torch.Tensor]:
        return {
            budget: beta_parameters[budget].detach().clone()
            for budget in config.budgets
        }

    def solve_value() -> torch.Tensor:
        designs = _m9_designs(
            problem.q_fit,
            ordered_keys,
            detached_betas(),
            config,
        )
        return fit_joint_value(designs, y_fit, config).detach()

    if initial_value is None:
        joint_value = solve_value()
    else:
        joint_value = initial_value.detach().float().clone()
        expected_shape = (maximum_budget, problem.full_v.shape[1])
        if joint_value.shape != expected_shape:
            raise ValueError(
                f"M9 initial_value must have shape {expected_shape}, "
                f"got {tuple(joint_value.shape)}"
            )
        if not bool(torch.isfinite(joint_value).all().item()):
            raise ValueError("M9 initial_value is non-finite")

    with torch.no_grad():
        total, output, lse, per_budget = _m9_loss_components(
            problem,
            ordered_keys,
            detached_betas(),
            joint_value,
            y_fit,
            full_lse,
            config,
            m9_config,
        )
    if not bool(torch.isfinite(total).item()):
        raise RuntimeError("M9 initial objective is non-finite")

    records = [
        _m9_trace_record(
            0,
            total,
            output,
            lse,
            per_budget,
            config,
            relative_improvement=None,
            function_evaluations=0,
            accepted=True,
        )
    ]
    best_total = float(total.item())
    previous_total = best_total
    best_cycle = 0
    best_betas = detached_betas()
    best_value = joint_value.clone()
    converged = False
    stop_reason = "outer_iters_zero" if m9_config.outer_iters == 0 else "max_outer_iters"

    if progress is not None:
        progress(
            "M9 cycle 0/"
            f"{m9_config.outer_iters}: total={best_total:.6e}, "
            f"output={float(output.item()):.6e}, lse={float(lse.item()):.6e}"
        )

    for cycle in range(1, m9_config.outer_iters + 1):
        fixed_value = joint_value.detach()
        optimizer = torch.optim.LBFGS(
            list(beta_parameters.values()),
            lr=m9_config.lbfgs_lr,
            max_iter=m9_config.beta_max_iter,
            max_eval=max(2, 2 * m9_config.beta_max_iter),
            history_size=10,
            line_search_fn="strong_wolfe",
        )
        function_evaluations = 0

        def closure() -> torch.Tensor:
            nonlocal function_evaluations
            function_evaluations += 1
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = _m9_loss_components(
                problem,
                ordered_keys,
                beta_parameters,
                fixed_value,
                y_fit,
                full_lse,
                config,
                m9_config,
            )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("M9 beta objective became non-finite")
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
        except (RuntimeError, FloatingPointError) as exc:
            stop_reason = f"optimizer_failure:{type(exc).__name__}"
            break

        if not all(
            bool(torch.isfinite(parameter).all().item())
            for parameter in beta_parameters.values()
        ):
            stop_reason = "non_finite_beta"
            break

        try:
            candidate_value = solve_value()
        except RuntimeError:
            stop_reason = "value_solve_failure"
            break

        with torch.no_grad():
            candidate_total, candidate_output, candidate_lse, candidate_budget = (
                _m9_loss_components(
                    problem,
                    ordered_keys,
                    detached_betas(),
                    candidate_value,
                    y_fit,
                    full_lse,
                    config,
                    m9_config,
                )
            )
        if not bool(torch.isfinite(candidate_total).item()):
            stop_reason = "non_finite_profiled_objective"
            break

        candidate_total_value = float(candidate_total.item())
        relative_improvement = (
            previous_total - candidate_total_value
        ) / max(abs(previous_total), config.epsilon)
        worsening_tolerance = max(1e-10, abs(previous_total) * 1e-7)
        accepted = candidate_total_value <= previous_total + worsening_tolerance
        record = _m9_trace_record(
            cycle,
            candidate_total,
            candidate_output,
            candidate_lse,
            candidate_budget,
            config,
            relative_improvement=relative_improvement,
            function_evaluations=function_evaluations,
            accepted=accepted,
        )
        records.append(record)

        if candidate_total_value < best_total:
            best_total = candidate_total_value
            best_cycle = cycle
            best_betas = detached_betas()
            best_value = candidate_value.clone()

        if progress is not None:
            progress(
                f"M9 cycle {cycle}/{m9_config.outer_iters}: "
                f"total={candidate_total_value:.6e}, "
                f"output={float(candidate_output.item()):.6e}, "
                f"lse={float(candidate_lse.item()):.6e}, "
                f"relative_improvement={relative_improvement:.3e}, "
                f"best={best_total:.6e}"
            )

        if not accepted:
            stop_reason = "profiled_objective_worsened"
            break

        joint_value = candidate_value
        previous_total = candidate_total_value
        if 0.0 <= relative_improvement < m9_config.relative_tolerance:
            converged = True
            stop_reason = "relative_tolerance"
            break

    records[best_cycle]["selected_as_best"] = True
    records[-1]["converged"] = converged
    records[-1]["stop_reason"] = stop_reason
    if progress is not None:
        progress(
            f"M9 finished: best_cycle={best_cycle}, best_total={best_total:.6e}, "
            f"stop_reason={stop_reason}"
        )
    return M9OptimizationResult(
        initial_beta_by_budget=initial_betas,
        beta_by_budget=best_betas,
        joint_value=best_value,
        records=records,
        converged=converged,
        stop_reason=stop_reason,
    )


def solve_shared_beta(
    omp: OMPCompaction,
    problem: MultiBudgetProblem,
    ordered_indices: Sequence[int],
    config: MultiBudgetConfig,
) -> Tuple[torch.Tensor, Dict]:
    """Fit one non-negative beta-weight vector against every Key prefix."""

    q_fit = problem.q_fit.float()
    logits = q_fit @ problem.full_k.float().T / math.sqrt(problem.full_k.shape[1])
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
    maximum_design = exp_full.index_select(1, index_tensor)
    maximum_budget = config.budgets[-1]
    stacked_design = torch.cat(
        [
            math.sqrt(weight)
            * pad_design(maximum_design[:, :budget], maximum_budget)
            for budget, weight in zip(config.budgets, config.budget_weights)
        ],
        dim=0,
    )
    stacked_target = torch.cat(
        [math.sqrt(weight) * target for weight in config.budget_weights], dim=0
    )
    weights = omp._nnls_pg(
        stacked_design,
        stacked_target,
        omp.nnls_iters,
        omp.nnls_lower_bound,
        omp.nnls_upper_bound,
    ).float()
    weights = weights.clamp_min(1e-12)
    beta = torch.log(weights)
    residual = stacked_design @ weights - stacked_target
    diagnostics = {
        "shared_beta_residual_frobenius_squared": float(
            residual.double().square().sum().item()
        ),
        "shared_beta_min_weight": float(weights.min().item()),
        "shared_beta_max_weight": float(weights.max().item()),
        "shared_beta_finite": bool(torch.isfinite(beta).all().item()),
        "shared_beta_nnls_iters": int(omp.nnls_iters),
        "shared_beta_nnls_lower_bound": omp.nnls_lower_bound,
        "shared_beta_nnls_upper_bound": omp.nnls_upper_bound,
    }
    return beta, diagnostics


def _fit_record(
    problem: MultiBudgetProblem,
    cache: MultiBudgetCache,
    y_fit: torch.Tensor,
    epsilon: float,
    oracle_losses: Mapping[int, float],
    regret_scales: Mapping[int, float],
    normalized_sum_weights: Mapping[int, float],
    minimax_dual_weights: Mapping[int, float],
) -> Dict:
    design = compact_design(problem.q_fit, cache.keys, cache.beta)
    prediction = design @ cache.values
    residual = prediction.double() - y_fit.double()
    loss = float(residual.square().sum().item())
    value_regret_method = cache.method_id in {
        "M3K",
        "M7K",
        "M7K-NS",
        "M7K-MM",
    }
    oracle_loss = (
        float(oracle_losses[cache.budget_tokens]) if value_regret_method else None
    )
    regret_scale = (
        float(regret_scales[cache.budget_tokens]) if value_regret_method else None
    )
    excess = max(0.0, loss - oracle_loss) if oracle_loss is not None else None
    return {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "method_id": cache.method_id,
        "method": METHOD_NAMES[cache.method_id],
        "budget_index": cache.budget_index,
        "budget_ratio": cache.budget_ratio,
        "budget_tokens": cache.budget_tokens,
        "fit_frobenius_squared": loss,
        "fit_relative_frobenius_squared": relative_frobenius_squared(
            prediction, y_fit, epsilon
        ),
        "oracle_fit_frobenius_squared": oracle_loss,
        "regret_scale": regret_scale,
        "normalized_sum_weight": (
            float(normalized_sum_weights[cache.budget_tokens])
            if value_regret_method
            else None
        ),
        "fit_excess_frobenius_squared": excess,
        "normalized_excess_regret": (
            excess / regret_scale if excess is not None else None
        ),
        "minimax_dual_weight": (
            float(minimax_dual_weights[cache.budget_tokens])
            if cache.method_id == "M7K-MM"
            else None
        ),
        "minimax_certified": cache.minimax_certified,
        "beta_source": cache.beta_source,
        "value_source": cache.value_source,
    }


def _test_records(
    problem: MultiBudgetProblem,
    cache: MultiBudgetCache,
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
                    "budget_index": cache.budget_index,
                    "budget_ratio": cache.budget_ratio,
                    "budget_tokens": cache.budget_tokens,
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
                    "minimax_certified": cache.minimax_certified,
                }
            )
    return records


def _value_factor_metrics(
    independent_value: torch.Tensor,
    shared_value: torch.Tensor,
    independent_prediction: torch.Tensor,
    shared_prediction: torch.Tensor,
    target: torch.Tensor,
    budget_tokens: int,
    epsilon: float,
    delta_output: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Return the exact scalar M3K--M7K quadratic/cross decomposition."""

    independent64 = independent_prediction.double()
    shared64 = shared_prediction.double()
    target64 = target.double()
    delta_value64 = shared_value.double() - independent_value.double()
    delta_output64 = (
        shared64 - independent64
        if delta_output is None
        else delta_output.double()
    )
    independent_residual64 = independent64 - target64
    shared_residual64 = shared64 - target64

    disagreement = float(delta_value64.square().sum().item())
    independent_value_sq = float(independent_value.double().square().sum().item())
    quadratic = float(delta_output64.square().sum().item())
    cross = float(
        (2.0 * (independent_residual64 * delta_output64).sum()).item()
    )
    independent_loss = float(independent_residual64.square().sum().item())
    shared_loss = float(shared_residual64.square().sum().item())
    tax = shared_loss - independent_loss
    closure_error = tax - quadratic - cross
    target_sse = float(target64.square().sum().item())
    closure_scale = max(
        target_sse, abs(tax), quadratic, abs(cross), float(epsilon)
    )
    sensitivity = 0.0 if disagreement == 0.0 else quadratic / disagreement
    dg_product = disagreement * sensitivity
    num_queries = int(target.shape[0])
    return {
        "value_disagreement_frobenius_squared": disagreement,
        "value_disagreement_per_token": disagreement / int(budget_tokens),
        "value_disagreement_relative_independent_value": disagreement
        / (independent_value_sq + float(epsilon)),
        "independent_value_frobenius_squared": independent_value_sq,
        "functional_sensitivity": sensitivity,
        "functional_sensitivity_per_query": sensitivity / max(num_queries, 1),
        "quadratic_output_sse": quadratic,
        "cross_output_sse": cross,
        "tax_output_sse": tax,
        "independent_output_sse": independent_loss,
        "shared_output_sse": shared_loss,
        "target_output_sse": target_sse,
        "tax_relative_target": tax / (target_sse + float(epsilon)),
        "quadratic_relative_target": quadratic / (target_sse + float(epsilon)),
        "cross_relative_target": cross / (target_sse + float(epsilon)),
        "decomposition_closure_error_sse": closure_error,
        "decomposition_closure_error_relative": abs(closure_error)
        / closure_scale,
        "dg_product_sse": dg_product,
        "dg_closure_error_sse": quadratic - dg_product,
        "cross_to_quadratic_ratio": abs(cross)
        / (quadratic + float(epsilon)),
        "num_queries": num_queries,
        "all_metrics_finite": all(
            math.isfinite(value)
            for value in (
                disagreement,
                independent_value_sq,
                sensitivity,
                quadratic,
                cross,
                tax,
                independent_loss,
                shared_loss,
                target_sse,
                closure_error,
            )
        ),
    }


def _validate_value_factor_pair(
    independent: MultiBudgetCache,
    shared: MultiBudgetCache,
) -> None:
    if independent.method_id != "M3K" or shared.method_id != "M7K":
        raise ValueError("Value-factor audit requires an M3K/M7K cache pair")
    if independent.budget_tokens != shared.budget_tokens:
        raise ValueError("Value-factor audit cache budgets do not match")
    if independent.indices != shared.indices or not torch.equal(
        independent.keys, shared.keys
    ):
        raise ValueError("Value-factor audit requires identical M3K/M7K Keys")
    if not torch.equal(independent.beta, shared.beta):
        raise ValueError("Value-factor audit requires identical M3K/M7K beta")


def _value_factor_fit_records(
    problem: MultiBudgetProblem,
    caches: Mapping[Tuple[str, int], MultiBudgetCache],
    designs: Mapping[int, torch.Tensor],
    y_fit: torch.Tensor,
    config: MultiBudgetConfig,
) -> List[Dict]:
    records: List[Dict] = []
    for budget_index, (budget, ratio) in enumerate(
        zip(config.budgets, config.budget_ratios)
    ):
        independent = caches[("M3K", budget)]
        shared = caches[("M7K", budget)]
        _validate_value_factor_pair(independent, shared)
        design = designs[budget]
        independent_prediction = design @ independent.values
        shared_prediction = design @ shared.values
        delta_output = design @ (shared.values - independent.values)
        metrics = _value_factor_metrics(
            independent.values,
            shared.values,
            independent_prediction,
            shared_prediction,
            y_fit,
            budget,
            config.epsilon,
            delta_output,
        )
        records.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "split": "q_fit",
                "budget_index": budget_index,
                "budget_ratio": ratio,
                "budget_tokens": budget,
                "joint_budget_weight": float(config.budget_weights[budget_index]),
                "joint_objective": "weighted_raw_sse_sum",
                "independent_method_id": "M3K",
                "shared_method_id": "M7K",
                "routing_source": "per_budget_omp_beta_fixed",
                "value_solver": "production_fp32_lstsq",
                "delta_output_source": "compact_design_times_fp32_value_delta",
                **metrics,
            }
        )
    return records


def _value_factor_test_records(
    problem: MultiBudgetProblem,
    caches: Mapping[Tuple[str, int], MultiBudgetCache],
    config: MultiBudgetConfig,
) -> List[Dict]:
    records: List[Dict] = []
    for budget_index, (budget, ratio) in enumerate(
        zip(config.budgets, config.budget_ratios)
    ):
        independent = caches[("M3K", budget)]
        shared = caches[("M7K", budget)]
        _validate_value_factor_pair(independent, shared)
        for group in problem.test_query_groups:
            for local_head, query_head_id in enumerate(group.query_head_indices):
                queries = group.queries[local_head]
                target = teacher_output(queries, problem.full_k, problem.full_v)
                design = compact_design(queries, independent.keys, independent.beta)
                independent_prediction = design @ independent.values
                shared_prediction = design @ shared.values
                delta_output = design @ (shared.values - independent.values)
                records.append(
                    {
                        "sample_id": problem.sample_id,
                        "question_id": group.question_id,
                        "layer_id": problem.layer_id,
                        "kv_head_id": problem.kv_head_id,
                        "query_head_id": int(query_head_id),
                        "split": "q_test",
                        "budget_index": budget_index,
                        "budget_ratio": ratio,
                        "budget_tokens": budget,
                        "joint_budget_weight": float(
                            config.budget_weights[budget_index]
                        ),
                        "joint_objective": "weighted_raw_sse_sum_qfit_only",
                        "independent_method_id": "M3K",
                        "shared_method_id": "M7K",
                        "routing_source": "per_budget_omp_beta_fixed",
                        "value_solver": "production_fp32_lstsq_frozen_after_qfit",
                        "delta_output_source": (
                            "compact_design_times_fp32_value_delta"
                        ),
                        "heldout_after_qfit_frozen": True,
                        **_value_factor_metrics(
                            independent.values,
                            shared.values,
                            independent_prediction,
                            shared_prediction,
                            target,
                            budget,
                            config.epsilon,
                            delta_output,
                        ),
                    }
                )
    return records


def run_multi_budget_experiment(
    problem: MultiBudgetProblem,
    omp: OMPCompaction,
    config: MultiBudgetConfig,
    method_ids: Optional[Sequence[str]] = None,
    progress: Optional[Callable[[str], None]] = None,
    m9_config: Optional[M9Config] = None,
    value_minimax_config: Optional[ValueMinimaxConfig] = None,
    value_factor_audit: bool = False,
    pairwise_value_tax_audit: bool = False,
    pairwise_normalized_value_tax_audit: bool = False,
    pairwise_value_tax_rank_rtol: float = DEFAULT_RANK_RTOL,
) -> MultiBudgetResult:
    """Fit multi-budget methods without allowing held-out queries into fitting."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    requested = _normalize_method_ids(method_ids)
    requested_set = set(requested)
    if value_factor_audit and not {"M3K", "M7K"}.issubset(requested_set):
        raise ValueError("Value-factor audit requires methods M3K and M7K")
    if value_factor_audit and len(
        {round(float(weight), 15) for weight in config.budget_weights}
    ) != 1:
        raise ValueError("Value-factor audit requires equal budget weights")
    if pairwise_value_tax_audit and not {"M3K", "M7K"}.issubset(requested_set):
        raise ValueError("pairwise Value-tax audit requires methods M3K and M7K")
    if pairwise_value_tax_audit and len(
        {round(float(weight), 15) for weight in config.budget_weights}
    ) != 1:
        raise ValueError("pairwise Value-tax audit requires equal budget weights")
    if pairwise_normalized_value_tax_audit and not {
        "M3K",
        "M7K-NS",
    }.issubset(requested_set):
        raise ValueError(
            "pairwise normalized Value-tax audit requires methods "
            "M3K and M7K-NS"
        )
    if pairwise_normalized_value_tax_audit and len(
        {round(float(weight), 15) for weight in config.budget_weights}
    ) != 1:
        raise ValueError(
            "pairwise normalized Value-tax audit requires equal budget weights"
        )
    if (
        (pairwise_value_tax_audit or pairwise_normalized_value_tax_audit)
        and (
            not math.isfinite(float(pairwise_value_tax_rank_rtol))
            or float(pairwise_value_tax_rank_rtol) <= 0.0
        )
    ):
        raise ValueError(
            "pairwise Value-tax rank_rtol must be finite and positive"
        )
    if config.budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    if problem.q_fit.shape[0] < config.budgets[-1]:
        raise ValueError(
            f"q_fit has {problem.q_fit.shape[0]} rows but maximum budget is "
            f"{config.budgets[-1]}"
        )
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("multi-budget checkpoints require OMP key dropping disabled")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    report(f"selecting OMP checkpoints for budgets={list(config.budgets)}")
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(config.budgets),
        problem.attention_bias_fit,
    )
    maximum_budget = config.budgets[-1]
    maximum_checkpoint = checkpoints[maximum_budget]
    ordered_indices = list(maximum_checkpoint["indices"])
    ordered_keys = maximum_checkpoint["keys"].float()
    for budget in config.budgets:
        if list(checkpoints[budget]["indices"]) != ordered_indices[:budget]:
            raise RuntimeError(f"OMP checkpoint at budget {budget} is not an exact prefix")
    report("OMP checkpoints ready")

    per_budget_beta = {
        budget: checkpoints[budget]["beta"].float() for budget in config.budgets
    }
    per_budget_design = {
        budget: compact_design(
            problem.q_fit,
            ordered_keys[:budget],
            per_budget_beta[budget],
        )
        for budget in config.budgets
    }

    needs_value_oracles = bool(
        requested_set.intersection({"M3K", "M7K", "M7K-NS", "M7K-MM"})
    )
    per_budget_values: Dict[int, torch.Tensor] = {}
    value_oracle_losses: Dict[int, float] = {}
    value_regret_scales: Dict[int, float] = {}
    normalized_sum_weights: Dict[int, float] = {}
    if needs_value_oracles:
        report("fitting M3K per-budget Value oracles")
        (
            per_budget_values,
            value_oracle_losses,
            value_regret_scales,
            normalized_sum_weights,
        ) = fit_value_oracles(per_budget_design, y_fit, config)
        report("M3K per-budget Value oracles ready")

    shared_beta = None
    shared_beta_diagnostics: Dict = {}
    shared_beta_design: Dict[int, torch.Tensor] = {}
    if "M6K" in requested_set:
        report("fitting M6K shared beta")
        shared_beta, shared_beta_diagnostics = solve_shared_beta(
            omp, problem, ordered_indices, config
        )
        shared_beta_design = {
            budget: compact_design(
                problem.q_fit,
                ordered_keys[:budget],
                shared_beta[:budget],
            )
            for budget in config.budgets
        }
        report("M6K shared beta ready")

    m7_joint_value = None
    if "M7K" in requested_set:
        report("fitting M7K joint Value")
        m7_joint_value = fit_joint_value(per_budget_design, y_fit, config)
        report("M7K joint Value ready")

    m7_normalized_sum_value = None
    if "M7K-NS" in requested_set:
        report("fitting M7K-NS normalized-sum joint Value")
        m7_normalized_sum_value = fit_joint_value_with_weights(
            per_budget_design,
            y_fit,
            config.budgets,
            tuple(normalized_sum_weights[budget] for budget in config.budgets),
            config.ridge,
        )
        report("M7K-NS normalized-sum joint Value ready")

    value_minimax_result = None
    if "M7K-MM" in requested_set:
        report("fitting M7K-MM normalized-minimax joint Value")
        value_minimax_result = fit_normalized_minimax_value(
            per_budget_design,
            y_fit,
            config,
            value_oracle_losses,
            value_regret_scales,
            value_minimax_config,
        )
        report(
            "M7K-MM normalized-minimax joint Value ready: "
            f"certified={value_minimax_result.certified}, "
            f"relative_gap={value_minimax_result.relative_gap:.6e}"
        )

    m6_joint_value = None
    if "M6K" in requested_set:
        report("fitting M6K joint Value")
        m6_joint_value = fit_joint_value(shared_beta_design, y_fit, config)
        report("M6K joint Value ready")

    m9_result = None
    if "M9" in requested_set:
        report("fitting M9 joint beta-Value")
        m9_result = fit_m9_joint_beta_value(
            problem,
            ordered_keys,
            per_budget_beta,
            config,
            m9_config=m9_config,
            initial_value=m7_joint_value,
            y_fit=y_fit,
            progress=report,
        )
        report("M9 joint beta-Value ready")

    caches: Dict[Tuple[str, int], MultiBudgetCache] = {}
    for budget_index, (budget, ratio) in enumerate(
        zip(config.budgets, config.budget_ratios)
    ):
        indices = ordered_indices[:budget]
        keys = ordered_keys[:budget].clone()
        if "M3K" in requested_set:
            caches[("M3K", budget)] = MultiBudgetCache(
                "M3K",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                per_budget_beta[budget].clone(),
                per_budget_values[budget].clone(),
                "trajectory_budget_checkpoint",
                "per_budget_lsq",
            )
        if "M6K" in requested_set:
            caches[("M6K", budget)] = MultiBudgetCache(
                "M6K",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                shared_beta[:budget].clone(),
                m6_joint_value[:budget].clone(),
                "shared_beta_prefix",
                "joint_value_shared_beta_prefix",
            )
        if "M7K" in requested_set:
            caches[("M7K", budget)] = MultiBudgetCache(
                "M7K",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                per_budget_beta[budget].clone(),
                m7_joint_value[:budget].clone(),
                "trajectory_budget_checkpoint",
                "joint_value_per_budget_beta_prefix",
            )
        if "M7K-NS" in requested_set:
            caches[("M7K-NS", budget)] = MultiBudgetCache(
                "M7K-NS",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                per_budget_beta[budget].clone(),
                m7_normalized_sum_value[:budget].clone(),
                "trajectory_budget_checkpoint",
                "normalized_sum_joint_value_per_budget_beta_prefix",
            )
        if "M7K-MM" in requested_set:
            caches[("M7K-MM", budget)] = MultiBudgetCache(
                "M7K-MM",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                per_budget_beta[budget].clone(),
                value_minimax_result.joint_value[:budget].clone(),
                "trajectory_budget_checkpoint",
                "normalized_minimax_joint_value_per_budget_beta_prefix",
                value_minimax_result.certified,
            )
        if "M9" in requested_set:
            caches[("M9", budget)] = MultiBudgetCache(
                "M9",
                budget_index,
                ratio,
                budget,
                indices,
                keys.clone(),
                m9_result.beta_by_budget[budget].clone(),
                m9_result.joint_value[:budget].clone(),
                "joint_optimized_per_budget_beta",
                "joint_value_joint_optimized_beta_prefix",
            )
    value_factor_fit_records = (
        _value_factor_fit_records(
            problem,
            caches,
            per_budget_design,
            y_fit,
            config,
        )
        if value_factor_audit
        else []
    )
    pairwise_value_tax_records: List[Dict] = []
    pairwise_value_tax_diagnostics: Dict[str, object] = {
        "pairwise_value_tax_audit": False,
        "pairwise_value_tax_qfit_only": True,
        "pairwise_value_tax_pair_count": 0,
    }
    pairwise_normalized_value_tax_records: List[Dict] = []
    pairwise_normalized_value_tax_diagnostics: Dict[str, object] = {
        "pairwise_normalized_value_tax_audit": False,
        "pairwise_normalized_value_tax_qfit_only": True,
        "pairwise_normalized_value_tax_pair_count": 0,
    }
    pairwise_factors: Optional[
        Mapping[int, _FP64ReducedValueFactor]
    ] = None
    if pairwise_value_tax_audit or pairwise_normalized_value_tax_audit:
        pairwise_factors = _fp64_reduce_pairwise_designs(
            per_budget_design,
            y_fit,
            config.budgets,
            config.epsilon,
            pairwise_value_tax_rank_rtol,
        )
    if pairwise_value_tax_audit:
        report("fitting pairwise FP64 shared-Value tax oracles")
        (
            pairwise_value_tax_records,
            pairwise_value_tax_diagnostics,
        ) = _pairwise_value_tax_records(
            problem,
            per_budget_design,
            y_fit,
            config,
            value_oracle_losses,
            pairwise_value_tax_rank_rtol,
            pairwise_factors,
        )
        report(
            "pairwise FP64 shared-Value tax oracles ready: "
            f"pairs={len(pairwise_value_tax_records)}"
        )
    if pairwise_normalized_value_tax_audit:
        report("fitting pairwise normalized FP64 shared-Value tax oracles")
        (
            pairwise_normalized_value_tax_records,
            pairwise_normalized_value_tax_diagnostics,
        ) = _pairwise_normalized_value_tax_records(
            problem,
            per_budget_design,
            y_fit,
            config,
            value_oracle_losses,
            normalized_sum_weights,
            m7_normalized_sum_value,
            pairwise_value_tax_rank_rtol,
            pairwise_factors,
        )
        report(
            "pairwise normalized FP64 shared-Value tax oracles ready: "
            f"pairs={len(pairwise_normalized_value_tax_records)}"
        )
    report("evaluating fit and held-out records")
    fit_records = [
        _fit_record(
            problem,
            cache,
            y_fit,
            config.epsilon,
            value_oracle_losses,
            value_regret_scales,
            normalized_sum_weights,
            (
                value_minimax_result.dual_weights
                if value_minimax_result is not None
                else {}
            ),
        )
        for cache in caches.values()
    ]
    test_records = [
        row
        for cache in caches.values()
        for row in _test_records(problem, cache, config.epsilon)
    ]
    value_factor_test_records = (
        _value_factor_test_records(problem, caches, config)
        if value_factor_audit
        else []
    )
    diagnostics = {
        **shared_beta_diagnostics,
        **pairwise_value_tax_diagnostics,
        **pairwise_normalized_value_tax_diagnostics,
        "trajectory_prefix_is_exact_all": True,
        "budget_count": len(config.budgets),
        "budget_tokens": list(config.budgets),
        "budget_ratios": list(config.budget_ratios),
        "budget_weights": list(config.budget_weights),
        "cache_count": len(caches),
        "expected_cache_count": len(requested) * len(config.budgets),
        "value_ridge": config.ridge,
        "beta_nnls_iters": int(omp.nnls_iters),
        "beta_nnls_lower_bound": omp.nnls_lower_bound,
        "beta_nnls_upper_bound": omp.nnls_upper_bound,
        "value_factor_audit": bool(value_factor_audit),
        "value_factor_equal_budget_weights": len(
            {round(float(weight), 15) for weight in config.budget_weights}
        )
        == 1,
        "value_factor_fit_record_count": len(value_factor_fit_records),
        "value_factor_test_record_count": len(value_factor_test_records),
        "value_factor_max_closure_error_relative": max(
            (
                float(row["decomposition_closure_error_relative"])
                for row in (
                    *value_factor_fit_records,
                    *value_factor_test_records,
                )
            ),
            default=0.0,
        ),
        "value_factor_scalar_records_only": all(
            not isinstance(value, torch.Tensor)
            for row in (*value_factor_fit_records, *value_factor_test_records)
            for value in row.values()
        ),
    }
    if needs_value_oracles:
        diagnostics.update(
            {
                "value_oracle_available": True,
                "normalized_sum_weight_sum": float(
                    sum(normalized_sum_weights.values())
                ),
                "value_regret_scale_min": float(min(value_regret_scales.values())),
                "value_regret_scale_max": float(max(value_regret_scales.values())),
            }
        )
    if m7_joint_value is not None:
        diagnostics["m7k_value_prefix_exact_all"] = all(
            torch.equal(
                caches[("M7K", budget)].values,
                m7_joint_value[:budget],
            )
            for budget in config.budgets
        )
    if m6_joint_value is not None:
        diagnostics["m6k_value_prefix_exact_all"] = all(
            torch.equal(
                caches[("M6K", budget)].values,
                m6_joint_value[:budget],
            )
            for budget in config.budgets
        )
    if m9_result is not None:
        diagnostics.update(
            {
                "m9_value_prefix_exact_all": all(
                    torch.equal(
                        caches[("M9", budget)].values,
                        m9_result.joint_value[:budget],
                    )
                    for budget in config.budgets
                ),
                "m9_converged": m9_result.converged,
                "m9_stop_reason": m9_result.stop_reason,
                "m9_cycles_completed": len(m9_result.records) - 1,
                "m9_initial_total_loss": m9_result.records[0]["total_loss"],
                "m9_best_total_loss": min(
                    record["total_loss"]
                    for record in m9_result.records
                    if record["accepted"]
                ),
                "m9_optimization_records": m9_result.records,
            }
        )
    if value_minimax_result is not None:
        diagnostics.update(
            {
                "value_minimax_certified": value_minimax_result.certified,
                "value_minimax_iterations": value_minimax_result.iterations,
                "value_minimax_primal": value_minimax_result.primal,
                "value_minimax_dual": value_minimax_result.dual,
                "value_minimax_gap": value_minimax_result.gap,
                "value_minimax_relative_gap": value_minimax_result.relative_gap,
                "value_minimax_stop_reason": value_minimax_result.stop_reason,
            }
        )
    checkpoint_records = {
        int(budget): {
            "indices": list(checkpoints[budget]["indices"]),
            "beta": checkpoints[budget]["beta"].float(),
        }
        for budget in config.budgets
    }
    report(f"fit complete: {len(caches)} method-budget caches")
    return MultiBudgetResult(
        caches=caches,
        fit_records=fit_records,
        test_records=test_records,
        value_factor_fit_records=value_factor_fit_records,
        value_factor_test_records=value_factor_test_records,
        pairwise_value_tax_records=pairwise_value_tax_records,
        pairwise_normalized_value_tax_records=(
            pairwise_normalized_value_tax_records
        ),
        diagnostics=diagnostics,
        omp_checkpoints=checkpoint_records,
        shared_beta=shared_beta,
        m9_initial_beta_by_budget=(
            m9_result.initial_beta_by_budget if m9_result is not None else None
        ),
        m9_beta_by_budget=(
            m9_result.beta_by_budget if m9_result is not None else None
        ),
        m9_joint_value=(m9_result.joint_value if m9_result is not None else None),
        m9_optimization_records=(m9_result.records if m9_result is not None else []),
        m9_converged=(m9_result.converged if m9_result is not None else None),
        m9_stop_reason=(m9_result.stop_reason if m9_result is not None else None),
        value_oracle_losses=value_oracle_losses,
        value_regret_scales=value_regret_scales,
        normalized_sum_weights=normalized_sum_weights,
        value_minimax_dual_weights=(
            value_minimax_result.dual_weights
            if value_minimax_result is not None
            else {}
        ),
        value_minimax_certified=(
            value_minimax_result.certified
            if value_minimax_result is not None
            else None
        ),
        value_minimax_diagnostics=(
            {
                "iterations": value_minimax_result.iterations,
                "primal": value_minimax_result.primal,
                "dual": value_minimax_result.dual,
                "gap": value_minimax_result.gap,
                "relative_gap": value_minimax_result.relative_gap,
                "stop_reason": value_minimax_result.stop_reason,
            }
            if value_minimax_result is not None
            else {}
        ),
    )


__all__ = [
    "DEFAULT_METHOD_IDS",
    "M9Config",
    "M9OptimizationResult",
    "ValueMinimaxConfig",
    "ValueMinimaxResult",
    "METHOD_NAMES",
    "MultiBudgetCache",
    "MultiBudgetConfig",
    "MultiBudgetProblem",
    "MultiBudgetResult",
    "TestQueryGroup",
    "compute_budgets",
    "fit_m9_joint_beta_value",
    "fit_joint_value",
    "fit_joint_value_with_weights",
    "fit_normalized_minimax_value",
    "fit_value_oracles",
    "run_multi_budget_experiment",
    "solve_shared_beta",
    "teacher_lse",
]
