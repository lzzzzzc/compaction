"""Multi-budget minimax audit for shared Attention-Matching beta weights.

The audit deliberately stops before Value fitting.  OMP supplies one fixed
maximum-budget Key order; every reported beta/mass solution is then refit with
the same converged convex solver on prefixes of that order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from compaction.algorithms.omp import OMPCompaction


DEFAULT_WEIGHT_MULTIPLIERS = (
    1.0 / 16.0,
    1.0 / 8.0,
    1.0 / 4.0,
    1.0 / 2.0,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
)


@dataclass
class BetaMinimaxProblem:
    """One detached per-article/per-layer/per-KV-head beta fitting problem."""

    sample_id: str
    layer_id: int
    kv_head_id: int
    full_k: torch.Tensor
    q_fit: torch.Tensor
    attention_bias_fit: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        self.sample_id = str(self.sample_id)
        self.layer_id = int(self.layer_id)
        self.kv_head_id = int(self.kv_head_id)
        self.full_k = _finite_fp32(self.full_k, "full_k")
        self.q_fit = _finite_fp32(self.q_fit, "q_fit")
        if self.full_k.ndim != 2 or self.q_fit.ndim != 2:
            raise ValueError("full_k and q_fit must both be rank-2")
        if self.full_k.shape[1] != self.q_fit.shape[1]:
            raise ValueError("full_k and q_fit must share their head dimension")
        if self.attention_bias_fit is not None:
            self.attention_bias_fit = _finite_fp32(
                self.attention_bias_fit, "attention_bias_fit"
            )


@dataclass(frozen=True)
class BetaMinimaxConfig:
    """Numerical policy shared by every final beta/mass solve."""

    run_weighted_sweep: bool = False
    compute_support_gap: bool = False
    weight_multipliers: Tuple[float, ...] = DEFAULT_WEIGHT_MULTIPLIERS
    regret_epsilon: float = 1e-12
    solver_tolerance: float = 1e-8
    feasibility_tolerance: float = 1e-7
    solver_max_iters: int = 500
    inactive_relative_tolerance: float = 1e-8
    pareto_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        multipliers = tuple(float(value) for value in self.weight_multipliers)
        object.__setattr__(self, "weight_multipliers", multipliers)
        if not multipliers or any(value <= 0 for value in multipliers):
            raise ValueError("weight_multipliers must contain positive values")
        for name in (
            "regret_epsilon",
            "solver_tolerance",
            "feasibility_tolerance",
            "inactive_relative_tolerance",
            "pareto_tolerance",
        ):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.solver_max_iters <= 0:
            raise ValueError("solver_max_iters must be positive")


@dataclass
class ConvexSolution:
    """One solver result in the original, unnormalised mass-loss units."""

    weights: np.ndarray
    loss: float
    diagnostics: Dict
    t_solver: Optional[float] = None
    t_recomputed: Optional[float] = None


@dataclass
class SharedSolution:
    method_id: str
    point_id: str
    solution: ConvexSolution
    lambda_vector: Optional[Tuple[float, ...]] = None


@dataclass
class BetaMinimaxResult:
    budgets: Tuple[int, ...]
    ordered_indices: List[int]
    regret_records: List[Dict] = field(default_factory=list)
    transition_records: List[Dict] = field(default_factory=list)
    support_gap_records: List[Dict] = field(default_factory=list)
    pareto_records: List[Dict] = field(default_factory=list)
    diagnostics: Dict = field(default_factory=dict)
    artifacts: Dict = field(default_factory=dict)


def _finite_fp32(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    result = tensor.detach().to(dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(result).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")
    return result


def _require_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise RuntimeError(
            "beta minimax requires cvxpy==1.9.2 and clarabel==0.11.1"
        ) from exc
    if "CLARABEL" not in cp.installed_solvers():
        raise RuntimeError("CVXPY is installed but the CLARABEL solver is unavailable")
    return cp


def compute_budgets(token_count: int, budget_ratios: Sequence[float]) -> Tuple[int, ...]:
    """Convert ratios with round(), rejecting collisions instead of adjusting them."""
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
            f"token_count={token_count}, ratios={list(ratios)}, budgets={list(budgets)}"
        )
    return budgets


def coordinate_weight_vectors(
    budgets: Sequence[int], multipliers: Sequence[float]
) -> Tuple[Tuple[float, ...], ...]:
    """Return mean-one coordinate sweeps, deduplicated up to global scaling."""
    count = len(tuple(budgets))
    if count < 2:
        raise ValueError("at least two budgets are required")
    values = tuple(float(value) for value in multipliers)
    if not values or any(value <= 0 for value in values):
        raise ValueError("multipliers must contain positive values")

    candidates = [np.ones(count, dtype=np.float64)]
    for index in range(count):
        for multiplier in values:
            vector = np.ones(count, dtype=np.float64)
            vector[index] = multiplier
            candidates.append(vector)

    result: List[Tuple[float, ...]] = []
    seen = set()
    for vector in candidates:
        vector = vector / float(vector.mean())
        key = tuple(np.round(vector, decimals=12).tolist())
        if key in seen:
            continue
        seen.add(key)
        result.append(tuple(float(value) for value in vector))
    return tuple(result)


def regret_scales(
    oracle_losses: Mapping[int, float],
    target_norm_squared: float,
    epsilon: float,
) -> Dict[int, float]:
    """Return s_b=max(L_b*, epsilon*||z||^2) in raw loss units."""
    if target_norm_squared < 0 or epsilon <= 0:
        raise ValueError("target_norm_squared must be non-negative and epsilon positive")
    result = {}
    for budget, loss in oracle_losses.items():
        loss = float(loss)
        if loss < 0:
            raise ValueError("oracle losses must be non-negative")
        result[int(budget)] = max(loss, epsilon * float(target_norm_squared))
    return result


def partition_system(
    full_k: torch.Tensor,
    queries: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the stabilized full-cache exponential mass system."""
    if full_k.ndim != 2 or queries.ndim != 2:
        raise ValueError("full_k and queries must be rank-2")
    if full_k.shape[1] != queries.shape[1]:
        raise ValueError("full_k and queries must share their head dimension")
    scores = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        try:
            scores = scores + torch.broadcast_to(attention_bias.float(), scores.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"attention_bias must be broadcastable to {tuple(scores.shape)}"
            ) from exc
    exp_scores = torch.exp(scores - scores.max(dim=1, keepdim=True).values)
    return exp_scores, exp_scores.sum(dim=1)


def _as_float64_matrix(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite rank-2 array")
    return np.ascontiguousarray(array)


def _as_float64_vector(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(array)


def _loss(design: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    residual = design @ weights - target
    return float(np.dot(residual, residual))


def _solver_stats(problem) -> Dict:
    stats = problem.solver_stats
    return {
        "solver_status": str(problem.status),
        "solver_name": str(getattr(stats, "solver_name", "CLARABEL")),
        "solver_num_iters": getattr(stats, "num_iters", None),
        "solver_solve_time": getattr(stats, "solve_time", None),
        "solver_setup_time": getattr(stats, "setup_time", None),
        "solver_objective": float(problem.value),
    }


def _solve(
    problem,
    config: BetaMinimaxConfig,
    *,
    tolerance: Optional[float] = None,
    warm_start: bool = False,
) -> Dict:
    cp = _require_cvxpy()
    tolerance = (
        float(config.solver_tolerance) if tolerance is None else float(tolerance)
    )
    problem.solve(
        solver=cp.CLARABEL,
        verbose=False,
        warm_start=warm_start,
        max_iter=int(config.solver_max_iters),
        tol_gap_abs=tolerance,
        tol_gap_rel=tolerance,
        tol_feas=tolerance,
    )
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(
            f"CLARABEL did not return OPTIMAL: status={problem.status}"
        )
    return _solver_stats(problem)


def _clean_weights(value, config: BetaMinimaxConfig) -> np.ndarray:
    weights = _as_float64_vector(value, "solver weights")
    minimum = float(weights.min(initial=0.0))
    if minimum < -config.feasibility_tolerance:
        raise RuntimeError(
            "solver violated non-negativity: "
            f"minimum={minimum:.6e}, tolerance={config.feasibility_tolerance:.6e}"
        )
    weights[weights < 0] = 0.0
    return weights


def solve_nonnegative_lsq(
    design,
    target,
    config: BetaMinimaxConfig,
) -> ConvexSolution:
    """Solve one exact fixed-support NNLS with the audit's common backend."""
    cp = _require_cvxpy()
    design = _as_float64_matrix(design, "design")
    target = _as_float64_vector(target, "target")
    if design.shape[0] != target.shape[0] or design.shape[1] == 0:
        raise ValueError("design must be (n, m>0) and target must be (n,)")
    weights_var = cp.Variable(design.shape[1], nonneg=True)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(design @ weights_var - target))
    )
    diagnostics = _solve(problem, config)
    weights = _clean_weights(weights_var.value, config)
    loss = _loss(design, target, weights)
    diagnostics["recomputed_loss"] = loss
    return ConvexSolution(weights=weights, loss=loss, diagnostics=diagnostics)


def solve_weighted_joint(
    maximum_design,
    target,
    budgets: Sequence[int],
    lambda_vector: Sequence[float],
    config: BetaMinimaxConfig,
) -> ConvexSolution:
    """Solve one shared-prefix weighted NNLS point."""
    cp = _require_cvxpy()
    design = _as_float64_matrix(maximum_design, "maximum_design")
    target = _as_float64_vector(target, "target")
    budgets = _validate_budgets(budgets, design.shape[1])
    lambdas = _as_float64_vector(lambda_vector, "lambda_vector")
    if lambdas.shape[0] != len(budgets) or np.any(lambdas <= 0):
        raise ValueError("lambda_vector must contain one positive value per budget")
    weights_var = cp.Variable(design.shape[1], nonneg=True)
    objective = 0
    for budget, weight in zip(budgets, lambdas):
        objective += float(weight) * cp.sum_squares(
            design[:, :budget] @ weights_var[:budget] - target
        )
    problem = cp.Problem(cp.Minimize(objective))
    diagnostics = _solve(problem, config)
    weights = _clean_weights(weights_var.value, config)
    component_losses = {
        int(budget): _loss(design[:, :budget], target, weights[:budget])
        for budget in budgets
    }
    diagnostics["component_losses"] = component_losses
    loss = float(
        sum(
            weight * component_losses[budget]
            for budget, weight in zip(budgets, lambdas)
        )
    )
    diagnostics["recomputed_loss"] = loss
    return ConvexSolution(weights=weights, loss=loss, diagnostics=diagnostics)


def solve_minimax_joint(
    maximum_design,
    target,
    budgets: Sequence[int],
    oracle_losses: Mapping[int, float],
    scales: Mapping[int, float],
    config: BetaMinimaxConfig,
) -> ConvexSolution:
    """Solve the normalized-excess-regret epigraph QCQP."""
    cp = _require_cvxpy()
    design = _as_float64_matrix(maximum_design, "maximum_design")
    target = _as_float64_vector(target, "target")
    budgets = _validate_budgets(budgets, design.shape[1])
    weights_var = cp.Variable(design.shape[1], nonneg=True)
    t_var = cp.Variable(nonneg=True)
    constraints = []
    for budget in budgets:
        oracle = float(oracle_losses[budget])
        scale = float(scales[budget])
        if oracle < 0 or scale <= 0:
            raise ValueError("oracle losses must be non-negative and scales positive")
        # Express the constraint directly in normalized-regret units.  This is
        # algebraically identical to L_b <= L_b* + t s_b, while avoiding poor
        # conic scaling when L_b* is much smaller than ||z||^2.
        constraints.append(
            cp.sum_squares(design[:, :budget] @ weights_var[:budget] - target)
            / scale
            <= oracle / scale + t_var
        )
    problem = cp.Problem(cp.Minimize(t_var), constraints)
    diagnostics = _solve(problem, config)

    def extract_solution():
        weights = _clean_weights(weights_var.value, config)
        t_solver = float(t_var.value)
        normalized_constraints = {}
        for budget in budgets:
            loss = _loss(design[:, :budget], target, weights[:budget])
            normalized_constraints[budget] = (
                loss - float(oracle_losses[budget])
            ) / float(scales[budget])
        t_recomputed = max(0.0, max(normalized_constraints.values()))
        violation = max(
            0.0,
            max(value - t_solver for value in normalized_constraints.values()),
        )
        return (
            weights,
            t_solver,
            normalized_constraints,
            t_recomputed,
            violation,
        )

    (
        weights,
        t_solver,
        normalized_constraints,
        t_recomputed,
        violation,
    ) = extract_solution()
    if violation > config.feasibility_tolerance:
        retry_tolerance = config.solver_tolerance * 0.1
        diagnostics = _solve(
            problem,
            config,
            tolerance=retry_tolerance,
            warm_start=True,
        )
        diagnostics["solver_retry_tolerance"] = retry_tolerance
        (
            weights,
            t_solver,
            normalized_constraints,
            t_recomputed,
            violation,
        ) = extract_solution()
    # The conic solver's scalar epigraph variable can undershoot the loss
    # recomputed from its returned w by a few ulps.  Certify the result with
    # t=max(t_solver, max_b regret_b); this changes no fitted weight and makes
    # the reported QCQP point exactly feasible in recomputed loss units.
    raw_solver_shortfall = violation
    allowed_shortfall = max(
        config.feasibility_tolerance,
        10.0
        * config.solver_tolerance
        * max(1.0, abs(t_recomputed)),
    )
    if raw_solver_shortfall > allowed_shortfall:
        raise RuntimeError(
            "minimax solver epigraph is inconsistent with recomputed losses: "
            f"shortfall={raw_solver_shortfall:.6e}, "
            f"allowed={allowed_shortfall:.6e}"
        )
    t_certified = max(t_solver, t_recomputed)
    certified_violation = max(
        0.0,
        max(value - t_certified for value in normalized_constraints.values()),
    )
    if certified_violation > config.feasibility_tolerance:
        raise RuntimeError(
            "certified minimax point violates a normalized QCQP constraint: "
            f"violation={certified_violation:.6e}"
        )
    diagnostics.update(
        {
            "normalized_constraints": normalized_constraints,
            "t_solver": t_solver,
            "t_recomputed": t_recomputed,
            "t_certified": t_certified,
            "raw_solver_t_shortfall": raw_solver_shortfall,
            "max_normalized_constraint_violation": certified_violation,
        }
    )
    return ConvexSolution(
        weights=weights,
        loss=t_certified,
        diagnostics=diagnostics,
        t_solver=t_solver,
        t_recomputed=t_certified,
    )


def _validate_budgets(budgets: Sequence[int], maximum_width: int) -> Tuple[int, ...]:
    normalized = tuple(int(value) for value in budgets)
    if len(normalized) < 2:
        raise ValueError("at least two budgets are required")
    if any(left >= right for left, right in zip(normalized, normalized[1:])):
        raise ValueError("budgets must be strictly increasing and unique")
    if normalized[0] <= 0 or normalized[-1] != int(maximum_width):
        raise ValueError(
            "budgets must be positive and end at maximum_design width: "
            f"budgets={normalized}, width={maximum_width}"
        )
    return normalized


def inactive_mask(weights, relative_tolerance: float = 1e-8) -> np.ndarray:
    weights = _as_float64_vector(weights, "weights")
    threshold = float(relative_tolerance) * max(
        1.0, float(np.max(np.abs(weights), initial=0.0))
    )
    return weights <= threshold


def display_beta(weights) -> np.ndarray:
    """Return finite display-only beta without changing the fitted weights."""
    weights = _as_float64_vector(weights, "weights")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")
    return np.log(np.maximum(weights, np.finfo(np.float64).tiny))


def _point_id_for_lambdas(
    budgets: Sequence[int], lambdas: Sequence[float]
) -> str:
    if np.allclose(lambdas, np.ones(len(lambdas)), rtol=0.0, atol=1e-12):
        return "joint_weighted_uniform"
    # Positions, rather than absolute token budgets, keep IDs stable across
    # articles whose ratio-derived budgets round to different widths.
    parts = [f"i{index}_{value:.12g}" for index, value in enumerate(lambdas)]
    return "joint_weighted__" + "__".join(parts)


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _evaluate_solution(
    method_id: str,
    point_id: str,
    weights_by_budget: Mapping[int, np.ndarray],
    maximum_design: np.ndarray,
    target: np.ndarray,
    budgets: Sequence[int],
    oracle_losses: Mapping[int, float],
    scales: Mapping[int, float],
    solver_diagnostics: Mapping,
    config: BetaMinimaxConfig,
    lambda_vector: Optional[Sequence[float]] = None,
    t_solver: Optional[float] = None,
) -> Tuple[List[Dict], float]:
    rows = []
    regrets = []
    for budget in budgets:
        weights = weights_by_budget[budget]
        loss = _loss(maximum_design[:, :budget], target, weights[:budget])
        signed_excess = loss - float(oracle_losses[budget])
        signed_regret = signed_excess / float(scales[budget])
        if signed_regret < -config.feasibility_tolerance:
            raise RuntimeError(
                f"{point_id} beat the fixed-support oracle beyond tolerance at "
                f"budget {budget}: normalized signed regret={signed_regret:.6e}"
            )
        regret = max(0.0, signed_regret)
        regrets.append(regret)
        rows.append(
            {
                "method_id": method_id,
                "point_id": point_id,
                "budget": int(budget),
                "loss": loss,
                "oracle_loss": float(oracle_losses[budget]),
                "regret_scale": float(scales[budget]),
                "signed_excess_loss": signed_excess,
                "signed_normalized_excess_regret": signed_regret,
                "normalized_excess_regret": regret,
                "lambda_vector": (
                    list(float(value) for value in lambda_vector)
                    if lambda_vector is not None
                    else None
                ),
                "t_solver": t_solver,
                "solver_status": solver_diagnostics.get("solver_status"),
                "solver_num_iters": solver_diagnostics.get("solver_num_iters"),
            }
        )
    maximum = max(regrets)
    for row in rows:
        row["max_b_regret"] = maximum
    return rows, maximum


def _transition_rows(
    method_id: str,
    point_id: str,
    weights_by_budget: Mapping[int, np.ndarray],
    oracle_weights: Mapping[int, np.ndarray],
    maximum_design: np.ndarray,
    target: np.ndarray,
    budgets: Sequence[int],
    config: BetaMinimaxConfig,
) -> List[Dict]:
    target_norm = max(float(np.linalg.norm(target)), np.finfo(np.float64).tiny)
    rows = []
    for previous, current in zip(budgets, budgets[1:]):
        current_weights = weights_by_budget[current]
        old_delta = current_weights[:previous] - oracle_weights[previous]
        old_rerouting = maximum_design[:, :previous] @ old_delta
        suffix_weights = current_weights[previous:current]
        suffix_mass = maximum_design[:, previous:current] @ suffix_weights
        inactive = inactive_mask(
            current_weights[:current], config.inactive_relative_tolerance
        )[previous:current]
        rows.append(
            {
                "method_id": method_id,
                "point_id": point_id,
                "from_budget": int(previous),
                "to_budget": int(current),
                "suffix_width": int(current - previous),
                "suffix_inactive_count": int(inactive.sum()),
                "suffix_inactive_fraction": float(inactive.mean()),
                "suffix_functional_mass_relative_l2": float(
                    np.linalg.norm(suffix_mass) / target_norm
                ),
                "old_prefix_functional_mass_rerouting_relative_l2": float(
                    np.linalg.norm(old_rerouting) / target_norm
                ),
            }
        )
    return rows


def _pareto_rows(
    shared_solutions: Sequence[SharedSolution],
    regret_lookup: Mapping[str, Sequence[float]],
    tolerance: float,
) -> List[Dict]:
    rows = []
    for candidate in shared_solutions:
        candidate_regrets = np.asarray(regret_lookup[candidate.point_id], dtype=np.float64)
        dominated_by = []
        for other in shared_solutions:
            if other.point_id == candidate.point_id:
                continue
            other_regrets = np.asarray(regret_lookup[other.point_id], dtype=np.float64)
            no_worse = np.all(other_regrets <= candidate_regrets + tolerance)
            strictly_better = np.any(other_regrets < candidate_regrets - tolerance)
            if no_worse and strictly_better:
                dominated_by.append(other.point_id)
        rows.append(
            {
                "method_id": candidate.method_id,
                "point_id": candidate.point_id,
                "sampled_pareto": not dominated_by,
                "dominated_by_count": len(dominated_by),
                "dominated_by": dominated_by,
                "max_b_regret": float(candidate_regrets.max()),
                "regret_vector": candidate_regrets.tolist(),
                "lambda_vector": (
                    list(candidate.lambda_vector)
                    if candidate.lambda_vector is not None
                    else None
                ),
            }
        )
    return rows


def run_beta_minimax_audit(
    problem: BetaMinimaxProblem,
    omp: OMPCompaction,
    budgets: Sequence[int],
    config: Optional[BetaMinimaxConfig] = None,
) -> BetaMinimaxResult:
    """Run the light audit, with weighted and SupportGap work as opt-ins."""
    config = config or BetaMinimaxConfig()
    budgets = tuple(int(value) for value in budgets)
    if len(budgets) < 2 or any(
        left >= right for left, right in zip(budgets, budgets[1:])
    ):
        raise ValueError("budgets must contain at least two strictly increasing values")
    if budgets[0] <= 0 or budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("budgets must lie within the FullKV token count")
    if problem.q_fit.shape[0] < budgets[-1]:
        raise ValueError(
            f"q_fit has {problem.q_fit.shape[0]} rows but max budget is {budgets[-1]}"
        )
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("beta minimax requires OMP key dropping disabled")

    trajectory = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(budgets),
        problem.attention_bias_fit,
    )
    ordered_indices = list(trajectory[budgets[-1]]["indices"])
    for budget in budgets:
        if list(trajectory[budget]["indices"]) != ordered_indices[:budget]:
            raise RuntimeError(f"OMP checkpoint at budget {budget} is not an exact prefix")

    exp_scores, target_tensor = partition_system(
        problem.full_k, problem.q_fit, problem.attention_bias_fit
    )
    index_tensor = torch.tensor(
        ordered_indices, device=exp_scores.device, dtype=torch.long
    )
    maximum_design = (
        exp_scores.index_select(1, index_tensor).detach().cpu().numpy().astype(np.float64)
    )
    target = target_tensor.detach().cpu().numpy().astype(np.float64)
    target_norm_squared = float(np.dot(target, target))

    oracle_solutions: Dict[int, ConvexSolution] = {}
    oracle_losses: Dict[int, float] = {}
    oracle_weights: Dict[int, np.ndarray] = {}
    for budget in budgets:
        solution = solve_nonnegative_lsq(
            maximum_design[:, :budget], target, config
        )
        oracle_solutions[budget] = solution
        oracle_losses[budget] = solution.loss
        oracle_weights[budget] = solution.weights
    scales = regret_scales(
        oracle_losses, target_norm_squared, config.regret_epsilon
    )

    support_gap_records = []
    standalone_supports: Dict[int, List[int]] = {}
    if config.compute_support_gap:
        for budget in budgets:
            if budget == budgets[-1]:
                standalone_indices = list(ordered_indices)
                standalone_solution = oracle_solutions[budget]
            else:
                standalone_checkpoint = omp.compute_prefix_checkpoints(
                    problem.full_k,
                    problem.q_fit,
                    [budget],
                    problem.attention_bias_fit,
                )[budget]
                standalone_indices = list(standalone_checkpoint["indices"])
                standalone_index_tensor = torch.tensor(
                    standalone_indices, device=exp_scores.device, dtype=torch.long
                )
                standalone_design = (
                    exp_scores.index_select(1, standalone_index_tensor)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                standalone_solution = solve_nonnegative_lsq(
                    standalone_design, target, config
                )
            standalone_supports[budget] = standalone_indices
            standalone_scale = max(
                standalone_solution.loss,
                config.regret_epsilon * target_norm_squared,
            )
            signed_gap = (
                oracle_losses[budget] - standalone_solution.loss
            ) / standalone_scale
            prefix_set = set(ordered_indices[:budget])
            standalone_set = set(standalone_indices)
            support_gap_records.append(
                {
                    "budget": int(budget),
                    "prefix_loss": oracle_losses[budget],
                    "standalone_support_loss": standalone_solution.loss,
                    "support_gap_signed": signed_gap,
                    "support_gap": max(0.0, signed_gap),
                    "support_order_exact": (
                        ordered_indices[:budget] == standalone_indices
                    ),
                    "support_jaccard": float(
                        len(prefix_set & standalone_set)
                        / len(prefix_set | standalone_set)
                    ),
                    "prefix_indices": list(ordered_indices[:budget]),
                    "standalone_indices": standalone_indices,
                }
            )

    lambda_vectors = (
        coordinate_weight_vectors(budgets, config.weight_multipliers)
        if config.run_weighted_sweep
        else ()
    )
    shared_solutions: List[SharedSolution] = []
    for lambdas in lambda_vectors:
        solution = solve_weighted_joint(
            maximum_design, target, budgets, lambdas, config
        )
        shared_solutions.append(
            SharedSolution(
                method_id="joint_weighted",
                point_id=_point_id_for_lambdas(budgets, lambdas),
                solution=solution,
                lambda_vector=tuple(lambdas),
            )
        )

    high_anchor_solution = ConvexSolution(
        weights=oracle_weights[budgets[-1]].copy(),
        loss=oracle_losses[budgets[-1]],
        diagnostics={
            **oracle_solutions[budgets[-1]].diagnostics,
            "solver_status": "derived_from_max_budget_oracle",
        },
    )
    shared_solutions.append(
        SharedSolution(
            method_id="high_anchor",
            point_id="high_anchor",
            solution=high_anchor_solution,
        )
    )

    minimax_solution = solve_minimax_joint(
        maximum_design,
        target,
        budgets,
        oracle_losses,
        scales,
        config,
    )
    shared_solutions.append(
        SharedSolution(
            method_id="minimax_joint",
            point_id="minimax_joint",
            solution=minimax_solution,
        )
    )

    regret_records: List[Dict] = []
    transition_records: List[Dict] = []
    independent_weights_by_budget = {
        budget: oracle_weights[budget] for budget in budgets
    }
    independent_rows, _ = _evaluate_solution(
        "independent_oracle",
        "independent_oracle",
        independent_weights_by_budget,
        maximum_design,
        target,
        budgets,
        oracle_losses,
        scales,
        {"solver_status": "per_budget_optimal"},
        config,
    )
    regret_records.extend(independent_rows)
    transition_records.extend(
        _transition_rows(
            "independent_oracle",
            "independent_oracle",
            independent_weights_by_budget,
            oracle_weights,
            maximum_design,
            target,
            budgets,
            config,
        )
    )

    regret_lookup: Dict[str, List[float]] = {}
    for shared in shared_solutions:
        weights_by_budget = {
            budget: shared.solution.weights for budget in budgets
        }
        rows, _ = _evaluate_solution(
            shared.method_id,
            shared.point_id,
            weights_by_budget,
            maximum_design,
            target,
            budgets,
            oracle_losses,
            scales,
            shared.solution.diagnostics,
            config,
            lambda_vector=shared.lambda_vector,
            t_solver=shared.solution.t_solver,
        )
        regret_records.extend(rows)
        regret_lookup[shared.point_id] = [
            float(row["normalized_excess_regret"]) for row in rows
        ]
        transition_records.extend(
            _transition_rows(
                shared.method_id,
                shared.point_id,
                weights_by_budget,
                oracle_weights,
                maximum_design,
                target,
                budgets,
                config,
            )
        )

    pareto_records = _pareto_rows(
        shared_solutions, regret_lookup, config.pareto_tolerance
    )
    artifacts = {
        "budgets": list(budgets),
        "ordered_indices": ordered_indices,
        "trajectory_supports": {
            int(budget): list(trajectory[budget]["indices"]) for budget in budgets
        },
        "standalone_supports": standalone_supports,
        "oracle": {
            int(budget): {
                "weights": torch.from_numpy(oracle_weights[budget].copy()),
                "beta_display": torch.from_numpy(
                    display_beta(oracle_weights[budget]).copy()
                ),
                "inactive": torch.from_numpy(
                    inactive_mask(
                        oracle_weights[budget], config.inactive_relative_tolerance
                    ).copy()
                ),
                "loss": oracle_losses[budget],
                "solver_diagnostics": oracle_solutions[budget].diagnostics,
            }
            for budget in budgets
        },
        "shared_solutions": {
            shared.point_id: {
                "method_id": shared.method_id,
                "weights": torch.from_numpy(shared.solution.weights.copy()),
                "beta_display": torch.from_numpy(
                    display_beta(shared.solution.weights).copy()
                ),
                "inactive": torch.from_numpy(
                    inactive_mask(
                        shared.solution.weights,
                        config.inactive_relative_tolerance,
                    ).copy()
                ),
                "lambda_vector": shared.lambda_vector,
                "solver_diagnostics": shared.solution.diagnostics,
            }
            for shared in shared_solutions
        },
    }
    diagnostics = {
        "n_fit_queries": int(problem.q_fit.shape[0]),
        "full_token_count": int(problem.full_k.shape[0]),
        "target_norm_squared": target_norm_squared,
        "cvxpy_version": _package_version("cvxpy"),
        "clarabel_version": _package_version("clarabel"),
        "solver_backend": "CVXPY/CLARABEL CPU FP64",
        "solver_tolerance": config.solver_tolerance,
        "feasibility_tolerance": config.feasibility_tolerance,
        "omp_selection_nnls_iters": int(omp.nnls_iters),
        "omp_selection_nnls_lower_bound": omp.nnls_lower_bound,
        "omp_selection_nnls_upper_bound": omp.nnls_upper_bound,
        "weight_sweep_point_count": len(lambda_vectors),
        "run_weighted_sweep": bool(config.run_weighted_sweep),
        "compute_support_gap": bool(config.compute_support_gap),
        "omp_trajectory_count": 1
        + (len(budgets) - 1 if config.compute_support_gap else 0),
        "minimax_t_solver": minimax_solution.t_solver,
        "minimax_t_recomputed": minimax_solution.t_recomputed,
    }
    return BetaMinimaxResult(
        budgets=budgets,
        ordered_indices=ordered_indices,
        regret_records=regret_records,
        transition_records=transition_records,
        support_gap_records=support_gap_records,
        pareto_records=pareto_records,
        diagnostics=diagnostics,
        artifacts=artifacts,
    )


__all__ = [
    "DEFAULT_WEIGHT_MULTIPLIERS",
    "BetaMinimaxConfig",
    "BetaMinimaxProblem",
    "BetaMinimaxResult",
    "ConvexSolution",
    "compute_budgets",
    "coordinate_weight_vectors",
    "display_beta",
    "inactive_mask",
    "partition_system",
    "regret_scales",
    "run_beta_minimax_audit",
    "solve_minimax_joint",
    "solve_nonnegative_lsq",
    "solve_weighted_joint",
]
