"""Canonical OMP Value-rewrite scaling audit.

One standard AM-OMP trajectory supplies exact checkpoints at deployment
budgets.  Every checkpoint keeps its own fully refitted beta.  After the Key
trajectory is frozen, the audit fits the existing production-style FP32 Value
least-squares problem independently at every budget and decomposes each
adjacent doubling transition into suffix gain and old-Value rewrite gain.

Public outputs are scalar-only.  Q-test never participates in Key, beta, or
Value fitting and retains signed gains.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    compact_design,
    solve_value_lsq,
    teacher_output,
)


DEFAULT_SCALING_BUDGETS: Tuple[int, ...] = (4, 8, 16, 32, 64)


@dataclass(frozen=True)
class AMOMPRewriteScalingConfig:
    """Fixed numerical and budget controls for one scaling audit unit."""

    budgets: Tuple[int, ...] = DEFAULT_SCALING_BUDGETS
    epsilon: float = 1e-12
    fp32_tolerance_rtol: float = 1e-5

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if len(budgets) < 2 or any(value <= 0 for value in budgets):
            raise ValueError("budgets must contain at least two positive values")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        if any(right != 2 * left for left, right in zip(budgets, budgets[1:])):
            raise ValueError("rewrite scaling budgets must be adjacent doublings")
        if not math.isfinite(float(self.epsilon)) or float(self.epsilon) <= 0.0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(float(self.fp32_tolerance_rtol)) or float(
            self.fp32_tolerance_rtol
        ) <= 0.0:
            raise ValueError("fp32_tolerance_rtol must be finite and positive")
        object.__setattr__(self, "budgets", budgets)


@dataclass
class AMOMPRewriteScalingResult:
    """Scalar-only outputs for one article/layer/KV-head unit."""

    records: List[Dict]
    checkpoint_records: List[Dict]
    failures: List[Dict]
    diagnostics: Dict


class AMOMPRewriteScalingError(RuntimeError):
    """Structured unit-fatal scaling audit error."""

    def __init__(self, failure_code: str, message: str, details: Mapping[str, object]):
        super().__init__(message)
        self.failure_code = str(failure_code)
        self.details = {"failure_code": self.failure_code, **dict(details)}


@dataclass
class _BudgetState:
    budget: int
    indices: Tuple[int, ...]
    keys: torch.Tensor = field(repr=False)
    beta: torch.Tensor = field(repr=False)
    routing: torch.Tensor = field(repr=False)
    value: torch.Tensor = field(repr=False)
    loss_sse: float


@dataclass
class _TransitionState:
    from_budget: int
    to_budget: int
    keys: torch.Tensor = field(repr=False)
    beta: torch.Tensor = field(repr=False)
    low_value: torch.Tensor = field(repr=False)
    extension_value: torch.Tensor = field(repr=False)
    free_value: torch.Tensor = field(repr=False)
    snapshots: Tuple[torch.Tensor, ...] = field(repr=False)


def _validate_omp(omp: OMPCompaction) -> None:
    if int(omp.k_choice) != 1:
        raise ValueError("rewrite scaling audit requires OMP k_choice=1")
    if int(omp.nnls_interval) != 1:
        raise ValueError("rewrite scaling audit requires OMP nnls_interval=1")
    if omp.progressive_schedule is not None:
        raise ValueError("rewrite scaling audit requires progressive_schedule=None")
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("rewrite scaling audit requires drop_key_beta_cutoff=None")


def _support_hash(indices: Sequence[int]) -> str:
    payload = ",".join(str(int(value)) for value in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().float().contiguous().cpu()
    payload = bytes(value.view(torch.uint8).reshape(-1).tolist())
    return hashlib.sha256(payload).hexdigest()


def _relative(value: float, target_sse: float, epsilon: float) -> float:
    return float(value) / max(float(target_sse), float(epsilon))


def _sse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    residual = prediction.float() - target.float()
    value = float(residual.double().square().sum().item())
    if not math.isfinite(value) or value < 0.0:
        raise FloatingPointError("SSE accumulation returned an invalid value")
    return value


def _record_has_tensor(record: Mapping[str, object]) -> bool:
    return any(isinstance(value, torch.Tensor) for value in record.values())


def _fit_value(design: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Use only the repository's production-style FP32 default Torch LS."""

    value = solve_value_lsq(design.float(), target.float(), ridge=0.0)
    if value.dtype != torch.float32:
        raise RuntimeError("default Value least-squares did not return FP32")
    if not bool(torch.isfinite(value).all().item()):
        raise RuntimeError("default Value least-squares returned NaN or Inf")
    return value.detach().clone()


def _fp32_tolerance(
    losses: Sequence[float], target_sse: float, config: AMOMPRewriteScalingConfig
) -> float:
    return float(config.fp32_tolerance_rtol) * max(
        *(abs(float(value)) for value in losses), abs(float(target_sse)), 1.0
    )


def _clamp_fit_gain(
    raw: float,
    tolerance: float,
    *,
    component: str,
    from_budget: int,
    to_budget: int,
) -> float:
    if raw < -tolerance:
        raise AMOMPRewriteScalingError(
            "fp32_loss_ordering_failed",
            "FP32 Value solve violated the constrained/free loss ordering",
            {
                "component": component,
                "from_budget": from_budget,
                "to_budget": to_budget,
                "raw_gain_sse": raw,
                "tolerance_sse": tolerance,
            },
        )
    return max(0.0, float(raw))


def _omp_mass_objective(
    problem: DualBudgetProblem,
    indices: Sequence[int],
    beta: torch.Tensor,
    epsilon: float,
) -> Tuple[float, float]:
    logits = problem.q_fit @ problem.full_k.T
    logits = logits.float() / math.sqrt(problem.full_k.shape[1])
    if problem.attention_bias_fit is not None:
        logits = logits + torch.broadcast_to(
            problem.attention_bias_fit.float(), logits.shape
        )
    logits = logits - logits.max(dim=1, keepdim=True).values
    dictionary = torch.exp(logits)
    target = dictionary.sum(dim=1)
    index = torch.tensor(indices, dtype=torch.long, device=dictionary.device)
    prediction = dictionary.index_select(1, index) @ torch.exp(beta.float())
    residual_sse = float((prediction - target).double().square().sum().item())
    target_sse = max(float(target.double().square().sum().item()), float(epsilon))
    return residual_sse, residual_sse / target_sse


def _test_metrics(
    problem: DualBudgetProblem,
    state: _TransitionState,
    epsilon: float,
    fp32_tolerance_rtol: float,
) -> Dict[str, object]:
    l_base = 0.0
    l_new = 0.0
    l_free = 0.0
    target_sse = 0.0
    query_count = 0
    question_ids = set()
    query_head_ids = set()
    for group in problem.test_query_groups:
        question_ids.add(str(group.question_id))
        for local_head, query_head_id in enumerate(group.query_head_indices):
            query_head_ids.add(int(query_head_id))
            queries = group.queries[local_head]
            target = teacher_output(queries, problem.full_k, problem.full_v)
            routing = compact_design(queries, state.keys, state.beta)
            base_prediction = (
                routing[:, : state.from_budget] @ state.low_value
            )
            extension_prediction = routing @ state.extension_value
            free_prediction = routing @ state.free_value
            l_base += _sse(base_prediction, target)
            l_new += _sse(extension_prediction, target)
            l_free += _sse(free_prediction, target)
            target_sse += float(target.double().square().sum().item())
            query_count += int(queries.shape[0])
    delta_budget = state.to_budget - state.from_budget
    if query_count == 0:
        return {
            "l_base_test_sse": None,
            "l_new_test_sse": None,
            "l_free_test_sse": None,
            "g_new_test_sse": None,
            "g_rewrite_test_sse": None,
            "g_total_test_sse": None,
            "rho_rewrite_test": None,
            "rho_rewrite_test_valid": False,
            "rho_rewrite_test_status": "unavailable_empty_test_queries",
            "test_target_sse": None,
            "test_fp32_tolerance_sse": None,
            "num_test_queries": 0,
            "num_test_questions": 0,
            "num_test_query_heads": 0,
            "qtest_used_for_fitting": False,
        }
    g_new = l_base - l_new
    g_rewrite = l_new - l_free
    g_total = g_new + g_rewrite
    tolerance = float(fp32_tolerance_rtol) * max(
        abs(l_base), abs(l_new), abs(l_free), abs(target_sse), 1.0
    )
    if g_new >= -tolerance and g_rewrite >= -tolerance and g_total > tolerance:
        rho = max(0.0, g_rewrite) / (
            max(0.0, g_new) + max(0.0, g_rewrite) + epsilon
        )
        rho_status = "valid_nonnegative_test_improvements"
        rho_valid = True
    elif g_total <= tolerance:
        rho = None
        rho_status = "undefined_nonpositive_or_small_total_test_improvement"
        rho_valid = False
    else:
        rho = None
        rho_status = "undefined_signed_test_component"
        rho_valid = False
    scale = max(target_sse, epsilon)
    slot_scale = delta_budget * scale
    return {
        "l_base_test_sse": l_base,
        "l_new_test_sse": l_new,
        "l_free_test_sse": l_free,
        "g_new_test_sse": g_new,
        "g_rewrite_test_sse": g_rewrite,
        "g_total_test_sse": g_total,
        "g_new_test_relative_target": g_new / scale,
        "g_rewrite_test_relative_target": g_rewrite / scale,
        "g_total_test_relative_target": g_total / scale,
        "g_new_test_per_added_slot_sse": g_new / delta_budget,
        "g_rewrite_test_per_added_slot_sse": g_rewrite / delta_budget,
        "g_total_test_per_added_slot_sse": g_total / delta_budget,
        "g_new_test_per_added_slot": g_new / slot_scale,
        "g_rewrite_test_per_added_slot": g_rewrite / slot_scale,
        "g_total_test_per_added_slot": g_total / slot_scale,
        "rho_rewrite_test": rho,
        "rho_rewrite_test_valid": rho_valid,
        "rho_rewrite_test_status": rho_status,
        "test_target_sse": target_sse,
        "test_fp32_tolerance_sse": tolerance,
        "num_test_queries": query_count,
        "num_test_questions": len(question_ids),
        "num_test_query_heads": len(query_head_ids),
        "qtest_used_for_fitting": False,
    }


def run_am_omp_rewrite_scaling_audit(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: AMOMPRewriteScalingConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> AMOMPRewriteScalingResult:
    """Run one canonical OMP trajectory and audit all doubling transitions."""

    _validate_omp(omp)
    maximum_budget = config.budgets[-1]
    if maximum_budget > int(problem.full_k.shape[0]):
        raise AMOMPRewriteScalingError(
            "maximum_budget_exceeds_context",
            "maximum scaling budget exceeds FullKV token count",
            {
                "maximum_budget": maximum_budget,
                "context_tokens": int(problem.full_k.shape[0]),
            },
        )
    if int(problem.q_fit.shape[0]) < maximum_budget:
        raise AMOMPRewriteScalingError(
            "qfit_rows_below_maximum_budget",
            "Q-fit query count is smaller than the maximum scaling budget",
            {
                "maximum_budget": maximum_budget,
                "q_fit_rows": int(problem.q_fit.shape[0]),
            },
        )

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    # Freeze every Key/beta choice before FullKV Value is read below.
    report(f"selecting one canonical OMP trajectory through budget {maximum_budget}")
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(config.budgets),
        problem.attention_bias_fit,
    )
    maximum = checkpoints[maximum_budget]
    maximum_indices = tuple(int(value) for value in maximum["indices"])
    maximum_keys = maximum["keys"].detach().float().clone()
    if len(maximum_indices) != maximum_budget or maximum_keys.shape[0] != maximum_budget:
        raise AMOMPRewriteScalingError(
            "maximum_checkpoint_width_mismatch",
            "maximum OMP checkpoint does not have the requested width",
            {"maximum_budget": maximum_budget},
        )

    checkpoint_records: List[Dict] = []
    checkpoint_runtime: Dict[int, Tuple[Tuple[int, ...], torch.Tensor, torch.Tensor]] = {}
    support_prefix_exact = True
    for budget in config.budgets:
        checkpoint = checkpoints[budget]
        indices = tuple(int(value) for value in checkpoint["indices"])
        keys = checkpoint["keys"].detach().float().clone()
        beta = checkpoint["beta"].detach().float().clone()
        exact = (
            indices == maximum_indices[:budget]
            and keys.shape == maximum_keys[:budget].shape
            and torch.equal(keys, maximum_keys[:budget])
        )
        valid_beta = beta.ndim == 1 and beta.shape[0] == budget and bool(
            torch.isfinite(beta).all().item()
        )
        support_prefix_exact = support_prefix_exact and exact
        if not exact:
            raise AMOMPRewriteScalingError(
                "omp_support_not_exact_prefix",
                "requested OMP checkpoints are not exact prefixes",
                {"budget": budget, "maximum_budget": maximum_budget},
            )
        if not valid_beta:
            raise AMOMPRewriteScalingError(
                "checkpoint_beta_invalid",
                "per-budget OMP checkpoint beta is invalid",
                {"budget": budget, "beta_shape": list(beta.shape)},
            )
        mass_sse, mass_relative = _omp_mass_objective(
            problem, indices, beta, config.epsilon
        )
        checkpoint_runtime[budget] = (indices, keys, beta)
        checkpoint_records.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "budget": budget,
                "maximum_budget": maximum_budget,
                "support_hash": _support_hash(indices),
                "support_indices_text": ",".join(str(value) for value in indices),
                "beta_hash": _tensor_hash(beta),
                "beta_l2_norm": float(beta.double().norm().item()),
                "beta_min": float(beta.min().item()),
                "beta_max": float(beta.max().item()),
                "omp_mass_objective_sse": mass_sse,
                "omp_mass_objective_relative": mass_relative,
                "support_prefix_exact": True,
                "beta_full_refit_at_checkpoint": True,
                "beta_refit_before_next_score": True,
                "beta_contract": "independent_per_budget",
                "routing_beta_source": "per_budget_omp_checkpoint",
                "omp_k_choice": int(omp.k_choice),
                "omp_nnls_interval": int(omp.nnls_interval),
                "candidate_generation_uses_value": False,
            }
        )

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    target_sse = float(y_fit.double().square().sum().item())
    budget_states: Dict[int, _BudgetState] = {}
    report("fitting independent FP32 Value oracles at every checkpoint")
    for budget in config.budgets:
        indices, keys, beta = checkpoint_runtime[budget]
        routing = compact_design(problem.q_fit, keys, beta).float()
        value = _fit_value(routing, y_fit)
        loss = _sse(routing @ value, y_fit)
        budget_states[budget] = _BudgetState(
            budget=budget,
            indices=indices,
            keys=keys,
            beta=beta,
            routing=routing,
            value=value,
            loss_sse=loss,
        )

    records: List[Dict] = []
    transition_states: List[_TransitionState] = []
    for position, (from_budget, to_budget) in enumerate(
        zip(config.budgets, config.budgets[1:]), start=1
    ):
        low = budget_states[from_budget]
        high = budget_states[to_budget]
        delta_budget = to_budget - from_budget
        routing_old = high.routing[:, :from_budget]
        routing_new = high.routing[:, from_budget:to_budget]
        base_prediction = routing_old @ low.value
        l_base = _sse(base_prediction, y_fit)
        suffix_value = _fit_value(routing_new, y_fit - base_prediction)
        extension_value = torch.cat((low.value, suffix_value), dim=0)
        l_new = _sse(high.routing @ extension_value, y_fit)
        l_free = high.loss_sse
        tolerance = _fp32_tolerance(
            (l_base, l_new, l_free), target_sse, config
        )
        g_new_raw = l_base - l_new
        g_rewrite_raw = l_new - l_free
        g_new = _clamp_fit_gain(
            g_new_raw,
            tolerance,
            component="g_new",
            from_budget=from_budget,
            to_budget=to_budget,
        )
        g_rewrite = _clamp_fit_gain(
            g_rewrite_raw,
            tolerance,
            component="g_rewrite",
            from_budget=from_budget,
            to_budget=to_budget,
        )
        g_total = g_new + g_rewrite
        rho = g_rewrite / (g_total + config.epsilon)
        rho_valid = g_total > tolerance
        raw_closure_error = abs(
            (l_base - l_free) - (g_new_raw + g_rewrite_raw)
        )
        closure_error = abs((l_base - l_free) - g_total)
        closure_tolerance = 2.0 * tolerance
        fit_invariants = (
            g_new_raw >= -tolerance
            and g_rewrite_raw >= -tolerance
            and -1e-12 <= rho <= 1.0 + 1e-12
            and closure_error <= closure_tolerance
        )
        if not fit_invariants:
            raise AMOMPRewriteScalingError(
                "fit_decomposition_invariant_failed",
                "FP32 scaling decomposition failed its algebraic invariants",
                {
                    "from_budget": from_budget,
                    "to_budget": to_budget,
                    "closure_error_sse": closure_error,
                    "closure_tolerance_sse": closure_tolerance,
                },
            )
        target_scale = max(target_sse, config.epsilon)
        slot_scale = delta_budget * target_scale
        transition_state = _TransitionState(
            from_budget=from_budget,
            to_budget=to_budget,
            keys=high.keys.detach().clone(),
            beta=high.beta.detach().clone(),
            low_value=low.value.detach().clone(),
            extension_value=extension_value.detach().clone(),
            free_value=high.value.detach().clone(),
            snapshots=tuple(
                value.detach().clone()
                for value in (
                    high.keys,
                    high.beta,
                    low.value,
                    extension_value,
                    high.value,
                )
            ),
        )
        transition_states.append(transition_state)
        record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "transition_position": position,
            "transition": f"{from_budget}->{to_budget}",
            "from_budget": from_budget,
            "to_budget": to_budget,
            "delta_budget": delta_budget,
            "maximum_budget": maximum_budget,
            "low_support_hash": _support_hash(low.indices),
            "high_support_hash": _support_hash(high.indices),
            "support_prefix_exact": True,
            "beta_contract": "independent_per_budget",
            "routing_beta_source": "per_budget_omp_checkpoint",
            "value_solver": "torch.linalg.lstsq",
            "value_solver_driver": "default",
            "value_solver_dtype": "float32",
            "ridge": 0.0,
            "solver_fallback": False,
            "fit_target_sse": target_sse,
            "l_low_oracle_fit_sse": low.loss_sse,
            "l_base_fit_sse": l_base,
            "l_new_fit_sse": l_new,
            "l_free_fit_sse": l_free,
            "g_new_fit_raw_sse": g_new_raw,
            "g_rewrite_fit_raw_sse": g_rewrite_raw,
            "g_new_fit_sse": g_new,
            "g_rewrite_fit_sse": g_rewrite,
            "g_total_fit_sse": g_total,
            "l_base_fit_relative_target": _relative(
                l_base, target_sse, config.epsilon
            ),
            "l_new_fit_relative_target": _relative(
                l_new, target_sse, config.epsilon
            ),
            "l_free_fit_relative_target": _relative(
                l_free, target_sse, config.epsilon
            ),
            "g_new_fit_relative_target": g_new / target_scale,
            "g_rewrite_fit_relative_target": g_rewrite / target_scale,
            "g_total_fit_relative_target": g_total / target_scale,
            "g_new_fit_per_added_slot_sse": g_new / delta_budget,
            "g_rewrite_fit_per_added_slot_sse": g_rewrite / delta_budget,
            "g_total_fit_per_added_slot_sse": g_total / delta_budget,
            "g_new_fit_per_added_slot": g_new / slot_scale,
            "g_rewrite_fit_per_added_slot": g_rewrite / slot_scale,
            "g_total_fit_per_added_slot": g_total / slot_scale,
            "rho_rewrite_fit": rho,
            "rho_rewrite_fit_valid": rho_valid,
            "rho_rewrite_fit_status": (
                "valid_total_improvement_above_fp32_tolerance"
                if rho_valid
                else "invalid_small_total_improvement"
            ),
            "fit_fp32_tolerance_sse": tolerance,
            "raw_improvement_closure_error_sse": raw_closure_error,
            "improvement_closure_error_sse": closure_error,
            "improvement_closure_tolerance_sse": closure_tolerance,
            "fit_invariants_passed": True,
            "qtest_used_for_fitting": False,
        }
        if _record_has_tensor(record):
            raise RuntimeError("scaling audit attempted to emit a Tensor record")
        records.append(record)
        report(f"fit transition {position}/{len(config.budgets) - 1} {record['transition']}")

    # All budget and suffix Values are frozen before the first Q-test target is
    # materialized.  This makes the no-Q-test-refit boundary directly auditable.
    for position, (record, transition_state) in enumerate(
        zip(records, transition_states), start=1
    ):
        test = _test_metrics(
            problem,
            transition_state,
            config.epsilon,
            config.fp32_tolerance_rtol,
        )
        current = (
            transition_state.keys,
            transition_state.beta,
            transition_state.low_value,
            transition_state.extension_value,
            transition_state.free_value,
        )
        frozen_unchanged = all(
            torch.equal(snapshot, value)
            for snapshot, value in zip(transition_state.snapshots, current)
        )
        if not frozen_unchanged:
            raise RuntimeError("Q-test mutated a frozen Key, beta, or Value tensor")
        record.update(test)
        record["frozen_tensors_unchanged_during_qtest"] = frozen_unchanged
        if _record_has_tensor(record):
            raise RuntimeError("scaling audit attempted to emit a Tensor record")
        report(
            f"tested frozen transition {position}/{len(transition_states)} "
            f"{record['transition']}"
        )

    if any(_record_has_tensor(row) for row in checkpoint_records):
        raise RuntimeError("scaling checkpoint attempted to emit a Tensor record")
    diagnostics = {
        "budgets": list(config.budgets),
        "maximum_budget": maximum_budget,
        "transition_count": len(records),
        "checkpoint_count": len(checkpoint_records),
        "support_prefix_exact": support_prefix_exact,
        "per_budget_beta_refit": True,
        "omp_k_choice": int(omp.k_choice),
        "omp_nnls_interval": int(omp.nnls_interval),
        "candidate_generation_uses_value": False,
        "value_solver": "torch.linalg.lstsq",
        "value_solver_driver": "default",
        "value_solver_dtype": "float32",
        "ridge": 0.0,
        "solver_fallback": False,
        "fit_invariants_all_passed": all(
            bool(row["fit_invariants_passed"]) for row in records
        ),
        "frozen_tensors_unchanged": all(
            bool(row["frozen_tensors_unchanged_during_qtest"])
            for row in records
        ),
        "qtest_used_for_fitting": False,
        "scalar_records_only": True,
        "per_token_localization_emitted": False,
    }
    return AMOMPRewriteScalingResult(
        records=records,
        checkpoint_records=checkpoint_records,
        failures=[],
        diagnostics=diagnostics,
    )


def _as_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _bootstrap_interval(
    values: Sequence[float], replicates: int, seed: int
) -> Tuple[float, float, float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    rng = random.Random(seed)
    samples = sorted(
        median([values[rng.randrange(len(values))] for _ in range(len(values))])
        for _ in range(replicates)
    )
    return (
        samples[int(math.floor(0.025 * (replicates - 1)))],
        median(samples),
        samples[int(math.ceil(0.975 * (replicates - 1)))],
    )


def _bootstrap_seed(key: Sequence[object]) -> int:
    payload = "|".join(str(value) for value in key).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _median_field(rows: Sequence[Mapping[str, object]], field: str) -> Optional[float]:
    values = [value for value in (_as_float(row.get(field)) for row in rows) if value is not None]
    return median(values) if values else None


def build_omp_rewrite_scaling_summary(
    records: Iterable[Mapping[str, object]],
    *,
    bootstrap_replicates: int = 10_000,
    expected_seed_count: Optional[int] = None,
    expected_kv_head_count: Optional[int] = None,
    expected_article_count: Optional[int] = None,
) -> List[Dict]:
    """Aggregate paired transitions as head median -> seed median -> article."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    raw_rows = [dict(row) for row in records]
    metrics = (
        "rho_rewrite_fit",
        "g_rewrite_fit_per_added_slot",
        "g_total_fit_per_added_slot",
        "g_rewrite_test_per_added_slot",
        "g_total_test_per_added_slot",
    )
    by_seed_transition: Dict[Tuple[object, ...], List[Dict]] = {}
    for row in raw_rows:
        key = (
            row.get("dataset_index", row.get("sample_id")),
            str(row.get("sample_id", "")),
            int(row.get("layer_id", 0)),
            int(row.get("fit_seed", 0)),
            int(row.get("from_budget", 0)),
            int(row.get("to_budget", 0)),
        )
        by_seed_transition.setdefault(key, []).append(row)

    head_median_rows: List[Dict] = []
    by_article_transition: Dict[Tuple[object, ...], List[Dict]] = {}
    for key, rows in sorted(by_seed_transition.items()):
        rho_rows = [row for row in rows if bool(row.get("rho_rewrite_fit_valid"))]
        test_rho_valid = sum(bool(row.get("rho_rewrite_test_valid")) for row in rows)
        result = {
            "summary_level": "kv_head_median_within_seed",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "fit_seed": key[3],
            "from_budget": key[4],
            "to_budget": key[5],
            "transition": f"{key[4]}->{key[5]}",
            "kv_head_count": len(rows),
            "kv_head_count_expected": expected_kv_head_count,
            "kv_head_count_complete": (
                expected_kv_head_count is None or len(rows) == expected_kv_head_count
            ),
            "fit_rho_valid_fraction": len(rho_rows) / len(rows),
            "test_rho_valid_fraction": test_rho_valid / len(rows),
        }
        for metric in metrics:
            source = rho_rows if metric == "rho_rewrite_fit" else rows
            result[f"head_median_{metric}"] = _median_field(source, metric)
        head_median_rows.append(result)
        by_article_transition.setdefault(
            (key[0], key[1], key[2], key[4], key[5]), []
        ).append(result)

    article_rows: List[Dict] = []
    bootstrap_groups: Dict[Tuple[int, int, int], List[Dict]] = {}
    for key, rows in sorted(by_article_transition.items()):
        result = {
            "summary_level": "seed_median_within_article",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "from_budget": key[3],
            "to_budget": key[4],
            "transition": f"{key[3]}->{key[4]}",
            "seed_count": len(rows),
            "seed_count_expected": expected_seed_count,
            "seed_count_complete": (
                expected_seed_count is None or len(rows) == expected_seed_count
            ),
            "all_seed_head_groups_complete": all(
                bool(row["kv_head_count_complete"]) for row in rows
            ),
            "article_fit_rho_valid_fraction": median(
                [float(row["fit_rho_valid_fraction"]) for row in rows]
            ),
            "article_test_rho_valid_fraction": median(
                [float(row["test_rho_valid_fraction"]) for row in rows]
            ),
        }
        for metric in metrics:
            result[f"article_median_{metric}"] = _median_field(
                rows, f"head_median_{metric}"
            )
        article_rows.append(result)
        if bool(result["seed_count_complete"]) and bool(
            result["all_seed_head_groups_complete"]
        ):
            bootstrap_groups.setdefault((key[2], key[3], key[4]), []).append(result)

    bootstrap_rows: List[Dict] = []
    for key, rows in sorted(bootstrap_groups.items()):
        result = {
            "summary_level": "article_bootstrap_transition",
            "bootstrap_unit": "article_after_head_seed_medians",
            "layer_id": key[0],
            "from_budget": key[1],
            "to_budget": key[2],
            "transition": f"{key[1]}->{key[2]}",
            "article_count": len(rows),
            "article_count_expected": expected_article_count,
            "article_count_complete": (
                expected_article_count is None or len(rows) >= expected_article_count
            ),
            "bootstrap_replicates": bootstrap_replicates,
            "article_median_fit_rho_valid_fraction": median(
                [float(row["article_fit_rho_valid_fraction"]) for row in rows]
            ),
            "article_median_test_rho_valid_fraction": median(
                [float(row["article_test_rho_valid_fraction"]) for row in rows]
            ),
        }
        for metric in (
            "rho_rewrite_fit",
            "g_rewrite_fit_per_added_slot",
            "g_total_fit_per_added_slot",
        ):
            field_name = f"article_median_{metric}"
            values = [
                value
                for value in (_as_float(row.get(field_name)) for row in rows)
                if value is not None
            ]
            if values:
                lower, center, upper = _bootstrap_interval(
                    values,
                    bootstrap_replicates,
                    _bootstrap_seed((*key, metric)),
                )
                result[field_name] = median(values)
                result[f"{metric}_bootstrap_p025"] = lower
                result[f"{metric}_bootstrap_p500"] = center
                result[f"{metric}_bootstrap_p975"] = upper
            else:
                result[field_name] = None
                result[f"{metric}_bootstrap_p025"] = None
                result[f"{metric}_bootstrap_p500"] = None
                result[f"{metric}_bootstrap_p975"] = None
        bootstrap_rows.append(result)

    by_article_layer: Dict[Tuple[object, ...], Dict[Tuple[int, int], Dict]] = {}
    for row in article_rows:
        key = (row["dataset_index"], row["sample_id"], row["layer_id"])
        by_article_layer.setdefault(key, {})[
            (int(row["from_budget"]), int(row["to_budget"]))
        ] = row
    contrast_groups: Dict[Tuple[int, int, int, int, int], List[Dict]] = {}
    for key, transitions in by_article_layer.items():
        ordered = sorted(transitions)
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier[1] != later[0]:
                continue
            first = transitions[earlier]
            second = transitions[later]
            contrast = {
                "dataset_index": key[0],
                "sample_id": key[1],
                "layer_id": key[2],
                "earlier_from_budget": earlier[0],
                "earlier_to_budget": earlier[1],
                "later_from_budget": later[0],
                "later_to_budget": later[1],
            }
            complete = True
            for metric in ("rho_rewrite_fit", "g_rewrite_fit_per_added_slot"):
                left = _as_float(first.get(f"article_median_{metric}"))
                right = _as_float(second.get(f"article_median_{metric}"))
                if left is None or right is None:
                    contrast[f"delta_{metric}"] = None
                    complete = False
                else:
                    contrast[f"delta_{metric}"] = right - left
            contrast["complete_pair"] = complete
            contrast_groups.setdefault(
                (key[2], earlier[0], earlier[1], later[0], later[1]), []
            ).append(contrast)

    contrast_rows: List[Dict] = []
    for key, rows in sorted(contrast_groups.items()):
        result = {
            "summary_level": "article_bootstrap_adjacent_contrast",
            "bootstrap_unit": "paired_article_transition_difference",
            "layer_id": key[0],
            "earlier_transition": f"{key[1]}->{key[2]}",
            "later_transition": f"{key[3]}->{key[4]}",
            "article_count": len(rows),
            "article_count_expected": expected_article_count,
            "article_count_complete": (
                expected_article_count is None or len(rows) >= expected_article_count
            ),
            "bootstrap_replicates": bootstrap_replicates,
        }
        for metric in ("rho_rewrite_fit", "g_rewrite_fit_per_added_slot"):
            field_name = f"delta_{metric}"
            values = [
                value
                for value in (_as_float(row.get(field_name)) for row in rows)
                if value is not None
            ]
            if values:
                lower, center, upper = _bootstrap_interval(
                    values,
                    bootstrap_replicates,
                    _bootstrap_seed((*key, field_name)),
                )
                result[f"article_median_{field_name}"] = median(values)
                result[f"{field_name}_bootstrap_p025"] = lower
                result[f"{field_name}_bootstrap_p500"] = center
                result[f"{field_name}_bootstrap_p975"] = upper
            else:
                result[f"article_median_{field_name}"] = None
                result[f"{field_name}_bootstrap_p025"] = None
                result[f"{field_name}_bootstrap_p500"] = None
                result[f"{field_name}_bootstrap_p975"] = None
        contrast_rows.append(result)

    return head_median_rows + article_rows + bootstrap_rows + contrast_rows


__all__ = [
    "AMOMPRewriteScalingConfig",
    "AMOMPRewriteScalingError",
    "AMOMPRewriteScalingResult",
    "DEFAULT_SCALING_BUDGETS",
    "build_omp_rewrite_scaling_summary",
    "run_am_omp_rewrite_scaling_audit",
]
