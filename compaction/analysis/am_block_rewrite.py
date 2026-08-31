"""Complete-block 8->16 Value rewrite audit for Attention Matching.

The candidate generator forks only once: the low-budget OMP state supplies a
Top-k set for the next Key, and every branch then completes greedily to the
high budget with a full beta refit after every selected Key.  Candidate
generation depends only on K, Q, attention bias, and the OMP mass objective.

After complete supports and their independently fitted high-budget betas are
frozen, the audit measures how much high-budget output improvement is supplied
by suffix Values and how much additionally requires rewriting the low-budget
Value prefix.  Public records are scalar-only and contain one row per unique
complete high-budget support; intermediate prefixes are provenance only.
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
    teacher_output,
)
from compaction.analysis.value_projection import (
    DEFAULT_RANK_RTOL,
    fit_frozen_prefix_extension,
    nonnegative_penalty,
    projection_oracle,
)


@dataclass(frozen=True)
class AMBlockRewriteConfig:
    """Numerical and candidate controls for one complete-block audit."""

    low_budget: int = 8
    high_budget: int = 16
    candidate_count: int = 4
    epsilon: float = 1e-12
    rank_rtol: float = DEFAULT_RANK_RTOL

    def __post_init__(self) -> None:
        if int(self.low_budget) <= 0:
            raise ValueError("low_budget must be positive")
        if int(self.high_budget) <= int(self.low_budget):
            raise ValueError("high_budget must exceed low_budget")
        if int(self.candidate_count) <= 0:
            raise ValueError("candidate_count must be positive")
        if not math.isfinite(float(self.epsilon)) or float(self.epsilon) <= 0.0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(float(self.rank_rtol)) or float(self.rank_rtol) <= 0.0:
            raise ValueError("rank_rtol must be finite and positive")


@dataclass
class AMBlockRewriteResult:
    """Scalar-only audit outputs for one article/layer/KV-head problem."""

    records: List[Dict]
    trajectory_records: List[Dict]
    failures: List[Dict]
    diagnostics: Dict


@dataclass
class _MassState:
    indices: Tuple[int, ...]
    weights: torch.Tensor = field(repr=False)
    beta: torch.Tensor = field(repr=False)
    residual: torch.Tensor = field(repr=False)
    residual_sse: float
    relative_sse: float


@dataclass
class _CandidateState:
    candidate_id: str
    branch_rank: int
    branch_key: int
    indices: Tuple[int, ...]
    beta: torch.Tensor = field(repr=False)
    duplicate_count: int = 1
    duplicate_branch_keys: Tuple[int, ...] = field(default_factory=tuple)


class AMBlockRewriteError(RuntimeError):
    """Structured unit-fatal block-rewrite error."""

    def __init__(self, failure_code: str, message: str, details: Mapping[str, object]):
        super().__init__(message)
        self.failure_code = str(failure_code)
        self.details = {"failure_code": self.failure_code, **dict(details)}


def _support_hash(indices: Sequence[int], *, unordered: bool = False) -> str:
    values = sorted(int(index) for index in indices) if unordered else [
        int(index) for index in indices
    ]
    payload = ",".join(str(value) for value in values).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _positive_dictionary(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    attention_bias: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = queries @ full_k.T
    logits = logits.to(torch.float32) / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    logits = logits - logits.max(dim=1, keepdim=True).values
    dictionary = torch.exp(logits)
    target = dictionary.sum(dim=1)
    if not bool(torch.isfinite(dictionary).all().item()) or not bool(
        (target > 0).all().item()
    ):
        raise FloatingPointError("OMP mass dictionary is non-finite or non-positive")
    return dictionary, target


def _validate_omp(omp: OMPCompaction) -> None:
    if int(omp.k_choice) != 1:
        raise ValueError("block rewrite audit requires OMP k_choice=1")
    if int(omp.nnls_interval) != 1:
        raise ValueError("block rewrite audit requires OMP nnls_interval=1")
    if omp.progressive_schedule is not None:
        raise ValueError("block rewrite audit requires progressive_schedule=None")
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("block rewrite audit requires drop_key_beta_cutoff=None")


def _fit_mass_state(
    dictionary: torch.Tensor,
    target: torch.Tensor,
    indices: Sequence[int],
    omp: OMPCompaction,
    epsilon: float,
) -> _MassState:
    normalized = tuple(int(index) for index in indices)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError("OMP support must be non-empty and unique")
    index = torch.tensor(normalized, dtype=torch.long, device=dictionary.device)
    design = dictionary.index_select(1, index)
    weights = omp._nnls_pg(
        design,
        target,
        omp.nnls_iters,
        omp.nnls_lower_bound,
        omp.nnls_upper_bound,
    )
    if not bool(torch.isfinite(weights).all().item()) or not bool(
        (weights > 0).all().item()
    ):
        raise FloatingPointError("OMP beta refit returned invalid mass weights")
    residual = target - design @ weights.float()
    residual_sse = float(residual.double().square().sum().item())
    target_sse = max(float(target.double().square().sum().item()), epsilon)
    return _MassState(
        indices=normalized,
        weights=weights.detach().clone(),
        beta=torch.log(weights).detach().clone(),
        residual=residual.detach().clone(),
        residual_sse=residual_sse,
        relative_sse=residual_sse / target_sse,
    )


def _candidate_scores(
    dictionary: torch.Tensor,
    state: _MassState,
    omp: OMPCompaction,
) -> torch.Tensor:
    atoms = dictionary
    if omp.normalize_exp_scores:
        atoms = atoms / (torch.norm(atoms, dim=0, keepdim=True) + 1e-12)
    scores = atoms.T @ state.residual.float()
    if omp.use_abs_corr:
        scores = torch.abs(scores)
    result = scores.detach().clone()
    selected = torch.tensor(state.indices, dtype=torch.long, device=result.device)
    result[selected] = -float("inf")
    return result


def _stable_top_indices(scores: torch.Tensor, count: int) -> List[int]:
    finite_count = int(torch.isfinite(scores).sum().item())
    requested = min(int(count), finite_count)
    if requested <= 0:
        return []
    order = torch.argsort(scores, descending=True, stable=True)
    result = [int(index) for index in order[:requested].tolist()]
    if any(not math.isfinite(float(scores[index].item())) for index in result):
        raise RuntimeError("OMP candidate ranking included a non-finite score")
    return result


def _generate_candidates(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: AMBlockRewriteConfig,
) -> Tuple[_MassState, List[_CandidateState], List[Dict], Dict]:
    dictionary, target = _positive_dictionary(
        problem.q_fit, problem.full_k, problem.attention_bias_fit
    )
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        [config.low_budget, config.high_budget],
        problem.attention_bias_fit,
    )
    canonical_low = tuple(int(value) for value in checkpoints[config.low_budget]["indices"])
    canonical_high = tuple(
        int(value) for value in checkpoints[config.high_budget]["indices"]
    )
    low_state = _fit_mass_state(
        dictionary, target, canonical_low, omp, config.epsilon
    )
    step9_scores = _candidate_scores(dictionary, low_state, omp)
    branch_keys = _stable_top_indices(step9_scores, config.candidate_count)
    if not branch_keys:
        raise AMBlockRewriteError(
            "empty_step9_candidate_pool",
            "Step-9 OMP candidate pool is empty",
            {"candidate_count": config.candidate_count},
        )

    completed: List[_CandidateState] = []
    trajectory_records: List[Dict] = []
    for branch_rank, branch_key in enumerate(branch_keys, start=1):
        support = [*canonical_low, int(branch_key)]
        state = _fit_mass_state(dictionary, target, support, omp, config.epsilon)
        trajectory_records.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "branch_rank_9": branch_rank,
                "branch_key_9": int(branch_key),
                "step": config.low_budget + 1,
                "selected_key": int(branch_key),
                "selected_score": float(step9_scores[branch_key].item()),
                "support_hash": _support_hash(support),
                "support_indices_text": ",".join(str(value) for value in support),
                "mass_residual_sse_after_refit": state.residual_sse,
                "mass_relative_sse_after_refit": state.relative_sse,
                "beta_refit_before_next_score": True,
                "candidate_generation_uses_value": False,
            }
        )
        while len(support) < config.high_budget:
            scores = _candidate_scores(dictionary, state, omp)
            next_keys = _stable_top_indices(scores, 1)
            if not next_keys:
                raise AMBlockRewriteError(
                    "branch_ran_out_of_keys",
                    "OMP branch ran out of candidate Keys",
                    {
                        "branch_rank_9": branch_rank,
                        "support_size": len(support),
                    },
                )
            selected = next_keys[0]
            support.append(selected)
            state = _fit_mass_state(dictionary, target, support, omp, config.epsilon)
            trajectory_records.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "branch_rank_9": branch_rank,
                    "branch_key_9": int(branch_key),
                    "step": len(support),
                    "selected_key": int(selected),
                    "selected_score": float(scores[selected].item()),
                    "support_hash": _support_hash(support),
                    "support_indices_text": ",".join(str(value) for value in support),
                    "mass_residual_sse_after_refit": state.residual_sse,
                    "mass_relative_sse_after_refit": state.relative_sse,
                    "beta_refit_before_next_score": True,
                    "candidate_generation_uses_value": False,
                }
            )
        completed.append(
            _CandidateState(
                candidate_id=_support_hash(support, unordered=True)[:16],
                branch_rank=branch_rank,
                branch_key=int(branch_key),
                indices=tuple(support),
                beta=state.beta.detach().clone(),
                duplicate_branch_keys=(int(branch_key),),
            )
        )

    top1_reproduces = completed[0].indices == canonical_high
    if not top1_reproduces:
        raise AMBlockRewriteError(
            "top1_branch_does_not_reproduce_canonical_omp",
            "Top-1 Step-9 branch did not reproduce the canonical OMP trajectory",
            {
                "expected_support_hash": _support_hash(canonical_high),
                "actual_support_hash": _support_hash(completed[0].indices),
            },
        )

    unique: Dict[Tuple[int, ...], _CandidateState] = {}
    for candidate in completed:
        support_set = tuple(sorted(candidate.indices))
        existing = unique.get(support_set)
        if existing is None:
            unique[support_set] = candidate
        else:
            existing.duplicate_count += 1
            existing.duplicate_branch_keys = tuple(
                sorted({*existing.duplicate_branch_keys, candidate.branch_key})
            )
    candidates = sorted(unique.values(), key=lambda item: item.branch_rank)
    diagnostics = {
        "low_budget": config.low_budget,
        "high_budget": config.high_budget,
        "candidate_count_requested": config.candidate_count,
        "step9_candidate_count": len(branch_keys),
        "unique_complete_candidate_count": len(candidates),
        "duplicate_complete_trajectory_count": len(completed) - len(candidates),
        "candidate_diversity_sufficient": len(candidates) >= 2,
        "canonical_top1_reproduced": top1_reproduces,
        "canonical_low_support_hash": _support_hash(canonical_low),
        "canonical_high_support_hash": _support_hash(canonical_high),
        "candidate_generation_uses_value": False,
    }
    return low_state, candidates, trajectory_records, diagnostics


def _relative(value: float, scale: float, epsilon: float) -> float:
    return float(value) / max(float(scale), float(epsilon))


def _test_metrics(
    problem: DualBudgetProblem,
    keys: torch.Tensor,
    beta: torch.Tensor,
    low_value: torch.Tensor,
    extension_value: torch.Tensor,
    free_value: torch.Tensor,
    low_budget: int,
    epsilon: float,
) -> Dict[str, object]:
    l_base = 0.0
    l_new = 0.0
    l_free = 0.0
    target_sse = 0.0
    query_count = 0
    question_ids = set()
    query_head_ids = set()
    for group in problem.test_query_groups:
        question_ids.add(group.question_id)
        for local_head, query_head_id in enumerate(group.query_head_indices):
            query_head_ids.add(int(query_head_id))
            queries = group.queries[local_head]
            target = teacher_output(queries, problem.full_k, problem.full_v).double()
            routing = compact_design(queries, keys, beta).double()
            base_prediction = routing[:, :low_budget] @ low_value
            new_prediction = routing @ extension_value
            free_prediction = routing @ free_value
            l_base += float((base_prediction - target).square().sum().item())
            l_new += float((new_prediction - target).square().sum().item())
            l_free += float((free_prediction - target).square().sum().item())
            target_sse += float(target.square().sum().item())
            query_count += int(queries.shape[0])
    if query_count == 0:
        return {
            "l_base_test_sse": None,
            "l_new_test_sse": None,
            "l_free_test_sse": None,
            "g_new_test_sse": None,
            "g_rewrite_test_sse": None,
            "g_total_test_sse": None,
            "rho_rewrite_test": None,
            "rho_rewrite_test_status": "unavailable_empty_test_queries",
            "test_target_sse": None,
            "num_test_queries": 0,
            "num_test_questions": 0,
            "num_test_query_heads": 0,
            "qtest_used_for_fitting": False,
        }
    g_new = l_base - l_new
    g_rewrite = l_new - l_free
    g_total = g_new + g_rewrite
    tolerance = 1e-12 * max(abs(l_base), abs(l_new), abs(l_free), target_sse, 1.0)
    if g_new >= -tolerance and g_rewrite >= -tolerance and g_total > tolerance:
        rho = max(0.0, g_rewrite) / (
            max(0.0, g_new) + max(0.0, g_rewrite) + epsilon
        )
        rho_status = "valid_nonnegative_test_improvements"
    elif g_total <= tolerance:
        rho = None
        rho_status = "undefined_nonpositive_total_test_improvement"
    else:
        rho = None
        rho_status = "undefined_signed_test_component"
    return {
        "l_base_test_sse": l_base,
        "l_new_test_sse": l_new,
        "l_free_test_sse": l_free,
        "g_new_test_sse": g_new,
        "g_rewrite_test_sse": g_rewrite,
        "g_total_test_sse": g_total,
        "g_new_test_relative_target": _relative(g_new, target_sse, epsilon),
        "g_rewrite_test_relative_target": _relative(g_rewrite, target_sse, epsilon),
        "g_total_test_relative_target": _relative(g_total, target_sse, epsilon),
        "rho_rewrite_test": rho,
        "rho_rewrite_test_status": rho_status,
        "test_target_sse": target_sse,
        "num_test_queries": query_count,
        "num_test_questions": len(question_ids),
        "num_test_query_heads": len(query_head_ids),
        "qtest_used_for_fitting": False,
    }


def _record_has_tensor(record: Mapping[str, object]) -> bool:
    return any(isinstance(value, torch.Tensor) for value in record.values())


def run_am_block_rewrite_audit(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: AMBlockRewriteConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> AMBlockRewriteResult:
    """Generate complete OMP branches and audit their block-level rewrite tax."""

    _validate_omp(omp)
    if config.high_budget > int(problem.full_k.shape[0]):
        raise AMBlockRewriteError(
            "high_budget_exceeds_context",
            "high budget exceeds FullKV token count",
            {
                "high_budget": config.high_budget,
                "context_tokens": int(problem.full_k.shape[0]),
            },
        )
    if int(problem.q_fit.shape[0]) < config.high_budget:
        raise AMBlockRewriteError(
            "qfit_rows_below_high_budget",
            "Q-fit query count is smaller than the high budget",
            {"high_budget": config.high_budget, "q_fit_rows": int(problem.q_fit.shape[0])},
        )

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    report("generating Step-9 Top-k branches and greedy complete blocks")
    low_state, candidates, trajectory_records, diagnostics = _generate_candidates(
        problem, omp, config
    )
    # FullKV Value is deliberately read only after every complete Key/beta
    # candidate is frozen, preventing compatibility information from entering
    # candidate generation.
    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    target_sse = float(y_fit.double().square().sum().item())
    low_indices = low_state.indices
    low_keys = problem.full_k[
        torch.tensor(low_indices, dtype=torch.long, device=problem.full_k.device)
    ]
    low_routing = compact_design(problem.q_fit, low_keys, low_state.beta).double()
    low_oracle = projection_oracle(
        low_routing, y_fit, config.epsilon, config.rank_rtol
    )

    records: List[Dict] = []
    for candidate_position, candidate in enumerate(candidates, start=1):
        index = torch.tensor(
            candidate.indices, dtype=torch.long, device=problem.full_k.device
        )
        keys = problem.full_k.index_select(0, index)
        routing = compact_design(problem.q_fit, keys, candidate.beta).double()
        routing_old = routing[:, : config.low_budget]
        routing_new = routing[:, config.low_budget :]
        base_prediction = routing_old @ low_oracle.value
        l_base = float((base_prediction - y_fit.double()).square().sum().item())
        extension = fit_frozen_prefix_extension(
            routing_old,
            routing_new,
            low_oracle.value,
            y_fit,
            config.epsilon,
            config.rank_rtol,
        )
        g_new_raw, g_new, g_new_tolerance = nonnegative_penalty(
            l_base, extension.frozen_loss_sse, config.epsilon
        )
        g_rewrite = extension.rewrite_tax_sse
        g_total = g_new + g_rewrite
        rho = g_rewrite / (g_total + config.epsilon)
        closure_error = abs((l_base - extension.full_oracle.loss_sse) - g_total)
        closure_tolerance = 1e-9 * max(
            abs(l_base),
            abs(extension.frozen_loss_sse),
            abs(extension.full_oracle.loss_sse),
            target_sse,
            config.epsilon,
        )
        fit_invariants = (
            g_new_raw >= -g_new_tolerance
            and extension.rewrite_tax_raw_sse >= -extension.nonnegative_tolerance
            and -1e-12 <= rho <= 1.0 + 1e-12
            and closure_error <= closure_tolerance
        )
        if not fit_invariants:
            raise AMBlockRewriteError(
                "fit_decomposition_invariant_failed",
                "block rewrite fit decomposition failed its algebraic invariants",
                {
                    "candidate_id": candidate.candidate_id,
                    "closure_error_sse": closure_error,
                    "closure_tolerance_sse": closure_tolerance,
                },
            )
        frozen_snapshots = tuple(
            value.detach().clone()
            for value in (
                keys,
                candidate.beta,
                low_oracle.value,
                extension.combined_value,
                extension.full_oracle.value,
            )
        )
        test = _test_metrics(
            problem,
            keys,
            candidate.beta,
            low_oracle.value,
            extension.combined_value,
            extension.full_oracle.value,
            config.low_budget,
            config.epsilon,
        )
        frozen_values_unchanged = all(
            torch.equal(snapshot, current)
            for snapshot, current in zip(
                frozen_snapshots,
                (
                    keys,
                    candidate.beta,
                    low_oracle.value,
                    extension.combined_value,
                    extension.full_oracle.value,
                ),
            )
        )
        if not frozen_values_unchanged:
            raise RuntimeError("Q-test mutated a frozen Key, beta, or Value tensor")
        record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "candidate_id": candidate.candidate_id,
            "candidate_position": candidate_position,
            "branch_rank_9": candidate.branch_rank,
            "branch_key_9": candidate.branch_key,
            "low_budget": config.low_budget,
            "high_budget": config.high_budget,
            "low_support_hash": _support_hash(low_indices),
            "complete_support_hash": _support_hash(candidate.indices),
            "complete_support_set_hash": _support_hash(candidate.indices, unordered=True),
            "complete_support_indices_text": ",".join(
                str(value) for value in candidate.indices
            ),
            "duplicate_complete_trajectory_count": candidate.duplicate_count - 1,
            "duplicate_branch_keys_text": ",".join(
                str(value) for value in candidate.duplicate_branch_keys
            ),
            "beta_contract": "independent_per_budget",
            "candidate_generation": "step9_topk_then_independent_greedy_completion",
            "candidate_generation_uses_value": False,
            "value_solver": "fp64_truncated_svd",
            "ridge": 0.0,
            "rank_rtol": float(config.rank_rtol),
            "epsilon": float(config.epsilon),
            "fit_target_sse": target_sse,
            "l_low_oracle_fit_sse": low_oracle.loss_sse,
            "l_base_fit_sse": l_base,
            "l_new_fit_sse": extension.frozen_loss_sse,
            "l_free_fit_sse": extension.full_oracle.loss_sse,
            "g_new_fit_raw_sse": g_new_raw,
            "g_new_fit_sse": g_new,
            "g_rewrite_fit_raw_sse": extension.rewrite_tax_raw_sse,
            "g_rewrite_fit_sse": g_rewrite,
            "g_total_fit_sse": g_total,
            "l_base_fit_relative_target": _relative(l_base, target_sse, config.epsilon),
            "l_new_fit_relative_target": _relative(
                extension.frozen_loss_sse, target_sse, config.epsilon
            ),
            "l_free_fit_relative_target": _relative(
                extension.full_oracle.loss_sse, target_sse, config.epsilon
            ),
            "g_new_fit_relative_target": _relative(g_new, target_sse, config.epsilon),
            "g_rewrite_fit_relative_target": _relative(
                g_rewrite, target_sse, config.epsilon
            ),
            "g_total_fit_relative_target": _relative(
                g_total, target_sse, config.epsilon
            ),
            "rho_rewrite_fit": rho,
            "improvement_closure_error_sse": closure_error,
            "improvement_closure_tolerance_sse": closure_tolerance,
            "g_new_nonnegative_tolerance_sse": g_new_tolerance,
            "g_rewrite_nonnegative_tolerance_sse": extension.nonnegative_tolerance,
            "fit_invariants_passed": True,
            "frozen_values_unchanged_during_qtest": frozen_values_unchanged,
            **test,
        }
        if _record_has_tensor(record):
            raise RuntimeError("block rewrite audit attempted to emit a Tensor record")
        records.append(record)
        report(
            f"audited complete candidate {candidate_position}/{len(candidates)} "
            f"branch_rank_9={candidate.branch_rank}"
        )

    if any(_record_has_tensor(row) for row in trajectory_records):
        raise RuntimeError("block rewrite trajectory attempted to emit a Tensor record")
    diagnostics.update(
        {
            "record_count": len(records),
            "trajectory_record_count": len(trajectory_records),
            "fit_invariants_all_passed": all(
                bool(row["fit_invariants_passed"]) for row in records
            ),
            "qtest_used_for_fitting": False,
            "scalar_records_only": True,
            "per_prefix_rewrite_metrics_emitted": False,
        }
    )
    return AMBlockRewriteResult(
        records=records,
        trajectory_records=trajectory_records,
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


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    position = probability * (len(ordered) - 1)
    left = int(math.floor(position))
    right = int(math.ceil(position))
    if left == right:
        return ordered[left]
    weight = position - left
    return ordered[left] * (1.0 - weight) + ordered[right] * weight


def _bootstrap_interval(
    values: Sequence[float], replicates: int, seed: int
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    samples = [
        median([values[rng.randrange(len(values))] for _ in range(len(values))])
        for _ in range(replicates)
    ]
    samples.sort()
    return (
        samples[int(math.floor(0.025 * (replicates - 1)))],
        median(samples),
        samples[int(math.ceil(0.975 * (replicates - 1)))],
    )


def _bootstrap_seed(key: Sequence[object]) -> int:
    payload = "|".join(str(value) for value in key).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_block_rewrite_summary(
    records: Iterable[Mapping[str, object]],
    *,
    bootstrap_replicates: int = 10_000,
    expected_seed_count: Optional[int] = None,
    expected_kv_head_count: Optional[int] = None,
) -> List[Dict]:
    """Aggregate candidate -> KV-head -> seed -> article without pseudo-replication."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    by_head: Dict[Tuple[object, ...], List[Mapping[str, object]]] = {}
    for row in records:
        rho = _as_float(row.get("rho_rewrite_fit"))
        if rho is None:
            continue
        key = (
            row.get("dataset_index", row.get("sample_id")),
            str(row.get("sample_id", "")),
            int(row.get("layer_id", 0)),
            int(row.get("fit_seed", 0)),
            int(row.get("kv_head_id", 0)),
        )
        by_head.setdefault(key, []).append(row)

    head_rows: List[Dict] = []
    by_seed: Dict[Tuple[object, ...], List[Dict]] = {}
    for key, rows in sorted(by_head.items()):
        rho_values = [float(row["rho_rewrite_fit"]) for row in rows]
        rewrite_values = [float(row["g_rewrite_fit_relative_target"]) for row in rows]
        new_values = [float(row["g_new_fit_relative_target"]) for row in rows]
        test_rewrite = [
            value
            for value in (_as_float(row.get("g_rewrite_test_relative_target")) for row in rows)
            if value is not None
        ]
        row = {
            "summary_level": "candidate_set_within_kv_head",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "fit_seed": key[3],
            "kv_head_id": key[4],
            "unique_candidate_count": len(rows),
            "candidate_diversity_sufficient": len(rows) >= 2,
            "candidate_median_rho_rewrite_fit": median(rho_values),
            "candidate_p25_rho_rewrite_fit": _quantile(rho_values, 0.25),
            "candidate_p75_rho_rewrite_fit": _quantile(rho_values, 0.75),
            "candidate_min_rho_rewrite_fit": min(rho_values),
            "candidate_max_rho_rewrite_fit": max(rho_values),
            "candidate_median_g_rewrite_fit_relative": median(rewrite_values),
            "candidate_median_g_new_fit_relative": median(new_values),
            "candidate_median_g_rewrite_test_relative": (
                median(test_rewrite) if test_rewrite else None
            ),
        }
        head_rows.append(row)
        by_seed.setdefault(key[:4], []).append(row)

    seed_rows: List[Dict] = []
    by_article: Dict[Tuple[object, ...], List[Dict]] = {}
    for key, rows in sorted(by_seed.items()):
        seed_row = {
            "summary_level": "kv_head_median_within_seed",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "fit_seed": key[3],
            "kv_head_count": len(rows),
            "kv_head_count_expected": expected_kv_head_count,
            "kv_head_count_complete": (
                expected_kv_head_count is None or len(rows) == expected_kv_head_count
            ),
            "all_heads_candidate_diverse": all(
                bool(row["candidate_diversity_sufficient"]) for row in rows
            ),
            "head_median_rho_rewrite_fit": median(
                [float(row["candidate_median_rho_rewrite_fit"]) for row in rows]
            ),
            "head_median_g_rewrite_fit_relative": median(
                [float(row["candidate_median_g_rewrite_fit_relative"]) for row in rows]
            ),
        }
        seed_rows.append(seed_row)
        by_article.setdefault(key[:3], []).append(seed_row)

    article_rows: List[Dict] = []
    bootstrap_groups: Dict[int, List[Dict]] = {}
    for key, rows in sorted(by_article.items()):
        article_row = {
            "summary_level": "seed_median_within_article",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "seed_count": len(rows),
            "seed_count_expected": expected_seed_count,
            "seed_count_complete": (
                expected_seed_count is None or len(rows) == expected_seed_count
            ),
            "all_seed_head_groups_complete": all(
                bool(row["kv_head_count_complete"]) for row in rows
            ),
            "all_units_candidate_diverse": all(
                bool(row["all_heads_candidate_diverse"]) for row in rows
            ),
            "article_median_rho_rewrite_fit": median(
                [float(row["head_median_rho_rewrite_fit"]) for row in rows]
            ),
            "article_median_g_rewrite_fit_relative": median(
                [float(row["head_median_g_rewrite_fit_relative"]) for row in rows]
            ),
        }
        article_rows.append(article_row)
        if bool(article_row["seed_count_complete"]) and bool(
            article_row["all_seed_head_groups_complete"]
        ):
            bootstrap_groups.setdefault(int(key[2]), []).append(article_row)

    bootstrap_rows: List[Dict] = []
    for layer_id, rows in sorted(bootstrap_groups.items()):
        values = [float(row["article_median_rho_rewrite_fit"]) for row in rows]
        lower, center, upper = _bootstrap_interval(
            values, bootstrap_replicates, _bootstrap_seed((layer_id, "rho_rewrite"))
        )
        bootstrap_rows.append(
            {
                "summary_level": "article_bootstrap",
                "bootstrap_unit": "article_after_candidate_head_seed_medians",
                "layer_id": layer_id,
                "article_count": len(rows),
                "bootstrap_replicates": bootstrap_replicates,
                "article_median_rho_rewrite_fit": median(values),
                "bootstrap_median_p025": lower,
                "bootstrap_median_p500": center,
                "bootstrap_median_p975": upper,
                "rho_rewrite_ci_lower_positive": lower > 0.0,
                "article_count_meets_confirmation_protocol": len(rows) >= 5,
                "all_articles_candidate_diverse": all(
                    bool(row["all_units_candidate_diverse"]) for row in rows
                ),
            }
        )
    return head_rows + seed_rows + article_rows + bootstrap_rows


__all__ = [
    "AMBlockRewriteConfig",
    "AMBlockRewriteError",
    "AMBlockRewriteResult",
    "build_block_rewrite_summary",
    "run_am_block_rewrite_audit",
]
