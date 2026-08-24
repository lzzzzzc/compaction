"""Mass-OMP versus mass-screened Output-Greedy Key-order audit.

The experiment in this module deliberately isolates Key support selection.
Both arms use the same mass least-squares-with-clamp beta fit and the same
closed-form Value least-squares fit at every evaluated prefix.  Held-out
queries are read only after the complete Q-fit trajectory has been frozen.

Optional Post-Refit-Mass-Greedy trajectories screen the same mass-correlation
candidate pool, but select the candidate with the lowest mass objective after
jointly refitting all support weights.  Optional Hybrid trajectories share an
Output-Greedy prefix, then resume Mass-OMP from that prefix by recomputing the
mass residual.  No trajectory splices in a suffix selected on another support.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    solve_value_lsq,
)


OutputGreedyProblem = DualBudgetProblem
ProgressCallback = Callable[[str], None]

MASS_METHOD_ID = "mass_omp"
MASS_METHOD_NAME = "Mass-OMP"
POST_REFIT_MASS_METHOD_NAME = "Post-Refit Mass-Greedy"
HYBRID_FULL_GAIN_MIN_RELATIVE = 0.01


@dataclass(frozen=True)
class OutputGreedyConfig:
    """Configuration for one per-layer/per-KV-head selection audit."""

    budgets: Tuple[int, ...] = (4, 8, 16, 32)
    candidate_pool_size: int = 32
    include_post_refit_mass_greedy: bool = False
    hybrid_cutoffs: Tuple[int, ...] = ()
    near_tie_relative_tolerance: float = 1e-6
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if not budgets or budgets[0] <= 1:
            raise ValueError("budgets must be non-empty and larger than one")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        if self.candidate_pool_size <= 0:
            raise ValueError("candidate_pool_size must be positive")
        if self.near_tie_relative_tolerance < 0 or self.epsilon <= 0:
            raise ValueError("invalid numerical tolerances")
        hybrid_cutoffs = tuple(int(value) for value in self.hybrid_cutoffs)
        if any(
            left >= right
            for left, right in zip(hybrid_cutoffs, hybrid_cutoffs[1:])
        ):
            raise ValueError("hybrid_cutoffs must be strictly increasing")
        if any(cutoff < 2 or cutoff > budgets[-1] for cutoff in hybrid_cutoffs):
            raise ValueError(
                "hybrid_cutoffs must lie in [2, maximum budget]"
            )
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "hybrid_cutoffs", hybrid_cutoffs)

    @property
    def output_method_id(self) -> str:
        return f"output_greedy_top{self.candidate_pool_size}"

    @property
    def output_method_name(self) -> str:
        return (
            "Mass-Screened Output-Greedy "
            f"(Top-{self.candidate_pool_size})"
        )

    @property
    def post_refit_mass_method_id(self) -> str:
        return f"post_refit_mass_greedy_top{self.candidate_pool_size}"

    @property
    def post_refit_mass_method_name(self) -> str:
        return (
            f"{POST_REFIT_MASS_METHOD_NAME} "
            f"(Top-{self.candidate_pool_size})"
        )

    def hybrid_method_id(self, cutoff: int) -> str:
        return (
            f"og_through_{int(cutoff)}_omp_tail_top"
            f"{self.candidate_pool_size}"
        )

    def hybrid_method_name(self, cutoff: int) -> str:
        return (
            f"Output-Greedy Through {int(cutoff)}, Then Mass-OMP "
            f"(Top-{self.candidate_pool_size})"
        )


@dataclass
class _MassFit:
    indices: Tuple[int, ...]
    weights: torch.Tensor
    beta: torch.Tensor
    compact_mass: torch.Tensor = field(repr=False)
    residual_sse: float
    target_sse: float
    relative_sse: float


@dataclass
class _SupportFit:
    indices: Tuple[int, ...]
    weights: torch.Tensor
    beta: torch.Tensor
    value: torch.Tensor
    fit_sse: float
    fit_target_sse: float
    fit_relative_sse: float
    mass_sse_fit: float
    mass_objective_sse_fit: float
    mass_objective_target_sse_fit: float
    mass_objective_relative_sse_fit: float
    design: torch.Tensor = field(repr=False)


@dataclass
class OutputGreedyResult:
    """Scalar records plus non-serialized fitted states for verification."""

    method_records: List[Dict]
    candidate_records: List[Dict]
    mass_refit_candidate_records: List[Dict]
    trajectory_records: List[Dict]
    support_overlap: List[Dict]
    diagnostics: Dict
    orders: Dict[str, Tuple[int, ...]]
    states: Dict[Tuple[str, int], _SupportFit] = field(repr=False)


def tensor_digest(tensor: torch.Tensor) -> str:
    """Stable digest of a detached FP32 tensor, including its shape."""

    value = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def tensor_row_multiset_digest(tensor: torch.Tensor) -> str:
    """Order-invariant digest of the row multiset of a rank-2 tensor.

    Merely permuting the same Q-fit rows must not count as a genuinely new
    realization.  Sorting per-row hashes retains duplicate multiplicities
    while making the final digest insensitive to row order.
    """

    value = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    if value.ndim != 2:
        raise ValueError("row-multiset digest requires a rank-2 tensor")
    row_hashes = [
        hashlib.sha256(row.numpy().tobytes(order="C")).digest()
        for row in value
    ]
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    for row_hash in sorted(row_hashes):
        digest.update(row_hash)
    return digest.hexdigest()


def support_digest(indices: Sequence[int]) -> str:
    payload = ",".join(str(int(index)) for index in indices)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _positive_dictionary(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the row-shifted positive dictionary D and z=D1 in FP32."""

    logits = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    logits = logits - logits.max(dim=1, keepdim=True).values
    dictionary = torch.exp(logits)
    mass = dictionary.sum(dim=1)
    if not bool(torch.isfinite(dictionary).all().item()) or not bool(
        (mass > 0).all().item()
    ):
        raise FloatingPointError("non-finite or non-positive attention dictionary")
    return dictionary, mass


def _fit_mass_weights(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    indices: Sequence[int],
    omp: OMPCompaction,
) -> torch.Tensor:
    index = torch.tensor(tuple(indices), dtype=torch.long, device=dictionary.device)
    design = dictionary.index_select(1, index)
    weights = omp._nnls_pg(
        design,
        target_mass,
        iters=0,
        lower_bound=omp.nnls_lower_bound,
        upper_bound=omp.nnls_upper_bound,
    )
    if not bool(torch.isfinite(weights).all().item()) or not bool(
        (weights > 0).all().item()
    ):
        raise FloatingPointError("mass lstsq-clamp returned invalid weights")
    return weights


def _routing_design(
    dictionary: torch.Tensor,
    indices: Sequence[int],
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    index = torch.tensor(tuple(indices), dtype=torch.long, device=dictionary.device)
    weighted = dictionary.index_select(1, index) * weights.float().unsqueeze(0)
    compact_mass = weighted.sum(dim=1)
    if not bool((compact_mass > 0).all().item()):
        raise FloatingPointError("compact attention mass must be positive")
    routing = weighted / compact_mass.unsqueeze(1)
    return routing, compact_mass


def _relative_sse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> Tuple[float, float, float]:
    residual_sse = float(
        (prediction.double() - target.double()).square().sum().item()
    )
    target_sse = float(target.double().square().sum().item())
    return residual_sse, target_sse, residual_sse / max(target_sse, epsilon)


def _fit_mass_state(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    indices: Sequence[int],
    omp: OMPCompaction,
    epsilon: float,
) -> _MassFit:
    """Fit support weights and evaluate OMP's unnormalized mass objective."""

    normalized = tuple(int(index) for index in indices)
    weights = _fit_mass_weights(dictionary, target_mass, normalized, omp)
    index = torch.tensor(normalized, dtype=torch.long, device=dictionary.device)
    compact_mass = dictionary.index_select(1, index) @ weights.float()
    residual_sse, target_sse, relative_sse = _relative_sse(
        compact_mass, target_mass, epsilon
    )
    return _MassFit(
        indices=normalized,
        weights=weights.detach().clone(),
        beta=torch.log(weights).detach().clone(),
        compact_mass=compact_mass.detach().clone(),
        residual_sse=residual_sse,
        target_sse=target_sse,
        relative_sse=relative_sse,
    )


def _fit_support(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    indices: Sequence[int],
    omp: OMPCompaction,
    epsilon: float,
) -> _SupportFit:
    normalized = tuple(int(index) for index in indices)
    mass_fit = _fit_mass_state(
        dictionary, target_mass, normalized, omp, epsilon
    )
    design, compact_mass = _routing_design(
        dictionary, normalized, mass_fit.weights
    )
    value = solve_value_lsq(design, target_output, ridge=0.0)
    prediction = design @ value
    fit_sse, target_sse, relative = _relative_sse(
        prediction, target_output, epsilon
    )
    mass_ratio = compact_mass / target_mass
    mass_sse = float((mass_ratio.double() - 1.0).square().mean().item())
    return _SupportFit(
        indices=normalized,
        weights=mass_fit.weights.detach().clone(),
        beta=mass_fit.beta.detach().clone(),
        value=value.detach().clone(),
        fit_sse=fit_sse,
        fit_target_sse=target_sse,
        fit_relative_sse=relative,
        mass_sse_fit=mass_sse,
        mass_objective_sse_fit=mass_fit.residual_sse,
        mass_objective_target_sse_fit=mass_fit.target_sse,
        mass_objective_relative_sse_fit=mass_fit.relative_sse,
        design=design.detach().clone(),
    )


def _fp64_value_loss(
    design: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> float:
    design64 = design.double()
    target64 = target.double()
    value64 = torch.linalg.lstsq(design64, target64).solution
    if not bool(torch.isfinite(value64).all().item()):
        raise FloatingPointError("FP64 near-tie Value solve returned NaN or Inf")
    residual = design64 @ value64 - target64
    loss = float(
        residual.square().sum().item()
        / max(float(target64.square().sum().item()), epsilon)
    )
    if not math.isfinite(loss):
        raise FloatingPointError("FP64 near-tie loss is not finite")
    return loss


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Tie-aware ascending ranks, starting at one."""

    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        average = 0.5 * ((start + 1) + stop)
        for position in range(start, stop):
            ranks[order[position]] = average
        start = stop
    return ranks


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_rank = torch.tensor(_average_ranks(left), dtype=torch.float64)
    right_rank = torch.tensor(_average_ranks(right), dtype=torch.float64)
    left_rank = left_rank - left_rank.mean()
    right_rank = right_rank - right_rank.mean()
    denominator = left_rank.norm() * right_rank.norm()
    if float(denominator.item()) == 0.0:
        return 0.0
    return float((left_rank @ right_rank / denominator).item())


def _stable_mass_candidates(
    scores: torch.Tensor,
    selected: Sequence[int],
    pool_size: int,
) -> List[int]:
    masked = scores.detach().clone()
    if selected:
        selected_tensor = torch.tensor(
            tuple(selected), dtype=torch.long, device=masked.device
        )
        masked[selected_tensor] = -float("inf")
    remaining = masked.numel() - len(selected)
    count = min(int(pool_size), int(remaining))
    if count <= 0:
        return []
    # Stable sorting retains ascending token index for exactly equal scores.
    order = torch.argsort(masked, descending=True, stable=True)
    result = [int(index) for index in order[:count].tolist()]
    if any(not math.isfinite(float(masked[index].item())) for index in result):
        raise RuntimeError("candidate screen included an invalid mass score")
    return result


def _continue_mass_omp_order(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    initial_support: Sequence[int],
    maximum_budget: int,
    omp: OMPCompaction,
) -> Tuple[Tuple[int, ...], List[Dict]]:
    """Resume eager one-Key Mass-OMP from an already selected prefix.

    This deliberately recomputes the mass least-squares weights and residual
    at every step.  It must not reuse a suffix from another trajectory.  The
    candidate choice follows the controlled `OMPCompaction` path (`topk` with
    `k_choice=1`) so it can be checked against the canonical OMP order.
    """

    support = [int(index) for index in initial_support]
    if not support:
        raise ValueError("initial_support must contain the shared first Key")
    if len(set(support)) != len(support):
        raise ValueError("initial_support must contain unique Keys")
    if any(index < 0 or index >= dictionary.shape[1] for index in support):
        raise ValueError("initial_support contains an out-of-range Key")
    if len(support) > maximum_budget:
        raise ValueError("initial_support exceeds maximum_budget")

    records: List[Dict] = []
    while len(support) < maximum_budget:
        support_before = tuple(support)
        weights = _fit_mass_weights(dictionary, target_mass, support_before, omp)
        current_mass = dictionary[:, list(support_before)] @ weights.float()
        residual = target_mass - current_mass
        scores = dictionary.T @ residual
        masked = scores.detach().clone()
        selected_tensor = torch.tensor(
            support_before, dtype=torch.long, device=masked.device
        )
        masked[selected_tensor] = -float("inf")
        if not bool(torch.isfinite(masked).any().item()):
            raise RuntimeError("Mass-OMP continuation ran out of candidate Keys")
        # Match OMPCompaction._select_keys_omp for k_choice=1.
        _, chosen_tensor = torch.topk(masked, 1, largest=True)
        chosen = int(chosen_tensor.item())
        step = len(support_before) + 1
        support.append(chosen)
        records.append(
            {
                "step": int(step),
                "support_size_before": int(len(support_before)),
                "support_hash_before": support_digest(support_before),
                "selected_token_index": chosen,
                "support_hash_after": support_digest(support),
                "candidate_mass_score": float(scores[chosen].item()),
                "mass_residual_sse_before": float(
                    residual.double().square().sum().item()
                ),
                "mass_residual_l2_before": float(residual.double().norm().item()),
                "selection_rule": "mass_omp",
                "recomputed_from_current_support": True,
            }
        )
    return tuple(support), records


def _post_refit_mass_greedy_order(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    first_key: int,
    maximum_budget: int,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    progress: Optional[ProgressCallback],
) -> Tuple[Tuple[int, ...], List[Dict]]:
    """Select each next Key by its exact post-refit mass objective.

    Candidate screening is identical to controlled Mass-OMP, but every
    screened candidate is temporarily appended and all support weights are
    refitted before ranking.  The routine intentionally has no output target,
    so neither teacher Values nor held-out queries can influence the order.
    """

    support = [int(first_key)]
    records: List[Dict] = []
    while len(support) < maximum_budget:
        step = len(support) + 1
        support_before = tuple(support)
        current = _fit_mass_state(
            dictionary, target_mass, support_before, omp, config.epsilon
        )
        residual = target_mass - current.compact_mass.float()
        mass_scores_all = dictionary.T @ residual
        candidates = _stable_mass_candidates(
            mass_scores_all, support_before, config.candidate_pool_size
        )
        if not candidates:
            raise RuntimeError("Post-Refit Mass-Greedy ran out of candidate Keys")

        candidate_fits = {
            candidate: _fit_mass_state(
                dictionary,
                target_mass,
                (*support_before, candidate),
                omp,
                config.epsilon,
            )
            for candidate in candidates
        }
        mass_scores = [float(mass_scores_all[index].item()) for index in candidates]
        post_refit_losses = [
            candidate_fits[index].relative_sse for index in candidates
        ]
        correlation_order = sorted(
            range(len(candidates)),
            key=lambda position: (-mass_scores[position], candidates[position]),
        )
        post_refit_order = sorted(
            range(len(candidates)),
            key=lambda position: (
                post_refit_losses[position],
                candidates[position],
            ),
        )
        correlation_best_position = correlation_order[0]
        chosen_position = post_refit_order[0]
        chosen = candidates[chosen_position]
        correlation_best_loss = post_refit_losses[correlation_best_position]
        chosen_loss = post_refit_losses[chosen_position]
        local_improvement = correlation_best_loss - chosen_loss
        numerical_tolerance = config.epsilon * max(
            1.0, abs(correlation_best_loss), abs(chosen_loss)
        )
        if local_improvement < -numerical_tolerance:
            raise AssertionError(
                "Post-Refit Mass-Greedy selected a candidate worse than "
                "the correlation top-1 under the same refit objective"
            )

        correlation_rank_by_position = {
            position: rank
            for rank, position in enumerate(correlation_order, start=1)
        }
        post_refit_rank_by_position = {
            position: rank
            for rank, position in enumerate(post_refit_order, start=1)
        }
        spearman = _spearman(mass_scores, [-loss for loss in post_refit_losses])
        top1_agreement = chosen_position == correlation_best_position
        relative_improvement = local_improvement / max(
            correlation_best_loss, config.epsilon
        )
        for position, candidate in enumerate(candidates):
            candidate_fit = candidate_fits[candidate]
            records.append(
                {
                    "trajectory_method_id": config.post_refit_mass_method_id,
                    "candidate_audit_state": "post_refit_mass_greedy_path",
                    "step": int(step),
                    "support_size_before": int(len(support_before)),
                    "support_hash_before": support_digest(support_before),
                    "candidate_token_index": int(candidate),
                    "candidate_pool_size": int(len(candidates)),
                    "candidate_pool_requested": int(config.candidate_pool_size),
                    "candidate_mass_score": mass_scores[position],
                    "candidate_mass_rank": int(
                        correlation_rank_by_position[position]
                    ),
                    "mass_residual_sse_before": current.residual_sse,
                    "mass_residual_l2_before": math.sqrt(current.residual_sse),
                    "candidate_post_refit_mass_sse": candidate_fit.residual_sse,
                    "candidate_post_refit_mass_target_sse": candidate_fit.target_sse,
                    "candidate_post_refit_mass_relative_sse": candidate_fit.relative_sse,
                    "candidate_post_refit_mass_rank": int(
                        post_refit_rank_by_position[position]
                    ),
                    "selected_by_correlation": position == correlation_best_position,
                    "selected_by_post_refit_mass": position == chosen_position,
                    "correlation_top1_token_index": int(
                        candidates[correlation_best_position]
                    ),
                    "post_refit_mass_best_token_index": int(chosen),
                    "correlation_post_refit_mass_spearman": spearman,
                    "top1_agreement": bool(top1_agreement),
                    "correlation_top1_post_refit_mass_relative_sse": correlation_best_loss,
                    "local_post_refit_mass_improvement": max(
                        0.0, float(local_improvement)
                    ),
                    "local_post_refit_mass_improvement_relative": max(
                        0.0, float(relative_improvement)
                    ),
                    "mass_solver": "lstsq_clamp",
                    "value_solver": "not_used_during_selection",
                    "selection_split": "q_fit",
                    "output_aware": False,
                }
            )
        support.append(chosen)
        if progress is not None:
            progress(
                f"Post-Refit Mass-Greedy selected step={step}/{maximum_budget} "
                f"token={chosen} top1_agreement={top1_agreement} "
                f"local_mass_gain={max(0.0, local_improvement):.6g}"
            )

    return tuple(support), records


def _first_trajectory_record(
    method_id: str,
    first_key: int,
    target_mass: torch.Tensor,
    cutoff: Optional[int],
) -> Dict:
    """Record the shared canonical first Key once per emitted trajectory."""

    initial_sse = float(target_mass.double().square().sum().item())
    return {
        "trajectory_method_id": method_id,
        "step": 1,
        "support_size_before": 0,
        "support_hash_before": support_digest(()),
        "selected_token_index": int(first_key),
        "support_hash_after": support_digest((int(first_key),)),
        "candidate_mass_score": None,
        "mass_residual_sse_before": initial_sse,
        "mass_residual_l2_before": math.sqrt(initial_sse),
        "selection_rule": "shared_first_mass_omp",
        "recomputed_from_current_support": False,
        "output_aware": False,
        "hybrid_cutoff": cutoff,
        "is_post_switch_step": False,
        "selection_split": "q_fit",
    }


def _decorate_mass_trajectory_records(
    method_id: str,
    records: Sequence[Mapping],
    cutoff: Optional[int],
    selection_rule: str,
) -> List[Dict]:
    """Attach method-level Hybrid provenance to mass-continuation records."""

    decorated = []
    for row in records:
        decorated.append(
            {
                **dict(row),
                "trajectory_method_id": method_id,
                "selection_rule": selection_rule,
                "output_aware": False,
                "hybrid_cutoff": cutoff,
                "is_post_switch_step": (
                    cutoff is not None and int(row["step"]) > int(cutoff)
                ),
                "selection_split": "q_fit",
            }
        )
    return decorated


def _output_trajectory_records(
    method_id: str,
    first_key: int,
    order: Sequence[int],
    candidate_records: Sequence[Mapping],
    target_mass: torch.Tensor,
    maximum_budget: int,
    cutoff: Optional[int],
    selection_rule: str,
) -> List[Dict]:
    """Collapse the chosen Output-Greedy candidate at each step into a trace."""

    records = [_first_trajectory_record(method_id, first_key, target_mass, cutoff)]
    for step in range(2, maximum_budget + 1):
        selected = [
            row
            for row in candidate_records
            if int(row["step"]) == step and bool(row["selected_by_output"])
        ]
        if len(selected) != 1:
            raise AssertionError(
                f"expected one Output-Greedy selection at step {step}, got {len(selected)}"
            )
        row = selected[0]
        records.append(
            {
                "trajectory_method_id": method_id,
                "step": int(step),
                "support_size_before": int(row["support_size_before"]),
                "support_hash_before": row["support_hash_before"],
                "selected_token_index": int(row["candidate_token_index"]),
                "support_hash_after": support_digest(order[:step]),
                "candidate_mass_score": row["candidate_mass_score"],
                "candidate_output_loss_fit": row["candidate_output_loss_fit"],
                "candidate_output_rank": row["candidate_output_rank"],
                "mass_residual_sse_before": row["mass_residual_sse_before"],
                "mass_residual_l2_before": row["mass_residual_l2_before"],
                "selection_rule": selection_rule,
                "recomputed_from_current_support": True,
                "output_aware": True,
                "hybrid_cutoff": cutoff,
                "is_post_switch_step": False,
                "selection_split": "q_fit",
            }
        )
    return records


def _post_refit_mass_trajectory_records(
    method_id: str,
    first_key: int,
    order: Sequence[int],
    candidate_records: Sequence[Mapping],
    target_mass: torch.Tensor,
    maximum_budget: int,
) -> List[Dict]:
    """Collapse Post-Refit-Mass candidate evaluations into one trace row per step."""

    records = [_first_trajectory_record(method_id, first_key, target_mass, None)]
    for step in range(2, maximum_budget + 1):
        selected = [
            row
            for row in candidate_records
            if int(row["step"]) == step
            and bool(row["selected_by_post_refit_mass"])
        ]
        if len(selected) != 1:
            raise AssertionError(
                "expected one Post-Refit-Mass selection at step "
                f"{step}, got {len(selected)}"
            )
        row = selected[0]
        records.append(
            {
                "trajectory_method_id": method_id,
                "step": int(step),
                "support_size_before": int(row["support_size_before"]),
                "support_hash_before": row["support_hash_before"],
                "selected_token_index": int(row["candidate_token_index"]),
                "support_hash_after": support_digest(order[:step]),
                "candidate_mass_score": row["candidate_mass_score"],
                "candidate_post_refit_mass_relative_sse": row[
                    "candidate_post_refit_mass_relative_sse"
                ],
                "candidate_post_refit_mass_rank": row[
                    "candidate_post_refit_mass_rank"
                ],
                "correlation_top1_token_index": row[
                    "correlation_top1_token_index"
                ],
                "top1_agreement": row["top1_agreement"],
                "local_post_refit_mass_improvement": row[
                    "local_post_refit_mass_improvement"
                ],
                "local_post_refit_mass_improvement_relative": row[
                    "local_post_refit_mass_improvement_relative"
                ],
                "mass_residual_sse_before": row["mass_residual_sse_before"],
                "mass_residual_l2_before": row["mass_residual_l2_before"],
                "selection_rule": "post_refit_mass_greedy",
                "recomputed_from_current_support": True,
                "output_aware": False,
                "hybrid_cutoff": None,
                "is_post_switch_step": False,
                "selection_split": "q_fit",
            }
        )
    return records


def _output_greedy_order(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    first_key: int,
    maximum_budget: int,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    progress: Optional[ProgressCallback],
) -> Tuple[Tuple[int, ...], List[Dict]]:
    support = [int(first_key)]
    records: List[Dict] = []

    while len(support) < maximum_budget:
        step = len(support) + 1
        current = _fit_support(
            dictionary, target_mass, target_output, support, omp, config.epsilon
        )
        current_mass = (
            dictionary[:, list(support)] @ current.weights.float()
        )
        residual = target_mass - current_mass
        mass_residual_sse = float(residual.double().square().sum().item())
        mass_residual_l2 = float(residual.double().norm().item())
        mass_scores_all = dictionary.T @ residual
        candidates = _stable_mass_candidates(
            mass_scores_all, support, config.candidate_pool_size
        )
        if not candidates:
            raise RuntimeError("Output-Greedy ran out of candidate Keys")

        candidate_fits: Dict[int, _SupportFit] = {}
        for candidate in candidates:
            candidate_fits[candidate] = _fit_support(
                dictionary,
                target_mass,
                target_output,
                (*support, candidate),
                omp,
                config.epsilon,
            )

        mass_scores = [float(mass_scores_all[index].item()) for index in candidates]
        output_losses = [candidate_fits[index].fit_relative_sse for index in candidates]
        post_refit_mass_losses = [
            candidate_fits[index].mass_objective_relative_sse_fit
            for index in candidates
        ]
        mass_order = sorted(
            range(len(candidates)), key=lambda position: (-mass_scores[position], candidates[position])
        )
        post_refit_mass_order = sorted(
            range(len(candidates)),
            key=lambda position: (
                post_refit_mass_losses[position],
                candidates[position],
            ),
        )
        output_order = sorted(
            range(len(candidates)), key=lambda position: (output_losses[position], candidates[position])
        )
        mass_best_position = mass_order[0]
        best_position = output_order[0]
        second_position = output_order[1] if len(output_order) > 1 else output_order[0]
        best_loss = output_losses[best_position]
        second_loss = output_losses[second_position]
        absolute_margin = max(0.0, second_loss - best_loss)
        relative_margin = absolute_margin / max(abs(best_loss), config.epsilon)
        near_tie = len(output_order) > 1 and (
            relative_margin < config.near_tie_relative_tolerance
        )
        fp64_losses: Dict[int, float] = {}
        fp64_flipped = False
        if near_tie:
            for position in (best_position, second_position):
                candidate = candidates[position]
                fp64_losses[position] = _fp64_value_loss(
                    candidate_fits[candidate].design,
                    target_output,
                    config.epsilon,
                )
            fp64_best = fp64_losses[best_position]
            fp64_second = fp64_losses[second_position]
            fp64_relative_gap = abs(fp64_second - fp64_best) / max(
                min(abs(fp64_best), abs(fp64_second)), config.epsilon
            )
            if fp64_relative_gap <= config.near_tie_relative_tolerance:
                chosen_position = min(
                    (best_position, second_position),
                    key=lambda position: candidates[position],
                )
            else:
                chosen_position = min(
                    (best_position, second_position),
                    key=lambda position: (fp64_losses[position], candidates[position]),
                )
            fp64_flipped = chosen_position != best_position
        else:
            chosen_position = best_position

        chosen = candidates[chosen_position]
        output_rank_by_position = {
            position: rank for rank, position in enumerate(output_order, start=1)
        }
        mass_rank_by_position = {
            position: rank for rank, position in enumerate(mass_order, start=1)
        }
        post_refit_mass_rank_by_position = {
            position: rank
            for rank, position in enumerate(post_refit_mass_order, start=1)
        }
        spearman = _spearman(mass_scores, [-loss for loss in output_losses])
        mass_best_output_rank = output_rank_by_position[mass_best_position]
        top1_agreement = candidates[mass_best_position] == chosen
        # Regret is defined against the minimum FP32 candidate loss.  A
        # near-tie may be resolved by the FP64 check in favor of the initial
        # runner-up, but that numerical guard must not make regret negative.
        regret = max(
            0.0,
            output_losses[mass_best_position] - min(output_losses),
        )
        support_before = tuple(support)
        for position, candidate in enumerate(candidates):
            records.append(
                {
                    "trajectory_method_id": config.output_method_id,
                    "candidate_audit_state": "output_greedy_path",
                    "step": int(step),
                    "support_size_before": int(len(support_before)),
                    "support_hash_before": support_digest(support_before),
                    "candidate_token_index": int(candidate),
                    "candidate_pool_size": int(len(candidates)),
                    "candidate_pool_requested": int(config.candidate_pool_size),
                    "candidate_mass_score": mass_scores[position],
                    "mass_residual_sse_before": mass_residual_sse,
                    "mass_residual_l2_before": mass_residual_l2,
                    "candidate_mass_rank": int(mass_rank_by_position[position]),
                    "candidate_post_refit_mass_sse": candidate_fits[
                        candidate
                    ].mass_objective_sse_fit,
                    "candidate_post_refit_mass_target_sse": candidate_fits[
                        candidate
                    ].mass_objective_target_sse_fit,
                    "candidate_post_refit_mass_relative_sse": post_refit_mass_losses[
                        position
                    ],
                    "candidate_post_refit_mass_rank": int(
                        post_refit_mass_rank_by_position[position]
                    ),
                    "candidate_output_loss_fit": output_losses[position],
                    "candidate_output_rank": int(output_rank_by_position[position]),
                    "candidate_fp64_top2_loss": fp64_losses.get(position),
                    "selected_by_mass": position == mass_best_position,
                    "selected_by_post_refit_mass": (
                        position == post_refit_mass_order[0]
                    ),
                    "selected_by_output": position == chosen_position,
                    "mass_best_token_index": int(candidates[mass_best_position]),
                    "output_best_token_index": int(chosen),
                    "mass_output_spearman": spearman,
                    "top1_agreement": bool(top1_agreement),
                    "mass_best_output_rank": int(mass_best_output_rank),
                    "mass_to_output_regret": float(regret),
                    "output_selection_margin": float(absolute_margin),
                    "relative_output_selection_margin": float(relative_margin),
                    "near_tie": bool(near_tie),
                    "fp64_top2_flipped": bool(fp64_flipped),
                    "mass_solver": "lstsq_clamp",
                    "value_solver": "ordinary_lstsq",
                    "selection_split": "q_fit",
                }
            )
        support.append(chosen)
        if progress is not None:
            progress(
                f"Output-Greedy selected step={step}/{maximum_budget} "
                f"token={chosen} spearman={spearman:.4f} "
                f"top1_agreement={top1_agreement}"
            )

    return tuple(support), records


def _test_metrics(
    problem: OutputGreedyProblem,
    fit: _SupportFit,
    epsilon: float,
) -> Dict:
    residual_sse = 0.0
    target_sse = 0.0
    mass_error_sse = 0.0
    query_count = 0
    per_query_errors: List[torch.Tensor] = []
    cosines: List[torch.Tensor] = []
    last_token_errors: List[float] = []
    question_ids = set()
    query_head_ids = set()

    for group in problem.test_query_groups:
        question_ids.add(group.question_id)
        for local_head, query_head_id in enumerate(group.query_head_indices):
            query_head_ids.add(int(query_head_id))
            queries = group.queries[local_head]
            dictionary, full_mass = _positive_dictionary(queries, problem.full_k)
            target = (dictionary / full_mass.unsqueeze(1)) @ problem.full_v.float()
            design, compact_mass = _routing_design(
                dictionary, fit.indices, fit.weights
            )
            prediction = design @ fit.value.float()
            residual = prediction.double() - target.double()
            residual_sse += float(residual.square().sum().item())
            target_sse += float(target.double().square().sum().item())
            mass_ratio = compact_mass / full_mass
            mass_error_sse += float(
                (mass_ratio.double() - 1.0).square().sum().item()
            )
            query_count += int(queries.shape[0])
            per_query = residual.square().sum(dim=1) / (
                target.double().square().sum(dim=1) + epsilon
            )
            per_query_errors.append(per_query.detach().cpu())
            cosines.append(
                F.cosine_similarity(
                    prediction.float(), target.float(), dim=1, eps=1e-8
                ).detach().cpu()
            )
            last_token_errors.append(
                float(per_query[int(group.last_question_token_index)].item())
            )

    if query_count == 0:
        return {
            "l_output_test": None,
            "mass_sse_test": None,
            "num_test_queries": 0,
            "num_test_questions": 0,
            "num_test_query_heads": 0,
            "mean_per_query_relative_squared_error": None,
            "median_per_query_relative_squared_error": None,
            "p90_per_query_relative_squared_error": None,
            "max_per_query_relative_squared_error": None,
            "mean_last_question_token_error": None,
            "output_cosine_similarity": None,
        }

    per_query = torch.cat(per_query_errors).double()
    cosine = torch.cat(cosines).double()
    return {
        "l_output_test": residual_sse / max(target_sse, epsilon),
        "test_output_sse": residual_sse,
        "test_target_sse": target_sse,
        "mass_sse_test": mass_error_sse / query_count,
        "num_test_queries": int(query_count),
        "num_test_questions": int(len(question_ids)),
        "num_test_query_heads": int(len(query_head_ids)),
        "mean_per_query_relative_squared_error": float(per_query.mean().item()),
        "median_per_query_relative_squared_error": float(per_query.median().item()),
        "p90_per_query_relative_squared_error": float(
            torch.quantile(per_query, 0.9).item()
        ),
        "max_per_query_relative_squared_error": float(per_query.max().item()),
        "mean_last_question_token_error": float(
            sum(last_token_errors) / len(last_token_errors)
        ),
        "output_cosine_similarity": float(cosine.mean().item()),
    }


def _method_record(
    problem: OutputGreedyProblem,
    method_id: str,
    method_name: str,
    budget: int,
    fit: _SupportFit,
    qfit_digest: str,
    qfit_multiset_digest: str,
    epsilon: float,
    hybrid_cutoff: Optional[int] = None,
    is_full_output_greedy: bool = False,
    is_post_refit_mass_greedy: bool = False,
) -> Dict:
    test = _test_metrics(problem, fit, epsilon)
    l_test = test["l_output_test"]
    return {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "method_id": method_id,
        "method": method_name,
        "budget_tokens": int(budget),
        "support_hash": support_digest(fit.indices),
        "support_indices": ",".join(str(index) for index in fit.indices),
        "qfit_digest": qfit_digest,
        "qfit_multiset_digest": qfit_multiset_digest,
        "l_output_fit": fit.fit_relative_sse,
        "fit_output_sse": fit.fit_sse,
        "fit_target_sse": fit.fit_target_sse,
        "l_output_test": l_test,
        "generalization_gap": (
            None if l_test is None else float(l_test - fit.fit_relative_sse)
        ),
        "mass_sse_fit": fit.mass_sse_fit,
        "mass_objective_sse_fit": fit.mass_objective_sse_fit,
        "mass_objective_target_sse_fit": fit.mass_objective_target_sse_fit,
        "mass_objective_relative_sse_fit": fit.mass_objective_relative_sse_fit,
        **test,
        "mass_solver": "lstsq_clamp",
        "value_solver": "ordinary_lstsq",
        "ridge": 0.0,
        "selection_split": "q_fit",
        "evaluation_split": "q_test",
        "heldout_after_qfit_frozen": True,
        "strict_elastic": False,
        "budget_specific_beta": True,
        "budget_specific_value": True,
        "hybrid_cutoff": hybrid_cutoff,
        "is_full_output_greedy": bool(is_full_output_greedy),
        "is_post_refit_mass_greedy": bool(is_post_refit_mass_greedy),
        "is_hybrid": hybrid_cutoff is not None,
        "post_switch_evaluation": (
            hybrid_cutoff is not None and int(budget) > int(hybrid_cutoff)
        ),
    }


def _support_overlap_records(
    problem: OutputGreedyProblem,
    mass_order: Sequence[int],
    output_order: Sequence[int],
    budgets: Sequence[int],
) -> List[Dict]:
    if mass_order[0] != output_order[0]:
        raise AssertionError("the two methods must share their first Key")
    maximum = min(len(mass_order), len(output_order))
    rows: List[Dict] = []
    conditional_values = []
    same_next_values = []
    for depth in range(2, maximum + 1):
        intersection = len(set(mass_order[:depth]) & set(output_order[:depth]))
        conditional = (intersection - 1) / (depth - 1)
        conditional_values.append(conditional)
        same_next = mass_order[depth - 1] == output_order[depth - 1]
        same_next_values.append(float(same_next))
        rows.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "depth": int(depth),
                "is_reported_budget": depth in set(budgets),
                "intersection_size": int(intersection),
                "prefix_overlap": intersection / depth,
                "conditional_prefix_overlap": conditional,
                "same_next": bool(same_next),
                "mass_support_hash": support_digest(mass_order[:depth]),
                "output_support_hash": support_digest(output_order[:depth]),
                "shared_first_key": int(mass_order[0]),
            }
        )
    ao32 = sum(conditional_values) / len(conditional_values)
    same_next_rate = sum(same_next_values) / len(same_next_values)
    for row in rows:
        row["ao_at_max_budget"] = ao32
        row["ao_at_32"] = ao32 if maximum == 32 else None
        row["average_conditional_prefix_overlap"] = ao32
        row["same_next_rate"] = same_next_rate
        row["forced_shared_first_excluded"] = True
    return rows


def run_output_greedy_audit(
    problem: OutputGreedyProblem,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    progress: Optional[ProgressCallback] = None,
) -> OutputGreedyResult:
    """Run both Q-fit Key trajectories, freeze them, then evaluate Q-test."""

    maximum_budget = config.budgets[-1]
    if maximum_budget > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    required_omp = {
        "nnls_iters": 0,
        "k_choice": 1,
        "nnls_interval": 1,
        "drop_key_beta_cutoff": None,
        "progressive_schedule": None,
        "use_abs_corr": False,
        "normalize_exp_scores": False,
    }
    for field_name, expected in required_omp.items():
        if getattr(omp, field_name) != expected:
            raise ValueError(
                f"controlled audit requires omp.{field_name}={expected!r}"
            )

    dictionary, target_mass = _positive_dictionary(
        problem.q_fit, problem.full_k, problem.attention_bias_fit
    )
    target_output = (dictionary / target_mass.unsqueeze(1)) @ problem.full_v.float()
    qfit_hash = tensor_digest(problem.q_fit)
    qfit_multiset_hash = tensor_row_multiset_digest(problem.q_fit)
    if progress is not None:
        progress("selecting canonical Mass-OMP order")
    mass_order = tuple(
        omp.get_full_selection_order(
            # Keep the canonical Mass-OMP path in the same FP32 dictionary
            # domain used by candidate screening, beta fitting, and Hybrid
            # continuation.  This makes the continuation equivalence check a
            # real algorithmic invariant rather than a BF16-matmul artifact.
            problem.full_k.float(),
            problem.q_fit.float(),
            max_keys=maximum_budget,
            attention_bias=problem.attention_bias_fit,
        )
    )
    if len(mass_order) != maximum_budget or len(set(mass_order)) != maximum_budget:
        raise RuntimeError("Mass-OMP did not return a unique full-length order")

    continued_mass_order, mass_tail_records = _continue_mass_omp_order(
        dictionary,
        target_mass,
        mass_order[:1],
        maximum_budget,
        omp,
    )
    if continued_mass_order != mass_order:
        raise RuntimeError(
            "Mass-OMP continuation from the canonical first Key did not "
            "reproduce the canonical Mass-OMP order"
        )

    post_refit_mass_order: Optional[Tuple[int, ...]] = None
    mass_refit_candidate_records: List[Dict] = []
    if config.include_post_refit_mass_greedy:
        if progress is not None:
            progress("selecting mass-screened Post-Refit Mass-Greedy order")
        post_refit_mass_order, mass_refit_candidate_records = (
            _post_refit_mass_greedy_order(
                dictionary,
                target_mass,
                first_key=mass_order[0],
                maximum_budget=maximum_budget,
                omp=omp,
                config=config,
                progress=progress,
            )
        )
        if len(set(post_refit_mass_order)) != maximum_budget:
            raise RuntimeError("Post-Refit Mass-Greedy returned duplicate Keys")

    if progress is not None:
        progress("selecting mass-screened Output-Greedy order")
    output_order, candidate_records = _output_greedy_order(
        dictionary,
        target_mass,
        target_output,
        first_key=mass_order[0],
        maximum_budget=maximum_budget,
        omp=omp,
        config=config,
        progress=progress,
    )
    if len(set(output_order)) != maximum_budget:
        raise RuntimeError("Output-Greedy returned duplicate Keys")

    hybrid_orders: Dict[str, Tuple[int, ...]] = {}
    hybrid_tail_records: Dict[str, List[Dict]] = {}
    for cutoff in config.hybrid_cutoffs:
        method_id = config.hybrid_method_id(cutoff)
        hybrid_order, tail_records = _continue_mass_omp_order(
            dictionary,
            target_mass,
            output_order[:cutoff],
            maximum_budget,
            omp,
        )
        if hybrid_order[:cutoff] != output_order[:cutoff]:
            raise AssertionError("Hybrid Output-Greedy prefix changed unexpectedly")
        if len(set(hybrid_order)) != maximum_budget:
            raise RuntimeError("Hybrid trajectory returned duplicate Keys")
        hybrid_orders[method_id] = hybrid_order
        hybrid_tail_records[method_id] = tail_records

    states: Dict[Tuple[str, int], _SupportFit] = {}
    method_records: List[Dict] = []
    method_specs = [
        (MASS_METHOD_ID, MASS_METHOD_NAME, mass_order, None, False, False)
    ]
    if post_refit_mass_order is not None:
        method_specs.append(
            (
                config.post_refit_mass_method_id,
                config.post_refit_mass_method_name,
                post_refit_mass_order,
                None,
                False,
                True,
            )
        )
    method_specs.extend(
        (
            config.hybrid_method_id(cutoff),
            config.hybrid_method_name(cutoff),
            hybrid_orders[config.hybrid_method_id(cutoff)],
            cutoff,
            False,
            False,
        )
        for cutoff in config.hybrid_cutoffs
    )
    method_specs.append(
        (
            config.output_method_id,
            config.output_method_name,
            output_order,
            None,
            True,
            False,
        )
    )
    for (
        method_id,
        method_name,
        order,
        hybrid_cutoff,
        is_full_output_greedy,
        is_post_refit_mass_greedy,
    ) in method_specs:
        if order is None:
            raise AssertionError("enabled method is missing its selection order")
        for budget in config.budgets:
            fit = _fit_support(
                dictionary,
                target_mass,
                target_output,
                order[:budget],
                omp,
                config.epsilon,
            )
            states[(method_id, budget)] = fit
            method_records.append(
                _method_record(
                    problem,
                    method_id,
                    method_name,
                    budget,
                    fit,
                    qfit_hash,
                    qfit_multiset_hash,
                    config.epsilon,
                    hybrid_cutoff=hybrid_cutoff,
                    is_full_output_greedy=is_full_output_greedy,
                    is_post_refit_mass_greedy=is_post_refit_mass_greedy,
                )
            )

    trajectory_records = [
        _first_trajectory_record(
            MASS_METHOD_ID, mass_order[0], target_mass, cutoff=None
        ),
        *_decorate_mass_trajectory_records(
            MASS_METHOD_ID,
            mass_tail_records,
            cutoff=None,
            selection_rule="mass_omp",
        ),
        *(
            _post_refit_mass_trajectory_records(
                config.post_refit_mass_method_id,
                mass_order[0],
                post_refit_mass_order,
                mass_refit_candidate_records,
                target_mass,
                maximum_budget,
            )
            if post_refit_mass_order is not None
            else []
        ),
        *_output_trajectory_records(
            config.output_method_id,
            mass_order[0],
            output_order,
            candidate_records,
            target_mass,
            maximum_budget,
            cutoff=None,
            selection_rule="output_greedy",
        ),
    ]
    for cutoff in config.hybrid_cutoffs:
        method_id = config.hybrid_method_id(cutoff)
        hybrid_order = hybrid_orders[method_id]
        trajectory_records.extend(
            _output_trajectory_records(
                method_id,
                mass_order[0],
                hybrid_order,
                candidate_records,
                target_mass,
                cutoff,
                cutoff=cutoff,
                selection_rule="output_greedy_prefix_reused",
            )
        )
        trajectory_records.extend(
            _decorate_mass_trajectory_records(
                method_id,
                hybrid_tail_records[method_id],
                cutoff=cutoff,
                selection_rule="mass_omp_tail",
            )
        )

    overlap = _support_overlap_records(
        problem, mass_order, output_order, config.budgets
    )
    common = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "qfit_digest": qfit_hash,
        "qfit_multiset_digest": qfit_multiset_hash,
    }
    candidate_records = [{**common, **row} for row in candidate_records]
    mass_refit_candidate_records = [
        {**common, **row} for row in mass_refit_candidate_records
    ]
    trajectory_records = [{**common, **row} for row in trajectory_records]
    diagnostics = {
        **common,
        "mass_method_id": MASS_METHOD_ID,
        "output_method_id": config.output_method_id,
        "post_refit_mass_method_id": (
            config.post_refit_mass_method_id
            if config.include_post_refit_mass_greedy
            else None
        ),
        "candidate_pool_size": config.candidate_pool_size,
        "mass_selection_precision": "fp32_dictionary",
        "hybrid_cutoffs": list(config.hybrid_cutoffs),
        "hybrid_method_ids": [
            config.hybrid_method_id(cutoff) for cutoff in config.hybrid_cutoffs
        ],
        "maximum_budget": maximum_budget,
        "candidate_evaluation_count": len(candidate_records),
        "mass_refit_candidate_evaluation_count": len(
            mass_refit_candidate_records
        ),
        "trajectory_record_count": len(trajectory_records),
        "shared_first_key": int(mass_order[0]),
        "mass_order_unique": len(set(mass_order)) == maximum_budget,
        "output_order_unique": len(set(output_order)) == maximum_budget,
        "post_refit_mass_order_unique": (
            None
            if post_refit_mass_order is None
            else len(set(post_refit_mass_order)) == maximum_budget
        ),
        "mass_continuation_matches_canonical": True,
        "hybrid_orders_unique": all(
            len(set(order)) == maximum_budget
            for order in hybrid_orders.values()
        ),
        "qtest_read_only_after_qfit_freeze": True,
        "strict_elastic": False,
        "scalar_records_only": True,
    }
    return OutputGreedyResult(
        method_records=method_records,
        candidate_records=candidate_records,
        mass_refit_candidate_records=mass_refit_candidate_records,
        trajectory_records=trajectory_records,
        support_overlap=overlap,
        diagnostics=diagnostics,
        orders={
            MASS_METHOD_ID: mass_order,
            **(
                {config.post_refit_mass_method_id: post_refit_mass_order}
                if post_refit_mass_order is not None
                else {}
            ),
            **hybrid_orders,
            config.output_method_id: output_order,
        },
        states=states,
    )


def _group_rows(rows: Iterable[Mapping], fields: Sequence[str]) -> Dict[Tuple, List[Mapping]]:
    grouped: Dict[Tuple, List[Mapping]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        grouped.setdefault(key, []).append(row)
    return grouped


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return None if not finite else float(median(finite))


def build_output_greedy_paired_summary(
    method_records: Sequence[Mapping],
    candidate_records: Sequence[Mapping],
    support_overlap: Sequence[Mapping],
) -> List[Dict]:
    """Build exact pairs, seed head-medians, and per-budget seed-direction rows."""

    unit_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
    )
    paired_fields = (*unit_fields, "budget_tokens")
    method_groups = _group_rows(method_records, paired_fields)
    overlap_lookup = {
        tuple(row.get(field) for field in unit_fields) + (int(row["depth"]),): row
        for row in support_overlap
        if row.get("is_reported_budget")
    }
    step_rows = [row for row in candidate_records if int(row["candidate_mass_rank"]) == 1]
    candidate_by_unit = _group_rows(step_rows, unit_fields)
    pair_rows: List[Dict] = []
    for key, rows in sorted(method_groups.items(), key=lambda item: str(item[0])):
        by_method = {str(row["method_id"]): row for row in rows}
        output_ids = [method_id for method_id in by_method if method_id.startswith("output_greedy_top")]
        if MASS_METHOD_ID not in by_method or len(output_ids) != 1:
            continue
        mass = by_method[MASS_METHOD_ID]
        output = by_method[output_ids[0]]
        mass_test = mass.get("l_output_test")
        output_test = output.get("l_output_test")
        delta_test = None if mass_test is None or output_test is None else float(output_test) - float(mass_test)
        delta_test_relative = (
            None
            if delta_test is None
            else delta_test / max(float(mass_test), 1e-12)
        )
        unit_key = key[:-1]
        overlap = overlap_lookup.get(tuple(key))
        candidate = candidate_by_unit.get(unit_key, [])
        pair_rows.append(
            {
                "record_type": "pair_unit",
                **{field: value for field, value in zip(paired_fields, key)},
                "mass_method_id": MASS_METHOD_ID,
                "output_method_id": output_ids[0],
                "mass_l_output_fit": mass["l_output_fit"],
                "output_l_output_fit": output["l_output_fit"],
                "delta_output_fit": float(output["l_output_fit"]) - float(mass["l_output_fit"]),
                "delta_output_fit_relative": (
                    float(output["l_output_fit"]) - float(mass["l_output_fit"])
                ) / max(float(mass["l_output_fit"]), 1e-12),
                "mass_l_output_test": mass_test,
                "output_l_output_test": output_test,
                "delta_output_test": delta_test,
                "delta_output_test_relative": delta_test_relative,
                "delta_mass_sse_fit": float(output["mass_sse_fit"]) - float(mass["mass_sse_fit"]),
                "delta_mass_sse_test": (
                    None
                    if mass.get("mass_sse_test") is None or output.get("mass_sse_test") is None
                    else float(output["mass_sse_test"]) - float(mass["mass_sse_test"])
                ),
                "prefix_overlap": None if overlap is None else overlap["prefix_overlap"],
                "conditional_prefix_overlap": None if overlap is None else overlap["conditional_prefix_overlap"],
                "ao_at_max_budget": None if overlap is None else overlap["ao_at_max_budget"],
                "same_next_rate": None if overlap is None else overlap["same_next_rate"],
                "median_mass_output_spearman": _median(row["mass_output_spearman"] for row in candidate),
                "top1_agreement_rate": (
                    None if not candidate else sum(bool(row["top1_agreement"]) for row in candidate) / len(candidate)
                ),
                "median_mass_best_output_rank": _median(row["mass_best_output_rank"] for row in candidate),
                "median_mass_to_output_regret": _median(row["mass_to_output_regret"] for row in candidate),
                "paired": True,
            }
        )

    seed_fields = ("sample_id", "dataset_index", "layer_id", "fit_seed", "budget_tokens")
    seed_rows: List[Dict] = []
    for key, rows in sorted(_group_rows(pair_rows, seed_fields).items(), key=lambda item: str(item[0])):
        seed_rows.append(
            {
                "record_type": "seed_head_median",
                **{field: value for field, value in zip(seed_fields, key)},
                "paired_head_count": len(rows),
                "head_median_delta_output_fit_relative": _median(row["delta_output_fit_relative"] for row in rows),
                "head_median_delta_output_test_relative": _median(row["delta_output_test_relative"] for row in rows),
                "head_median_conditional_prefix_overlap": _median(row["conditional_prefix_overlap"] for row in rows),
                "head_median_ao_at_max_budget": _median(row["ao_at_max_budget"] for row in rows),
                "head_median_mass_output_spearman": _median(row["median_mass_output_spearman"] for row in rows),
            }
        )

    budget_fields = ("sample_id", "dataset_index", "layer_id", "budget_tokens")
    budget_rows: List[Dict] = []
    for key, rows in sorted(_group_rows(seed_rows, budget_fields).items(), key=lambda item: str(item[0])):
        test_deltas = [row["head_median_delta_output_test_relative"] for row in rows]
        negative = sum(value is not None and value < 0 for value in test_deltas)
        budget_rows.append(
            {
                "record_type": "budget_seed_summary",
                **{field: value for field, value in zip(budget_fields, key)},
                "seed_count": len(rows),
                "negative_test_seed_count": int(negative),
                "at_least_two_of_three_test_directions_negative": len(rows) == 3 and negative >= 2,
                "median_seed_head_median_delta_output_fit_relative": _median(row["head_median_delta_output_fit_relative"] for row in rows),
                "median_seed_head_median_delta_output_test_relative": _median(test_deltas),
                "median_seed_head_median_conditional_prefix_overlap": _median(row["head_median_conditional_prefix_overlap"] for row in rows),
                "median_seed_head_median_ao_at_max_budget": _median(row["head_median_ao_at_max_budget"] for row in rows),
                "median_seed_head_median_mass_output_spearman": _median(row["head_median_mass_output_spearman"] for row in rows),
            }
        )
    return [*pair_rows, *seed_rows, *budget_rows]


def _relative_gain(
    baseline: Optional[float],
    candidate: Optional[float],
    epsilon: float,
) -> Optional[float]:
    if baseline is None or candidate is None:
        return None
    return (float(baseline) - float(candidate)) / max(
        float(baseline), epsilon
    )


def _prefix_overlap(left: Mapping, right: Mapping) -> Optional[float]:
    """Return set overlap for two equal-budget method records."""

    left_text = left.get("support_indices")
    right_text = right.get("support_indices")
    if left_text is None or right_text is None:
        return None
    left_indices = {int(value) for value in str(left_text).split(",") if value}
    right_indices = {int(value) for value in str(right_text).split(",") if value}
    if not left_indices and not right_indices:
        return 1.0
    return len(left_indices & right_indices) / max(len(left_indices | right_indices), 1)


def build_mass_selector_gap_summary(
    method_records: Sequence[Mapping],
    mass_refit_candidate_records: Sequence[Mapping],
    full_gain_min_relative: float = HYBRID_FULL_GAIN_MIN_RELATIVE,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Decompose Output-Greedy headroom into proxy and objective gaps."""

    if full_gain_min_relative <= 0 or epsilon <= 0:
        raise ValueError("selector-gap tolerances must be positive")
    unit_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
    )
    paired_fields = (*unit_fields, "budget_tokens")
    method_groups = _group_rows(method_records, paired_fields)
    chosen_refit_rows = [
        row
        for row in mass_refit_candidate_records
        if bool(row.get("selected_by_post_refit_mass"))
    ]
    candidate_by_unit = _group_rows(chosen_refit_rows, unit_fields)

    pair_rows: List[Dict] = []
    for key, rows in sorted(method_groups.items(), key=lambda item: str(item[0])):
        by_method = {str(row["method_id"]): row for row in rows}
        post_refit_ids = [
            method_id
            for method_id in by_method
            if method_id.startswith("post_refit_mass_greedy_top")
        ]
        output_ids = [
            method_id
            for method_id in by_method
            if method_id.startswith("output_greedy_top")
        ]
        if (
            MASS_METHOD_ID not in by_method
            or len(post_refit_ids) != 1
            or len(output_ids) != 1
        ):
            continue
        mass = by_method[MASS_METHOD_ID]
        post_refit = by_method[post_refit_ids[0]]
        output = by_method[output_ids[0]]
        budget = int(key[-1])
        unit_key = key[:-1]
        candidate_steps = [
            row
            for row in candidate_by_unit.get(unit_key, [])
            if int(row["step"]) <= budget
        ]

        mass_test = mass.get("l_output_test")
        post_refit_test = post_refit.get("l_output_test")
        output_test = output.get("l_output_test")
        output_gain_test = _relative_gain(mass_test, output_test, epsilon)
        post_refit_gain_test = _relative_gain(
            mass_test, post_refit_test, epsilon
        )
        output_gain_fit = _relative_gain(
            mass.get("l_output_fit"), output.get("l_output_fit"), epsilon
        )
        post_refit_gain_fit = _relative_gain(
            mass.get("l_output_fit"), post_refit.get("l_output_fit"), epsilon
        )
        mass_objective_gain_fit = _relative_gain(
            mass.get("mass_objective_relative_sse_fit"),
            post_refit.get("mass_objective_relative_sse_fit"),
            epsilon,
        )
        pair_rows.append(
            {
                "record_type": "selector_gap_pair_unit",
                **{field: value for field, value in zip(paired_fields, key)},
                "mass_method_id": MASS_METHOD_ID,
                "post_refit_mass_method_id": post_refit_ids[0],
                "output_method_id": output_ids[0],
                "mass_l_output_fit": mass.get("l_output_fit"),
                "post_refit_mass_l_output_fit": post_refit.get("l_output_fit"),
                "output_l_output_fit": output.get("l_output_fit"),
                "mass_l_output_test": mass_test,
                "post_refit_mass_l_output_test": post_refit_test,
                "output_l_output_test": output_test,
                "full_output_gain_fit_relative": output_gain_fit,
                "post_refit_mass_gain_fit_relative": post_refit_gain_fit,
                "full_output_gain_test_relative": output_gain_test,
                "post_refit_mass_gain_test_relative": post_refit_gain_test,
                "mass_objective_gain_fit_relative": mass_objective_gain_fit,
                "mass_mass_objective_relative_sse_fit": mass.get(
                    "mass_objective_relative_sse_fit"
                ),
                "post_refit_mass_objective_relative_sse_fit": post_refit.get(
                    "mass_objective_relative_sse_fit"
                ),
                "output_mass_objective_relative_sse_fit": output.get(
                    "mass_objective_relative_sse_fit"
                ),
                "mass_post_refit_prefix_overlap": _prefix_overlap(
                    mass, post_refit
                ),
                "post_refit_output_prefix_overlap": _prefix_overlap(
                    post_refit, output
                ),
                "mass_output_prefix_overlap": _prefix_overlap(mass, output),
                "post_refit_mass_beats_mass_output_test": (
                    post_refit_gain_test is not None
                    and post_refit_gain_test > 0.0
                ),
                "mass_fit_improvement_translates_to_output_test": (
                    mass_objective_gain_fit is not None
                    and mass_objective_gain_fit > 0.0
                    and post_refit_gain_test is not None
                    and post_refit_gain_test > 0.0
                ),
                "prm_selected_step_count": len(candidate_steps),
                "prm_correlation_top1_agreement_rate": (
                    None
                    if not candidate_steps
                    else sum(bool(row["top1_agreement"]) for row in candidate_steps)
                    / len(candidate_steps)
                ),
                "prm_median_local_mass_improvement_relative": _median(
                    row.get("local_post_refit_mass_improvement_relative")
                    for row in candidate_steps
                ),
                "paired": True,
            }
        )

    seed_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "budget_tokens",
    )
    seed_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(pair_rows, seed_fields).items(), key=lambda item: str(item[0])
    ):
        full_gain = _median(
            row.get("full_output_gain_test_relative") for row in rows
        )
        post_refit_gain = _median(
            row.get("post_refit_mass_gain_test_relative") for row in rows
        )
        denominator_valid = (
            full_gain is not None and full_gain > full_gain_min_relative
        )
        seed_rows.append(
            {
                "record_type": "selector_gap_seed_head_median",
                **{field: value for field, value in zip(seed_fields, key)},
                "paired_head_count": len(rows),
                "head_median_full_output_gain_fit_relative": _median(
                    row.get("full_output_gain_fit_relative") for row in rows
                ),
                "head_median_post_refit_mass_gain_fit_relative": _median(
                    row.get("post_refit_mass_gain_fit_relative") for row in rows
                ),
                "head_median_full_output_gain_test_relative": full_gain,
                "head_median_post_refit_mass_gain_test_relative": post_refit_gain,
                "head_median_mass_objective_gain_fit_relative": _median(
                    row.get("mass_objective_gain_fit_relative") for row in rows
                ),
                "proxy_recovery_denominator_valid": denominator_valid,
                "proxy_recovery_test": (
                    None
                    if not denominator_valid or post_refit_gain is None
                    else post_refit_gain / full_gain
                ),
                "post_refit_mass_gain_positive": (
                    post_refit_gain is not None and post_refit_gain > 0.0
                ),
                "head_median_mass_post_refit_prefix_overlap": _median(
                    row.get("mass_post_refit_prefix_overlap") for row in rows
                ),
                "head_median_post_refit_output_prefix_overlap": _median(
                    row.get("post_refit_output_prefix_overlap") for row in rows
                ),
                "head_median_prm_correlation_top1_agreement_rate": _median(
                    row.get("prm_correlation_top1_agreement_rate") for row in rows
                ),
                "head_median_prm_local_mass_improvement_relative": _median(
                    row.get("prm_median_local_mass_improvement_relative")
                    for row in rows
                ),
                "mass_fit_translation_head_count": sum(
                    bool(row["mass_fit_improvement_translates_to_output_test"])
                    for row in rows
                ),
            }
        )

    budget_fields = ("sample_id", "dataset_index", "layer_id", "budget_tokens")
    budget_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(seed_rows, budget_fields).items(), key=lambda item: str(item[0])
    ):
        valid_recoveries = [
            row["proxy_recovery_test"]
            for row in rows
            if row.get("proxy_recovery_test") is not None
        ]
        median_recovery = _median(valid_recoveries)
        budget = int(key[-1])
        if budget != 16:
            classification = "not_primary_budget"
        elif len(valid_recoveries) < 2:
            classification = "inconclusive_no_full_og_gap"
        elif median_recovery is not None and median_recovery >= 0.70:
            classification = "correlation_proxy_dominated"
        elif median_recovery is not None and median_recovery <= 0.30:
            classification = "mass_output_objective_dominated"
        else:
            classification = "mixed_proxy_and_objective_gap"
        budget_rows.append(
            {
                "record_type": "selector_gap_budget_seed_summary",
                **{field: value for field, value in zip(budget_fields, key)},
                "seed_count": len(rows),
                "valid_proxy_recovery_seed_count": len(valid_recoveries),
                "positive_post_refit_mass_gain_seed_count": sum(
                    bool(row["post_refit_mass_gain_positive"]) for row in rows
                ),
                "median_seed_head_median_full_output_gain_test_relative": _median(
                    row.get("head_median_full_output_gain_test_relative")
                    for row in rows
                ),
                "median_seed_head_median_post_refit_mass_gain_test_relative": _median(
                    row.get("head_median_post_refit_mass_gain_test_relative")
                    for row in rows
                ),
                "median_seed_proxy_recovery_test": median_recovery,
                "median_seed_head_median_mass_objective_gain_fit_relative": _median(
                    row.get("head_median_mass_objective_gain_fit_relative")
                    for row in rows
                ),
                "median_seed_head_median_mass_post_refit_prefix_overlap": _median(
                    row.get("head_median_mass_post_refit_prefix_overlap")
                    for row in rows
                ),
                "median_seed_head_median_post_refit_output_prefix_overlap": _median(
                    row.get("head_median_post_refit_output_prefix_overlap")
                    for row in rows
                ),
                "median_seed_head_median_prm_correlation_top1_agreement_rate": _median(
                    row.get("head_median_prm_correlation_top1_agreement_rate")
                    for row in rows
                ),
                "median_seed_head_median_prm_local_mass_improvement_relative": _median(
                    row.get("head_median_prm_local_mass_improvement_relative")
                    for row in rows
                ),
                "mechanism_classification": classification,
            }
        )
    return [*pair_rows, *seed_rows, *budget_rows]


def build_hybrid_summary(
    method_records: Sequence[Mapping],
    full_gain_min_relative: float = HYBRID_FULL_GAIN_MIN_RELATIVE,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Summarize Hybrid retention against Mass-OMP and Full Output-Greedy.

    Gains are positive when a method improves Q-test or Q-fit output error over
    Mass-OMP.  Retention is intentionally reported only after a Hybrid has
    switched to its Mass-OMP tail and when Full Output-Greedy has a material
    (>1% by default) gain, avoiding a small-denominator ratio.
    """

    if full_gain_min_relative <= 0:
        raise ValueError("full_gain_min_relative must be positive")
    unit_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
    )
    paired_fields = (*unit_fields, "budget_tokens")
    method_groups = _group_rows(method_records, paired_fields)
    pair_rows: List[Dict] = []
    for key, rows in sorted(method_groups.items(), key=lambda item: str(item[0])):
        by_method = {str(row["method_id"]): row for row in rows}
        mass = by_method.get(MASS_METHOD_ID)
        full_output = [
            row for row in rows if bool(row.get("is_full_output_greedy"))
        ]
        if mass is None or len(full_output) != 1:
            continue
        full_output_row = full_output[0]
        for hybrid in rows:
            cutoff = hybrid.get("hybrid_cutoff")
            if cutoff is None:
                continue
            cutoff = int(cutoff)
            budget = int(hybrid["budget_tokens"])
            post_switch = budget > cutoff
            full_gain_fit = _relative_gain(
                mass.get("l_output_fit"), full_output_row.get("l_output_fit"), epsilon
            )
            hybrid_gain_fit = _relative_gain(
                mass.get("l_output_fit"), hybrid.get("l_output_fit"), epsilon
            )
            full_gain_test = _relative_gain(
                mass.get("l_output_test"), full_output_row.get("l_output_test"), epsilon
            )
            hybrid_gain_test = _relative_gain(
                mass.get("l_output_test"), hybrid.get("l_output_test"), epsilon
            )
            retention_valid = (
                post_switch
                and full_gain_test is not None
                and full_gain_test > full_gain_min_relative
            )
            fit_retention_valid = (
                post_switch
                and full_gain_fit is not None
                and full_gain_fit > full_gain_min_relative
            )
            pair_rows.append(
                {
                    "record_type": "hybrid_pair_unit",
                    **{field: value for field, value in zip(paired_fields, key)},
                    "mass_method_id": MASS_METHOD_ID,
                    "full_output_method_id": full_output_row["method_id"],
                    "hybrid_method_id": hybrid["method_id"],
                    "hybrid_cutoff": cutoff,
                    "is_post_switch_budget": post_switch,
                    "mass_l_output_fit": mass.get("l_output_fit"),
                    "full_output_l_output_fit": full_output_row.get("l_output_fit"),
                    "hybrid_l_output_fit": hybrid.get("l_output_fit"),
                    "mass_l_output_test": mass.get("l_output_test"),
                    "full_output_l_output_test": full_output_row.get("l_output_test"),
                    "hybrid_l_output_test": hybrid.get("l_output_test"),
                    "full_output_gain_fit_relative": full_gain_fit,
                    "hybrid_gain_fit_relative": hybrid_gain_fit,
                    "full_output_gain_test_relative": full_gain_test,
                    "hybrid_gain_test_relative": hybrid_gain_test,
                    "full_output_gain_min_relative": full_gain_min_relative,
                    "retention_fit_denominator_valid": fit_retention_valid,
                    "retention_test_denominator_valid": retention_valid,
                    "hybrid_retention_fit": (
                        None
                        if not fit_retention_valid
                        else hybrid_gain_fit / full_gain_fit
                    ),
                    "hybrid_retention_test": (
                        None
                        if not retention_valid
                        else hybrid_gain_test / full_gain_test
                    ),
                    "hybrid_beats_mass_test": (
                        hybrid_gain_test is not None and hybrid_gain_test > 0.0
                    ),
                    "full_output_beats_mass_test": (
                        full_gain_test is not None and full_gain_test > 0.0
                    ),
                    "mass_hybrid_prefix_overlap": _prefix_overlap(mass, hybrid),
                    "full_output_hybrid_prefix_overlap": _prefix_overlap(
                        full_output_row, hybrid
                    ),
                    "hybrid_matches_full_output_prefix": (
                        tuple(str(hybrid.get("support_indices", "")).split(","))
                        == tuple(
                            str(full_output_row.get("support_indices", "")).split(",")
                        )
                    ),
                    "paired": True,
                }
            )

    seed_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "budget_tokens",
        "hybrid_cutoff",
    )
    seed_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(pair_rows, seed_fields).items(), key=lambda item: str(item[0])
    ):
        post_switch = bool(rows[0]["is_post_switch_budget"])
        full_gain_test = _median(
            row["full_output_gain_test_relative"] for row in rows
        )
        hybrid_gain_test = _median(
            row["hybrid_gain_test_relative"] for row in rows
        )
        full_gain_fit = _median(
            row["full_output_gain_fit_relative"] for row in rows
        )
        hybrid_gain_fit = _median(
            row["hybrid_gain_fit_relative"] for row in rows
        )
        test_retention_valid = (
            post_switch
            and full_gain_test is not None
            and full_gain_test > full_gain_min_relative
        )
        fit_retention_valid = (
            post_switch
            and full_gain_fit is not None
            and full_gain_fit > full_gain_min_relative
        )
        seed_rows.append(
            {
                "record_type": "hybrid_seed_head_median",
                **{field: value for field, value in zip(seed_fields, key)},
                "is_post_switch_budget": post_switch,
                "paired_head_count": len(rows),
                "head_median_full_output_gain_fit_relative": full_gain_fit,
                "head_median_hybrid_gain_fit_relative": hybrid_gain_fit,
                "head_median_full_output_gain_test_relative": full_gain_test,
                "head_median_hybrid_gain_test_relative": hybrid_gain_test,
                "head_median_retention_fit_denominator_valid": fit_retention_valid,
                "head_median_retention_test_denominator_valid": test_retention_valid,
                "head_median_hybrid_retention_fit": (
                    None
                    if not fit_retention_valid
                    else hybrid_gain_fit / full_gain_fit
                ),
                "head_median_hybrid_retention_test": (
                    None
                    if not test_retention_valid
                    else hybrid_gain_test / full_gain_test
                ),
                "head_median_hybrid_beats_mass_test": (
                    hybrid_gain_test is not None and hybrid_gain_test > 0.0
                ),
            }
        )

    cell_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "budget_tokens",
        "hybrid_cutoff",
    )
    cell_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(seed_rows, cell_fields).items(), key=lambda item: str(item[0])
    ):
        test_retentions = [
            row["head_median_hybrid_retention_test"] for row in rows
        ]
        positive_seed_count = sum(
            bool(row["head_median_hybrid_beats_mass_test"]) for row in rows
        )
        cell_rows.append(
            {
                "record_type": "hybrid_budget_seed_summary",
                **{field: value for field, value in zip(cell_fields, key)},
                "is_post_switch_budget": bool(rows[0]["is_post_switch_budget"]),
                "seed_count": len(rows),
                "valid_retention_seed_count": sum(
                    value is not None for value in test_retentions
                ),
                "positive_hybrid_gain_seed_count": int(positive_seed_count),
                "at_least_two_of_three_hybrid_gain_positive": (
                    len(rows) == 3 and positive_seed_count >= 2
                ),
                "median_seed_head_median_full_output_gain_fit_relative": _median(
                    row["head_median_full_output_gain_fit_relative"] for row in rows
                ),
                "median_seed_head_median_hybrid_gain_fit_relative": _median(
                    row["head_median_hybrid_gain_fit_relative"] for row in rows
                ),
                "median_seed_head_median_full_output_gain_test_relative": _median(
                    row["head_median_full_output_gain_test_relative"] for row in rows
                ),
                "median_seed_head_median_hybrid_gain_test_relative": _median(
                    row["head_median_hybrid_gain_test_relative"] for row in rows
                ),
                "median_seed_head_median_hybrid_retention_test": _median(
                    test_retentions
                ),
            }
        )
    return [*pair_rows, *seed_rows, *cell_rows]


__all__ = [
    "HYBRID_FULL_GAIN_MIN_RELATIVE",
    "MASS_METHOD_ID",
    "MASS_METHOD_NAME",
    "POST_REFIT_MASS_METHOD_NAME",
    "OutputGreedyConfig",
    "OutputGreedyProblem",
    "OutputGreedyResult",
    "TestQueryGroup",
    "build_hybrid_summary",
    "build_mass_selector_gap_summary",
    "build_output_greedy_paired_summary",
    "run_output_greedy_audit",
    "support_digest",
    "tensor_digest",
    "tensor_row_multiset_digest",
]
