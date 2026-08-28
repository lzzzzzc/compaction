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

Optional fixed-budget VP trajectories freeze old beta while scoring each
candidate, fit only one new scalar mass weight, and select by either frozen
routing variable projection or exact softmax-rerouted Value projection.  The
chosen support is fully refitted once before the next greedy step.

Optional two-step lookahead audits leave the canonical Output-Greedy order
unchanged.  At registered prefixes they recompute a conditional mass-screened
candidate pool after every complete beta/softmax/Value support refit.
"""

from __future__ import annotations

import hashlib
import math
import time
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
FROZEN_VP_SELECTOR_KIND = "frozen_vp"
MASS_METHOD_NAME = "Mass-OMP"
POST_REFIT_MASS_METHOD_NAME = "Post-Refit Mass-Greedy"
FROZEN_VP_METHOD_NAME = "Frozen VP-Greedy"
REROUTING_VP_METHOD_NAME = "Rerouting VP-Greedy"
HYBRID_FULL_GAIN_MIN_RELATIVE = 0.01
VP_FULL_GAIN_MIN_RELATIVE = 0.01


@dataclass(frozen=True)
class OutputGreedyConfig:
    """Configuration for one per-layer/per-KV-head selection audit."""

    budgets: Tuple[int, ...] = (4, 8, 16, 32)
    candidate_pool_size: int = 32
    include_post_refit_mass_greedy: bool = False
    include_vp_routing: bool = False
    hybrid_cutoffs: Tuple[int, ...] = ()
    near_tie_relative_tolerance: float = 1e-6
    epsilon: float = 1e-12
    include_two_step_lookahead: bool = False
    lookahead_checkpoints: Tuple[int, ...] = (2, 6, 14)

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
        lookahead_checkpoints = tuple(
            int(value) for value in self.lookahead_checkpoints
        )
        if any(
            left >= right
            for left, right in zip(
                lookahead_checkpoints, lookahead_checkpoints[1:]
            )
        ):
            raise ValueError("lookahead_checkpoints must be strictly increasing")
        if self.include_two_step_lookahead:
            if not lookahead_checkpoints or lookahead_checkpoints[0] < 1:
                raise ValueError(
                    "lookahead_checkpoints must be non-empty and positive"
                )
            if lookahead_checkpoints[-1] + 2 > budgets[-1]:
                raise ValueError(
                    "every lookahead checkpoint must leave room for two Keys"
                )
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "hybrid_cutoffs", hybrid_cutoffs)
        object.__setattr__(
            self, "lookahead_checkpoints", lookahead_checkpoints
        )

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

    @property
    def frozen_vp_method_id(self) -> str:
        return f"frozen_vp_greedy_top{self.candidate_pool_size}"

    @property
    def frozen_vp_method_name(self) -> str:
        return f"{FROZEN_VP_METHOD_NAME} (Top-{self.candidate_pool_size})"

    @property
    def rerouting_vp_method_id(self) -> str:
        return f"rerouting_vp_greedy_top{self.candidate_pool_size}"

    @property
    def rerouting_vp_method_name(self) -> str:
        return f"{REROUTING_VP_METHOD_NAME} (Top-{self.candidate_pool_size})"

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
    vp_candidate_records: List[Dict]
    selector_timing_records: List[Dict]
    trajectory_records: List[Dict]
    support_overlap: List[Dict]
    diagnostics: Dict
    orders: Dict[str, Tuple[int, ...]]
    states: Dict[Tuple[str, int], _SupportFit] = field(repr=False)
    lookahead_records: List[Dict]
    lookahead_candidate_records: List[Dict]


@dataclass
class MassFrozenVPOrderResult:
    """Order-only result for multi-budget fitting experiments.

    The public result deliberately contains no fitted beta/Value tensors and
    no Output-Greedy or Rerouting-VP candidate audit.  It is therefore safe to
    use when the downstream experiment must isolate parameter sharing while
    keeping the two Key selectors unchanged.
    """

    orders: Dict[str, Tuple[int, ...]]
    trajectory_records: List[Dict]
    diagnostics: Dict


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


def _synchronize_for_timing(tensor: torch.Tensor) -> None:
    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)


def _candidate_scalar_weights_and_gates(
    dictionary: torch.Tensor,
    current: _SupportFit,
    target_mass: torch.Tensor,
    candidates: Sequence[int],
    omp: OMPCompaction,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit only each candidate's new scalar weight while freezing old beta."""

    if not candidates:
        raise ValueError("VP candidate scoring requires at least one candidate")
    index = torch.tensor(
        tuple(int(value) for value in candidates),
        dtype=torch.long,
        device=dictionary.device,
    )
    atoms = dictionary.index_select(1, index).float()
    support_index = torch.tensor(
        current.indices, dtype=torch.long, device=dictionary.device
    )
    compact_mass = (
        dictionary.index_select(1, support_index) @ current.weights.float()
    )
    residual = target_mass.float() - compact_mass
    denominators = atoms.square().sum(dim=0)
    if not bool((denominators > 0).all().item()):
        raise FloatingPointError("VP candidate atom has zero norm")
    weights = (atoms * residual.unsqueeze(1)).sum(dim=0) / denominators
    lower = 1e-12 if omp.nnls_lower_bound is None else float(omp.nnls_lower_bound)
    weights = weights.clamp(min=lower)
    if omp.nnls_upper_bound is not None:
        weights = weights.clamp(max=float(omp.nnls_upper_bound))
    contributions = atoms * weights.unsqueeze(0)
    gates = contributions / (compact_mass.unsqueeze(1) + contributions)
    candidate_mass = compact_mass.unsqueeze(1) + contributions
    target_sse = max(float(target_mass.double().square().sum().item()), epsilon)
    mass_relative_sse = (
        (candidate_mass.double() - target_mass.double().unsqueeze(1))
        .square()
        .sum(dim=0)
        / target_sse
    ).float()
    if not bool(torch.isfinite(weights).all().item()) or not bool(
        (weights > 0).all().item()
    ):
        raise FloatingPointError("VP scalar mass fit returned invalid weights")
    if not bool(torch.isfinite(gates).all().item()) or not bool(
        ((gates >= 0) & (gates <= 1)).all().item()
    ):
        raise FloatingPointError("VP candidate gates must lie in [0, 1]")
    return weights, gates, mass_relative_sse


def _frozen_vp_losses(
    current: _SupportFit,
    target_output: torch.Tensor,
    gates: torch.Tensor,
    epsilon: float,
) -> List[float]:
    """Batched exact rank-one variable-projection losses for frozen routing."""

    design = current.design.float()
    target = target_output.float()
    residual = target - design @ current.value.float()
    coefficients = torch.linalg.lstsq(design, gates.float()).solution
    residualized = gates.float() - design @ coefficients
    cross = residualized.T @ residual
    numerator = cross.double().square().sum(dim=1)
    denominator = residualized.double().square().sum(dim=0)
    improvement = torch.where(
        denominator > epsilon,
        numerator / denominator.clamp_min(epsilon),
        torch.zeros_like(denominator),
    )
    losses = (
        torch.clamp(
            torch.tensor(
                current.fit_sse,
                dtype=torch.float64,
                device=improvement.device,
            )
            - improvement,
            min=0.0,
        )
        / max(current.fit_target_sse, epsilon)
    )
    if not bool(torch.isfinite(losses).all().item()):
        raise FloatingPointError("Frozen-VP loss returned NaN or Inf")
    return [float(value) for value in losses.tolist()]


def _rerouting_design(
    current_design: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    gate_column = gate.float().unsqueeze(1)
    return torch.cat(
        ((1.0 - gate_column) * current_design.float(), gate_column), dim=1
    )


def _rerouting_vp_losses(
    current: _SupportFit,
    target_output: torch.Tensor,
    gates: torch.Tensor,
    epsilon: float,
) -> Tuple[List[float], List[torch.Tensor]]:
    """Project Values exactly after applying candidate softmax dilution."""

    losses: List[float] = []
    designs: List[torch.Tensor] = []
    for position in range(gates.shape[1]):
        design = _rerouting_design(current.design, gates[:, position])
        value = solve_value_lsq(design, target_output, ridge=0.0)
        _, _, relative = _relative_sse(design @ value, target_output, epsilon)
        losses.append(relative)
        designs.append(design)
    return losses, designs


def _resolve_vp_choice(
    candidates: Sequence[int],
    losses: Sequence[float],
    design_for_position: Callable[[int], torch.Tensor],
    target_output: torch.Tensor,
    config: OutputGreedyConfig,
) -> Tuple[int, List[int], Dict[int, int], Dict[int, float], bool, bool, float, float]:
    """Stable loss ranking with the same FP64 near-tie guard as Output-Greedy."""

    order = sorted(
        range(len(candidates)),
        key=lambda position: (float(losses[position]), int(candidates[position])),
    )
    best_position = order[0]
    second_position = order[1] if len(order) > 1 else order[0]
    best_loss = float(losses[best_position])
    second_loss = float(losses[second_position])
    absolute_margin = max(0.0, second_loss - best_loss)
    relative_margin = absolute_margin / max(abs(best_loss), config.epsilon)
    near_tie = len(order) > 1 and (
        relative_margin < config.near_tie_relative_tolerance
    )
    fp64_losses: Dict[int, float] = {}
    chosen_position = best_position
    if near_tie:
        for position in (best_position, second_position):
            fp64_losses[position] = _fp64_value_loss(
                design_for_position(position), target_output, config.epsilon
            )
        fp64_best = fp64_losses[best_position]
        fp64_second = fp64_losses[second_position]
        fp64_relative_gap = abs(fp64_second - fp64_best) / max(
            min(abs(fp64_best), abs(fp64_second)), config.epsilon
        )
        if fp64_relative_gap <= config.near_tie_relative_tolerance:
            chosen_position = min(
                (best_position, second_position),
                key=lambda position: int(candidates[position]),
            )
        else:
            chosen_position = min(
                (best_position, second_position),
                key=lambda position: (
                    fp64_losses[position],
                    int(candidates[position]),
                ),
            )
    rank_by_position = {
        position: rank for rank, position in enumerate(order, start=1)
    }
    return (
        chosen_position,
        order,
        rank_by_position,
        fp64_losses,
        near_tie,
        chosen_position != best_position,
        absolute_margin,
        relative_margin,
    )


def _vp_greedy_order(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    first_key: int,
    maximum_budget: int,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    variant: str,
    progress: Optional[ProgressCallback],
) -> Tuple[Tuple[int, ...], List[Dict], Dict[str, int]]:
    """Build an independent Frozen- or Rerouting-VP trajectory."""

    if variant not in {"frozen", "rerouting"}:
        raise ValueError("VP variant must be 'frozen' or 'rerouting'")
    method_id = (
        config.frozen_vp_method_id
        if variant == "frozen"
        else config.rerouting_vp_method_id
    )
    support = [int(first_key)]
    current = _fit_support(
        dictionary, target_mass, target_output, support, omp, config.epsilon
    )
    records: List[Dict] = []
    candidate_value_lsq_count = 0
    batched_projection_count = 0
    fp64_near_tie_value_lsq_count = 0
    while len(support) < maximum_budget:
        step = len(support) + 1
        support_before = tuple(support)
        support_index = torch.tensor(
            support_before, dtype=torch.long, device=dictionary.device
        )
        current_mass = (
            dictionary.index_select(1, support_index) @ current.weights.float()
        )
        mass_residual = target_mass.float() - current_mass
        mass_scores_all = dictionary.T @ mass_residual
        candidates = _stable_mass_candidates(
            mass_scores_all,
            support_before,
            config.candidate_pool_size,
        )
        if not candidates:
            raise RuntimeError(f"{variant} VP ran out of candidate Keys")
        scalar_weights, gates, scalar_mass_losses = (
            _candidate_scalar_weights_and_gates(
                dictionary,
                current,
                target_mass,
                candidates,
                omp,
                config.epsilon,
            )
        )
        if variant == "frozen":
            losses = _frozen_vp_losses(
                current, target_output, gates, config.epsilon
            )
            batched_projection_count += 1

            def design_for_position(position: int) -> torch.Tensor:
                return torch.cat(
                    (current.design.float(), gates[:, position].float().unsqueeze(1)),
                    dim=1,
                )

        else:
            losses, rerouting_designs = _rerouting_vp_losses(
                current, target_output, gates, config.epsilon
            )
            candidate_value_lsq_count += len(candidates)

            def design_for_position(position: int) -> torch.Tensor:
                return rerouting_designs[position]

        (
            chosen_position,
            _,
            loss_rank_by_position,
            fp64_losses,
            near_tie,
            fp64_flipped,
            absolute_margin,
            relative_margin,
        ) = _resolve_vp_choice(
            candidates,
            losses,
            design_for_position,
            target_output,
            config,
        )
        fp64_near_tie_value_lsq_count += len(fp64_losses)
        mass_scores = [float(mass_scores_all[index].item()) for index in candidates]
        mass_order = sorted(
            range(len(candidates)),
            key=lambda position: (-mass_scores[position], candidates[position]),
        )
        mass_rank_by_position = {
            position: rank for rank, position in enumerate(mass_order, start=1)
        }
        chosen = int(candidates[chosen_position])
        support.append(chosen)
        selected_fit = _fit_support(
            dictionary,
            target_mass,
            target_output,
            support,
            omp,
            config.epsilon,
        )
        spearman = _spearman(mass_scores, [-float(loss) for loss in losses])
        mass_top1_position = mass_order[0]
        top1_agreement = chosen_position == mass_top1_position
        mass_residual_sse = float(mass_residual.double().square().sum().item())
        scalar_weight_values = [
            float(value) for value in scalar_weights.detach().cpu().tolist()
        ]
        scalar_beta_values = [
            float(value)
            for value in torch.log(scalar_weights).detach().cpu().tolist()
        ]
        scalar_mass_loss_values = [
            float(value) for value in scalar_mass_losses.detach().cpu().tolist()
        ]
        gate_mean_values = [
            float(value) for value in gates.double().mean(dim=0).cpu().tolist()
        ]
        gate_max_values = [
            float(value)
            for value in gates.double().max(dim=0).values.cpu().tolist()
        ]
        gate_min_values = [
            float(value)
            for value in gates.double().min(dim=0).values.cpu().tolist()
        ]
        for position, candidate in enumerate(candidates):
            records.append(
                {
                    "trajectory_method_id": method_id,
                    "candidate_audit_state": f"{variant}_vp_path",
                    "vp_variant": variant,
                    "step": int(step),
                    "support_size_before": len(support_before),
                    "support_hash_before": support_digest(support_before),
                    "candidate_token_index": int(candidate),
                    "candidate_pool_size": len(candidates),
                    "candidate_pool_requested": config.candidate_pool_size,
                    "candidate_mass_score": mass_scores[position],
                    "candidate_mass_rank": mass_rank_by_position[position],
                    "mass_residual_sse_before": mass_residual_sse,
                    "mass_residual_l2_before": math.sqrt(mass_residual_sse),
                    "candidate_scalar_mass_weight": scalar_weight_values[position],
                    "candidate_scalar_beta": scalar_beta_values[position],
                    "candidate_scalar_post_add_mass_relative_sse": (
                        scalar_mass_loss_values[position]
                    ),
                    "candidate_gate_mean": gate_mean_values[position],
                    "candidate_gate_min": gate_min_values[position],
                    "candidate_gate_max": gate_max_values[position],
                    "candidate_vp_loss_fit": float(losses[position]),
                    "candidate_vp_rank": loss_rank_by_position[position],
                    "candidate_fp64_top2_loss": fp64_losses.get(position),
                    "selected_by_vp": position == chosen_position,
                    "vp_best_token_index": chosen,
                    "mass_vp_spearman": spearman,
                    "mass_top1_vp_rank": loss_rank_by_position[mass_top1_position],
                    "mass_vp_top1_agreement": bool(top1_agreement),
                    "vp_selection_margin": absolute_margin,
                    "relative_vp_selection_margin": relative_margin,
                    "near_tie": bool(near_tie),
                    "fp64_top2_flipped": bool(fp64_flipped),
                    "current_output_loss_fit": current.fit_relative_sse,
                    "selected_predicted_output_loss_fit": (
                        float(losses[chosen_position])
                        if position == chosen_position
                        else None
                    ),
                    "selected_post_refit_output_loss_fit": (
                        selected_fit.fit_relative_sse
                        if position == chosen_position
                        else None
                    ),
                    "selected_post_refit_mass_relative_sse": (
                        selected_fit.mass_objective_relative_sse_fit
                        if position == chosen_position
                        else None
                    ),
                    "old_beta_frozen_during_candidate_scoring": True,
                    "full_beta_refit_during_candidate_scoring": False,
                    "softmax_rerouting_during_candidate_scoring": (
                        variant == "rerouting"
                    ),
                    "value_solver_during_candidate_scoring": (
                        "batched_variable_projection"
                        if variant == "frozen"
                        else "ordinary_lstsq_per_candidate"
                    ),
                    "post_selection_support_refit": True,
                    "selection_split": "q_fit",
                }
            )
        current = selected_fit
        if progress is not None:
            progress(
                f"{variant.title()}-VP selected step={step}/{maximum_budget} "
                f"token={chosen} spearman={spearman:.4f} "
                f"mass_top1_agreement={top1_agreement}"
            )
    counters = {
        "decision_count": maximum_budget - 1,
        "candidate_evaluation_count": len(records),
        "candidate_scalar_mass_fit_count": len(records),
        "candidate_support_mass_refit_count": 0,
        "candidate_value_lsq_count": candidate_value_lsq_count,
        "fp64_near_tie_value_lsq_count": fp64_near_tie_value_lsq_count,
        "batched_vp_projection_count": batched_projection_count,
        "post_selection_support_refit_count": maximum_budget - 1,
    }
    return tuple(support), records, counters


def _audit_vp_on_output_path(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    output_order: Sequence[int],
    candidate_records: Sequence[Mapping],
    omp: OMPCompaction,
    config: OutputGreedyConfig,
) -> List[Dict]:
    """Score both VP variants on the already frozen Output-Greedy states."""

    augmented = [dict(row) for row in candidate_records]
    rows_by_step = _group_rows(augmented, ("step",))
    for step in range(2, len(output_order) + 1):
        rows = rows_by_step.get((step,), [])
        if not rows:
            raise AssertionError(f"missing Output-Greedy candidates at step {step}")
        support = tuple(int(index) for index in output_order[: step - 1])
        if any(row["support_hash_before"] != support_digest(support) for row in rows):
            raise AssertionError("VP audit support does not match Output-Greedy path")
        candidates = [int(row["candidate_token_index"]) for row in rows]
        current = _fit_support(
            dictionary,
            target_mass,
            target_output,
            support,
            omp,
            config.epsilon,
        )
        support_index = torch.tensor(
            support, dtype=torch.long, device=dictionary.device
        )
        current_mass = (
            dictionary.index_select(1, support_index) @ current.weights.float()
        )
        expected_candidates = _stable_mass_candidates(
            dictionary.T @ (target_mass.float() - current_mass),
            support,
            config.candidate_pool_size,
        )
        if candidates != expected_candidates:
            raise AssertionError(
                "VP audit candidate pool does not match Output-Greedy screen"
            )
        scalar_weights, gates, scalar_mass_losses = (
            _candidate_scalar_weights_and_gates(
                dictionary,
                current,
                target_mass,
                candidates,
                omp,
                config.epsilon,
            )
        )
        frozen_losses = _frozen_vp_losses(
            current, target_output, gates, config.epsilon
        )
        rerouting_losses, rerouting_designs = _rerouting_vp_losses(
            current, target_output, gates, config.epsilon
        )

        def frozen_design(position: int) -> torch.Tensor:
            return torch.cat(
                (current.design.float(), gates[:, position].float().unsqueeze(1)),
                dim=1,
            )

        def rerouting_design(position: int) -> torch.Tensor:
            return rerouting_designs[position]

        frozen_choice = _resolve_vp_choice(
            candidates,
            frozen_losses,
            frozen_design,
            target_output,
            config,
        )
        rerouting_choice = _resolve_vp_choice(
            candidates,
            rerouting_losses,
            rerouting_design,
            target_output,
            config,
        )
        frozen_position, _, frozen_ranks, _, _, _, _, _ = frozen_choice
        rerouting_position, _, rerouting_ranks, _, _, _, _, _ = rerouting_choice
        output_losses = [float(row["candidate_output_loss_fit"]) for row in rows]
        selected_output_positions = [
            position
            for position, row in enumerate(rows)
            if bool(row["selected_by_output"])
        ]
        if len(selected_output_positions) != 1:
            raise AssertionError("VP audit requires one Output-Greedy selection")
        output_position = selected_output_positions[0]
        exact_best_loss = min(output_losses)
        exact_improvement = current.fit_relative_sse - exact_best_loss

        def normalized_regret(proxy_position: int) -> Optional[float]:
            if exact_improvement <= config.epsilon:
                return None
            return max(0.0, output_losses[proxy_position] - exact_best_loss) / max(
                exact_improvement, config.epsilon
            )

        frozen_spearman = _spearman(
            [-loss for loss in frozen_losses], [-loss for loss in output_losses]
        )
        rerouting_spearman = _spearman(
            [-loss for loss in rerouting_losses], [-loss for loss in output_losses]
        )
        frozen_top1 = frozen_position == output_position
        rerouting_top1 = rerouting_position == output_position
        frozen_top4 = frozen_ranks[output_position] <= min(4, len(candidates))
        rerouting_top4 = rerouting_ranks[output_position] <= min(4, len(candidates))
        frozen_regret = normalized_regret(frozen_position)
        rerouting_regret = normalized_regret(rerouting_position)
        gate_means = gates.double().mean(dim=0)
        gate_maxima = gates.double().max(dim=0).values
        gate_minima = gates.double().min(dim=0).values
        for position, row in enumerate(rows):
            row.update(
                {
                    "candidate_scalar_mass_weight": float(
                        scalar_weights[position].item()
                    ),
                    "candidate_scalar_beta": float(
                        torch.log(scalar_weights[position]).item()
                    ),
                    "candidate_scalar_post_add_mass_relative_sse": float(
                        scalar_mass_losses[position].item()
                    ),
                    "candidate_gate_mean": float(gate_means[position].item()),
                    "candidate_gate_min": float(gate_minima[position].item()),
                    "candidate_gate_max": float(gate_maxima[position].item()),
                    "candidate_frozen_vp_loss_fit": frozen_losses[position],
                    "candidate_frozen_vp_rank": frozen_ranks[position],
                    "selected_by_frozen_vp_on_output_path": (
                        position == frozen_position
                    ),
                    "candidate_rerouting_vp_loss_fit": rerouting_losses[position],
                    "candidate_rerouting_vp_rank": rerouting_ranks[position],
                    "selected_by_rerouting_vp_on_output_path": (
                        position == rerouting_position
                    ),
                    "frozen_vp_output_spearman": frozen_spearman,
                    "rerouting_vp_output_spearman": rerouting_spearman,
                    "frozen_vp_output_top1_agreement": bool(frozen_top1),
                    "rerouting_vp_output_top1_agreement": bool(rerouting_top1),
                    "frozen_vp_output_top4_recall": bool(frozen_top4),
                    "rerouting_vp_output_top4_recall": bool(rerouting_top4),
                    "frozen_vp_normalized_regret": frozen_regret,
                    "rerouting_vp_normalized_regret": rerouting_regret,
                    "vp_exact_output_improvement_denominator_valid": (
                        exact_improvement > config.epsilon
                    ),
                    "vp_audit_old_beta_frozen": True,
                    "vp_audit_selection_split": "q_fit",
                }
            )
    return augmented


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


def _vp_trajectory_records(
    method_id: str,
    first_key: int,
    order: Sequence[int],
    candidate_records: Sequence[Mapping],
    target_mass: torch.Tensor,
    maximum_budget: int,
    variant: str,
) -> List[Dict]:
    """Collapse one independent VP path into one scalar row per selected Key."""

    records = [_first_trajectory_record(method_id, first_key, target_mass, None)]
    records[0]["selection_rule"] = f"shared_first_mass_omp_for_{variant}_vp"
    for step in range(2, maximum_budget + 1):
        selected = [
            row
            for row in candidate_records
            if row.get("trajectory_method_id") == method_id
            and int(row["step"]) == step
            and bool(row["selected_by_vp"])
        ]
        if len(selected) != 1:
            raise AssertionError(
                f"expected one {variant} VP selection at step {step}, "
                f"got {len(selected)}"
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
                "candidate_scalar_mass_weight": row[
                    "candidate_scalar_mass_weight"
                ],
                "candidate_scalar_beta": row["candidate_scalar_beta"],
                "candidate_gate_mean": row["candidate_gate_mean"],
                "candidate_gate_max": row["candidate_gate_max"],
                "candidate_vp_loss_fit": row["candidate_vp_loss_fit"],
                "candidate_vp_rank": row["candidate_vp_rank"],
                "selected_post_refit_output_loss_fit": row[
                    "selected_post_refit_output_loss_fit"
                ],
                "mass_vp_spearman": row["mass_vp_spearman"],
                "mass_vp_top1_agreement": row["mass_vp_top1_agreement"],
                "mass_residual_sse_before": row["mass_residual_sse_before"],
                "mass_residual_l2_before": row["mass_residual_l2_before"],
                "selection_rule": f"{variant}_vp_greedy",
                "recomputed_from_current_support": True,
                "old_beta_frozen_during_candidate_scoring": True,
                "post_selection_support_refit": True,
                "softmax_rerouting_during_candidate_scoring": (
                    variant == "rerouting"
                ),
                "output_aware": True,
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


def _resolve_support_fit_choice(
    candidates: Sequence[int],
    fits: Mapping[int, _SupportFit],
    target_output: torch.Tensor,
    config: OutputGreedyConfig,
) -> Tuple[int, Dict[int, int], Dict[int, float], bool, bool]:
    """Resolve an output-loss choice with Output-Greedy's FP64 tie guard."""

    if not candidates:
        raise ValueError("support-fit choice requires at least one candidate")
    losses = [
        float(fits[int(candidate)].fit_relative_sse)
        for candidate in candidates
    ]
    order = sorted(
        range(len(candidates)),
        key=lambda position: (losses[position], int(candidates[position])),
    )
    best_position = order[0]
    second_position = order[1] if len(order) > 1 else order[0]
    absolute_margin = max(
        0.0, losses[second_position] - losses[best_position]
    )
    relative_margin = absolute_margin / max(
        abs(losses[best_position]), config.epsilon
    )
    near_tie = len(order) > 1 and (
        relative_margin < config.near_tie_relative_tolerance
    )
    fp64_losses: Dict[int, float] = {}
    chosen_position = best_position
    if near_tie:
        for position in (best_position, second_position):
            candidate = int(candidates[position])
            fp64_losses[position] = _fp64_value_loss(
                fits[candidate].design,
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
                key=lambda position: int(candidates[position]),
            )
        else:
            chosen_position = min(
                (best_position, second_position),
                key=lambda position: (
                    fp64_losses[position],
                    int(candidates[position]),
                ),
            )
    ranks = {
        position: rank for rank, position in enumerate(order, start=1)
    }
    return (
        chosen_position,
        ranks,
        fp64_losses,
        bool(near_tie),
        chosen_position != best_position,
    )


def _mass_candidates_from_fit(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    fit: _SupportFit,
    pool_size: int,
) -> Tuple[List[int], torch.Tensor]:
    """Recompute a dynamic mass-residual screen after a complete support fit."""

    index = torch.tensor(
        fit.indices, dtype=torch.long, device=dictionary.device
    )
    compact_mass = dictionary.index_select(1, index) @ fit.weights.float()
    scores = dictionary.T @ (target_mass - compact_mass)
    return _stable_mass_candidates(
        scores, fit.indices, pool_size
    ), scores


def _run_two_step_lookahead_audit(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    problem: OutputGreedyProblem,
    output_order: Sequence[int],
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    progress: Optional[ProgressCallback],
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Audit frozen Output-Greedy prefixes with a conditional Top-k oracle."""

    records: List[Dict] = []
    candidate_records: List[Dict] = []
    pending_test: List[Tuple[Dict, _SupportFit, _SupportFit]] = []
    outer_evaluation_count = 0
    second_order_refit_count = 0
    fp64_near_tie_count = 0

    for checkpoint in config.lookahead_checkpoints:
        support = tuple(int(value) for value in output_order[:checkpoint])
        current = _fit_support(
            dictionary,
            target_mass,
            target_output,
            support,
            omp,
            config.epsilon,
        )
        outer_candidates, outer_scores = _mass_candidates_from_fit(
            dictionary,
            target_mass,
            current,
            config.candidate_pool_size,
        )
        if not outer_candidates:
            raise RuntimeError("two-step lookahead has no outer candidates")

        immediate_fits = {
            candidate: _fit_support(
                dictionary,
                target_mass,
                target_output,
                (*support, candidate),
                omp,
                config.epsilon,
            )
            for candidate in outer_candidates
        }
        outer_evaluation_count += len(outer_candidates)
        (
            greedy_position,
            immediate_ranks,
            immediate_fp64,
            immediate_near_tie,
            immediate_fp64_flipped,
        ) = _resolve_support_fit_choice(
            outer_candidates, immediate_fits, target_output, config
        )
        fp64_near_tie_count += len(immediate_fp64)
        greedy_key = int(outer_candidates[greedy_position])
        if greedy_key != int(output_order[checkpoint]):
            raise RuntimeError(
                "lookahead immediate choice did not reproduce the frozen "
                f"Output-Greedy order at checkpoint {checkpoint}"
            )

        best_future_fits: Dict[int, _SupportFit] = {}
        best_completion_by_outer: Dict[int, int] = {}
        inner_pool_size_by_outer: Dict[int, int] = {}
        inner_near_tie_by_outer: Dict[int, bool] = {}
        inner_fp64_flipped_by_outer: Dict[int, bool] = {}
        inner_fp64_count_by_outer: Dict[int, int] = {}
        for outer_candidate in outer_candidates:
            outer_fit = immediate_fits[outer_candidate]
            inner_candidates, _ = _mass_candidates_from_fit(
                dictionary,
                target_mass,
                outer_fit,
                config.candidate_pool_size,
            )
            if not inner_candidates:
                raise RuntimeError(
                    "two-step lookahead has no conditional inner candidates"
                )
            inner_fits = {
                inner_candidate: _fit_support(
                    dictionary,
                    target_mass,
                    target_output,
                    (*support, outer_candidate, inner_candidate),
                    omp,
                    config.epsilon,
                )
                for inner_candidate in inner_candidates
            }
            second_order_refit_count += len(inner_candidates)
            (
                inner_position,
                _,
                inner_fp64,
                inner_near_tie,
                inner_fp64_flipped,
            ) = _resolve_support_fit_choice(
                inner_candidates, inner_fits, target_output, config
            )
            fp64_near_tie_count += len(inner_fp64)
            completion = int(inner_candidates[inner_position])
            best_completion_by_outer[outer_candidate] = completion
            best_future_fits[outer_candidate] = inner_fits[completion]
            inner_pool_size_by_outer[outer_candidate] = len(inner_candidates)
            inner_near_tie_by_outer[outer_candidate] = inner_near_tie
            inner_fp64_flipped_by_outer[outer_candidate] = inner_fp64_flipped
            inner_fp64_count_by_outer[outer_candidate] = len(inner_fp64)

        (
            lookahead_position,
            future_ranks,
            future_fp64,
            future_near_tie,
            future_fp64_flipped,
        ) = _resolve_support_fit_choice(
            outer_candidates, best_future_fits, target_output, config
        )
        fp64_near_tie_count += len(future_fp64)
        lookahead_key = int(outer_candidates[lookahead_position])
        greedy_final = best_future_fits[greedy_key]
        lookahead_final = best_future_fits[lookahead_key]
        immediate_price = max(
            0.0,
            float(immediate_fits[lookahead_key].fit_relative_sse)
            - float(immediate_fits[greedy_key].fit_relative_sse),
        )
        future_regret_fit = max(
            0.0,
            float(greedy_final.fit_relative_sse)
            - float(lookahead_final.fit_relative_sse),
        )
        record = {
            "checkpoint": int(checkpoint),
            "endpoint_budget": int(checkpoint + 2),
            "support_size_before": int(checkpoint),
            "support_hash_before": support_digest(support),
            "support_indices_before": ",".join(str(value) for value in support),
            "greedy_key": greedy_key,
            "lookahead_key": lookahead_key,
            "greedy_completion_key": int(
                best_completion_by_outer[greedy_key]
            ),
            "lookahead_completion_key": int(
                best_completion_by_outer[lookahead_key]
            ),
            "switched": greedy_key != lookahead_key,
            "greedy_immediate_loss_fit": float(
                immediate_fits[greedy_key].fit_relative_sse
            ),
            "lookahead_immediate_loss_fit": float(
                immediate_fits[lookahead_key].fit_relative_sse
            ),
            "immediate_price_fit": immediate_price,
            "greedy_future_loss_fit": float(greedy_final.fit_relative_sse),
            "lookahead_future_loss_fit": float(
                lookahead_final.fit_relative_sse
            ),
            "future_regret_fit": future_regret_fit,
            "greedy_future_loss_test": None,
            "lookahead_future_loss_test": None,
            "future_regret_test": None,
            "outer_candidate_count": len(outer_candidates),
            "second_order_refit_count": sum(
                inner_pool_size_by_outer.values()
            ),
            "candidate_pool_requested": int(config.candidate_pool_size),
            "immediate_near_tie": immediate_near_tie,
            "immediate_fp64_flipped": immediate_fp64_flipped,
            "future_near_tie": future_near_tie,
            "future_fp64_flipped": future_fp64_flipped,
            "selection_split": "q_fit",
            "evaluation_split": "q_test",
            "beta_refit_objective": "attention_mass_lstsq_clamp",
            "routing": "exact_softmax_normalization",
            "value_solver": "ordinary_lstsq",
            "oracle_scope": "dynamic_mass_screened_topk_squared",
            "qtest_refit": False,
        }
        records.append(record)
        pending_test.append((record, greedy_final, lookahead_final))

        for position, outer_candidate in enumerate(outer_candidates):
            candidate_records.append(
                {
                    "checkpoint": int(checkpoint),
                    "endpoint_budget": int(checkpoint + 2),
                    "support_hash_before": support_digest(support),
                    "outer_candidate_token_index": int(outer_candidate),
                    "outer_candidate_mass_score": float(
                        outer_scores[outer_candidate].item()
                    ),
                    "immediate_output_loss_fit": float(
                        immediate_fits[outer_candidate].fit_relative_sse
                    ),
                    "immediate_output_rank": int(
                        immediate_ranks[position]
                    ),
                    "best_completion_token_index": int(
                        best_completion_by_outer[outer_candidate]
                    ),
                    "best_future_output_loss_fit": float(
                        best_future_fits[outer_candidate].fit_relative_sse
                    ),
                    "future_output_rank": int(future_ranks[position]),
                    "conditional_inner_candidate_count": int(
                        inner_pool_size_by_outer[outer_candidate]
                    ),
                    "selected_by_greedy": outer_candidate == greedy_key,
                    "selected_by_lookahead": (
                        outer_candidate == lookahead_key
                    ),
                    "inner_near_tie": inner_near_tie_by_outer[
                        outer_candidate
                    ],
                    "inner_fp64_flipped": inner_fp64_flipped_by_outer[
                        outer_candidate
                    ],
                    "inner_fp64_evaluation_count": inner_fp64_count_by_outer[
                        outer_candidate
                    ],
                    "conditional_candidate_screen_recomputed": True,
                    "complete_beta_value_refit_per_second_order_support": True,
                    "selection_split": "q_fit",
                }
            )
        if progress is not None:
            progress(
                "Two-step lookahead audited "
                f"checkpoint={checkpoint} endpoint={checkpoint + 2} "
                f"greedy={greedy_key} lookahead={lookahead_key} "
                f"regret_fit={future_regret_fit:.6g}"
            )

    # All lookahead choices are frozen before any held-out query is read.
    for record, greedy_final, lookahead_final in pending_test:
        greedy_test = _test_metrics(problem, greedy_final, config.epsilon)[
            "l_output_test"
        ]
        lookahead_test = _test_metrics(
            problem, lookahead_final, config.epsilon
        )["l_output_test"]
        record["greedy_future_loss_test"] = greedy_test
        record["lookahead_future_loss_test"] = lookahead_test
        record["future_regret_test"] = (
            None
            if greedy_test is None or lookahead_test is None
            else float(greedy_test) - float(lookahead_test)
        )

    diagnostics = {
        "lookahead_checkpoint_count": len(records),
        "lookahead_outer_evaluation_count": outer_evaluation_count,
        "lookahead_second_order_refit_count": second_order_refit_count,
        "lookahead_fp64_near_tie_evaluation_count": fp64_near_tie_count,
        "lookahead_qtest_read_after_all_qfit_choices_frozen": True,
    }
    return records, candidate_records, diagnostics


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
    selector_kind: str = "unknown",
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
        "multi_budget_loss": False,
        "budget_objective": "independent_checkpoint_refit",
        "hybrid_cutoff": hybrid_cutoff,
        "is_full_output_greedy": bool(is_full_output_greedy),
        "is_post_refit_mass_greedy": bool(is_post_refit_mass_greedy),
        "selector_kind": selector_kind,
        "is_vp_routing": selector_kind in {"frozen_vp", "rerouting_vp"},
        "vp_variant": (
            selector_kind
            if selector_kind in {"frozen_vp", "rerouting_vp"}
            else None
        ),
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


def _validate_controlled_omp(omp: OMPCompaction) -> None:
    """Reject OMP settings that would change the registered selector."""

    required = {
        "nnls_iters": 0,
        "k_choice": 1,
        "nnls_interval": 1,
        "drop_key_beta_cutoff": None,
        "progressive_schedule": None,
        "use_abs_corr": False,
        "normalize_exp_scores": False,
    }
    for field_name, expected in required.items():
        if getattr(omp, field_name) != expected:
            raise ValueError(
                f"controlled audit requires omp.{field_name}={expected!r}"
            )


def select_mass_and_frozen_vp_orders(
    problem: OutputGreedyProblem,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    selector_kinds: Sequence[str] = (MASS_METHOD_ID, FROZEN_VP_SELECTOR_KIND),
    progress: Optional[ProgressCallback] = None,
) -> MassFrozenVPOrderResult:
    """Generate selected canonical Mass-OMP/Frozen-VP orders.

    This is the selector boundary used by the joint-budget experiment.  It
    intentionally never calls Output-Greedy, Rerouting-VP, Hybrid, or
    Post-Refit-Mass selection.  Candidate scoring follows the existing
    Frozen-VP implementation exactly, including the shared first Key, Top-k
    mass-correlation screen, frozen old beta during scoring, and one complete
    beta/Value refit after the selected Key is appended.
    """

    selector_kinds = tuple(str(value) for value in selector_kinds)
    supported_selector_kinds = {MASS_METHOD_ID, FROZEN_VP_SELECTOR_KIND}
    if not selector_kinds or len(set(selector_kinds)) != len(selector_kinds):
        raise ValueError("selector_kinds must be non-empty and unique")
    unknown_selector_kinds = sorted(
        set(selector_kinds) - supported_selector_kinds
    )
    if unknown_selector_kinds:
        raise ValueError(
            f"unknown joint-budget selector kinds: {unknown_selector_kinds}"
        )

    maximum_budget = config.budgets[-1]
    if maximum_budget > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    _validate_controlled_omp(omp)

    dictionary, target_mass = _positive_dictionary(
        problem.q_fit, problem.full_k, problem.attention_bias_fit
    )
    if progress is not None:
        progress("selecting canonical Mass-OMP order (order-only)")
    mass_order = tuple(
        omp.get_full_selection_order(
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

    orders: Dict[str, Tuple[int, ...]] = {}
    trajectories: List[Dict] = []
    if MASS_METHOD_ID in selector_kinds:
        orders[MASS_METHOD_ID] = mass_order
        trajectories.extend(
            [
                _first_trajectory_record(
                    MASS_METHOD_ID, mass_order[0], target_mass, cutoff=None
                ),
                *_decorate_mass_trajectory_records(
                    MASS_METHOD_ID,
                    mass_tail_records,
                    cutoff=None,
                    selection_rule="mass_omp",
                ),
            ]
        )

    frozen_order: Optional[Tuple[int, ...]] = None
    frozen_candidates: List[Dict] = []
    counters: Dict[str, int] = {}
    if FROZEN_VP_SELECTOR_KIND in selector_kinds:
        target_output = (
            dictionary / target_mass.unsqueeze(1)
        ) @ problem.full_v.float()
        if progress is not None:
            progress("selecting independent Frozen-VP order (order-only)")
        frozen_order, frozen_candidates, counters = _vp_greedy_order(
            dictionary,
            target_mass,
            target_output,
            first_key=mass_order[0],
            maximum_budget=maximum_budget,
            omp=omp,
            config=config,
            variant="frozen",
            progress=progress,
        )
        if (
            len(frozen_order) != maximum_budget
            or len(set(frozen_order)) != maximum_budget
        ):
            raise RuntimeError("Frozen-VP returned an invalid order")
        if frozen_order[0] != mass_order[0]:
            raise AssertionError(
                "Mass-OMP and Frozen-VP must share their first Key"
            )
        orders[config.frozen_vp_method_id] = frozen_order
        trajectories.extend(
            _vp_trajectory_records(
                config.frozen_vp_method_id,
                mass_order[0],
                frozen_order,
                frozen_candidates,
                target_mass,
                maximum_budget,
                variant="frozen",
            )
        )
    common = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "qfit_digest": tensor_digest(problem.q_fit),
        "qfit_multiset_digest": tensor_row_multiset_digest(problem.q_fit),
    }
    trajectories = [{**common, **row} for row in trajectories]
    resolved_selector_ids = tuple(orders)
    diagnostics = {
        **common,
        "maximum_budget": maximum_budget,
        "candidate_pool_size": config.candidate_pool_size,
        "selector_kinds": list(selector_kinds),
        "selector_ids": list(resolved_selector_ids),
        "selector_count": len(resolved_selector_ids),
        "mass_method_id": MASS_METHOD_ID,
        "frozen_vp_method_id": (
            config.frozen_vp_method_id
            if FROZEN_VP_SELECTOR_KIND in selector_kinds
            else None
        ),
        "shared_first_key": int(mass_order[0]),
        "mass_continuation_matches_canonical": True,
        "mass_order_unique": True,
        "frozen_vp_order_unique": (
            True if frozen_order is not None else None
        ),
        "output_greedy_executed": False,
        "rerouting_vp_executed": False,
        "post_refit_mass_executed": False,
        "hybrid_executed": False,
        "trajectory_record_count": len(trajectories),
        "frozen_candidate_evaluation_count_internal": len(frozen_candidates),
        **{f"frozen_{key}": value for key, value in counters.items()},
    }
    return MassFrozenVPOrderResult(
        orders=orders,
        trajectory_records=trajectories,
        diagnostics=diagnostics,
    )


def run_output_greedy_audit(
    problem: OutputGreedyProblem,
    omp: OMPCompaction,
    config: OutputGreedyConfig,
    progress: Optional[ProgressCallback] = None,
) -> OutputGreedyResult:
    """Build all enabled Q-fit Key trajectories, freeze them, then read Q-test."""

    maximum_budget = config.budgets[-1]
    if maximum_budget > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    _validate_controlled_omp(omp)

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
    output_selector_start = None
    if config.include_vp_routing:
        _synchronize_for_timing(dictionary)
        output_selector_start = time.perf_counter()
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
    output_selector_seconds = None
    if output_selector_start is not None:
        _synchronize_for_timing(dictionary)
        output_selector_seconds = time.perf_counter() - output_selector_start
    if len(set(output_order)) != maximum_budget:
        raise RuntimeError("Output-Greedy returned duplicate Keys")

    vp_orders: Dict[str, Tuple[int, ...]] = {}
    vp_candidate_records: List[Dict] = []
    selector_timing_records: List[Dict] = []
    vp_output_path_audit_seconds = None
    if config.include_vp_routing:
        _synchronize_for_timing(dictionary)
        audit_start = time.perf_counter()
        candidate_records = _audit_vp_on_output_path(
            dictionary,
            target_mass,
            target_output,
            output_order,
            candidate_records,
            omp,
            config,
        )
        _synchronize_for_timing(dictionary)
        vp_output_path_audit_seconds = time.perf_counter() - audit_start
        if output_selector_seconds is None:
            raise AssertionError("Output-Greedy selector timing was not captured")
        selector_timing_records.append(
            {
                "method_id": config.output_method_id,
                "selector_seconds": output_selector_seconds,
                "decision_count": maximum_budget - 1,
                "candidate_evaluation_count": len(candidate_records),
                "candidate_scalar_mass_fit_count": 0,
                "candidate_support_mass_refit_count": len(candidate_records),
                "candidate_value_lsq_count": len(candidate_records),
                "fp64_near_tie_value_lsq_count": sum(
                    row.get("candidate_fp64_top2_loss") is not None
                    for row in candidate_records
                ),
                "batched_vp_projection_count": 0,
                "post_selection_support_refit_count": 0,
                "cuda_synchronized": dictionary.device.type == "cuda",
            }
        )
        for variant in ("frozen", "rerouting"):
            if progress is not None:
                progress(f"selecting independent {variant.title()}-VP order")
            _synchronize_for_timing(dictionary)
            selector_start = time.perf_counter()
            vp_order, vp_records, counters = _vp_greedy_order(
                dictionary,
                target_mass,
                target_output,
                first_key=mass_order[0],
                maximum_budget=maximum_budget,
                omp=omp,
                config=config,
                variant=variant,
                progress=progress,
            )
            _synchronize_for_timing(dictionary)
            selector_seconds = time.perf_counter() - selector_start
            method_id = (
                config.frozen_vp_method_id
                if variant == "frozen"
                else config.rerouting_vp_method_id
            )
            if len(vp_order) != maximum_budget or len(set(vp_order)) != maximum_budget:
                raise RuntimeError(f"{variant.title()}-VP returned an invalid order")
            vp_orders[method_id] = vp_order
            vp_candidate_records.extend(vp_records)
            selector_timing_records.append(
                {
                    "method_id": method_id,
                    "selector_seconds": selector_seconds,
                    **counters,
                    "cuda_synchronized": dictionary.device.type == "cuda",
                }
            )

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

    lookahead_records: List[Dict] = []
    lookahead_candidate_records: List[Dict] = []
    lookahead_diagnostics: Dict = {}
    if config.include_two_step_lookahead:
        if progress is not None:
            progress(
                "auditing frozen Output-Greedy prefixes with two-step "
                "lookahead"
            )
        (
            lookahead_records,
            lookahead_candidate_records,
            lookahead_diagnostics,
        ) = _run_two_step_lookahead_audit(
            dictionary,
            target_mass,
            target_output,
            problem,
            output_order,
            omp,
            config,
            progress,
        )

    states: Dict[Tuple[str, int], _SupportFit] = {}
    method_records: List[Dict] = []
    method_specs = [
        (
            MASS_METHOD_ID,
            MASS_METHOD_NAME,
            mass_order,
            None,
            False,
            False,
            "mass_omp",
        )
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
                "post_refit_mass",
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
            "hybrid",
        )
        for cutoff in config.hybrid_cutoffs
    )
    if config.include_vp_routing:
        method_specs.extend(
            (
                method_id,
                method_name,
                vp_orders[method_id],
                None,
                False,
                False,
                selector_kind,
            )
            for method_id, method_name, selector_kind in (
                (
                    config.frozen_vp_method_id,
                    config.frozen_vp_method_name,
                    "frozen_vp",
                ),
                (
                    config.rerouting_vp_method_id,
                    config.rerouting_vp_method_name,
                    "rerouting_vp",
                ),
            )
        )
    method_specs.append(
        (
            config.output_method_id,
            config.output_method_name,
            output_order,
            None,
            True,
            False,
            "output_greedy",
        )
    )
    for (
        method_id,
        method_name,
        order,
        hybrid_cutoff,
        is_full_output_greedy,
        is_post_refit_mass_greedy,
        selector_kind,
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
                    selector_kind=selector_kind,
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
    if config.include_vp_routing:
        trajectory_records.extend(
            _vp_trajectory_records(
                config.frozen_vp_method_id,
                mass_order[0],
                vp_orders[config.frozen_vp_method_id],
                vp_candidate_records,
                target_mass,
                maximum_budget,
                variant="frozen",
            )
        )
        trajectory_records.extend(
            _vp_trajectory_records(
                config.rerouting_vp_method_id,
                mass_order[0],
                vp_orders[config.rerouting_vp_method_id],
                vp_candidate_records,
                target_mass,
                maximum_budget,
                variant="rerouting",
            )
        )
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
    vp_candidate_records = [
        {**common, **row} for row in vp_candidate_records
    ]
    lookahead_records = [
        {**common, **row} for row in lookahead_records
    ]
    lookahead_candidate_records = [
        {**common, **row} for row in lookahead_candidate_records
    ]
    selector_timing_records = [
        {**common, **row} for row in selector_timing_records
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
        "include_vp_routing": bool(config.include_vp_routing),
        "include_two_step_lookahead": bool(
            config.include_two_step_lookahead
        ),
        "lookahead_checkpoints": list(config.lookahead_checkpoints),
        "lookahead_record_count": len(lookahead_records),
        "lookahead_candidate_record_count": len(
            lookahead_candidate_records
        ),
        **lookahead_diagnostics,
        "frozen_vp_method_id": (
            config.frozen_vp_method_id if config.include_vp_routing else None
        ),
        "rerouting_vp_method_id": (
            config.rerouting_vp_method_id if config.include_vp_routing else None
        ),
        "vp_candidate_beta_mode": (
            "frozen_old_plus_scalar_mass_residual_lstsq_clamp"
            if config.include_vp_routing
            else None
        ),
        "frozen_vp_candidate_design_row_stochastic": (
            False if config.include_vp_routing else None
        ),
        "rerouting_vp_candidate_design_row_stochastic": (
            True if config.include_vp_routing else None
        ),
        "vp_output_path_audit_seconds": vp_output_path_audit_seconds,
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
        "vp_candidate_evaluation_count": len(vp_candidate_records),
        "selector_timing_record_count": len(selector_timing_records),
        "trajectory_record_count": len(trajectory_records),
        "shared_first_key": int(mass_order[0]),
        "mass_order_unique": len(set(mass_order)) == maximum_budget,
        "output_order_unique": len(set(output_order)) == maximum_budget,
        "post_refit_mass_order_unique": (
            None
            if post_refit_mass_order is None
            else len(set(post_refit_mass_order)) == maximum_budget
        ),
        "vp_orders_unique": (
            None
            if not config.include_vp_routing
            else all(
                len(order) == maximum_budget
                and len(set(order)) == maximum_budget
                for order in vp_orders.values()
            )
        ),
        "mass_continuation_matches_canonical": True,
        "hybrid_orders_unique": all(
            len(set(order)) == maximum_budget
            for order in hybrid_orders.values()
        ),
        "qtest_read_only_after_qfit_freeze": True,
        "strict_elastic": False,
        "multi_budget_loss": False,
        "budget_objective": "independent_checkpoint_refit",
        "scalar_records_only": True,
    }
    return OutputGreedyResult(
        method_records=method_records,
        candidate_records=candidate_records,
        mass_refit_candidate_records=mass_refit_candidate_records,
        vp_candidate_records=vp_candidate_records,
        lookahead_records=lookahead_records,
        lookahead_candidate_records=lookahead_candidate_records,
        selector_timing_records=selector_timing_records,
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
            **vp_orders,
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


def build_vp_routing_summary(
    method_records: Sequence[Mapping],
    candidate_records: Sequence[Mapping],
    vp_candidate_records: Sequence[Mapping],
    selector_timing_records: Sequence[Mapping],
    full_gain_min_relative: float = VP_FULL_GAIN_MIN_RELATIVE,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Summarize fixed-budget VP gains, local fidelity, and selector cost."""

    if full_gain_min_relative <= 0 or epsilon <= 0:
        raise ValueError("VP summary tolerances must be positive")
    unit_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
    )
    paired_fields = (*unit_fields, "budget_tokens")
    pair_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(method_records, paired_fields).items(),
        key=lambda item: str(item[0]),
    ):
        by_method = {str(row["method_id"]): row for row in rows}
        output_ids = [
            method_id
            for method_id in by_method
            if method_id.startswith("output_greedy_top")
        ]
        frozen_ids = [
            method_id
            for method_id in by_method
            if method_id.startswith("frozen_vp_greedy_top")
        ]
        rerouting_ids = [
            method_id
            for method_id in by_method
            if method_id.startswith("rerouting_vp_greedy_top")
        ]
        if (
            MASS_METHOD_ID not in by_method
            or len(output_ids) != 1
            or len(frozen_ids) != 1
            or len(rerouting_ids) != 1
        ):
            continue
        mass = by_method[MASS_METHOD_ID]
        output = by_method[output_ids[0]]
        frozen = by_method[frozen_ids[0]]
        rerouting = by_method[rerouting_ids[0]]
        pair_rows.append(
            {
                "record_type": "vp_pair_unit",
                **{field: value for field, value in zip(paired_fields, key)},
                "mass_method_id": MASS_METHOD_ID,
                "output_method_id": output_ids[0],
                "frozen_vp_method_id": frozen_ids[0],
                "rerouting_vp_method_id": rerouting_ids[0],
                "mass_l_output_fit": mass.get("l_output_fit"),
                "mass_l_output_test": mass.get("l_output_test"),
                "full_output_l_output_fit": output.get("l_output_fit"),
                "full_output_l_output_test": output.get("l_output_test"),
                "frozen_vp_l_output_fit": frozen.get("l_output_fit"),
                "frozen_vp_l_output_test": frozen.get("l_output_test"),
                "rerouting_vp_l_output_fit": rerouting.get("l_output_fit"),
                "rerouting_vp_l_output_test": rerouting.get("l_output_test"),
                "full_output_gain_fit_relative": _relative_gain(
                    mass.get("l_output_fit"), output.get("l_output_fit"), epsilon
                ),
                "frozen_vp_gain_fit_relative": _relative_gain(
                    mass.get("l_output_fit"), frozen.get("l_output_fit"), epsilon
                ),
                "rerouting_vp_gain_fit_relative": _relative_gain(
                    mass.get("l_output_fit"),
                    rerouting.get("l_output_fit"),
                    epsilon,
                ),
                "full_output_gain_test_relative": _relative_gain(
                    mass.get("l_output_test"), output.get("l_output_test"), epsilon
                ),
                "frozen_vp_gain_test_relative": _relative_gain(
                    mass.get("l_output_test"), frozen.get("l_output_test"), epsilon
                ),
                "rerouting_vp_gain_test_relative": _relative_gain(
                    mass.get("l_output_test"),
                    rerouting.get("l_output_test"),
                    epsilon,
                ),
                "mass_frozen_prefix_overlap": _prefix_overlap(mass, frozen),
                "mass_rerouting_prefix_overlap": _prefix_overlap(mass, rerouting),
                "output_frozen_prefix_overlap": _prefix_overlap(output, frozen),
                "output_rerouting_prefix_overlap": _prefix_overlap(
                    output, rerouting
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
        full_fit = _median(row["full_output_gain_fit_relative"] for row in rows)
        frozen_fit = _median(row["frozen_vp_gain_fit_relative"] for row in rows)
        rerouting_fit = _median(
            row["rerouting_vp_gain_fit_relative"] for row in rows
        )
        full_test = _median(row["full_output_gain_test_relative"] for row in rows)
        frozen_test = _median(row["frozen_vp_gain_test_relative"] for row in rows)
        rerouting_test = _median(
            row["rerouting_vp_gain_test_relative"] for row in rows
        )
        valid = full_test is not None and full_test > full_gain_min_relative
        seed_rows.append(
            {
                "record_type": "vp_seed_head_median",
                **{field: value for field, value in zip(seed_fields, key)},
                "paired_head_count": len(rows),
                "head_median_full_output_gain_fit_relative": full_fit,
                "head_median_frozen_vp_gain_fit_relative": frozen_fit,
                "head_median_rerouting_vp_gain_fit_relative": rerouting_fit,
                "head_median_full_output_gain_test_relative": full_test,
                "head_median_frozen_vp_gain_test_relative": frozen_test,
                "head_median_rerouting_vp_gain_test_relative": rerouting_test,
                "recovery_denominator_valid": valid,
                "frozen_vp_recovery_test": (
                    None
                    if not valid or frozen_test is None
                    else frozen_test / full_test
                ),
                "rerouting_vp_recovery_test": (
                    None
                    if not valid or rerouting_test is None
                    else rerouting_test / full_test
                ),
                "frozen_vp_gain_positive": (
                    frozen_test is not None and frozen_test > 0.0
                ),
                "rerouting_vp_gain_positive": (
                    rerouting_test is not None and rerouting_test > 0.0
                ),
                "head_median_output_frozen_prefix_overlap": _median(
                    row["output_frozen_prefix_overlap"] for row in rows
                ),
                "head_median_output_rerouting_prefix_overlap": _median(
                    row["output_rerouting_prefix_overlap"] for row in rows
                ),
            }
        )

    budget_fields = ("sample_id", "dataset_index", "layer_id", "budget_tokens")
    budget_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(seed_rows, budget_fields).items(), key=lambda item: str(item[0])
    ):
        frozen_recoveries = [row["frozen_vp_recovery_test"] for row in rows]
        rerouting_recoveries = [
            row["rerouting_vp_recovery_test"] for row in rows
        ]
        budget_rows.append(
            {
                "record_type": "vp_budget_seed_summary",
                **{field: value for field, value in zip(budget_fields, key)},
                "seed_count": len(rows),
                "valid_recovery_seed_count": sum(
                    bool(row["recovery_denominator_valid"]) for row in rows
                ),
                "positive_frozen_vp_gain_seed_count": sum(
                    bool(row["frozen_vp_gain_positive"]) for row in rows
                ),
                "positive_rerouting_vp_gain_seed_count": sum(
                    bool(row["rerouting_vp_gain_positive"]) for row in rows
                ),
                "median_seed_head_median_full_output_gain_fit_relative": _median(
                    row["head_median_full_output_gain_fit_relative"] for row in rows
                ),
                "median_seed_head_median_frozen_vp_gain_fit_relative": _median(
                    row["head_median_frozen_vp_gain_fit_relative"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_gain_fit_relative": _median(
                    row["head_median_rerouting_vp_gain_fit_relative"]
                    for row in rows
                ),
                "median_seed_head_median_full_output_gain_test_relative": _median(
                    row["head_median_full_output_gain_test_relative"] for row in rows
                ),
                "median_seed_head_median_frozen_vp_gain_test_relative": _median(
                    row["head_median_frozen_vp_gain_test_relative"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_gain_test_relative": _median(
                    row["head_median_rerouting_vp_gain_test_relative"]
                    for row in rows
                ),
                "median_seed_frozen_vp_recovery_test": _median(
                    frozen_recoveries
                ),
                "median_seed_rerouting_vp_recovery_test": _median(
                    rerouting_recoveries
                ),
                "median_seed_head_median_output_frozen_prefix_overlap": _median(
                    row["head_median_output_frozen_prefix_overlap"] for row in rows
                ),
                "median_seed_head_median_output_rerouting_prefix_overlap": _median(
                    row["head_median_output_rerouting_prefix_overlap"]
                    for row in rows
                ),
            }
        )

    step_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(candidate_records, (*unit_fields, "step")).items(),
        key=lambda item: str(item[0]),
    ):
        row = rows[0]
        if row.get("candidate_frozen_vp_loss_fit") is None:
            continue
        step_rows.append(
            {
                **{field: value for field, value in zip((*unit_fields, "step"), key)},
                "frozen_vp_output_spearman": row.get(
                    "frozen_vp_output_spearman"
                ),
                "rerouting_vp_output_spearman": row.get(
                    "rerouting_vp_output_spearman"
                ),
                "frozen_vp_output_top1_agreement": float(
                    bool(row.get("frozen_vp_output_top1_agreement"))
                ),
                "rerouting_vp_output_top1_agreement": float(
                    bool(row.get("rerouting_vp_output_top1_agreement"))
                ),
                "frozen_vp_output_top4_recall": float(
                    bool(row.get("frozen_vp_output_top4_recall"))
                ),
                "rerouting_vp_output_top4_recall": float(
                    bool(row.get("rerouting_vp_output_top4_recall"))
                ),
                "frozen_vp_normalized_regret": row.get(
                    "frozen_vp_normalized_regret"
                ),
                "rerouting_vp_normalized_regret": row.get(
                    "rerouting_vp_normalized_regret"
                ),
            }
        )

    candidate_band_rows: List[Dict] = []
    for unit_key, rows in sorted(
        _group_rows(step_rows, unit_fields).items(), key=lambda item: str(item[0])
    ):
        bands = {
            "early_2_4": [row for row in rows if 2 <= int(row["step"]) <= 4],
            "middle_5_8": [row for row in rows if 5 <= int(row["step"]) <= 8],
            "late_9_16": [row for row in rows if 9 <= int(row["step"]) <= 16],
            "all_2_16": [row for row in rows if 2 <= int(row["step"]) <= 16],
        }
        for band, selected_rows in bands.items():
            if not selected_rows:
                continue
            candidate_band_rows.append(
                {
                    "record_type": "vp_candidate_band_unit",
                    **{
                        field: value for field, value in zip(unit_fields, unit_key)
                    },
                    "step_band": band,
                    "step_count": len(selected_rows),
                    "median_frozen_vp_output_spearman": _median(
                        row["frozen_vp_output_spearman"] for row in selected_rows
                    ),
                    "median_rerouting_vp_output_spearman": _median(
                        row["rerouting_vp_output_spearman"]
                        for row in selected_rows
                    ),
                    "frozen_vp_output_top1_agreement_rate": sum(
                        row["frozen_vp_output_top1_agreement"]
                        for row in selected_rows
                    )
                    / len(selected_rows),
                    "rerouting_vp_output_top1_agreement_rate": sum(
                        row["rerouting_vp_output_top1_agreement"]
                        for row in selected_rows
                    )
                    / len(selected_rows),
                    "frozen_vp_output_top4_recall_rate": sum(
                        row["frozen_vp_output_top4_recall"]
                        for row in selected_rows
                    )
                    / len(selected_rows),
                    "rerouting_vp_output_top4_recall_rate": sum(
                        row["rerouting_vp_output_top4_recall"]
                        for row in selected_rows
                    )
                    / len(selected_rows),
                    "median_frozen_vp_normalized_regret": _median(
                        row["frozen_vp_normalized_regret"]
                        for row in selected_rows
                    ),
                    "median_rerouting_vp_normalized_regret": _median(
                        row["rerouting_vp_normalized_regret"]
                        for row in selected_rows
                    ),
                }
            )

    band_seed_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "step_band",
    )
    candidate_band_seed_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(candidate_band_rows, band_seed_fields).items(),
        key=lambda item: str(item[0]),
    ):
        candidate_band_seed_rows.append(
            {
                "record_type": "vp_candidate_band_seed_head_median",
                **{field: value for field, value in zip(band_seed_fields, key)},
                "head_count": len(rows),
                "head_median_frozen_vp_output_spearman": _median(
                    row["median_frozen_vp_output_spearman"] for row in rows
                ),
                "head_median_rerouting_vp_output_spearman": _median(
                    row["median_rerouting_vp_output_spearman"] for row in rows
                ),
                "head_median_frozen_vp_output_top4_recall": _median(
                    row["frozen_vp_output_top4_recall_rate"] for row in rows
                ),
                "head_median_rerouting_vp_output_top4_recall": _median(
                    row["rerouting_vp_output_top4_recall_rate"] for row in rows
                ),
                "head_median_frozen_vp_normalized_regret": _median(
                    row["median_frozen_vp_normalized_regret"] for row in rows
                ),
                "head_median_rerouting_vp_normalized_regret": _median(
                    row["median_rerouting_vp_normalized_regret"] for row in rows
                ),
            }
        )

    band_cell_fields = ("sample_id", "dataset_index", "layer_id", "step_band")
    candidate_band_cell_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(candidate_band_seed_rows, band_cell_fields).items(),
        key=lambda item: str(item[0]),
    ):
        candidate_band_cell_rows.append(
            {
                "record_type": "vp_candidate_band_seed_summary",
                **{field: value for field, value in zip(band_cell_fields, key)},
                "seed_count": len(rows),
                "median_seed_head_median_frozen_vp_output_spearman": _median(
                    row["head_median_frozen_vp_output_spearman"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_output_spearman": _median(
                    row["head_median_rerouting_vp_output_spearman"]
                    for row in rows
                ),
                "median_seed_head_median_frozen_vp_output_top4_recall": _median(
                    row["head_median_frozen_vp_output_top4_recall"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_output_top4_recall": _median(
                    row["head_median_rerouting_vp_output_top4_recall"]
                    for row in rows
                ),
                "median_seed_head_median_frozen_vp_normalized_regret": _median(
                    row["head_median_frozen_vp_normalized_regret"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_normalized_regret": _median(
                    row["head_median_rerouting_vp_normalized_regret"]
                    for row in rows
                ),
            }
        )

    timing_unit_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(selector_timing_records, unit_fields).items(),
        key=lambda item: str(item[0]),
    ):
        by_method = {str(row["method_id"]): row for row in rows}
        output_ids = [value for value in by_method if value.startswith("output_greedy_top")]
        frozen_ids = [value for value in by_method if value.startswith("frozen_vp_greedy_top")]
        rerouting_ids = [value for value in by_method if value.startswith("rerouting_vp_greedy_top")]
        if len(output_ids) != 1 or len(frozen_ids) != 1 or len(rerouting_ids) != 1:
            continue
        output_seconds = float(by_method[output_ids[0]]["selector_seconds"])
        frozen_seconds = float(by_method[frozen_ids[0]]["selector_seconds"])
        rerouting_seconds = float(by_method[rerouting_ids[0]]["selector_seconds"])
        timing_unit_rows.append(
            {
                "record_type": "vp_timing_unit",
                **{field: value for field, value in zip(unit_fields, key)},
                "output_selector_seconds": output_seconds,
                "frozen_vp_selector_seconds": frozen_seconds,
                "rerouting_vp_selector_seconds": rerouting_seconds,
                "frozen_vp_speedup_vs_output": output_seconds
                / max(frozen_seconds, epsilon),
                "rerouting_vp_speedup_vs_output": output_seconds
                / max(rerouting_seconds, epsilon),
            }
        )

    timing_seed_fields = ("sample_id", "dataset_index", "layer_id", "fit_seed")
    timing_seed_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(timing_unit_rows, timing_seed_fields).items(),
        key=lambda item: str(item[0]),
    ):
        timing_seed_rows.append(
            {
                "record_type": "vp_timing_seed_head_median",
                **{field: value for field, value in zip(timing_seed_fields, key)},
                "head_count": len(rows),
                "head_median_frozen_vp_speedup_vs_output": _median(
                    row["frozen_vp_speedup_vs_output"] for row in rows
                ),
                "head_median_rerouting_vp_speedup_vs_output": _median(
                    row["rerouting_vp_speedup_vs_output"] for row in rows
                ),
            }
        )

    timing_cell_fields = ("sample_id", "dataset_index", "layer_id")
    timing_cell_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(timing_seed_rows, timing_cell_fields).items(),
        key=lambda item: str(item[0]),
    ):
        timing_cell_rows.append(
            {
                "record_type": "vp_timing_seed_summary",
                **{field: value for field, value in zip(timing_cell_fields, key)},
                "seed_count": len(rows),
                "median_seed_head_median_frozen_vp_speedup_vs_output": _median(
                    row["head_median_frozen_vp_speedup_vs_output"] for row in rows
                ),
                "median_seed_head_median_rerouting_vp_speedup_vs_output": _median(
                    row["head_median_rerouting_vp_speedup_vs_output"]
                    for row in rows
                ),
            }
        )

    # The raw independent-path rows are intentionally consumed only for
    # provenance/count validation here.  Local exact regret is available only
    # on the common Output-Greedy path, where exact candidate losses already
    # exist without adding more full beta refits.
    if vp_candidate_records and not all(
        row.get("candidate_audit_state") in {"frozen_vp_path", "rerouting_vp_path"}
        for row in vp_candidate_records
    ):
        raise ValueError("unexpected VP candidate audit state")
    return [
        *pair_rows,
        *seed_rows,
        *budget_rows,
        *candidate_band_rows,
        *candidate_band_seed_rows,
        *candidate_band_cell_rows,
        *timing_unit_rows,
        *timing_seed_rows,
        *timing_cell_rows,
    ]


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


def build_two_step_lookahead_summary(
    lookahead_records: Sequence[Mapping],
) -> List[Dict]:
    """Aggregate KV heads first, then matched seed/checkpoint units."""

    if not lookahead_records:
        return []
    seed_unit_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "checkpoint",
        "endpoint_budget",
    )
    seed_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(lookahead_records, seed_unit_fields).items(),
        key=lambda item: str(item[0]),
    ):
        seed_rows.append(
            {
                "record_type": "seed_checkpoint_head_summary",
                **{
                    field: value
                    for field, value in zip(seed_unit_fields, key)
                },
                "kv_head_count": len(rows),
                "switch_count": sum(bool(row["switched"]) for row in rows),
                "switch_rate": sum(bool(row["switched"]) for row in rows)
                / len(rows),
                "head_median_immediate_price_fit": _median(
                    row.get("immediate_price_fit") for row in rows
                ),
                "head_median_future_regret_fit": _median(
                    row.get("future_regret_fit") for row in rows
                ),
                "head_median_future_regret_test": _median(
                    row.get("future_regret_test") for row in rows
                ),
            }
        )

    checkpoint_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "checkpoint",
        "endpoint_budget",
    )
    checkpoint_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(seed_rows, checkpoint_fields).items(),
        key=lambda item: str(item[0]),
    ):
        fit_values = [row["head_median_future_regret_fit"] for row in rows]
        test_values = [row["head_median_future_regret_test"] for row in rows]
        checkpoint_rows.append(
            {
                "record_type": "checkpoint_seed_summary",
                **{
                    field: value
                    for field, value in zip(checkpoint_fields, key)
                },
                "seed_count": len(rows),
                "mean_seed_head_switch_rate": sum(
                    float(row["switch_rate"]) for row in rows
                )
                / len(rows),
                "median_seed_head_median_immediate_price_fit": _median(
                    row["head_median_immediate_price_fit"] for row in rows
                ),
                "median_seed_head_median_future_regret_fit": _median(
                    fit_values
                ),
                "median_seed_head_median_future_regret_test": _median(
                    test_values
                ),
                "positive_fit_seed_count": sum(
                    value is not None and float(value) > 0
                    for value in fit_values
                ),
                "positive_test_seed_count": sum(
                    value is not None and float(value) > 0
                    for value in test_values
                ),
                "negative_test_seed_count": sum(
                    value is not None and float(value) < 0
                    for value in test_values
                ),
            }
        )

    overall_fields = ("sample_id", "dataset_index", "layer_id")
    overall_rows: List[Dict] = []
    for key, rows in sorted(
        _group_rows(seed_rows, overall_fields).items(),
        key=lambda item: str(item[0]),
    ):
        fit_values = [row["head_median_future_regret_fit"] for row in rows]
        test_values = [row["head_median_future_regret_test"] for row in rows]
        immediate_values = [
            row["head_median_immediate_price_fit"] for row in rows
        ]
        decision_count = sum(int(row["kv_head_count"]) for row in rows)
        switch_count = sum(int(row["switch_count"]) for row in rows)
        overall_rows.append(
            {
                "record_type": "overall_summary",
                **{
                    field: value
                    for field, value in zip(overall_fields, key)
                },
                "matched_seed_checkpoint_count": len(rows),
                "kv_head_decision_count": decision_count,
                "switch_count": switch_count,
                "switch_rate": switch_count / max(decision_count, 1),
                "median_unit_immediate_price_fit": _median(immediate_values),
                "median_unit_future_regret_fit": _median(fit_values),
                "median_unit_future_regret_test": _median(test_values),
                "positive_fit_unit_count": sum(
                    value is not None and float(value) > 0
                    for value in fit_values
                ),
                "zero_fit_unit_count": sum(
                    value is not None and float(value) == 0
                    for value in fit_values
                ),
                "positive_test_unit_count": sum(
                    value is not None and float(value) > 0
                    for value in test_values
                ),
                "negative_test_unit_count": sum(
                    value is not None and float(value) < 0
                    for value in test_values
                ),
                "zero_test_unit_count": sum(
                    value is not None and float(value) == 0
                    for value in test_values
                ),
            }
        )
    return [*seed_rows, *checkpoint_rows, *overall_rows]


__all__ = [
    "FROZEN_VP_METHOD_NAME",
    "HYBRID_FULL_GAIN_MIN_RELATIVE",
    "FROZEN_VP_SELECTOR_KIND",
    "MASS_METHOD_ID",
    "MASS_METHOD_NAME",
    "POST_REFIT_MASS_METHOD_NAME",
    "REROUTING_VP_METHOD_NAME",
    "VP_FULL_GAIN_MIN_RELATIVE",
    "OutputGreedyConfig",
    "OutputGreedyProblem",
    "OutputGreedyResult",
    "MassFrozenVPOrderResult",
    "TestQueryGroup",
    "build_hybrid_summary",
    "build_mass_selector_gap_summary",
    "build_output_greedy_paired_summary",
    "build_two_step_lookahead_summary",
    "build_vp_routing_summary",
    "run_output_greedy_audit",
    "select_mass_and_frozen_vp_orders",
    "support_digest",
    "tensor_digest",
    "tensor_row_multiset_digest",
]
