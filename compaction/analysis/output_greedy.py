"""Mass-OMP versus mass-screened output-greedy Key-order audit.

The experiment in this module deliberately isolates Key support selection.
Both arms use the same mass least-squares-with-clamp beta fit and the same
closed-form Value least-squares fit at every evaluated prefix.  Held-out
queries are read only after the complete Q-fit trajectory has been frozen.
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


@dataclass(frozen=True)
class OutputGreedyConfig:
    """Configuration for one per-layer/per-KV-head selection audit."""

    budgets: Tuple[int, ...] = (4, 8, 16, 32)
    candidate_pool_size: int = 32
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
        object.__setattr__(self, "budgets", budgets)

    @property
    def output_method_id(self) -> str:
        return f"output_greedy_top{self.candidate_pool_size}"

    @property
    def output_method_name(self) -> str:
        return (
            "Mass-Screened Output-Greedy "
            f"(Top-{self.candidate_pool_size})"
        )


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
    design: torch.Tensor = field(repr=False)


@dataclass
class OutputGreedyResult:
    """Scalar records plus non-serialized fitted states for verification."""

    method_records: List[Dict]
    candidate_records: List[Dict]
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


def _fit_support(
    dictionary: torch.Tensor,
    target_mass: torch.Tensor,
    target_output: torch.Tensor,
    indices: Sequence[int],
    omp: OMPCompaction,
    epsilon: float,
) -> _SupportFit:
    normalized = tuple(int(index) for index in indices)
    weights = _fit_mass_weights(dictionary, target_mass, normalized, omp)
    design, compact_mass = _routing_design(dictionary, normalized, weights)
    value = solve_value_lsq(design, target_output, ridge=0.0)
    prediction = design @ value
    fit_sse, target_sse, relative = _relative_sse(
        prediction, target_output, epsilon
    )
    mass_ratio = compact_mass / target_mass
    mass_sse = float((mass_ratio.double() - 1.0).square().mean().item())
    return _SupportFit(
        indices=normalized,
        weights=weights.detach().clone(),
        beta=torch.log(weights).detach().clone(),
        value=value.detach().clone(),
        fit_sse=fit_sse,
        fit_target_sse=target_sse,
        fit_relative_sse=relative,
        mass_sse_fit=mass_sse,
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
        mass_order = sorted(
            range(len(candidates)), key=lambda position: (-mass_scores[position], candidates[position])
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
                    "candidate_mass_rank": int(mass_rank_by_position[position]),
                    "candidate_output_loss_fit": output_losses[position],
                    "candidate_output_rank": int(output_rank_by_position[position]),
                    "candidate_fp64_top2_loss": fp64_losses.get(position),
                    "selected_by_mass": position == mass_best_position,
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
            problem.full_k,
            problem.q_fit,
            max_keys=maximum_budget,
            attention_bias=problem.attention_bias_fit,
        )
    )
    if len(mass_order) != maximum_budget or len(set(mass_order)) != maximum_budget:
        raise RuntimeError("Mass-OMP did not return a unique full-length order")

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

    states: Dict[Tuple[str, int], _SupportFit] = {}
    method_records: List[Dict] = []
    method_specs = (
        (MASS_METHOD_ID, MASS_METHOD_NAME, mass_order),
        (config.output_method_id, config.output_method_name, output_order),
    )
    for method_id, method_name, order in method_specs:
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
    diagnostics = {
        **common,
        "mass_method_id": MASS_METHOD_ID,
        "output_method_id": config.output_method_id,
        "candidate_pool_size": config.candidate_pool_size,
        "maximum_budget": maximum_budget,
        "candidate_evaluation_count": len(candidate_records),
        "shared_first_key": int(mass_order[0]),
        "mass_order_unique": len(set(mass_order)) == maximum_budget,
        "output_order_unique": len(set(output_order)) == maximum_budget,
        "qtest_read_only_after_qfit_freeze": True,
        "strict_elastic": False,
        "scalar_records_only": True,
    }
    return OutputGreedyResult(
        method_records=method_records,
        candidate_records=candidate_records,
        support_overlap=overlap,
        diagnostics=diagnostics,
        orders={MASS_METHOD_ID: mass_order, config.output_method_id: output_order},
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


__all__ = [
    "MASS_METHOD_ID",
    "MASS_METHOD_NAME",
    "OutputGreedyConfig",
    "OutputGreedyProblem",
    "OutputGreedyResult",
    "TestQueryGroup",
    "build_output_greedy_paired_summary",
    "run_output_greedy_audit",
    "support_digest",
    "tensor_digest",
    "tensor_row_multiset_digest",
]
