"""Fixed-support Key-order signal and score-validity audit.

The audit deliberately keeps the maximum OMP support and one identity-bound
beta profile fixed.  Candidate moves are scored without fitting their Values;
only a small stratified subset receives exact independent/shared Value fits.
Held-out queries are consumed only after every Q-fit role has been frozen.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    solve_value_lsq,
    teacher_output,
)
from compaction.analysis.multi_budget_kv import fit_joint_value_with_weights


KeyOrderAuditProblem = DualBudgetProblem
ProgressCallback = Callable[[Mapping[str, object]], None]


@dataclass(frozen=True)
class KeyOrderAuditConfig:
    """Numerical and sampling controls for one layer/KV-head audit."""

    budgets: Tuple[int, int, int]
    budget_ratios: Tuple[float, float, float]
    moves_per_stratum: int = 4
    capacity_taus: Tuple[float, ...] = (0.001, 0.0025, 0.005)
    primary_capacity_tau: float = 0.001
    move_seed: int = 23
    bootstrap_seed: int = 29
    bootstrap_reps: int = 2000
    numerical_repeats: int = 3
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        ratios = tuple(float(value) for value in self.budget_ratios)
        taus = tuple(float(value) for value in self.capacity_taus)
        if len(budgets) != 3 or len(ratios) != 3:
            raise ValueError("the order audit requires exactly three budgets")
        if any(value <= 0 for value in budgets):
            raise ValueError("budgets must be positive")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        if any(value <= 0 or value > 1 for value in ratios):
            raise ValueError("budget ratios must lie in (0, 1]")
        if any(left >= right for left, right in zip(ratios, ratios[1:])):
            raise ValueError("budget ratios must be strictly increasing")
        if self.moves_per_stratum <= 0:
            raise ValueError("moves_per_stratum must be positive")
        if not taus or any(value <= 0 or not math.isfinite(value) for value in taus):
            raise ValueError("capacity_taus must be finite and positive")
        if any(left >= right for left, right in zip(taus, taus[1:])):
            raise ValueError("capacity_taus must be strictly increasing")
        primary = float(self.primary_capacity_tau)
        if primary not in taus:
            raise ValueError("primary_capacity_tau must occur in capacity_taus")
        if primary != taus[0]:
            raise ValueError("primary_capacity_tau must be the strictest capacity gate")
        if self.bootstrap_reps < 0:
            raise ValueError("bootstrap_reps must be non-negative")
        if self.numerical_repeats < 0:
            raise ValueError("numerical_repeats must be non-negative")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "budget_ratios", ratios)
        object.__setattr__(self, "capacity_taus", taus)
        object.__setattr__(self, "primary_capacity_tau", primary)


@dataclass
class _OrderFit:
    """Runtime-only exact Value fits for one order."""

    order: List[int]
    ordered_keys: torch.Tensor
    ordered_beta: torch.Tensor
    designs: Dict[int, torch.Tensor]
    independent_values: Dict[int, torch.Tensor]
    shared_value: torch.Tensor
    independent_errors: Dict[int, float]
    shared_errors: Dict[int, float]
    l_ind: float
    l_shared: float
    chi_v: float
    max_kkt_residual: float
    gap_numerator_per_query: torch.Tensor
    target_squared_per_query: torch.Tensor


@dataclass
class KeyOrderAuditResult:
    """JSON-safe audit rows.  No runtime Tensor is exposed."""

    candidate_score_records: List[Dict]
    move_fit_records: List[Dict]
    selected_move_records: List[Dict]
    qtest_records: List[Dict]
    capacity_sensitivity_records: List[Dict]
    boundary_summaries: List[Dict]
    diagnostics: Dict


def capacity_field_name(tau: float) -> str:
    text = f"{float(tau):.8f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"matched_tau_{text}"


def capacity_gate_results(
    per_budget_delta: Mapping[int, float], capacity_taus: Sequence[float]
) -> Dict[str, bool]:
    """Apply every all-budget non-inferiority gate with inclusive boundaries."""

    if not per_budget_delta:
        raise ValueError("per_budget_delta must be non-empty")
    maximum = max(float(value) for value in per_budget_delta.values())
    return {
        capacity_field_name(tau): bool(maximum <= float(tau))
        for tau in capacity_taus
    }


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = ":".join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def move_key_before_boundary(
    order: Sequence[int], source_position: int, boundary: int
) -> List[int]:
    """Move a zero-based suffix position into the last slot of prefix ``boundary``."""

    result = [int(index) for index in order]
    source_position = int(source_position)
    boundary = int(boundary)
    if boundary <= 0 or boundary >= len(result):
        raise ValueError("boundary must leave a non-empty suffix")
    if source_position < boundary or source_position >= len(result):
        raise ValueError("source_position must lie strictly after the boundary")
    moved = result.pop(source_position)
    result.insert(boundary - 1, moved)
    return result


def _ordered_tensors(
    full_k: torch.Tensor,
    order: Sequence[int],
    beta_by_identity: Mapping[int, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    indices = torch.tensor(list(order), dtype=torch.long, device=full_k.device)
    keys = full_k[indices].float()
    beta = torch.tensor(
        [float(beta_by_identity[int(index)]) for index in order],
        dtype=torch.float32,
        device=full_k.device,
    )
    return keys, beta


def _stationarity_residual(
    design: torch.Tensor,
    value: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> float:
    design64 = design.double()
    residual64 = design64 @ value.double() - target.double()
    gradient = design64.transpose(0, 1) @ residual64
    denominator = (
        design64.norm() * residual64.norm()
        + design64.transpose(0, 1).matmul(target.double()).norm()
        + epsilon
    )
    return float((gradient.norm() / denominator).item())


def fit_order_values(
    full_k: torch.Tensor,
    q_fit: torch.Tensor,
    y_fit: torch.Tensor,
    order: Sequence[int],
    beta_by_identity: Mapping[int, float],
    budgets: Sequence[int],
    epsilon: float = 1e-12,
) -> _OrderFit:
    """Fit exact per-budget and equal-weight shared Values for one fixed order."""

    normalized_budgets = tuple(int(value) for value in budgets)
    if normalized_budgets[-1] != len(order):
        raise ValueError("order length must equal the maximum budget")
    ordered_keys, ordered_beta = _ordered_tensors(full_k, order, beta_by_identity)
    designs: Dict[int, torch.Tensor] = {}
    independent_values: Dict[int, torch.Tensor] = {}
    independent_errors: Dict[int, float] = {}
    target_norm_squared = float(y_fit.double().square().sum().item())
    denominator = max(target_norm_squared, epsilon)
    max_kkt = 0.0

    for budget in normalized_budgets:
        design = compact_design(
            q_fit, ordered_keys[:budget], ordered_beta[:budget]
        )
        value = solve_value_lsq(design, y_fit, ridge=0.0)
        residual = design.double() @ value.double() - y_fit.double()
        designs[budget] = design
        independent_values[budget] = value
        independent_errors[budget] = float(residual.square().sum().item() / denominator)
        max_kkt = max(
            max_kkt,
            _stationarity_residual(design, value, y_fit, epsilon),
        )

    equal_weights = tuple(1.0 for _ in normalized_budgets)
    shared_value = fit_joint_value_with_weights(
        designs,
        y_fit,
        normalized_budgets,
        equal_weights,
        ridge=0.0,
    )
    shared_errors: Dict[int, float] = {}
    gap_per_query = torch.zeros(
        y_fit.shape[0], dtype=torch.float64, device=y_fit.device
    )
    for budget in normalized_budgets:
        design64 = designs[budget].double()
        independent_residual = (
            design64 @ independent_values[budget].double() - y_fit.double()
        )
        shared_residual = design64 @ shared_value[:budget].double() - y_fit.double()
        shared_errors[budget] = float(
            shared_residual.square().sum().item() / denominator
        )
        gap_per_query += (
            shared_residual.square().sum(dim=1)
            - independent_residual.square().sum(dim=1)
        ) / len(normalized_budgets)

    maximum_budget = normalized_budgets[-1]
    stacked_design = torch.cat(
        [
            torch.nn.functional.pad(
                designs[budget], (0, maximum_budget - budget)
            )
            / math.sqrt(len(normalized_budgets))
            for budget in normalized_budgets
        ],
        dim=0,
    )
    stacked_target = torch.cat(
        [y_fit / math.sqrt(len(normalized_budgets)) for _ in normalized_budgets],
        dim=0,
    )
    max_kkt = max(
        max_kkt,
        _stationarity_residual(
            stacked_design, shared_value, stacked_target, epsilon
        ),
    )

    l_ind = sum(independent_errors.values()) / len(normalized_budgets)
    l_shared = sum(shared_errors.values()) / len(normalized_budgets)
    return _OrderFit(
        order=list(order),
        ordered_keys=ordered_keys,
        ordered_beta=ordered_beta,
        designs=designs,
        independent_values=independent_values,
        shared_value=shared_value,
        independent_errors=independent_errors,
        shared_errors=shared_errors,
        l_ind=float(l_ind),
        l_shared=float(l_shared),
        chi_v=float(l_shared - l_ind),
        max_kkt_residual=float(max_kkt),
        gap_numerator_per_query=gap_per_query.detach(),
        target_squared_per_query=y_fit.double().square().sum(dim=1).detach(),
    )


def _z_scores(values: Sequence[float], epsilon: float) -> List[float]:
    if not values:
        return []
    mean = sum(float(value) for value in values) / len(values)
    variance = sum((float(value) - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(max(variance, 0.0))
    if std <= epsilon:
        return [0.0 for _ in values]
    return [(float(value) - mean) / std for value in values]


def score_boundary_candidates(
    problem: KeyOrderAuditProblem,
    baseline_order: Sequence[int],
    beta_by_identity: Mapping[int, float],
    boundary: int,
    next_budget: int,
    y_fit: torch.Tensor,
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Score every candidate in the immediately following budget block."""

    boundary = int(boundary)
    next_budget = int(next_budget)
    if boundary < 2:
        raise ValueError("boundary must be at least two for residual scoring")
    if next_budget <= boundary or next_budget > len(baseline_order):
        raise ValueError("next_budget must extend the boundary inside max support")

    ordered_keys, ordered_beta = _ordered_tensors(
        problem.full_k, baseline_order, beta_by_identity
    )
    logits = (
        problem.q_fit.float() @ ordered_keys.float().transpose(0, 1)
        / math.sqrt(ordered_keys.shape[1])
        + ordered_beta.float()
    )
    previous_design = torch.softmax(
        logits[:, : boundary - 1], dim=-1, dtype=torch.float32
    )
    previous_value = solve_value_lsq(previous_design, y_fit, ridge=0.0)
    previous_residual = y_fit.float() - previous_design @ previous_value.float()
    y_norm_squared = max(float(y_fit.double().square().sum().item()), epsilon)
    previous_norm = max(float(previous_design.double().norm().item()), epsilon)
    raw: List[Dict] = []

    for source_position in range(boundary, next_budget):
        prefix_positions = [*range(boundary - 1), source_position]
        transition_positions = [*prefix_positions, boundary - 1]
        design_b = torch.softmax(
            logits[:, prefix_positions], dim=-1, dtype=torch.float32
        )
        design_next = torch.softmax(
            logits[:, transition_positions], dim=-1, dtype=torch.float32
        )
        candidate_column = design_b[:, -1]
        candidate_projection = solve_value_lsq(
            previous_design,
            candidate_column.unsqueeze(1),
            ridge=0.0,
        ).squeeze(1)
        candidate_basis = (
            candidate_column.float()
            - previous_design.float() @ candidate_projection.float()
        )
        information_gain = float(
            (
                (candidate_basis.float().unsqueeze(0) @ previous_residual.float())
                .double()
                .square()
                .sum()
                / (
                    (candidate_basis.double().square().sum() + epsilon)
                    * y_norm_squared
                )
            ).item()
        )
        routing_disturbance = float(
            (
                (design_b[:, :-1].double() - previous_design.double()).norm()
                / previous_norm
            ).item()
        )
        old_routing = design_next[:, :-1].double()
        new_column = design_next[:, -1].double()
        coupling_denominator = (
            old_routing.norm() * new_column.norm() + epsilon
        )
        beta_coupling = float(
            (
                (old_routing.transpose(0, 1) @ new_column).norm()
                / coupling_denominator
            ).item()
        )
        routing_drift = float(
            (design_next[:, :-1].double() - design_b.double()).norm().item()
        )
        normalized_routing_drift = float(
            routing_drift / max(float(design_b.double().norm().item()), epsilon)
        )
        raw.append(
            {
                "boundary_tokens": boundary,
                "next_budget_tokens": next_budget,
                "source_position": source_position + 1,
                "destination_position": boundary,
                "moved_key_index": int(baseline_order[source_position]),
                "displaced_key_index": int(baseline_order[boundary - 1]),
                "information_gain": information_gain,
                "routing_disturbance": routing_disturbance,
                "beta_coupling_proxy": beta_coupling,
                "routing_drift_frobenius": routing_drift,
                "routing_drift_relative": normalized_routing_drift,
            }
        )

    gain_z = _z_scores([row["information_gain"] for row in raw], epsilon)
    disturbance_z = _z_scores(
        [row["routing_disturbance"] for row in raw], epsilon
    )
    coupling_z = _z_scores([row["beta_coupling_proxy"] for row in raw], epsilon)
    for row, z_gain, z_disturbance, z_coupling in zip(
        raw, gain_z, disturbance_z, coupling_z
    ):
        row["information_gain_z"] = float(z_gain)
        row["routing_disturbance_z"] = float(z_disturbance)
        row["beta_coupling_proxy_z"] = float(z_coupling)
        row["combined_score"] = float(z_gain - z_disturbance - z_coupling)
    ranked = sorted(raw, key=lambda row: (-row["combined_score"], row["source_position"]))
    for rank, row in enumerate(ranked, start=1):
        row["score_rank"] = rank
        row["candidate_count"] = len(raw)
    return raw


def select_scored_candidates(
    score_records: Sequence[Mapping[str, object]],
    moves_per_stratum: int,
    seed: int,
) -> List[Dict]:
    """Select disjoint top, middle, and random score strata."""

    ranked = sorted(
        (dict(row) for row in score_records),
        key=lambda row: (-float(row["combined_score"]), int(row["source_position"])),
    )
    if not ranked:
        return []
    chosen: List[Dict] = []
    chosen_sources = set()

    def add(rows: Sequence[Dict], stratum: str) -> None:
        for row in rows:
            source = int(row["source_position"])
            if source in chosen_sources:
                continue
            selected = dict(row)
            selected["stratum"] = stratum
            selected["selection_order"] = len(chosen) + 1
            chosen.append(selected)
            chosen_sources.add(source)

    add(ranked[:moves_per_stratum], "top")
    median_rank = (len(ranked) + 1) / 2.0
    middle_candidates = sorted(
        (row for row in ranked if int(row["source_position"]) not in chosen_sources),
        key=lambda row: (
            abs(float(row["score_rank"]) - median_rank),
            int(row["score_rank"]),
        ),
    )
    add(middle_candidates[:moves_per_stratum], "middle")
    remaining = [
        row for row in ranked if int(row["source_position"]) not in chosen_sources
    ]
    rng = random.Random(int(seed))
    rng.shuffle(remaining)
    add(remaining[:moves_per_stratum], "random")
    return chosen


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(float(value) for value in values), key=lambda item: item[1])
    ranks = [0.0] * len(indexed)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[indexed[position][0]] = average
        cursor = end
    return ranks


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return float("nan")
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left_rank, right_rank)
    )
    left_norm = math.sqrt(sum((x - left_mean) ** 2 for x in left_rank))
    right_norm = math.sqrt(sum((y - right_mean) ** 2 for y in right_rank))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return float(numerator / (left_norm * right_norm))


def _quantile(values: torch.Tensor, probability: float) -> float:
    if values.numel() == 0:
        return float("nan")
    return float(torch.quantile(values.float(), float(probability)).item())


def _bootstrap_delta_chi_many(
    candidates: Mapping[int, _OrderFit],
    baseline: _OrderFit,
    reps: int,
    seed: int,
    epsilon: float,
) -> Dict[int, Dict[str, float]]:
    """Bootstrap all sampled moves with one shared set of Q-fit resamples."""

    sources = sorted(int(source) for source in candidates)
    if not sources:
        return {}
    deltas = torch.stack(
        [
            candidates[source].gap_numerator_per_query.double()
            - baseline.gap_numerator_per_query.double()
            for source in sources
        ],
        dim=0,
    )
    target = baseline.target_squared_per_query.double()
    estimates = deltas.sum(dim=1) / (target.sum() + epsilon)
    if reps <= 0:
        return {
            source: {
                "estimate": float(estimates[position].item()),
                "lower": float(estimates[position].item()),
                "upper": float(estimates[position].item()),
                "absolute_deviation_p95": 0.0,
            }
            for position, source in enumerate(sources)
        }

    generator = torch.Generator(device=deltas.device)
    generator.manual_seed(int(seed))
    samples = []
    count = int(deltas.shape[1])
    remaining = int(reps)
    while remaining > 0:
        chunk = min(128, remaining)
        indices = torch.randint(
            count,
            (chunk, count),
            generator=generator,
            device=deltas.device,
        )
        numerator = deltas[:, indices].sum(dim=2).transpose(0, 1)
        denominator = target[indices].sum(dim=1, keepdim=True) + epsilon
        samples.append((numerator / denominator).float())
        remaining -= chunk
    values = torch.cat(samples, dim=0)
    result: Dict[int, Dict[str, float]] = {}
    for position, source in enumerate(sources):
        estimate = float(estimates[position].item())
        source_values = values[:, position]
        result[source] = {
            "estimate": estimate,
            "lower": _quantile(source_values, 0.025),
            "upper": _quantile(source_values, 0.975),
            "absolute_deviation_p95": _quantile(
                (source_values - estimate).abs(), 0.95
            ),
        }
    return result


def _numerical_chi_spread(
    problem: KeyOrderAuditProblem,
    y_fit: torch.Tensor,
    order: Sequence[int],
    beta_by_identity: Mapping[int, float],
    config: KeyOrderAuditConfig,
    seed: int,
) -> float:
    if config.numerical_repeats <= 0:
        return 0.0
    reference = fit_order_values(
        problem.full_k,
        problem.q_fit,
        y_fit,
        order,
        beta_by_identity,
        config.budgets,
        config.epsilon,
    ).chi_v
    generator = torch.Generator(device=problem.q_fit.device)
    generator.manual_seed(int(seed))
    deviations = []
    for _ in range(config.numerical_repeats):
        permutation = torch.randperm(
            problem.q_fit.shape[0],
            generator=generator,
            device=problem.q_fit.device,
        )
        repeated = fit_order_values(
            problem.full_k,
            problem.q_fit[permutation],
            y_fit[permutation],
            order,
            beta_by_identity,
            config.budgets,
            config.epsilon,
        )
        deviations.append(abs(repeated.chi_v - reference))
    return max(deviations, default=0.0)


def _move_fit_record(
    problem: KeyOrderAuditProblem,
    selected: Mapping[str, object],
    fit: _OrderFit,
    baseline: _OrderFit,
    config: KeyOrderAuditConfig,
    elapsed_seconds: float,
) -> Dict:
    per_budget_delta = {
        budget: fit.independent_errors[budget] - baseline.independent_errors[budget]
        for budget in config.budgets
    }
    max_capacity_delta = max(per_budget_delta.values())
    record = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        **dict(selected),
        "l_ind": fit.l_ind,
        "l_shared": fit.l_shared,
        "chi_v": fit.chi_v,
        "delta_l_ind": fit.l_ind - baseline.l_ind,
        "delta_l_shared": fit.l_shared - baseline.l_shared,
        "delta_chi_v": fit.chi_v - baseline.chi_v,
        "oracle_gain": baseline.chi_v - fit.chi_v,
        "max_capacity_delta": max_capacity_delta,
        "kkt_residual": fit.max_kkt_residual,
        "max_kkt_residual": fit.max_kkt_residual,
        "elapsed_seconds": float(elapsed_seconds),
    }
    for budget in config.budgets:
        record[f"ind_error_b{budget}"] = fit.independent_errors[budget]
        record[f"shared_error_b{budget}"] = fit.shared_errors[budget]
        record[f"delta_ind_error_b{budget}"] = per_budget_delta[budget]
    record.update(capacity_gate_results(per_budget_delta, config.capacity_taus))
    return record


def select_qfit_roles(
    move_records: Sequence[Mapping[str, object]],
    primary_tau: float,
) -> List[Dict]:
    """Freeze OMP/score/oracle/random roles using Q-fit records only."""

    if not move_records:
        raise ValueError("at least one fitted move is required")
    rows = [dict(row) for row in move_records]
    score_best = min(
        rows,
        key=lambda row: (-float(row["combined_score"]), int(row["source_position"])),
    )
    primary_field = capacity_field_name(primary_tau)
    matched = [row for row in rows if bool(row[primary_field])]
    oracle_pool = matched if matched else rows
    oracle = min(
        oracle_pool,
        key=lambda row: (
            float(row["delta_chi_v"]),
            float(row["delta_l_shared"]),
            int(row["source_position"]),
        ),
    )
    random_rows = [row for row in rows if row.get("stratum") == "random"]
    random_choice = min(
        random_rows or rows,
        key=lambda row: int(row.get("selection_order", 0)),
    )
    roles = [
        {
            "role": "omp",
            "source_position": None,
            "moved_key_index": None,
            "oracle_fallback": False,
        },
        {
            "role": "score_best",
            "source_position": int(score_best["source_position"]),
            "moved_key_index": int(score_best["moved_key_index"]),
            "oracle_fallback": False,
        },
        {
            "role": "qfit_oracle",
            "source_position": int(oracle["source_position"]),
            "moved_key_index": int(oracle["moved_key_index"]),
            "oracle_fallback": not bool(matched),
        },
        {
            "role": "random",
            "source_position": int(random_choice["source_position"]),
            "moved_key_index": int(random_choice["moved_key_index"]),
            "oracle_fallback": False,
        },
    ]
    return roles


def _capacity_sensitivity_rows(
    problem: KeyOrderAuditProblem,
    boundary: int,
    move_records: Sequence[Mapping[str, object]],
    score_best_source: int,
    config: KeyOrderAuditConfig,
    bootstrap_by_source: Mapping[int, Mapping[str, float]],
) -> List[Dict]:
    rows = []
    for tau in config.capacity_taus:
        field = capacity_field_name(tau)
        matched = [dict(row) for row in move_records if bool(row[field])]
        improved = [row for row in matched if float(row["delta_chi_v"]) < 0]
        best = min(
            matched,
            key=lambda row: (
                float(row["delta_chi_v"]),
                int(row["source_position"]),
            ),
        ) if matched else None
        score_best = next(
            row
            for row in move_records
            if int(row["source_position"]) == int(score_best_source)
        )
        best_bootstrap = (
            bootstrap_by_source[int(best["source_position"])]
            if best is not None
            else None
        )
        rows.append(
            {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                "tau": float(tau),
                "is_primary_tau": bool(tau == config.primary_capacity_tau),
                "evaluated_move_count": len(move_records),
                "matched_move_count": len(matched),
                "improved_move_count": len(improved),
                "improvement_rate_among_matched": (
                    len(improved) / len(matched) if matched else 0.0
                ),
                "best_source_position": (
                    int(best["source_position"]) if best is not None else None
                ),
                "best_delta_chi_v": (
                    float(best["delta_chi_v"]) if best is not None else None
                ),
                "best_bootstrap_lower": (
                    float(best_bootstrap["lower"])
                    if best_bootstrap is not None
                    else None
                ),
                "best_bootstrap_upper": (
                    float(best_bootstrap["upper"])
                    if best_bootstrap is not None
                    else None
                ),
                "best_improved_after_bootstrap": bool(
                    best is not None
                    and float(best["delta_chi_v"]) < 0
                    and best_bootstrap is not None
                    and float(best_bootstrap["upper"]) < 0
                ),
                "score_best_matched": bool(score_best[field]),
                "score_best_improved": bool(
                    score_best[field] and float(score_best["delta_chi_v"]) < 0
                ),
            }
        )
    return rows


def _qtest_records_for_role(
    problem: KeyOrderAuditProblem,
    fit: _OrderFit,
    boundary: int,
    role_record: Mapping[str, object],
    budgets: Sequence[int],
    epsilon: float,
) -> List[Dict]:
    records: List[Dict] = []
    for group in problem.test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head]
            target = teacher_output(queries, problem.full_k, problem.full_v)
            target_norm = max(float(target.double().square().sum().item()), epsilon)
            for budget in budgets:
                design = compact_design(
                    queries,
                    fit.ordered_keys[:budget],
                    fit.ordered_beta[:budget],
                )
                independent_output = design @ fit.independent_values[budget]
                shared_output = design @ fit.shared_value[:budget]
                shared_ind_raw = float(
                    (shared_output.double() - independent_output.double())
                    .square()
                    .sum()
                    .item()
                )
                shared_y_raw = float(
                    (shared_output.double() - target.double()).square().sum().item()
                )
                independent_y_raw = float(
                    (independent_output.double() - target.double())
                    .square()
                    .sum()
                    .item()
                )
                records.append(
                    {
                        "sample_id": problem.sample_id,
                        "question_id": group.question_id,
                        "layer_id": problem.layer_id,
                        "kv_head_id": problem.kv_head_id,
                        "query_head_id": int(query_head_id),
                        "boundary_tokens": int(boundary),
                        "role": str(role_record["role"]),
                        "source_position": role_record.get("source_position"),
                        "moved_key_index": role_record.get("moved_key_index"),
                        "oracle_fallback": bool(
                            role_record.get("oracle_fallback", False)
                        ),
                        "budget_tokens": int(budget),
                        "num_test_queries": int(queries.shape[0]),
                        "shared_ind_gap_raw": shared_ind_raw,
                        "shared_ind_gap": shared_ind_raw / target_norm,
                        "shared_to_y_raw": shared_y_raw,
                        "shared_to_y": shared_y_raw / target_norm,
                        "independent_to_y_raw": independent_y_raw,
                        "independent_to_y": independent_y_raw / target_norm,
                    }
                )
    return records


def _emit(callback: Optional[ProgressCallback], event: Mapping[str, object]) -> None:
    if callback is not None:
        callback(dict(event))


def run_key_order_audit(
    problem: KeyOrderAuditProblem,
    omp: OMPCompaction,
    config: KeyOrderAuditConfig,
    progress: Optional[ProgressCallback] = None,
) -> KeyOrderAuditResult:
    """Run one fixed-support order audit without Q-test selection leakage."""

    maximum_budget = config.budgets[-1]
    if maximum_budget > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds FullKV token count")
    if problem.q_fit.shape[0] < maximum_budget:
        raise ValueError(
            "max_budget_exceeds_qfit: "
            f"maximum budget {maximum_budget} exceeds Q-fit rows {problem.q_fit.shape[0]}"
        )
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("fixed-support audit requires OMP key dropping disabled")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    _emit(
        progress,
        {
            "stage": "omp_start",
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "maximum_budget": maximum_budget,
            "qfit_rows": int(problem.q_fit.shape[0]),
        },
    )
    omp_start = time.perf_counter()
    checkpoint = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        [maximum_budget],
        problem.attention_bias_fit,
    )[maximum_budget]
    baseline_order = [int(index) for index in checkpoint["indices"]]
    beta_ref = omp.fit_beta_for_indices(
        problem.full_k,
        problem.q_fit,
        baseline_order,
        problem.attention_bias_fit,
    ).float()
    beta_by_identity = {
        int(index): float(beta_ref[position].item())
        for position, index in enumerate(baseline_order)
    }
    baseline = fit_order_values(
        problem.full_k,
        problem.q_fit,
        y_fit,
        baseline_order,
        beta_by_identity,
        config.budgets,
        config.epsilon,
    )
    baseline_elapsed = time.perf_counter() - omp_start
    _emit(
        progress,
        {
            "stage": "baseline_fit",
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "budgets": list(config.budgets),
            "support_size": maximum_budget,
            "l_ind": baseline.l_ind,
            "l_shared": baseline.l_shared,
            "chi_v": baseline.chi_v,
            "max_kkt_residual": baseline.max_kkt_residual,
            "elapsed_seconds": baseline_elapsed,
        },
    )

    _emit(
        progress,
        {
            "stage": "numerical_check_start",
            "scope": "baseline",
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "repeats": config.numerical_repeats,
        },
    )
    baseline_numerical_spread = _numerical_chi_spread(
        problem,
        y_fit,
        baseline_order,
        beta_by_identity,
        config,
        stable_seed(
            config.bootstrap_seed,
            problem.sample_id,
            problem.layer_id,
            problem.kv_head_id,
            "baseline_numeric",
        ),
    )
    _emit(
        progress,
        {
            "stage": "numerical_check_complete",
            "scope": "baseline",
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "numerical_spread": baseline_numerical_spread,
        },
    )

    candidate_score_records: List[Dict] = []
    move_fit_records: List[Dict] = []
    selected_move_records: List[Dict] = []
    qtest_records: List[Dict] = []
    capacity_sensitivity_records: List[Dict] = []
    boundary_summaries: List[Dict] = []
    pending_qtest_evaluations: List[Tuple[int, Dict, _OrderFit]] = []

    for boundary_index, boundary in enumerate(config.budgets[:-1]):
        next_budget = config.budgets[boundary_index + 1]
        _emit(
            progress,
            {
                "stage": "candidate_scoring_start",
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                "next_budget_tokens": int(next_budget),
                "candidate_count": int(next_budget - boundary),
            },
        )
        scored = score_boundary_candidates(
            problem,
            baseline_order,
            beta_by_identity,
            boundary,
            next_budget,
            y_fit,
            config.epsilon,
        )
        for row in scored:
            row.update(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                }
            )
        candidate_score_records.extend(scored)
        selection_seed = stable_seed(
            config.move_seed,
            problem.sample_id,
            problem.layer_id,
            problem.kv_head_id,
            boundary,
        )
        selected = select_scored_candidates(
            scored, config.moves_per_stratum, selection_seed
        )
        if not selected:
            raise RuntimeError(f"no candidate move available at boundary {boundary}")
        _emit(
            progress,
            {
                "stage": "candidate_scoring_complete",
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                "candidate_count": len(scored),
                "selected_move_count": len(selected),
            },
        )

        fits_by_source: Dict[int, _OrderFit] = {}
        records_for_boundary: List[Dict] = []
        for move_index, selected_row in enumerate(selected, start=1):
            move_start = time.perf_counter()
            source_position = int(selected_row["source_position"])
            moved_order = move_key_before_boundary(
                baseline_order, source_position - 1, boundary
            )
            fitted = fit_order_values(
                problem.full_k,
                problem.q_fit,
                y_fit,
                moved_order,
                beta_by_identity,
                config.budgets,
                config.epsilon,
            )
            fits_by_source[source_position] = fitted
            record = _move_fit_record(
                problem,
                selected_row,
                fitted,
                baseline,
                config,
                time.perf_counter() - move_start,
            )
            record["move_index"] = move_index
            record["move_count"] = len(selected)
            records_for_boundary.append(record)
            move_fit_records.append(record)
            _emit(progress, {"stage": "move_fit", **record})

        roles = select_qfit_roles(records_for_boundary, config.primary_capacity_tau)
        score_role = next(role for role in roles if role["role"] == "score_best")
        oracle_role = next(role for role in roles if role["role"] == "qfit_oracle")
        score_source = int(score_role["source_position"])
        oracle_source = int(oracle_role["source_position"])
        min_record = min(records_for_boundary, key=lambda row: float(row["chi_v"]))
        max_record = max(records_for_boundary, key=lambda row: float(row["chi_v"]))
        min_source = int(min_record["source_position"])
        max_source = int(max_record["source_position"])

        bootstrap_by_source = _bootstrap_delta_chi_many(
            fits_by_source,
            baseline,
            config.bootstrap_reps,
            stable_seed(
                config.bootstrap_seed,
                problem.sample_id,
                problem.layer_id,
                problem.kv_head_id,
                boundary,
                "bootstrap",
            ),
            config.epsilon,
        )
        bootstrap_noise = max(
            (row["absolute_deviation_p95"] for row in bootstrap_by_source.values()),
            default=0.0,
        )

        _emit(
            progress,
            {
                "stage": "numerical_check_start",
                "scope": "boundary_extremes",
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                "repeats": config.numerical_repeats,
            },
        )
        candidate_numerical_spread = 0.0
        for source in sorted({min_source, max_source}):
            candidate_numerical_spread = max(
                candidate_numerical_spread,
                _numerical_chi_spread(
                    problem,
                    y_fit,
                    fits_by_source[source].order,
                    beta_by_identity,
                    config,
                    stable_seed(
                        config.bootstrap_seed,
                        problem.sample_id,
                        problem.layer_id,
                        problem.kv_head_id,
                        boundary,
                        source,
                        "numeric",
                    ),
                ),
            )
        numerical_floor = max(baseline_numerical_spread, candidate_numerical_spread)
        _emit(
            progress,
            {
                "stage": "numerical_check_complete",
                "scope": "boundary_extremes",
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                "numerical_spread": candidate_numerical_spread,
                "numerical_floor": numerical_floor,
            },
        )
        chi_values = [float(row["chi_v"]) for row in records_for_boundary]
        chi_range = max(chi_values) - min(chi_values)
        noise_threshold = max(bootstrap_noise, 10.0 * numerical_floor)
        rho = spearman_correlation(
            [float(row["combined_score"]) for row in records_for_boundary],
            [float(row["oracle_gain"]) for row in records_for_boundary],
        )

        sensitivity = _capacity_sensitivity_rows(
            problem,
            boundary,
            records_for_boundary,
            score_source,
            config,
            bootstrap_by_source,
        )
        capacity_sensitivity_records.extend(sensitivity)
        oracle_record = next(
            row
            for row in records_for_boundary
            if int(row["source_position"]) == oracle_source
        )
        oracle_bootstrap = bootstrap_by_source[oracle_source]
        summary = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "boundary_tokens": int(boundary),
            "next_budget_tokens": int(next_budget),
            "candidate_count": len(scored),
            "evaluated_move_count": len(records_for_boundary),
            "complete_twelve_move_protocol": len(records_for_boundary) == 3 * config.moves_per_stratum,
            "score_best_source_position": score_source,
            "primary_oracle_source_position": oracle_source,
            "primary_oracle_fallback": bool(oracle_role["oracle_fallback"]),
            "primary_oracle_delta_chi_v": float(oracle_record["delta_chi_v"]),
            "primary_oracle_bootstrap_lower": oracle_bootstrap["lower"],
            "primary_oracle_bootstrap_upper": oracle_bootstrap["upper"],
            "spearman_score_vs_oracle_gain": rho,
            "chi_v_min": min(chi_values),
            "chi_v_max": max(chi_values),
            "chi_v_range": chi_range,
            "bootstrap_noise_p95": bootstrap_noise,
            "numerical_floor": numerical_floor,
            "noise_threshold": noise_threshold,
            "signal_above_noise": bool(chi_range > noise_threshold),
        }
        for sensitivity_row in sensitivity:
            suffix = str(sensitivity_row["tau"]).replace(".", "p")
            summary[f"matched_count_tau_{suffix}"] = sensitivity_row[
                "matched_move_count"
            ]
            summary[f"improved_count_tau_{suffix}"] = sensitivity_row[
                "improved_move_count"
            ]
        boundary_summaries.append(summary)

        for role in roles:
            role_row = {
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "boundary_tokens": int(boundary),
                **role,
            }
            if role["source_position"] is not None:
                source_record = next(
                    row
                    for row in records_for_boundary
                    if int(row["source_position"]) == int(role["source_position"])
                )
                role_row.update(
                    {
                        "stratum": source_record["stratum"],
                        "combined_score": source_record["combined_score"],
                        "delta_chi_v": source_record["delta_chi_v"],
                        "max_capacity_delta": source_record["max_capacity_delta"],
                        **{
                            capacity_field_name(tau): source_record[
                                capacity_field_name(tau)
                            ]
                            for tau in config.capacity_taus
                        },
                    }
                )
            selected_move_records.append(role_row)
            fit = (
                baseline
                if role["role"] == "omp"
                else fits_by_source[int(role["source_position"])]
            )
            pending_qtest_evaluations.append((int(boundary), dict(role), fit))

        _emit(
            progress,
            {
                "stage": "boundary_complete",
                **summary,
                "capacity_sensitivity": sensitivity,
            },
        )

    # Freeze every boundary's Q-fit roles before materializing or printing any
    # held-out metric.  This ordering is part of the anti-leakage protocol.
    for boundary, role, fit in pending_qtest_evaluations:
        role_test_records = _qtest_records_for_role(
            problem,
            fit,
            boundary,
            role,
            config.budgets,
            config.epsilon,
        )
        qtest_records.extend(role_test_records)
        for test_record in role_test_records:
            _emit(progress, {"stage": "qtest", **test_record})
        for budget in config.budgets:
            budget_rows = [
                row
                for row in role_test_records
                if int(row["budget_tokens"]) == int(budget)
            ]
            if budget_rows:
                _emit(
                    progress,
                    {
                        "stage": "qtest_summary",
                        "sample_id": problem.sample_id,
                        "layer_id": problem.layer_id,
                        "kv_head_id": problem.kv_head_id,
                        "boundary_tokens": int(boundary),
                        "role": str(role["role"]),
                        "source_position": role.get("source_position"),
                        "oracle_fallback": bool(
                            role.get("oracle_fallback", False)
                        ),
                        "budget_tokens": int(budget),
                        "record_count": len(budget_rows),
                        "shared_ind_gap": sum(
                            float(row["shared_ind_gap"])
                            for row in budget_rows
                        )
                        / len(budget_rows),
                        "shared_to_y": sum(
                            float(row["shared_to_y"]) for row in budget_rows
                        )
                        / len(budget_rows),
                        "independent_to_y": sum(
                            float(row["independent_to_y"])
                            for row in budget_rows
                        )
                        / len(budget_rows),
                    },
                )

    evidence_level = "no evidence"
    improvement_by_tau = {
        tau: any(
            row["tau"] == tau and bool(row["best_improved_after_bootstrap"])
            for row in capacity_sensitivity_records
        )
        for tau in config.capacity_taus
    }
    if improvement_by_tau[config.capacity_taus[0]]:
        evidence_level = "strong evidence"
    elif len(config.capacity_taus) > 1 and improvement_by_tau[config.capacity_taus[1]]:
        evidence_level = "moderate evidence"
    elif improvement_by_tau[config.capacity_taus[-1]]:
        evidence_level = "weak evidence"

    diagnostics = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "budgets": list(config.budgets),
        "budget_ratios": list(config.budget_ratios),
        "qfit_rows": int(problem.q_fit.shape[0]),
        "maximum_support_size": maximum_budget,
        "beta_source": "max_support_refit_identity_bound",
        "baseline_l_ind": baseline.l_ind,
        "baseline_l_shared": baseline.l_shared,
        "baseline_chi_v": baseline.chi_v,
        "baseline_max_kkt_residual": baseline.max_kkt_residual,
        "baseline_numerical_spread": baseline_numerical_spread,
        "candidate_score_count": len(candidate_score_records),
        "move_fit_count": len(move_fit_records),
        "qtest_record_count": len(qtest_records),
        "evidence_level": evidence_level,
        "tensor_artifacts_saved": False,
    }
    return KeyOrderAuditResult(
        candidate_score_records=candidate_score_records,
        move_fit_records=move_fit_records,
        selected_move_records=selected_move_records,
        qtest_records=qtest_records,
        capacity_sensitivity_records=capacity_sensitivity_records,
        boundary_summaries=boundary_summaries,
        diagnostics=diagnostics,
    )


__all__ = [
    "KeyOrderAuditConfig",
    "KeyOrderAuditProblem",
    "KeyOrderAuditResult",
    "TestQueryGroup",
    "capacity_gate_results",
    "capacity_field_name",
    "fit_order_values",
    "move_key_before_boundary",
    "run_key_order_audit",
    "score_boundary_candidates",
    "select_qfit_roles",
    "select_scored_candidates",
    "spearman_correlation",
    "stable_seed",
]
