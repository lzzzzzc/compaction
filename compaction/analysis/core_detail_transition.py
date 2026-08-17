"""Pre-refit candidate-geometry audit for a Core-to-Detail transition.

The module deliberately separates three cheap Q-fit-only candidate diagnostics
from the expensive, fully refitted output oracle.  It never exposes tensors in
its result objects; callers may persist the returned scalar records directly.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    teacher_output,
)


CoreDetailProblem = DualBudgetProblem
ProgressCallback = Callable[[Mapping[str, object]], None]


@dataclass(frozen=True)
class CoreDetailConfig:
    """One fixed-OMP-prefix candidate audit for a layer/KV-head."""

    budgets: Tuple[int, ...]
    budget_ratios: Tuple[float, ...]
    uniform_candidates: int = 20
    contrast_candidates: int = 5
    candidate_seed: int = 41
    beta_max_iter: int = 20
    beta_tolerance: float = 1e-7
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        ratios = tuple(float(value) for value in self.budget_ratios)
        if len(budgets) != 4 or len(ratios) != 4:
            raise ValueError("the core-detail audit requires exactly four budgets")
        if any(value <= 0 for value in budgets) or any(
            left >= right for left, right in zip(budgets, budgets[1:])
        ):
            raise ValueError("budgets must be positive and strictly increasing")
        if any(value <= 0 or value > 1 for value in ratios) or any(
            left >= right for left, right in zip(ratios, ratios[1:])
        ):
            raise ValueError("budget ratios must be in (0, 1] and strictly increasing")
        if self.uniform_candidates <= 0 or self.contrast_candidates <= 0:
            raise ValueError("candidate counts must be positive")
        if self.beta_max_iter <= 0 or self.beta_tolerance < 0 or self.epsilon <= 0:
            raise ValueError("invalid optimization/numerical controls")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "budget_ratios", ratios)


@dataclass
class _SupportFit:
    indices: Tuple[int, ...]
    beta: torch.Tensor
    value: torch.Tensor
    design: torch.Tensor
    fit_loss: float
    initial_losses: Dict[str, float]
    best_initialization: str
    optimization_records: List[Dict]


@dataclass
class CoreDetailResult:
    """JSON-safe records; no runtime tensor is part of the public result."""

    candidate_records: List[Dict]
    state_records: List[Dict]
    diagnostics: Dict


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = ":".join([str(int(base_seed)), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _canonical_indices(indices: Iterable[int]) -> Tuple[int, ...]:
    result = tuple(sorted(int(index) for index in indices))
    if not result or len(result) != len(set(result)):
        raise ValueError("support indices must be non-empty and unique")
    return result


def _center(beta: torch.Tensor) -> torch.Tensor:
    return beta - beta.mean()


def _value_solution(design: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.lstsq(design, target).solution


def _loss(design: torch.Tensor, value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (design @ value - target).square().sum()


def _fit_support(
    problem: CoreDetailProblem,
    omp: OMPCompaction,
    indices: Sequence[int],
    target: torch.Tensor,
    config: CoreDetailConfig,
    parent_beta_by_index: Optional[Mapping[int, float]] = None,
) -> _SupportFit:
    """Best-found pure-output variable-projection fit for one support.

    The three deterministic starts are deliberately retained in the audit
    record: the solver is non-convex in beta, so this is not labelled a global
    oracle.
    """

    support = _canonical_indices(indices)
    device = problem.full_k.device
    index_tensor = torch.tensor(support, device=device, dtype=torch.long)
    keys = problem.full_k.index_select(0, index_tensor)
    staged = omp.fit_beta_for_indices(
        problem.full_k, problem.q_fit, list(support), problem.attention_bias_fit
    ).detach().float()
    parent = torch.tensor(
        [0.0 if parent_beta_by_index is None else parent_beta_by_index.get(index, 0.0)
         for index in support],
        device=device,
        dtype=torch.float32,
    )
    starts = (("staged_beta", staged), ("parent_plus_new_slot", parent), ("zero_beta", torch.zeros_like(staged)))
    unique_starts: List[Tuple[str, torch.Tensor]] = []
    for name, start in starts:
        centered = _center(start.detach().float())
        if not any(torch.allclose(centered, existing, atol=1e-7, rtol=0.0) for _, existing in unique_starts):
            unique_starts.append((name, centered))

    best: Optional[_SupportFit] = None
    initial_losses: Dict[str, float] = {}
    all_records: List[Dict] = []
    for name, start in unique_starts:
        raw_beta = torch.nn.Parameter(start.clone())

        def profiled_loss() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            beta = _center(raw_beta)
            design = compact_design(problem.q_fit, keys, beta)
            value = _value_solution(design, target)
            return _loss(design, value, target), design, value

        with torch.no_grad():
            start_loss, _, _ = profiled_loss()
        initial_losses[name] = float(start_loss.item())
        optimizer = torch.optim.LBFGS(
            [raw_beta],
            lr=0.5,
            max_iter=config.beta_max_iter,
            max_eval=max(2, 2 * config.beta_max_iter),
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_change=config.beta_tolerance,
        )
        evaluations = 0
        stop_reason = "max_iter"

        def closure() -> torch.Tensor:
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad(set_to_none=True)
            objective, _, _ = profiled_loss()
            if not bool(torch.isfinite(objective).item()):
                raise FloatingPointError("non-finite variable-projection loss")
            objective.backward()
            return objective

        try:
            optimizer.step(closure)
        except (RuntimeError, FloatingPointError) as exc:
            stop_reason = f"optimizer_failure:{type(exc).__name__}"
        with torch.no_grad():
            final_loss, final_design, final_value = profiled_loss()
            if not bool(torch.isfinite(final_loss).item()):
                raise RuntimeError("variable-projection fit returned non-finite loss")
            fit = _SupportFit(
                indices=support,
                beta=_center(raw_beta.detach()).clone(),
                value=final_value.detach().float().clone(),
                design=final_design.detach().float().clone(),
                fit_loss=float(final_loss.item()),
                initial_losses={},
                best_initialization=name,
                optimization_records=[],
            )
        record = {
            "initialization": name,
            "initial_loss": initial_losses[name],
            "final_loss": fit.fit_loss,
            "lbfgs_function_evaluations": evaluations,
            "stop_reason": stop_reason,
        }
        all_records.append(record)
        if best is None or fit.fit_loss < best.fit_loss:
            best = fit

    assert best is not None
    best.initial_losses = initial_losses
    best.optimization_records = all_records
    return best


def _full_attention_columns(
    problem: CoreDetailProblem,
) -> torch.Tensor:
    logits = problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1])
    if problem.attention_bias_fit is not None:
        logits = logits + torch.broadcast_to(problem.attention_bias_fit, logits.shape)
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def _projection_residual(design: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    coefficients = _value_solution(design, matrix)
    return matrix - design @ coefficients


def candidate_geometry(
    full_attention: torch.Tensor,
    target: torch.Tensor,
    state_fit: _SupportFit,
    candidate_indices: Sequence[int],
    epsilon: float = 1e-12,
) -> List[Dict]:
    """Compute structural C/N/D before a candidate beta/Value refit.

    ``a_j`` and the current support design are teacher-attention atoms.  This
    prevents the compact support's already-refitted beta/Value from defining
    the phase axis.  The former compact-routing quantities remain emitted with
    ``refit_`` names solely as compensation diagnostics.
    """

    support_tensor = torch.tensor(
        list(state_fit.indices), device=full_attention.device, dtype=torch.long
    )
    geometric_design = full_attention.index_select(1, support_tensor)
    geometric_value = _value_solution(geometric_design, target)
    geometric_residual = target - geometric_design @ geometric_value
    candidate_tensor = torch.tensor(
        list(candidate_indices), device=full_attention.device, dtype=torch.long
    )
    atoms = full_attention.index_select(1, candidate_tensor)
    novel_atoms = _projection_residual(geometric_design, atoms)
    atom_norm_squared = atoms.double().square().sum(dim=0)
    novel_norm_squared = novel_atoms.double().square().sum(dim=0)
    target_norm_squared = max(float(target.double().square().sum().item()), epsilon)
    global_alignment = atoms.double().T @ target.double()
    residual_alignment = novel_atoms.double().T @ geometric_residual.double()
    c_values = global_alignment.square().sum(dim=1) / (atom_norm_squared * target_norm_squared + epsilon)
    n_values = novel_norm_squared / (atom_norm_squared + epsilon)
    d_values = residual_alignment.square().sum(dim=1) / (novel_norm_squared * target_norm_squared + epsilon)
    refit_novel_atoms = _projection_residual(state_fit.design, atoms)
    refit_residual = target - state_fit.design @ state_fit.value
    refit_atom_norm_squared = refit_novel_atoms.double().square().sum(dim=0)
    refit_alignment = refit_novel_atoms.double().T @ refit_residual.double()
    refit_n_values = refit_atom_norm_squared / (atom_norm_squared + epsilon)
    refit_d_values = refit_alignment.square().sum(dim=1) / (refit_atom_norm_squared * target_norm_squared + epsilon)
    return [
        {
            "candidate_key_index": int(index),
            "global_structure_c": float(c_values[position].item()),
            "novelty_n": float(n_values[position].item()),
            "residual_alignment_d": float(d_values[position].item()),
            "refit_diagnostic_novelty_n": float(refit_n_values[position].item()),
            "refit_diagnostic_residual_alignment_d": float(refit_d_values[position].item()),
        }
        for position, index in enumerate(candidate_indices)
    ]


def omp_selection_scores(
    problem: CoreDetailProblem,
    omp: OMPCompaction,
    selected_indices: Sequence[int],
    beta: torch.Tensor,
) -> torch.Tensor:
    """Reproduce OMP's current full-candidate correlation score exactly."""

    logits = problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1])
    if problem.attention_bias_fit is not None:
        logits = logits + torch.broadcast_to(problem.attention_bias_fit, logits.shape)
    exp_scores = torch.exp(logits.float() - logits.float().max(dim=1, keepdim=True).values)
    target = exp_scores.sum(dim=1)
    selected = torch.tensor(list(selected_indices), device=exp_scores.device, dtype=torch.long)
    weights = torch.exp(beta.float())
    current = exp_scores.index_select(1, selected) @ weights
    residual = target - current
    if omp.normalize_exp_scores:
        columns = exp_scores / (exp_scores.norm(dim=0, keepdim=True) + 1e-12)
    else:
        columns = exp_scores
    scores = (columns * residual.unsqueeze(1)).sum(dim=0)
    if omp.use_abs_corr:
        scores = scores.abs()
    scores[selected] = -float("inf")
    return scores


def _tertiles(records: Sequence[Mapping[str, object]], field: str) -> Tuple[float, float]:
    values = sorted(float(row[field]) for row in records)
    if not values:
        return float("nan"), float("nan")
    return values[len(values) // 3], values[(2 * len(values)) // 3]


def select_candidates(
    geometry: Sequence[Mapping[str, object]],
    omp_next: int,
    config: CoreDetailConfig,
    seed: int,
) -> List[Dict]:
    """Sample 20 uniform candidates plus pre-registered A/B contrast strata."""

    records = [dict(row) for row in geometry]
    rng = random.Random(seed)
    by_index = {int(row["candidate_key_index"]): row for row in records}
    uniform = rng.sample(records, min(config.uniform_candidates, len(records)))
    n_low, n_high = _tertiles(records, "novelty_n")
    d_low, d_high = _tertiles(records, "residual_alignment_d")
    a_pool = [row for row in records if float(row["novelty_n"]) >= n_high and float(row["residual_alignment_d"]) <= d_low]
    b_pool = [row for row in records if float(row["residual_alignment_d"]) >= d_high and float(row["novelty_n"]) >= n_low]

    def pick(pool: Sequence[Dict], count: int) -> List[Dict]:
        available = [row for row in pool if int(row["candidate_key_index"]) not in chosen]
        return rng.sample(available, min(count, len(available)))

    chosen: Dict[int, Dict] = {}
    for row in uniform:
        chosen[int(row["candidate_key_index"])] = {**row, "selection_roles": ["uniform"]}
    for row, role in ((candidate, "contrast_a") for candidate in pick(a_pool, config.contrast_candidates)):
        item = chosen.setdefault(int(row["candidate_key_index"]), {**row, "selection_roles": []})
        item["selection_roles"].append(role)
    for row, role in ((candidate, "contrast_b") for candidate in pick(b_pool, config.contrast_candidates)):
        item = chosen.setdefault(int(row["candidate_key_index"]), {**row, "selection_roles": []})
        item["selection_roles"].append(role)
    if omp_next in by_index:
        item = chosen.setdefault(omp_next, {**by_index[omp_next], "selection_roles": []})
        item["selection_roles"].append("omp_next")
    return [chosen[index] for index in sorted(chosen)]


def _validation_loss(problem: CoreDetailProblem, fit: _SupportFit) -> float:
    numerator = 0.0
    denominator = 0.0
    keys = problem.full_k[torch.tensor(fit.indices, device=problem.full_k.device)]
    for group in problem.test_query_groups:
        queries = group.queries.reshape(-1, group.queries.shape[-1])
        target = teacher_output(queries, problem.full_k, problem.full_v)
        design = compact_design(queries, keys, fit.beta)
        numerator += float((design @ fit.value - target).double().square().sum().item())
        denominator += float(target.double().square().sum().item())
    return numerator / max(denominator, 1e-12)


def _rank(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: float(values[index]))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and float(values[order[end]]) == float(values[order[cursor]]):
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[order[position]] = rank
        cursor = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return float("nan")
    left_tensor = torch.tensor(left, dtype=torch.float64)
    right_tensor = torch.tensor(right, dtype=torch.float64)
    left_centered = left_tensor - left_tensor.mean()
    right_centered = right_tensor - right_tensor.mean()
    denominator = left_centered.norm() * right_centered.norm()
    if float(denominator.item()) == 0.0:
        return 0.0
    return float((left_centered @ right_centered / denominator).item())


def _partial_spearman(target: Sequence[float], feature: Sequence[float], controls: Sequence[Sequence[float]]) -> float:
    if len(target) < 3:
        return float("nan")
    y = torch.tensor(_rank(target), dtype=torch.float64)
    x = torch.tensor(_rank(feature), dtype=torch.float64)
    columns = [torch.ones(len(target), dtype=torch.float64)]
    columns.extend(torch.tensor(_rank(control), dtype=torch.float64) for control in controls)
    design = torch.stack(columns, dim=1)
    y_residual = y - design @ torch.linalg.lstsq(design, y).solution
    x_residual = x - design @ torch.linalg.lstsq(design, x).solution
    return _pearson(y_residual.tolist(), x_residual.tolist())


def _state_key(row: Mapping[str, object]) -> Tuple[str, int, int, int]:
    return (
        str(row["sample_id"]),
        int(row["layer_id"]),
        int(row["kv_head_id"]),
        int(row["budget_tokens"]),
    )


def _summarize_state(state: Dict, records: Sequence[Mapping[str, object]]) -> None:
    uniform = [row for row in records if "uniform" in row["selection_roles"]]
    def values(rows: Sequence[Mapping[str, object]], field: str) -> List[float]:
        return [float(row[field]) for row in rows]

    g = values(uniform, "g_val")
    c = values(uniform, "global_structure_c")
    n = values(uniform, "novelty_n")
    d = values(uniform, "residual_alignment_d")
    state.update(
        {
            "uniform_candidate_count": len(uniform),
            "spearman_gval_c": _pearson(_rank(g), _rank(c)),
            "spearman_gval_n": _pearson(_rank(g), _rank(n)),
            "spearman_gval_d": _pearson(_rank(g), _rank(d)),
            "partial_spearman_gval_c_given_n_d": _partial_spearman(g, c, (n, d)),
            "partial_spearman_gval_n_given_c_d": _partial_spearman(g, n, (c, d)),
            "partial_spearman_gval_d_given_c_n": _partial_spearman(g, d, (c, n)),
        }
    )
    a = [row for row in records if "contrast_a" in row["selection_roles"]]
    b = [row for row in records if "contrast_b" in row["selection_roles"]]
    a_mean = sum(values(a, "g_val")) / len(a) if a else None
    b_mean = sum(values(b, "g_val")) / len(b) if b else None
    top_d = max(records, key=lambda row: float(row["residual_alignment_d"])) if records else None
    omp_rows = [row for row in records if "omp_next" in row["selection_roles"]]
    omp_row = omp_rows[0] if omp_rows else None
    state.update(
        {
            "contrast_a_count": len(a),
            "contrast_b_count": len(b),
            "contrast_a_mean_gval": a_mean,
            "contrast_b_mean_gval": b_mean,
            "contrast_b_minus_a_gval": None if a_mean is None or b_mean is None else b_mean - a_mean,
            "top_d_candidate_key_index": None if top_d is None else int(top_d["candidate_key_index"]),
            "top_d_gval": None if top_d is None else float(top_d["g_val"]),
            "omp_next_gval": None if omp_row is None else float(omp_row["g_val"]),
            "top_d_minus_omp_next_gval": None if top_d is None or omp_row is None else float(top_d["g_val"]) - float(omp_row["g_val"]),
        }
    )


def _interaction_summary(records: Sequence[Mapping[str, object]]) -> Dict:
    grouped: Dict[Tuple[str, int, int, int], List[Mapping[str, object]]] = {}
    for row in records:
        if "uniform" in row["selection_roles"]:
            grouped.setdefault(_state_key(row), []).append(row)
    rows: List[Tuple[float, float, float, float, float]] = []
    for group in grouped.values():
        if len(group) < 4:
            continue
        g = _rank([float(row["g_val"]) for row in group])
        c = _rank([float(row["global_structure_c"]) for row in group])
        n = _rank([float(row["novelty_n"]) for row in group])
        d = _rank([float(row["residual_alignment_d"]) for row in group])
        rho = float(group[0]["coverage_rho"])
        rows.extend(zip(g, c, n, d, [rho] * len(group)))
    if len(rows) < 8:
        return {"interaction_row_count": len(rows), "interaction_coefficients": None}
    tensor = torch.tensor(rows, dtype=torch.float64)
    rho = tensor[:, 4]
    rho = (rho - rho.mean()) / max(float(rho.std(unbiased=False).item()), 1e-12)
    design = torch.stack(
        [
            torch.ones(len(rows), dtype=torch.float64),
            tensor[:, 1], tensor[:, 2], tensor[:, 3],
            rho * tensor[:, 1], rho * tensor[:, 2], rho * tensor[:, 3],
        ],
        dim=1,
    )
    coefficients = torch.linalg.lstsq(design, tensor[:, 0]).solution
    names = ("intercept", "c", "n", "d", "rho_c", "rho_n", "rho_d")
    return {
        "interaction_row_count": len(rows),
        "interaction_coefficients": {name: float(value.item()) for name, value in zip(names, coefficients)},
    }


def run_core_detail_transition_audit(
    problem: CoreDetailProblem,
    omp: OMPCompaction,
    config: CoreDetailConfig,
    progress: Optional[ProgressCallback] = None,
) -> CoreDetailResult:
    """Run the Q-fit candidate audit, then evaluate frozen fits on Q-test."""

    if config.budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds FullKV token count")
    target = teacher_output(problem.q_fit, problem.full_k, problem.full_v, problem.attention_bias_fit)
    maximum_budget = config.budgets[-1]
    # One extra OMP step makes OMP-next a real reference even at the last
    # audited prefix.  The compact fallback is only reachable on toy inputs
    # whose final budget already consumes FullKV.
    order_budget = min(maximum_budget + 1, problem.full_k.shape[0])
    checkpoint_budgets = sorted({*config.budgets, order_budget})
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k, problem.q_fit, checkpoint_budgets, problem.attention_bias_fit
    )
    maximum_order = [int(index) for index in checkpoints[order_budget]["indices"]]
    full_attention = _full_attention_columns(problem)
    candidate_records: List[Dict] = []
    state_records: List[Dict] = []
    frozen: List[Tuple[Dict, _SupportFit, _SupportFit]] = []

    for budget in config.budgets:
        omp_indices = [int(index) for index in maximum_order[:budget]]
        checkpoint_beta = checkpoints[budget]["beta"].detach().float()
        beta_by_index = {int(index): float(checkpoint_beta[position].item()) for position, index in enumerate(checkpoints[budget]["indices"])}
        started = time.perf_counter()
        state_fit = _fit_support(problem, omp, omp_indices, target, config, beta_by_index)
        support_tensor = torch.tensor(omp_indices, device=full_attention.device, dtype=torch.long)
        geometric_design = full_attention.index_select(1, support_tensor)
        geometric_value = _value_solution(geometric_design, target)
        geometric_loss = float(_loss(geometric_design, geometric_value, target).item())
        target_norm_squared = max(float(target.double().square().sum().item()), config.epsilon)
        rho_geom = 1.0 - geometric_loss / target_norm_squared
        rho_refit = 1.0 - state_fit.fit_loss / target_norm_squared
        scores = omp_selection_scores(problem, omp, omp_indices, checkpoint_beta)
        remaining = [index for index in range(problem.full_k.shape[0]) if index not in set(omp_indices)]
        geometry = candidate_geometry(full_attention, target, state_fit, remaining, config.epsilon)
        for row in geometry:
            row["omp_selection_score"] = float(scores[int(row["candidate_key_index"])].item())
        omp_next = (
            int(maximum_order[budget])
            if budget < len(maximum_order)
            else int(torch.argmax(scores).item())
        )
        sampled = select_candidates(
            geometry,
            omp_next,
            config,
            stable_seed(config.candidate_seed, problem.sample_id, problem.layer_id, problem.kv_head_id, budget),
        )
        state_record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "budget_tokens": int(budget),
            "coverage_rho": float(rho_geom),
            "coverage_rho_geom": float(rho_geom),
            "coverage_rho_refit_diagnostic": float(rho_refit),
            "geometric_fit_loss": geometric_loss,
            "fit_loss": state_fit.fit_loss,
            "fit_oracle_kind": "best_found_refit",
            "baseline_validation_loss": None,
            "omp_next_key_index": omp_next,
            "candidate_pool_size": len(remaining),
            "sampled_candidate_count": len(sampled),
            "elapsed_seconds_qfit": time.perf_counter() - started,
            "best_initialization": state_fit.best_initialization,
        }
        state_records.append(state_record)
        if progress is not None:
            progress({"stage": "state_fit", **state_record})
        for position, row in enumerate(sampled, start=1):
            candidate = int(row["candidate_key_index"])
            expanded = _fit_support(
                problem, omp, [*omp_indices, candidate], target, config,
                {index: float(state_fit.beta[offset].item()) for offset, index in enumerate(state_fit.indices)},
            )
            record = {
                **row,
                "sample_id": problem.sample_id,
                "layer_id": problem.layer_id,
                "kv_head_id": problem.kv_head_id,
                "budget_tokens": int(budget),
                "coverage_rho": float(rho_geom),
                "coverage_rho_geom": float(rho_geom),
                "coverage_rho_refit_diagnostic": float(rho_refit),
                "baseline_fit_loss": state_fit.fit_loss,
                "expanded_fit_loss": expanded.fit_loss,
                "fit_oracle_kind": "best_found_refit",
                "g_fit": state_fit.fit_loss - expanded.fit_loss,
                "candidate_position": position,
                "candidate_count": len(sampled),
                "expanded_best_initialization": expanded.best_initialization,
                "expanded_optimization_records": expanded.optimization_records,
            }
            candidate_records.append(record)
            frozen.append((record, state_fit, expanded))
            if progress is not None:
                progress({"stage": "candidate_fit", **record})

    # Held-out access starts only after every Q-fit candidate role has frozen.
    validation_by_state: Dict[Tuple[str, int, int, int], float] = {}
    for state in state_records:
        key = (state["sample_id"], state["layer_id"], state["kv_head_id"], state["budget_tokens"])
        matching = next(fit for record, fit, _ in frozen if (
            record["sample_id"], record["layer_id"], record["kv_head_id"], record["budget_tokens"]
        ) == key)
        validation_by_state[key] = _validation_loss(problem, matching)
        state["baseline_validation_loss"] = validation_by_state[key]
    for record, baseline, expanded in frozen:
        key = (record["sample_id"], record["layer_id"], record["kv_head_id"], record["budget_tokens"])
        expanded_validation = _validation_loss(problem, expanded)
        record["baseline_validation_loss"] = validation_by_state[key]
        record["expanded_validation_loss"] = expanded_validation
        record["g_val"] = validation_by_state[key] - expanded_validation
        record["heldout_after_qfit_frozen"] = True
        if progress is not None:
            progress({"stage": "candidate_qtest", **record})

    records_by_state: Dict[Tuple[str, int, int, int], List[Dict]] = {}
    for record in candidate_records:
        records_by_state.setdefault(_state_key(record), []).append(record)
    for state in state_records:
        _summarize_state(state, records_by_state.get(_state_key(state), []))
    interaction = _interaction_summary(candidate_records)

    return CoreDetailResult(
        candidate_records=candidate_records,
        state_records=state_records,
        diagnostics={
            "experiment": "core_detail_transition_pre_refit_geometry",
            "claim_boundary": "Q-fit geometry and held-out attention-output only; no downstream claim",
            "tensor_artifacts_saved": False,
            "budget_count": len(config.budgets),
            "candidate_record_count": len(candidate_records),
            **interaction,
        },
    )


__all__ = [
    "CoreDetailConfig",
    "CoreDetailProblem",
    "CoreDetailResult",
    "candidate_geometry",
    "omp_selection_scores",
    "run_core_detail_transition_audit",
    "select_candidates",
    "stable_seed",
]
