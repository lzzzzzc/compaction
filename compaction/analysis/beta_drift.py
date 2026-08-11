"""Clamped-LSQ beta diagnostics along one fixed OMP key trajectory.

OMP supplies one ordered key support.  Every prefix is fitted against the same
partition-function target with an unconstrained least-squares solve followed by
box clamping.  This module deliberately does not claim a converged NNLS/QP
solution and does not fit Values or evaluate downstream task quality.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class BetaDriftConfig:
    block_size: int = 256
    min_budget: int = 256
    max_budget: int = 2048
    budget_step: int = 256
    budget_ratios: Optional[Tuple[float, ...]] = None
    nnls_lower_bound: float = 1e-12
    nnls_upper_bound: Optional[float] = None
    noise_bootstrap_samples: int = 4
    noise_bootstrap_queries: int = 4096
    bootstrap_seed: int = 0
    shift_threshold: float = 0.90
    block_threshold: float = 0.80
    low_rank_threshold: float = 0.90
    unstructured_rank_threshold: float = 0.80
    boundary_fraction_threshold: float = 0.10
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        positive = {
            "block_size": self.block_size,
            "min_budget": self.min_budget,
            "max_budget": self.max_budget,
            "budget_step": self.budget_step,
            "nnls_lower_bound": self.nnls_lower_bound,
            "noise_bootstrap_queries": self.noise_bootstrap_queries,
            "epsilon": self.epsilon,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"configuration values must be positive: {invalid}")
        if self.max_budget < self.min_budget:
            raise ValueError("max_budget must be at least min_budget")
        if self.budget_ratios is not None:
            if len(self.budget_ratios) < 2:
                raise ValueError("budget_ratios must contain at least two ratios")
            if any(not 0 < ratio <= 1 for ratio in self.budget_ratios):
                raise ValueError("budget_ratios must lie in (0, 1]")
            if any(
                current >= following
                for current, following in zip(
                    self.budget_ratios, self.budget_ratios[1:]
                )
            ):
                raise ValueError("budget_ratios must be strictly increasing")
        if self.noise_bootstrap_samples < 0:
            raise ValueError("noise_bootstrap_samples must be non-negative")
        if self.nnls_upper_bound is not None:
            if self.nnls_upper_bound <= self.nnls_lower_bound:
                raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
        for name in (
            "shift_threshold",
            "block_threshold",
            "low_rank_threshold",
            "unstructured_rank_threshold",
            "boundary_fraction_threshold",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")


@dataclass
class BetaMassProblem:
    sample_id: str
    layer_id: int
    kv_head_id: int
    full_k: torch.Tensor
    q_fit: torch.Tensor
    attention_bias_fit: Optional[torch.Tensor] = None


@dataclass
class OracleCheckpoint:
    budget: int
    indices: List[int]
    beta: torch.Tensor
    weights: torch.Tensor
    raw_lstsq_weights: torch.Tensor
    lower_clamped: torch.Tensor
    upper_clamped: torch.Tensor
    solver_diagnostics: Dict


@dataclass
class BetaDriftResult:
    checkpoints: Dict[int, OracleCheckpoint]
    checkpoint_rows: List[Dict] = field(default_factory=list)
    budget_summary_rows: List[Dict] = field(default_factory=list)
    drift_value_rows: List[Dict] = field(default_factory=list)
    block_rows: List[Dict] = field(default_factory=list)
    summary_rows: List[Dict] = field(default_factory=list)
    drift_vectors: List[Dict] = field(default_factory=list)
    sharing_rows: List[Dict] = field(default_factory=list)


def budget_checkpoints(token_count: int, config: BetaDriftConfig) -> Tuple[int, ...]:
    """Return ratio-derived or fixed-width checkpoints for one cache."""
    if config.budget_ratios is not None:
        budgets = tuple(
            max(1, int(round(int(token_count) * ratio)))
            for ratio in config.budget_ratios
        )
        if any(
            current >= following
            for current, following in zip(budgets, budgets[1:])
        ):
            raise ValueError(
                "budget ratios do not yield strictly increasing token budgets: "
                f"token_count={token_count}, ratios={list(config.budget_ratios)}, "
                f"budgets={list(budgets)}"
            )
        return budgets
    capped_max = min(int(token_count), config.max_budget)
    return tuple(
        range(config.min_budget, capped_max + 1, config.budget_step)
    )


def _checkpoint_ratios(
    token_count: int,
    budgets: Sequence[int],
    config: BetaDriftConfig,
) -> Tuple[float, ...]:
    if config.budget_ratios is not None:
        return tuple(config.budget_ratios)
    return tuple(float(budget) / float(token_count) for budget in budgets)


def partition_system(
    full_k: torch.Tensor,
    queries: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the stabilized full-cache exponential design and its row sum."""
    if full_k.ndim != 2 or queries.ndim != 2:
        raise ValueError("full_k and queries must be rank-2")
    if full_k.shape[1] != queries.shape[1]:
        raise ValueError("full_k and queries must share their head dimension")
    scores = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        try:
            scores = scores + torch.broadcast_to(
                attention_bias.float(), scores.shape
            )
        except RuntimeError as exc:
            raise ValueError(
                f"attention_bias must be broadcastable to {tuple(scores.shape)}"
            ) from exc
    exp_scores = torch.exp(scores - scores.max(dim=1, keepdim=True).values)
    return exp_scores, exp_scores.sum(dim=1)


def solve_clamped_lstsq(
    design: torch.Tensor,
    target: torch.Tensor,
    *,
    lower_bound: float,
    upper_bound: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Solve unconstrained LSQ once, then clamp; no NNLS refinement is run."""
    if design.ndim != 2 or target.ndim != 1 or design.shape[0] != target.shape[0]:
        raise ValueError("design must be (n, m) and target must be (n,)")
    if lower_bound <= 0:
        raise ValueError("lower_bound must be positive so beta=log(weight) is finite")
    if upper_bound is not None and upper_bound <= lower_bound:
        raise ValueError("upper_bound must exceed lower_bound")

    design = design.float()
    target = target.float()
    if not bool(torch.isfinite(design).all().item()):
        raise ValueError("design contains NaN or Inf")
    if not bool(torch.isfinite(target).all().item()):
        raise ValueError("target contains NaN or Inf")

    raw_weights = torch.linalg.lstsq(
        design, target.unsqueeze(1), driver="gels"
    ).solution.squeeze(1)
    if raw_weights.shape != (design.shape[1],):
        raise RuntimeError(
            "lstsq returned an unexpected solution shape: "
            f"{tuple(raw_weights.shape)}"
        )
    if not bool(torch.isfinite(raw_weights).all().item()):
        raise RuntimeError("lstsq solution contains NaN or Inf")

    lower_clamped = raw_weights <= lower_bound
    upper_clamped = torch.zeros_like(lower_clamped)
    weights = raw_weights.clamp_min(lower_bound)
    if upper_bound is not None:
        upper_clamped = raw_weights >= upper_bound
        weights = weights.clamp_max(upper_bound)
    if not bool(torch.isfinite(weights).all().item()):
        raise RuntimeError("clamped LSQ weights contain NaN or Inf")

    raw_residual = design @ raw_weights - target
    clamped_residual = design @ weights - target
    raw_squared = raw_residual.double().square().sum()
    clamped_squared = clamped_residual.double().square().sum()
    target_norm = target.double().norm().clamp_min(1e-12)
    target_squared = target.double().square().sum().clamp_min(1e-24)
    free = ~(lower_clamped | upper_clamped)
    diagnostics = {
        "solver_mode": "clamped_lstsq",
        "raw_lstsq_relative_residual": float(
            (raw_residual.double().norm() / target_norm).item()
        ),
        "clamped_relative_residual": float(
            (clamped_residual.double().norm() / target_norm).item()
        ),
        "raw_lstsq_squared_residual": float(raw_squared.item()),
        "clamped_squared_residual": float(clamped_squared.item()),
        "clamp_squared_residual_penalty": float(
            ((clamped_squared - raw_squared) / target_squared).item()
        ),
        "lower_clamped_count": int(lower_clamped.sum().item()),
        "lower_clamped_fraction": float(lower_clamped.float().mean().item()),
        "upper_clamped_count": int(upper_clamped.sum().item()),
        "upper_clamped_fraction": float(upper_clamped.float().mean().item()),
        "free_weight_count": int(free.sum().item()),
        "free_weight_fraction": float(free.float().mean().item()),
    }
    return weights, raw_weights, lower_clamped, upper_clamped, diagnostics


def _fit_checkpoint(
    exp_scores: torch.Tensor,
    target: torch.Tensor,
    indices: Sequence[int],
    config: BetaDriftConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    index = torch.as_tensor(indices, device=exp_scores.device, dtype=torch.long)
    design = exp_scores.index_select(1, index)
    weights, raw_weights, lower_clamped, upper_clamped, diagnostics = (
        solve_clamped_lstsq(
            design,
            target,
            lower_bound=config.nnls_lower_bound,
            upper_bound=config.nnls_upper_bound,
        )
    )
    beta = torch.log(weights)
    return beta, weights, raw_weights, lower_clamped, upper_clamped, diagnostics


def _percentile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return float("nan")
    quantile_values = values if values.is_floating_point() else values.float()
    return float(torch.quantile(quantile_values, q).item())


def _noise_rms_p95(
    exp_scores: torch.Tensor,
    target: torch.Tensor,
    current: OracleCheckpoint,
    following: OracleCheckpoint,
    config: BetaDriftConfig,
    transition_index: int,
) -> float:
    if config.noise_bootstrap_samples == 0:
        return 0.0
    count = min(config.noise_bootstrap_queries, exp_scores.shape[0])
    generator = torch.Generator(device=exp_scores.device)
    generator.manual_seed(config.bootstrap_seed + transition_index)
    base_delta = following.beta[: current.budget] - current.beta
    deviations = []
    all_indices = torch.as_tensor(
        following.indices, device=exp_scores.device, dtype=torch.long
    )
    next_design_all = exp_scores.index_select(1, all_indices)
    for _ in range(config.noise_bootstrap_samples):
        rows = torch.randint(
            exp_scores.shape[0],
            (count,),
            generator=generator,
            device=exp_scores.device,
        )
        design_next = next_design_all.index_select(0, rows)
        sampled_target = target.index_select(0, rows)
        next_weights, _, _, _, _ = solve_clamped_lstsq(
            design_next,
            sampled_target,
            lower_bound=config.nnls_lower_bound,
            upper_bound=config.nnls_upper_bound,
        )
        current_weights, _, _, _, _ = solve_clamped_lstsq(
            design_next[:, : current.budget],
            sampled_target,
            lower_bound=config.nnls_lower_bound,
            upper_bound=config.nnls_upper_bound,
        )
        sampled_delta = (
            torch.log(next_weights[: current.budget]) - torch.log(current_weights)
        )
        deviations.append(
            torch.linalg.vector_norm(sampled_delta - base_delta)
            / math.sqrt(current.budget)
        )
    return _percentile(torch.stack(deviations), 0.95)


def _cosine_or_none(
    first: torch.Tensor, second: torch.Tensor, epsilon: float
) -> Optional[float]:
    denominator = first.double().norm() * second.double().norm()
    if denominator <= epsilon:
        return None
    return float((torch.dot(first.double(), second.double()) / denominator).item())


def _active_transition(current_active: bool, next_active: bool) -> str:
    if current_active and next_active:
        return "retained"
    if current_active:
        return "dropped"
    if next_active:
        return "reactivated"
    return "inactive"


def analyze_drift_vector(
    current: OracleCheckpoint,
    following: OracleCheckpoint,
    config: BetaDriftConfig,
    *,
    exp_scores: torch.Tensor,
    target: torch.Tensor,
    noise_rms_p95: float,
) -> Tuple[Dict, torch.Tensor, List[Dict]]:
    """Analyze one adjacent checkpoint pair without Value or Q_test."""
    support_prefix_equal = following.indices[: current.budget] == current.indices
    if not support_prefix_equal:
        raise ValueError("following checkpoint does not preserve current support prefix")

    delta = following.beta[: current.budget].float() - current.beta.float()
    finite = bool(torch.isfinite(delta).all().item())
    if not finite:
        centered = torch.full_like(delta, float("nan"))
        return {
            "m_r": current.budget,
            "m_next": following.budget,
            "support_prefix_equal": True,
            "beta_finite": False,
            "weight_floor_fraction": 1.0,
            "validation_rank4_energy": None,
            "structure_label": "boundary_or_clamp_dominated",
        }, centered, []

    mean_shift = delta.mean()
    centered = delta - mean_shift
    drift_energy = delta.double().square().sum()
    centered_energy = centered.double().square().sum()
    drift_l2 = torch.sqrt(drift_energy)
    drift_rms = drift_l2 / math.sqrt(current.budget)
    centered_rms = torch.sqrt(centered_energy) / math.sqrt(current.budget)
    shift_ratio = 1.0 - float(
        (centered_energy / (drift_energy + config.epsilon)).item()
    )
    shift_ratio = min(1.0, max(0.0, shift_ratio))

    block_rows = []
    reconstructed = torch.empty_like(centered)
    block_means = []
    for block_id, start in enumerate(range(0, current.budget, config.block_size)):
        end = min(start + config.block_size, current.budget)
        values = centered[start:end]
        block_mean = values.mean()
        reconstructed[start:end] = block_mean
        block_means.append(block_mean)
        block_rows.append(
            {
                "block_id": block_id,
                "key_start": start + 1,
                "key_end": end,
                "block_mean": float(block_mean.item()),
                "block_std": float(values.std(unbiased=False).item()),
                "block_rms": float(values.square().mean().sqrt().item()),
            }
        )
    block_residual = (centered - reconstructed).double().square().sum()
    block_r2 = 1.0 - float(
        (block_residual / (centered_energy + config.epsilon)).item()
    )
    block_r2 = min(1.0, max(0.0, block_r2))
    block_mean_tensor = torch.stack(block_means)

    current_active = ~current.lower_clamped
    next_old_active = ~following.lower_clamped[: current.budget]
    new_active = ~following.lower_clamped[current.budget :]
    retained = current_active & next_old_active
    dropped = current_active & ~next_old_active
    reactivated = ~current_active & next_old_active
    active_union = current_active | next_old_active
    current_active_count = int(current_active.sum().item())
    active_union_count = int(active_union.sum().item())
    active_retention = (
        float(retained.sum().item() / current_active_count)
        if current_active_count
        else None
    )
    active_jaccard = (
        float(retained.sum().item() / active_union_count)
        if active_union_count
        else None
    )

    delta_weight = following.weights[: current.budget].float() - current.weights.float()
    delta_weight_l2 = delta_weight.double().norm()
    current_weight_l2 = current.weights.double().norm()

    current_index = torch.as_tensor(
        current.indices, device=exp_scores.device, dtype=torch.long
    )
    following_index = torch.as_tensor(
        following.indices, device=exp_scores.device, dtype=torch.long
    )
    current_design = exp_scores.index_select(1, current_index).double()
    following_design = exp_scores.index_select(1, following_index).double()
    target64 = target.double()
    current_residual = target64 - current_design @ current.weights.double()
    next_residual = target64 - following_design @ following.weights.double()
    old_rerouting = current_design @ delta_weight.double()
    if following.budget > current.budget:
        new_contribution = (
            following_design[:, current.budget :]
            @ following.weights[current.budget :].double()
        )
    else:
        new_contribution = torch.zeros_like(current_residual)
    identity_error = (
        next_residual - (current_residual - old_rerouting - new_contribution)
    ).norm()

    target_norm = target64.norm().clamp_min(config.epsilon)
    target_squared = target64.square().sum().clamp_min(config.epsilon)
    current_residual_squared = current_residual.square().sum()
    next_residual_squared = next_residual.square().sum()
    residual_squared_gain = current_residual_squared - next_residual_squared
    relative_gain = (
        float((residual_squared_gain / current_residual_squared).item())
        if current_residual_squared > config.epsilon
        else None
    )

    prefix_lower_clamped = current.lower_clamped | following.lower_clamped[
        : current.budget
    ]
    new_lower_clamped = following.lower_clamped[current.budget :]
    summary = {
        "m_r": current.budget,
        "m_next": following.budget,
        "block_size": config.block_size,
        "num_old_blocks": len(block_rows),
        "support_prefix_equal": True,
        "drift_l2": float(drift_l2.item()),
        "drift_rms": float(drift_rms.item()),
        "drift_max_abs": float(delta.abs().max().item()),
        "noise_rms_p95": float(noise_rms_p95),
        "mean_shift": float(mean_shift.item()),
        "centered_rms": float(centered_rms.item()),
        "shift_energy_ratio": shift_ratio,
        "block_r2": block_r2,
        "block_mean_std": float(block_mean_tensor.std(unbiased=False).item()),
        "max_block_mean_difference": float(
            (block_mean_tensor.max() - block_mean_tensor.min()).item()
        ),
        "beta_finite": True,
        "weight_floor_fraction": float(prefix_lower_clamped.float().mean().item()),
        "new_block_weight_floor_fraction": (
            float(new_lower_clamped.float().mean().item())
            if new_lower_clamped.numel()
            else 0.0
        ),
        "current_active_count": current_active_count,
        "next_old_active_count": int(next_old_active.sum().item()),
        "active_retained_count": int(retained.sum().item()),
        "active_dropped_count": int(dropped.sum().item()),
        "active_reactivated_count": int(reactivated.sum().item()),
        "active_retention": active_retention,
        "active_jaccard_old_prefix": active_jaccard,
        "new_block_active_count": int(new_active.sum().item()),
        "new_block_active_fraction": (
            float(new_active.float().mean().item()) if new_active.numel() else 0.0
        ),
        "delta_weight_l2": float(delta_weight_l2.item()),
        "delta_weight_rms": float(
            (delta_weight_l2 / math.sqrt(current.budget)).item()
        ),
        "delta_weight_max_abs": float(delta_weight.abs().max().item()),
        "delta_weight_relative_l2": float(
            (delta_weight_l2 / current_weight_l2.clamp_min(config.epsilon)).item()
        ),
        "old_mass_rerouting_relative_l2": float(
            (old_rerouting.norm() / target_norm).item()
        ),
        "new_block_mass_relative_l2": float(
            (new_contribution.norm() / target_norm).item()
        ),
        "old_rerouting_residual_cosine": _cosine_or_none(
            current_residual, old_rerouting, config.epsilon
        ),
        "new_block_residual_cosine": _cosine_or_none(
            current_residual, new_contribution, config.epsilon
        ),
        "residual_decomposition_error": float(
            (identity_error / target_norm).item()
        ),
        "current_squared_residual": float(current_residual_squared.item()),
        "next_squared_residual": float(next_residual_squared.item()),
        "residual_squared_gain": float(residual_squared_gain.item()),
        "residual_squared_gain_normalized": float(
            (residual_squared_gain / target_squared).item()
        ),
        "residual_relative_gain": relative_gain,
        "residual_worsened": bool(
            residual_squared_gain < -config.epsilon * target_squared
        ),
        "current_clamped_relative_residual": current.solver_diagnostics[
            "clamped_relative_residual"
        ],
        "next_clamped_relative_residual": following.solver_diagnostics[
            "clamped_relative_residual"
        ],
        "validation_rank4_energy": None,
        "structure_label": "pending_low_rank",
    }
    return summary, centered, block_rows


def classify_structure(summary: Mapping, config: BetaDriftConfig) -> str:
    """Apply the pre-declared hierarchy to one clamped-LSQ drift row."""
    if (
        not summary.get("support_prefix_equal", False)
        or not summary.get("beta_finite", False)
        or float(summary.get("weight_floor_fraction", 1.0))
        > config.boundary_fraction_threshold
    ):
        return "boundary_or_clamp_dominated"
    drift_rms = float(summary["drift_rms"])
    noise = float(summary["noise_rms_p95"])
    if drift_rms <= noise:
        return "no_change"
    if (
        float(summary["shift_energy_ratio"]) >= config.shift_threshold
        and float(summary["centered_rms"]) <= noise
    ):
        return "common_shift"
    if (
        int(summary["num_old_blocks"]) >= 2
        and float(summary["shift_energy_ratio"]) < config.shift_threshold
        and float(summary["block_r2"]) >= config.block_threshold
    ):
        return "block_change"
    validation_rank4 = summary.get("validation_rank4_energy")
    if validation_rank4 is None:
        return "mixed_or_uncertain"
    if (
        float(summary["shift_energy_ratio"]) < config.shift_threshold
        and float(summary["block_r2"]) < config.block_threshold
        and float(validation_rank4) >= config.low_rank_threshold
    ):
        return "low_rank_change"
    if (
        float(summary["block_r2"]) < config.block_threshold
        and float(validation_rank4) < config.unstructured_rank_threshold
    ):
        return "unstructured_change"
    return "mixed_or_uncertain"


def _normalized_mass_loss(
    design: torch.Tensor,
    weights: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> float:
    residual = design.double() @ weights.double() - target.double()
    denominator = target.double().square().sum().clamp_min(epsilon)
    return float((residual.square().sum() / denominator).item())


def analyze_beta_sharing(
    checkpoints: Mapping[int, OracleCheckpoint],
    exp_scores: torch.Tensor,
    target: torch.Tensor,
    token_count: int,
    config: BetaDriftConfig,
) -> List[Dict]:
    """Compare every independently fitted prefix with the maximum-beta prefix."""
    budgets = tuple(sorted(checkpoints))
    if len(budgets) < 2:
        raise ValueError("beta sharing requires at least two checkpoints")
    ratios = _checkpoint_ratios(token_count, budgets, config)
    if len(ratios) != len(budgets):
        raise RuntimeError("budget ratio/checkpoint count mismatch")

    anchor_budget = budgets[-1]
    anchor_ratio = ratios[-1]
    anchor = checkpoints[anchor_budget]
    all_anchor_indices = torch.as_tensor(
        anchor.indices, device=exp_scores.device, dtype=torch.long
    )
    anchor_design = exp_scores.index_select(1, all_anchor_indices)
    rows = []
    for budget, ratio in zip(budgets, ratios):
        reference = checkpoints[budget]
        support_prefix_equal = reference.indices == anchor.indices[:budget]
        if not support_prefix_equal:
            raise ValueError(
                "maximum-budget support is not an exact prefix at "
                f"budget {budget}"
            )
        if not bool(torch.isfinite(reference.beta).all().item()):
            raise ValueError(f"reference beta is non-finite at budget {budget}")
        shared_beta = anchor.beta[:budget]
        shared_weights = anchor.weights[:budget]
        if not bool(torch.isfinite(shared_beta).all().item()):
            raise ValueError(f"shared beta is non-finite at budget {budget}")

        design = anchor_design[:, :budget]
        reference_loss = _normalized_mass_loss(
            design, reference.weights, target, config.epsilon
        )
        if budget == anchor_budget:
            shared_loss = reference_loss
        else:
            shared_loss = _normalized_mass_loss(
                design, shared_weights, target, config.epsilon
            )
        sharing_gap = shared_loss - reference_loss

        reference_clamped = reference.lower_clamped | reference.upper_clamped
        shared_clamped = (
            anchor.lower_clamped[:budget] | anchor.upper_clamped[:budget]
        )
        combined_clamped = reference_clamped | shared_clamped
        reference_active = ~reference_clamped
        shared_active = ~shared_clamped
        retained = reference_active & shared_active
        active_union = reference_active | shared_active
        active_transition = reference_active ^ shared_active
        reference_active_count = int(reference_active.sum().item())
        retained_count = int(retained.sum().item())
        union_count = int(active_union.sum().item())
        active_retention = (
            retained_count / reference_active_count
            if reference_active_count
            else (1.0 if not bool(shared_active.any().item()) else 0.0)
        )
        active_jaccard = retained_count / union_count if union_count else 1.0

        delta_beta = shared_beta.float() - reference.beta.float()
        centered_delta = delta_beta - delta_beta.mean()
        delta_weight = shared_weights.float() - reference.weights.float()
        reference_weight_norm = reference.weights.float().norm().clamp_min(
            config.epsilon
        )
        combined_clamped_fraction = float(
            combined_clamped.float().mean().item()
        )
        active_transition_count = int(active_transition.sum().item())
        clamp_dominated = (
            combined_clamped_fraction > config.boundary_fraction_threshold
        )
        rows.append(
            {
                "budget_ratio": float(ratio),
                "budget": budget,
                "anchor_budget_ratio": float(anchor_ratio),
                "anchor_budget": anchor_budget,
                "is_anchor": budget == anchor_budget,
                "support_prefix_equal": support_prefix_equal,
                "beta_source": "maximum_budget_prefix",
                "reference_loss": reference_loss,
                "shared_loss": shared_loss,
                "sharing_gap": sharing_gap,
                "sharing_gap_relative_to_reference": (
                    sharing_gap / max(reference_loss, config.epsilon)
                ),
                "beta_delta_l2": float(delta_beta.norm().item()),
                "beta_delta_centered_rms": float(
                    (centered_delta.norm() / math.sqrt(budget)).item()
                ),
                "weight_delta_l2": float(delta_weight.norm().item()),
                "weight_delta_relative_l2": float(
                    (delta_weight.norm() / reference_weight_norm).item()
                ),
                "reference_lower_clamped_fraction": float(
                    reference.lower_clamped.float().mean().item()
                ),
                "reference_upper_clamped_fraction": float(
                    reference.upper_clamped.float().mean().item()
                ),
                "shared_lower_clamped_fraction": float(
                    anchor.lower_clamped[:budget].float().mean().item()
                ),
                "shared_upper_clamped_fraction": float(
                    anchor.upper_clamped[:budget].float().mean().item()
                ),
                "combined_clamped_fraction": combined_clamped_fraction,
                "clamp_dominated": clamp_dominated,
                "reference_active_count": reference_active_count,
                "shared_active_count": int(shared_active.sum().item()),
                "active_retained_count": retained_count,
                "active_retention": active_retention,
                "active_jaccard": active_jaccard,
                "active_transition_count": active_transition_count,
                "active_transition_fraction": (
                    active_transition_count / float(budget)
                ),
                "active_set_changed": active_transition_count > 0,
                "boundary_transition": (
                    clamp_dominated or active_transition_count > 0
                ),
                "reference_solver_mode": reference.solver_diagnostics[
                    "solver_mode"
                ],
            }
        )
    return rows


def run_beta_drift_analysis(
    problem: BetaMassProblem,
    selection_omp,
    config: BetaDriftConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> BetaDriftResult:
    """Fit all clamped-LSQ checkpoints and analyze adjacent beta drift."""
    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    if int(getattr(selection_omp, "nnls_iters", -1)) != 0:
        raise ValueError("beta-drift OMP selection requires nnls_iters=0")
    budgets = budget_checkpoints(problem.full_k.shape[0], config)
    if len(budgets) < 2:
        raise ValueError(
            f"need at least two checkpoints; token_count={problem.full_k.shape[0]}, "
            f"budgets={list(budgets)}"
        )
    if problem.q_fit.shape[0] < budgets[-1]:
        raise ValueError(
            f"q_fit has {problem.q_fit.shape[0]} queries but maximum budget is "
            f"{budgets[-1]}"
        )
    report(f"selecting OMP order up to budget {budgets[-1]}")
    selection_order = selection_omp.get_full_selection_order(
        problem.full_k,
        problem.q_fit,
        max_keys=budgets[-1],
        attention_bias=problem.attention_bias_fit,
    )
    if len(selection_order) != budgets[-1]:
        raise RuntimeError("OMP did not return the requested maximum key order")
    report("OMP order complete")

    exp_scores, target = partition_system(
        problem.full_k, problem.q_fit, problem.attention_bias_fit
    )
    checkpoints: Dict[int, OracleCheckpoint] = {}
    checkpoint_rows: List[Dict] = []
    budget_summary_rows: List[Dict] = []
    for budget_index, budget in enumerate(budgets, start=1):
        report(f"fitting budget {budget} ({budget_index}/{len(budgets)})")
        indices = list(selection_order[:budget])
        beta, weights, raw_weights, lower_clamped, upper_clamped, diagnostics = (
            _fit_checkpoint(exp_scores, target, indices, config)
        )
        checkpoint = OracleCheckpoint(
            budget=budget,
            indices=indices,
            beta=beta,
            weights=weights,
            raw_lstsq_weights=raw_weights,
            lower_clamped=lower_clamped,
            upper_clamped=upper_clamped,
            solver_diagnostics=diagnostics,
        )
        checkpoints[budget] = checkpoint
        budget_summary_rows.append({"budget": budget, **diagnostics})
        for position, source_index in enumerate(indices):
            checkpoint_rows.append(
                {
                    "budget": budget,
                    "key_position": position + 1,
                    "source_token_index": int(source_index),
                    "block_id": position // config.block_size,
                    "beta": float(beta[position].item()),
                    "weight": float(weights[position].item()),
                    "raw_lstsq_weight": float(raw_weights[position].item()),
                    "weight_at_floor": bool(lower_clamped[position].item()),
                    "lower_clamped": bool(lower_clamped[position].item()),
                    "upper_clamped": bool(upper_clamped[position].item()),
                }
            )
        report(f"budget {budget} complete ({budget_index}/{len(budgets)})")

    result = BetaDriftResult(
        checkpoints=checkpoints,
        checkpoint_rows=checkpoint_rows,
        budget_summary_rows=budget_summary_rows,
    )
    report("evaluating maximum-beta prefix sharing")
    result.sharing_rows.extend(
        analyze_beta_sharing(
            checkpoints,
            exp_scores,
            target,
            problem.full_k.shape[0],
            config,
        )
    )
    report("maximum-beta prefix sharing complete")
    report(f"analyzing {len(budgets) - 1} adjacent budget transitions")
    for transition_index, (m_r, m_next) in enumerate(zip(budgets, budgets[1:])):
        current = checkpoints[m_r]
        following = checkpoints[m_next]
        noise = _noise_rms_p95(
            exp_scores,
            target,
            current,
            following,
            config,
            transition_index,
        )
        summary, centered, block_rows = analyze_drift_vector(
            current,
            following,
            config,
            exp_scores=exp_scores,
            target=target,
            noise_rms_p95=noise,
        )
        result.summary_rows.append(summary)
        result.drift_vectors.append(
            {
                "m_r": m_r,
                "m_next": m_next,
                "values": centered.detach().cpu(),
                "weight_floor_fraction": summary["weight_floor_fraction"],
            }
        )
        for row in block_rows:
            result.block_rows.append({"m_r": m_r, "m_next": m_next, **row})
        delta_beta = following.beta[:m_r].float() - current.beta.float()
        delta_weight = following.weights[:m_r].float() - current.weights.float()
        current_active = ~current.lower_clamped
        next_active = ~following.lower_clamped[:m_r]
        for position in range(m_r):
            result.drift_value_rows.append(
                {
                    "m_r": m_r,
                    "m_next": m_next,
                    "key_position": position + 1,
                    "source_token_index": int(current.indices[position]),
                    "block_id": position // config.block_size,
                    "beta_r": float(current.beta[position].item()),
                    "beta_next": float(following.beta[position].item()),
                    "delta_beta": float(delta_beta[position].item()),
                    "centered_delta_beta": float(centered[position].item()),
                    "weight_r": float(current.weights[position].item()),
                    "weight_next": float(following.weights[position].item()),
                    "delta_weight": float(delta_weight[position].item()),
                    "lower_clamped_r": bool(current.lower_clamped[position].item()),
                    "lower_clamped_next": bool(
                        following.lower_clamped[position].item()
                    ),
                    "upper_clamped_r": bool(current.upper_clamped[position].item()),
                    "upper_clamped_next": bool(
                        following.upper_clamped[position].item()
                    ),
                    "active_transition": _active_transition(
                        bool(current_active[position].item()),
                        bool(next_active[position].item()),
                    ),
                }
            )
        report(
            f"transition {m_r}->{m_next} complete "
            f"({transition_index + 1}/{len(budgets) - 1})"
        )
    report("beta trajectory complete")
    return result


def _energy_metrics(matrix: torch.Tensor) -> Dict:
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return {
            "rank1_energy": None,
            "rank2_energy": None,
            "rank4_energy": None,
            "rank8_energy": None,
            "effective_rank": None,
        }
    singular = torch.linalg.svdvals(matrix.float())
    energy = singular.square()
    total = energy.sum()
    if total <= 1e-20:
        return {
            "rank1_energy": 1.0,
            "rank2_energy": 1.0,
            "rank4_energy": 1.0,
            "rank8_energy": 1.0,
            "effective_rank": 0.0,
        }
    cumulative = energy.cumsum(0) / total

    def at(rank: int) -> float:
        return float(cumulative[min(rank, cumulative.numel()) - 1].item())

    probabilities = energy / total
    effective_rank = torch.exp(
        -(probabilities * probabilities.clamp_min(1e-20).log()).sum()
    )
    return {
        "rank1_energy": at(1),
        "rank2_energy": at(2),
        "rank4_energy": at(4),
        "rank8_energy": at(8),
        "effective_rank": float(effective_rank.item()),
    }


def _article_is_validation(sample_id: str, fraction: float = 0.20) -> bool:
    digest = hashlib.sha256(str(sample_id).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    return value < fraction


def summarize_low_rank(
    drift_rows: Sequence[Mapping],
    boundary_fraction_threshold: float = 0.10,
) -> Tuple[List[Dict], Dict]:
    """Fit per-transition SVD bases after excluding clamp-dominated rows."""
    grouped: Dict[Tuple[int, int], List[Mapping]] = {}
    for row in drift_rows:
        grouped.setdefault((int(row["m_r"]), int(row["m_next"])), []).append(row)

    output = []
    lookup = {}
    for (m_r, m_next), rows in sorted(grouped.items()):
        finite = [row for row in rows if torch.isfinite(row["values"]).all()]
        valid = [
            row
            for row in finite
            if float(row.get("weight_floor_fraction", 0.0))
            <= boundary_fraction_threshold
        ]
        matrix = (
            torch.stack([row["values"].float() for row in valid])
            if valid
            else torch.empty((0, m_r), dtype=torch.float32)
        )
        metrics = _energy_metrics(matrix)
        articles = sorted({str(row["sample_id"]) for row in valid})
        validation_articles = {
            article for article in articles if _article_is_validation(article)
        }
        if len(articles) >= 2 and not validation_articles:
            validation_articles = {articles[-1]}
        if validation_articles == set(articles) and len(articles) >= 2:
            validation_articles = {articles[-1]}
        train_indices = [
            i
            for i, row in enumerate(valid)
            if str(row["sample_id"]) not in validation_articles
        ]
        validation_indices = [
            i
            for i, row in enumerate(valid)
            if str(row["sample_id"]) in validation_articles
        ]
        validation_rank4 = None
        if train_indices and validation_indices:
            train = matrix[train_indices]
            validation = matrix[validation_indices]
            _, _, vh = torch.linalg.svd(train, full_matrices=False)
            rank = min(4, vh.shape[0])
            basis = vh[:rank]
            reconstruction = (validation @ basis.T) @ basis
            denominator = validation.double().square().sum()
            if denominator <= 1e-20:
                validation_rank4 = 1.0
            else:
                validation_rank4 = 1.0 - float(
                    (
                        (validation - reconstruction).double().square().sum()
                        / denominator
                    ).item()
                )
                validation_rank4 = min(1.0, max(0.0, validation_rank4))
        output_row = {
            "m_r": m_r,
            "m_next": m_next,
            "n_total_samples": len(rows),
            "n_finite_samples": len(finite),
            "n_excluded_clamp_samples": len(finite) - len(valid),
            "n_samples": len(valid),
            "n_articles": len(articles),
            "n_train_samples": len(train_indices),
            "n_validation_samples": len(validation_indices),
            **metrics,
            "validation_rank4_energy": validation_rank4,
        }
        output.append(output_row)
        lookup[(m_r, m_next)] = output_row
    return output, lookup


def _cluster_bootstrap_means(
    rows: Sequence[Mapping],
    samples: int,
    seed: int,
) -> torch.Tensor:
    if samples <= 0 or not rows:
        return torch.empty(0, dtype=torch.float64)
    grouped: Dict[str, List[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["sample_id"]), []).append(
            float(row["sharing_gap"])
        )
    clusters = [
        torch.tensor(grouped[article], dtype=torch.float64)
        for article in sorted(grouped)
    ]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    means = []
    for _ in range(samples):
        selected = torch.randint(
            len(clusters),
            (len(clusters),),
            generator=generator,
        )
        values = torch.cat([clusters[int(index)] for index in selected])
        means.append(values.mean())
    return torch.stack(means)


def summarize_beta_sharing(
    rows: Sequence[Mapping],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 0,
    negative_tolerance: float = 1e-10,
    boundary_gap_threshold: float = 0.80,
) -> Tuple[List[Dict], Dict]:
    """Aggregate Sharing Gap with article-clustered Bootstrap intervals."""
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if negative_tolerance < 0:
        raise ValueError("negative_tolerance must be non-negative")
    if not 0 <= boundary_gap_threshold <= 1:
        raise ValueError("boundary_gap_threshold must lie in [0, 1]")

    grouped: Dict[float, List[Mapping]] = {}
    for row in rows:
        grouped.setdefault(float(row["budget_ratio"]), []).append(row)
    output = []
    for group_index, (ratio, group) in enumerate(sorted(grouped.items())):
        finite = [
            row for row in group if math.isfinite(float(row["sharing_gap"]))
        ]
        if not finite:
            continue
        gaps = torch.tensor(
            [float(row["sharing_gap"]) for row in finite], dtype=torch.float64
        )
        mean_gap = float(gaps.mean().item())
        bootstrap = _cluster_bootstrap_means(
            finite,
            bootstrap_samples,
            bootstrap_seed + group_index,
        )
        ci_low = _percentile(bootstrap, 0.025)
        ci_high = _percentile(bootstrap, 0.975)
        bootstrap_noise_p95 = _percentile(
            (bootstrap - mean_gap).abs(), 0.95
        )
        article_count = len({str(row["sample_id"]) for row in finite})
        significant = bool(
            article_count >= 2 and math.isfinite(ci_low) and ci_low > 0.0
        )
        positive_gap = gaps.clamp_min(0.0)
        positive_total = float(positive_gap.sum().item())
        boundary_positive = sum(
            max(0.0, float(row["sharing_gap"]))
            for row in finite
            if bool(row["boundary_transition"])
        )
        boundary_gap_fraction = (
            boundary_positive / positive_total if positive_total > 0 else 0.0
        )
        output.append(
            {
                "budget_ratio": ratio,
                "budget_min": min(int(row["budget"]) for row in finite),
                "budget_max": max(int(row["budget"]) for row in finite),
                "is_anchor": all(bool(row["is_anchor"]) for row in finite),
                "n_records": len(finite),
                "n_articles": article_count,
                "sharing_gap_mean": mean_gap,
                "sharing_gap_median": _percentile(gaps, 0.50),
                "sharing_gap_p90": _percentile(gaps, 0.90),
                "sharing_gap_p95": _percentile(gaps, 0.95),
                "sharing_gap_ci95_low": ci_low,
                "sharing_gap_ci95_high": ci_high,
                "bootstrap_noise_p95": bootstrap_noise_p95,
                "significantly_above_bootstrap_noise": significant,
                "budget_status": (
                    "insufficient_article_clusters"
                    if article_count < 2
                    else (
                        "significantly_above_noise"
                        if significant
                        else "within_bootstrap_noise"
                    )
                ),
                "negative_gap_count": int(
                    (gaps < -negative_tolerance).sum().item()
                ),
                "clamp_dominated_fraction": sum(
                    bool(row["clamp_dominated"]) for row in finite
                )
                / len(finite),
                "active_set_changed_fraction": sum(
                    bool(row["active_set_changed"]) for row in finite
                )
                / len(finite),
                "boundary_transition_fraction": sum(
                    bool(row["boundary_transition"]) for row in finite
                )
                / len(finite),
                "boundary_gap_fraction": boundary_gap_fraction,
                "bootstrap_samples": bootstrap_samples,
            }
        )

    lower = [row for row in output if not row["is_anchor"]]
    anchor = [row for row in output if row["is_anchor"]]
    total_records = sum(int(row["n_records"]) for row in output)
    total_negative = sum(int(row["negative_gap_count"]) for row in output)
    anchor_anomaly = (
        len(anchor) != 1
        or abs(float(anchor[0]["sharing_gap_mean"])) > negative_tolerance
        or total_negative > 0.05 * max(1, total_records)
    )
    all_lower_within_noise = bool(lower) and all(
        int(row["n_articles"]) >= 2
        and not bool(row["significantly_above_bootstrap_noise"])
        for row in lower
    )
    ordered = sorted(output, key=lambda row: float(row["budget_ratio"]))
    systematic_truncation = bool(lower) and any(
        bool(row["significantly_above_bootstrap_noise"]) for row in lower
    ) and all(
        float(current["sharing_gap_mean"])
        + max(
            float(current["bootstrap_noise_p95"]),
            float(following["bootstrap_noise_p95"]),
            negative_tolerance,
        )
        >= float(following["sharing_gap_mean"])
        for current, following in zip(ordered, ordered[1:])
    )
    significant_lower = [
        row
        for row in lower
        if bool(row["significantly_above_bootstrap_noise"])
    ]
    boundary_dominated = bool(significant_lower) and all(
        float(row["boundary_gap_fraction"]) >= boundary_gap_threshold
        for row in significant_lower
    )
    if anchor_anomaly:
        verdict = "solver_or_implementation_anomaly"
    elif all_lower_within_noise:
        verdict = "approximate_budget_invariance"
    elif boundary_dominated:
        verdict = "boundary_transition_dominated"
    elif systematic_truncation:
        verdict = "systematic_truncation_gap"
    else:
        verdict = "mixed_or_inconclusive"
    verdict_row = {
        "experiment_verdict": verdict,
        "anchor_anomaly": anchor_anomaly,
        "all_lower_budgets_within_noise": all_lower_within_noise,
        "systematic_truncation_gap": systematic_truncation,
        "boundary_transition_dominated": boundary_dominated,
        "negative_gap_fraction": total_negative / max(1, total_records),
        "boundary_gap_threshold": boundary_gap_threshold,
    }
    for row in output:
        row.update(verdict_row)
    return output, verdict_row
