"""Deterministic FP64 projection primitives for fixed-routing Value audits.

These helpers deliberately solve only ordinary least squares on a fixed
routing design.  They are shared by audits that need a numerical reference
which is independent of the production FP32 ``lstsq`` implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


DEFAULT_RANK_RTOL = 1e-12


@dataclass(frozen=True)
class ProjectionOracle:
    """FP64 truncated-SVD least-squares reference for one routing design."""

    value: torch.Tensor = field(repr=False)
    loss_sse: float
    numerical_rank: int
    rank_cutoff: float
    sigma_max: float
    sigma_min_positive: float
    condition_number: Optional[float]
    full_column_rank: bool


@dataclass(frozen=True)
class FrozenPrefixExtension:
    """Best suffix-only extension of a frozen prefix Value."""

    suffix_value: torch.Tensor = field(repr=False)
    combined_value: torch.Tensor = field(repr=False)
    frozen_loss_sse: float
    residual_projection_loss_sse: float
    full_oracle: ProjectionOracle
    rewrite_tax_raw_sse: float
    rewrite_tax_sse: float
    nonnegative_tolerance: float


@dataclass(frozen=True)
class PairwiseValueTaxOracle:
    """Scalar-only FP64 audit of one fixed-routing budget pair."""

    metrics: Dict[str, object]


def _validate_solver_controls(epsilon: float, rank_rtol: float) -> None:
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if not math.isfinite(float(rank_rtol)) or float(rank_rtol) <= 0.0:
        raise ValueError("rank_rtol must be finite and positive")


def _as_design_and_target(
    design: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = design.detach().double()
    target64 = target.detach().double()
    if matrix.ndim != 2 or target64.ndim != 2:
        raise ValueError("projection oracle expects rank-2 design and target")
    if matrix.shape[0] != target64.shape[0] or matrix.shape[1] <= 0:
        raise ValueError("projection oracle received incompatible or empty inputs")
    if matrix.device != target64.device:
        raise ValueError("projection oracle design and target must share a device")
    if not bool(torch.isfinite(matrix).all().item()) or not bool(
        torch.isfinite(target64).all().item()
    ):
        raise FloatingPointError("projection oracle received NaN or Inf")
    return matrix, target64


def projection_oracle(
    design: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    rank_rtol: float = DEFAULT_RANK_RTOL,
) -> ProjectionOracle:
    """Return the deterministic FP64 truncated-SVD Value projection oracle."""

    _validate_solver_controls(epsilon, rank_rtol)
    matrix, target64 = _as_design_and_target(design, target)
    left, singular_values, right = torch.linalg.svd(matrix, full_matrices=False)
    sigma_max = float(singular_values[0].item())
    cutoff = max(float(epsilon), sigma_max * float(rank_rtol))
    keep = singular_values > cutoff
    rank = int(keep.sum().item())
    if rank == 0:
        value = torch.zeros(
            (matrix.shape[1], target64.shape[1]),
            device=matrix.device,
            dtype=torch.float64,
        )
        residual = target64
        sigma_min = 0.0
        condition = None
    else:
        kept_left = left[:, keep]
        kept_right = right[keep, :]
        retained = singular_values[keep]
        projected = kept_left.T @ target64
        value = kept_right.T @ (projected / retained.unsqueeze(1))
        residual = target64 - kept_left @ projected
        sigma_min = float(retained[-1].item())
        condition = sigma_max / sigma_min
    loss = float(residual.square().sum().item())
    if not math.isfinite(loss) or loss < 0.0 or not bool(
        torch.isfinite(value).all().item()
    ):
        raise FloatingPointError("projection oracle returned an invalid solution")
    return ProjectionOracle(
        value=value.detach().clone(),
        loss_sse=loss,
        numerical_rank=rank,
        rank_cutoff=cutoff,
        sigma_max=sigma_max,
        sigma_min_positive=sigma_min,
        condition_number=condition,
        full_column_rank=rank == matrix.shape[1],
    )


def matrix_svd_stats(
    matrix: torch.Tensor,
    epsilon: float,
    rank_rtol: float = DEFAULT_RANK_RTOL,
) -> Dict[str, object]:
    """Return scalar FP64 numerical-rank statistics for a routing matrix."""

    _validate_solver_controls(epsilon, rank_rtol)
    matrix64 = matrix.detach().double()
    if matrix64.ndim != 2:
        raise ValueError("matrix_svd_stats expects a rank-2 matrix")
    if not bool(torch.isfinite(matrix64).all().item()):
        raise FloatingPointError("matrix_svd_stats received NaN or Inf")
    singular_values = torch.linalg.svdvals(matrix64)
    if singular_values.numel() == 0:
        return {
            "numerical_rank": 0,
            "rank_cutoff": float(epsilon),
            "sigma_max": 0.0,
            "sigma_min_positive": 0.0,
            "condition_number": None,
            "full_column_rank": False,
        }
    sigma_max = float(singular_values[0].item())
    cutoff = max(float(epsilon), sigma_max * float(rank_rtol))
    rank = int((singular_values > cutoff).sum().item())
    sigma_min = float(singular_values[rank - 1].item()) if rank else 0.0
    return {
        "numerical_rank": rank,
        "rank_cutoff": cutoff,
        "sigma_max": sigma_max,
        "sigma_min_positive": sigma_min,
        "condition_number": None if rank == 0 else sigma_max / sigma_min,
        "full_column_rank": rank == matrix64.shape[1],
    }


def _entropy_effective_rank(eigenvalues: torch.Tensor) -> float:
    if eigenvalues.numel() == 0:
        return 0.0
    total = eigenvalues.sum()
    if float(total.item()) <= 0.0:
        return 0.0
    probabilities = eigenvalues / total
    entropy = -(probabilities * probabilities.clamp_min(1e-300).log()).sum()
    return float(torch.exp(entropy).item())


def _curvature_stats_from_design(
    design: torch.Tensor,
    epsilon: float,
    rank_rtol: float,
) -> Dict[str, object]:
    singular_values = torch.linalg.svdvals(design.detach().double())
    if singular_values.numel() == 0:
        return {
            "numerical_rank": 0,
            "rank_cutoff": float(epsilon) ** 2,
            "lambda_max": 0.0,
            "lambda_min_positive": 0.0,
            "effective_condition_number": None,
            "effective_rank": 0.0,
        }
    sigma_max = float(singular_values[0].item())
    sigma_cutoff = max(float(epsilon), sigma_max * float(rank_rtol))
    keep = singular_values > sigma_cutoff
    retained = singular_values[keep].square()
    rank = int(retained.numel())
    lambda_max = sigma_max * sigma_max
    lambda_min = float(retained[-1].item()) if rank else 0.0
    return {
        "numerical_rank": rank,
        "rank_cutoff": sigma_cutoff * sigma_cutoff,
        "lambda_max": lambda_max,
        "lambda_min_positive": lambda_min,
        "effective_condition_number": (
            None if rank == 0 else lambda_max / lambda_min
        ),
        "effective_rank": _entropy_effective_rank(retained),
    }


def _residualize_against_suffix(
    suffix_design: torch.Tensor,
    prefix_design: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    rank_rtol: float,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    suffix = suffix_design.detach().double()
    prefix = prefix_design.detach().double()
    target64 = target.detach().double()
    left, singular_values, _ = torch.linalg.svd(suffix, full_matrices=False)
    sigma_max = float(singular_values[0].item()) if singular_values.numel() else 0.0
    cutoff = max(float(epsilon), sigma_max * float(rank_rtol))
    keep = singular_values > cutoff
    if bool(keep.any().item()):
        basis = left[:, keep]
        residual_prefix = prefix - basis @ (basis.T @ prefix)
        residual_target = target64 - basis @ (basis.T @ target64)
    else:
        residual_prefix = prefix
        residual_target = target64
    return (
        residual_prefix,
        residual_target,
        {
            "suffix_numerical_rank": int(keep.sum().item()),
            "suffix_rank_cutoff": cutoff,
            "suffix_sigma_max": sigma_max,
        },
    )


def pairwise_shared_prefix_value_tax(
    low_design: torch.Tensor,
    high_prefix_design: torch.Tensor,
    high_suffix_design: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    rank_rtol: float = DEFAULT_RANK_RTOL,
    low_curvature_relative_cutoff: float = 1e-3,
) -> PairwiseValueTaxOracle:
    """Return the exact fixed-routing shared-prefix Value tax for one pair.

    The low- and high-budget routings are treated as immutable.  All fitting,
    residualization, Gram construction, and spectral diagnostics use FP64.
    Only scalar metrics are returned.
    """

    _validate_solver_controls(epsilon, rank_rtol)
    if not math.isfinite(float(low_curvature_relative_cutoff)) or not (
        0.0 < float(low_curvature_relative_cutoff) < 1.0
    ):
        raise ValueError("low_curvature_relative_cutoff must lie in (0, 1)")
    low, target64 = _as_design_and_target(low_design, target)
    high_prefix, high_target = _as_design_and_target(high_prefix_design, target)
    high_suffix, _ = _as_design_and_target(high_suffix_design, target)
    if low.shape[1] != high_prefix.shape[1]:
        raise ValueError("low and high-prefix designs must have the same width")
    if low.shape[0] != high_prefix.shape[0] or low.shape[0] != high_suffix.shape[0]:
        raise ValueError("pairwise Value tax requires aligned query rows")
    if target64.shape != high_target.shape:
        raise ValueError("pairwise Value tax received inconsistent targets")

    low_width = int(low.shape[1])
    suffix_width = int(high_suffix.shape[1])
    high_design = torch.cat((high_prefix, high_suffix), dim=1)
    low_oracle = projection_oracle(low, target64, epsilon, rank_rtol)
    high_oracle = projection_oracle(high_design, target64, epsilon, rank_rtol)

    residual_prefix, residual_target, suffix_stats = _residualize_against_suffix(
        high_suffix,
        high_prefix,
        target64,
        epsilon,
        rank_rtol,
    )
    high_prefix_oracle = projection_oracle(
        residual_prefix,
        residual_target,
        epsilon,
        rank_rtol,
    )

    zero_suffix = torch.zeros(
        (low.shape[0], suffix_width),
        dtype=torch.float64,
        device=low.device,
    )
    shared_design = torch.cat(
        (
            torch.cat((low, zero_suffix), dim=1),
            high_design,
        ),
        dim=0,
    )
    shared_target = torch.cat((target64, target64), dim=0)
    shared_oracle = projection_oracle(
        shared_design,
        shared_target,
        epsilon,
        rank_rtol,
    )
    shared_prefix_value = shared_oracle.value[:low_width]
    shared_suffix_value = shared_oracle.value[low_width:]
    shared_low_loss = float(
        (low @ shared_prefix_value - target64).square().sum().item()
    )
    shared_high_loss = float(
        (
            high_prefix @ shared_prefix_value
            + high_suffix @ shared_suffix_value
            - target64
        )
        .square()
        .sum()
        .item()
    )
    shared_loss = shared_low_loss + shared_high_loss

    target_sse = float(target64.square().sum().item())
    scale = max(target_sse, float(epsilon))
    identity_tolerance = 1e-9 * scale
    residualized_high_identity_error = abs(
        float(high_prefix_oracle.loss_sse) - float(high_oracle.loss_sse)
    )
    if residualized_high_identity_error > identity_tolerance:
        raise RuntimeError("residualized high-budget Value oracle identity failed")

    low_tax_raw = shared_low_loss - float(low_oracle.loss_sse)
    high_tax_raw = shared_high_loss - float(high_oracle.loss_sse)
    observed_tax_raw = shared_loss - (
        float(low_oracle.loss_sse) + float(high_oracle.loss_sse)
    )
    for label, value in (
        ("shared low-budget tax", low_tax_raw),
        ("shared high-budget tax", high_tax_raw),
        ("observed shared-prefix tax", observed_tax_raw),
    ):
        if value < -identity_tolerance:
            raise RuntimeError(f"{label} is negative beyond FP64 tolerance")
    low_tax = max(0.0, low_tax_raw)
    high_tax = max(0.0, high_tax_raw)
    observed_tax = max(0.0, observed_tax_raw)
    sacrifice_closure_error = abs((low_tax + high_tax) - observed_tax)
    if sacrifice_closure_error > identity_tolerance:
        raise RuntimeError("shared-budget sacrifice closure failed")

    mu_low = low_oracle.value
    mu_high = high_prefix_oracle.value
    delta_mu = mu_low - mu_high
    h_low = low.T @ low
    h_high = residual_prefix.T @ residual_prefix
    h_sum = 0.5 * ((h_low + h_high) + (h_low + h_high).T)
    sum_eigenvalues, sum_eigenvectors = torch.linalg.eigh(h_sum)
    sum_eigenvalues = sum_eigenvalues.clamp_min(0.0)
    sum_lambda_max = float(sum_eigenvalues[-1].item()) if sum_eigenvalues.numel() else 0.0
    sum_sigma_max = math.sqrt(max(sum_lambda_max, 0.0))
    sum_sigma_cutoff = max(
        float(epsilon), sum_sigma_max * float(rank_rtol)
    )
    sum_keep = sum_eigenvalues > sum_sigma_cutoff * sum_sigma_cutoff
    if bool(sum_keep.any().item()):
        kept_vectors = sum_eigenvectors[:, sum_keep]
        kept_values = sum_eigenvalues[sum_keep]
        h_sum_pinv = (kept_vectors / kept_values.unsqueeze(0)) @ kept_vectors.T
    else:
        h_sum_pinv = torch.zeros_like(h_sum)
    parallel_sum = h_low - h_low @ h_sum_pinv @ h_low
    parallel_sum = 0.5 * (parallel_sum + parallel_sum.T)
    q_eigenvalues, q_eigenvectors = torch.linalg.eigh(parallel_sum)
    q_max_abs = (
        float(q_eigenvalues.abs().max().item()) if q_eigenvalues.numel() else 0.0
    )
    q_negative_tolerance = max(
        float(epsilon) ** 2,
        1e-10 * max(sum_lambda_max, q_max_abs),
    )
    q_min = float(q_eigenvalues[0].item()) if q_eigenvalues.numel() else 0.0
    if q_min < -q_negative_tolerance:
        raise RuntimeError("parallel-sum curvature is materially non-PSD")
    q_eigenvalues = q_eigenvalues.clamp_min(0.0)
    order = torch.argsort(q_eigenvalues, descending=True)
    q_eigenvalues = q_eigenvalues[order]
    q_eigenvectors = q_eigenvectors[:, order]
    projected_delta = q_eigenvectors.T @ delta_mu
    contributions = q_eigenvalues * projected_delta.square().sum(dim=1)
    predicted_tax = float(contributions.sum().item())

    q_lambda_max = float(q_eigenvalues[0].item()) if q_eigenvalues.numel() else 0.0
    q_sigma_cutoff = max(
        float(epsilon), math.sqrt(max(q_lambda_max, 0.0)) * float(rank_rtol)
    )
    q_rank_cutoff = q_sigma_cutoff * q_sigma_cutoff
    q_keep = q_eigenvalues > q_rank_cutoff
    q_retained = q_eigenvalues[q_keep]
    q_rank = int(q_retained.numel())
    q_lambda_min = float(q_retained[-1].item()) if q_rank else 0.0
    tax_floor = 1e-12 * scale
    decomposition_error = abs(predicted_tax - observed_tax)
    if decomposition_error > identity_tolerance:
        raise RuntimeError("parallel-sum Value-tax decomposition failed")

    d_low_sq = float((delta_mu * (h_low @ delta_mu)).sum().item())
    d_high_sq = float((delta_mu * (h_high @ delta_mu)).sum().item())
    if observed_tax - min(d_low_sq, d_high_sq) > identity_tolerance:
        raise RuntimeError("shared-prefix tax exceeds an endpoint cross-regret")

    low_stats = _curvature_stats_from_design(low, epsilon, rank_rtol)
    high_stats = _curvature_stats_from_design(
        residual_prefix, epsilon, rank_rtol
    )
    q_stats = {
        "numerical_rank": q_rank,
        "rank_cutoff": q_rank_cutoff,
        "lambda_max": q_lambda_max,
        "lambda_min_positive": q_lambda_min,
        "effective_condition_number": (
            None if q_rank == 0 else q_lambda_max / q_lambda_min
        ),
        "effective_rank": _entropy_effective_rank(q_retained),
    }

    def tax_fraction(mask: torch.Tensor) -> Optional[float]:
        if predicted_tax <= tax_floor:
            return None
        return float(contributions[mask].sum().item()) / predicted_tax

    top_fractions: Dict[str, Optional[float]] = {}
    for count in (1, 5, 10):
        mask = torch.zeros_like(q_keep)
        retained_indices = torch.nonzero(q_keep, as_tuple=False).flatten()[:count]
        if retained_indices.numel():
            mask[retained_indices] = True
        top_fractions[f"top{count}_curvature_mode_tax_fraction"] = tax_fraction(mask)
    low_mask = q_keep & (
        q_eigenvalues
        <= q_lambda_max * float(low_curvature_relative_cutoff)
    )
    null_mask = ~q_keep
    retained_trace = float(q_retained.sum().item()) if q_rank else 0.0
    low_trace = float(q_eigenvalues[low_mask].sum().item())

    metrics: Dict[str, object] = {
        "l_b_star_sse": float(low_oracle.loss_sse),
        "l_B_star_sse": float(high_oracle.loss_sse),
        "l_B_residualized_star_sse": float(high_prefix_oracle.loss_sse),
        "l_shared_star_sse": shared_loss,
        "shared_low_budget_tax_sse": low_tax,
        "shared_high_budget_tax_sse": high_tax,
        "shared_low_budget_tax_relative_target": low_tax / scale,
        "shared_high_budget_tax_relative_target": high_tax / scale,
        "shared_sacrifice_closure_error_sse": sacrifice_closure_error,
        "t_obs_raw_sse": observed_tax_raw,
        "t_obs_sse": observed_tax,
        "t_norm": observed_tax / scale,
        "t_rel": observed_tax
        / max(
            float(low_oracle.loss_sse) + float(high_oracle.loss_sse),
            float(epsilon),
        ),
        "t_pred_sse": predicted_tax,
        "decomposition_error_relative_target": decomposition_error / scale,
        "decomposition_error_relative_tax": (
            None if observed_tax <= tax_floor else decomposition_error / observed_tax
        ),
        "residualized_high_identity_error_relative_target": (
            residualized_high_identity_error / scale
        ),
        "value_drift_frobenius": float(delta_mu.norm().item()),
        "value_drift_relative_mu_b": float(delta_mu.norm().item())
        / max(float(mu_low.norm().item()), float(epsilon)),
        "d_b_sq": d_low_sq,
        "d_B_sq": d_high_sq,
        "d_b_sq_relative_target": d_low_sq / scale,
        "d_B_sq_relative_target": d_high_sq / scale,
        "target_sse": target_sse,
        "low_curvature_relative_cutoff": float(
            low_curvature_relative_cutoff
        ),
        "low_curvature_mode_count": int(low_mask.sum().item()),
        "low_curvature_trace_fraction": (
            None if retained_trace <= 0.0 else low_trace / retained_trace
        ),
        "low_curvature_tax_fraction": tax_fraction(low_mask),
        "numerical_null_mode_count": int(null_mask.sum().item()),
        "numerical_null_tax_fraction": tax_fraction(null_mask),
        "tax_mode_contribution_closure_relative_error": (
            abs(float(contributions.sum().item()) - predicted_tax)
            / max(predicted_tax, tax_floor)
        ),
        "parallel_sum_min_eigenvalue_raw": q_min,
        "parallel_sum_negative_tolerance": q_negative_tolerance,
        "value_solver": "fp64_truncated_svd",
        "rank_rtol": float(rank_rtol),
        "rank_rule": "max(epsilon,sigma_max*rank_rtol)",
        **top_fractions,
        **suffix_stats,
    }
    for prefix, stats in (
        ("h_b", low_stats),
        ("h_B_to_p", high_stats),
        ("q_parallel_sum", q_stats),
    ):
        metrics.update({f"{prefix}_{key}": value for key, value in stats.items()})
    if any(isinstance(value, torch.Tensor) for value in metrics.values()):
        raise RuntimeError("pairwise Value-tax oracle attempted to return a Tensor")
    return PairwiseValueTaxOracle(metrics=metrics)


def nonnegative_penalty(
    constrained_loss: float,
    oracle_loss: float,
    epsilon: float,
) -> tuple[float, float, float]:
    """Validate and clamp a theoretically non-negative constrained loss gap."""

    _validate_solver_controls(epsilon, DEFAULT_RANK_RTOL)
    raw = float(constrained_loss) - float(oracle_loss)
    tolerance = 1e-9 * max(
        abs(float(constrained_loss)), abs(float(oracle_loss)), float(epsilon)
    )
    if raw < -tolerance:
        raise RuntimeError(
            "frozen-prefix loss is smaller than its free-Value projection oracle"
        )
    return raw, max(0.0, raw), tolerance


def fit_frozen_prefix_extension(
    prefix_design: torch.Tensor,
    suffix_design: Optional[torch.Tensor],
    frozen_prefix_value: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
    rank_rtol: float = DEFAULT_RANK_RTOL,
) -> FrozenPrefixExtension:
    """Fit only suffix Values, with the prefix Value fixed exactly.

    The returned ``rewrite_tax_sse`` is the constrained suffix-only loss minus
    the free Value projection loss for the complete high-budget routing.
    """

    _validate_solver_controls(epsilon, rank_rtol)
    prefix, target64 = _as_design_and_target(prefix_design, target)
    frozen = frozen_prefix_value.detach().double()
    if frozen.ndim != 2 or frozen.shape != (prefix.shape[1], target64.shape[1]):
        raise ValueError("frozen prefix Value has incompatible shape")
    if frozen.device != prefix.device:
        raise ValueError("frozen prefix Value must share the routing device")
    prefix_prediction = prefix @ frozen
    residual_target = target64 - prefix_prediction
    if suffix_design is None:
        suffix = None
    else:
        suffix = suffix_design.detach().double()
        if suffix.ndim != 2 or suffix.shape[0] != prefix.shape[0]:
            raise ValueError("suffix design has incompatible shape")
        if suffix.device != prefix.device:
            raise ValueError("suffix design must share the routing device")
        if not bool(torch.isfinite(suffix).all().item()):
            raise FloatingPointError("suffix design contains NaN or Inf")
    if suffix is None or suffix.shape[1] == 0:
        suffix_value = torch.empty(
            (0, target64.shape[1]), device=target64.device, dtype=torch.float64
        )
        prediction = prefix_prediction
        full_design = prefix
        residual_projection_loss = float(residual_target.square().sum().item())
    else:
        suffix_oracle = projection_oracle(
            suffix, residual_target, epsilon, rank_rtol
        )
        suffix_value = suffix_oracle.value
        prediction = prefix_prediction + suffix @ suffix_value
        full_design = torch.cat((prefix, suffix), dim=1)
        residual_projection_loss = suffix_oracle.loss_sse
    frozen_loss = float((prediction - target64).square().sum().item())
    identity_tolerance = 1e-9 * max(
        abs(frozen_loss), abs(residual_projection_loss), float(epsilon)
    )
    if abs(frozen_loss - residual_projection_loss) > identity_tolerance:
        raise RuntimeError("frozen-prefix residual projection identity failed")
    full_oracle = projection_oracle(full_design, target64, epsilon, rank_rtol)
    raw_tax, tax, tolerance = nonnegative_penalty(
        frozen_loss, full_oracle.loss_sse, epsilon
    )
    combined_value = torch.cat((frozen, suffix_value), dim=0)
    return FrozenPrefixExtension(
        suffix_value=suffix_value.detach().clone(),
        combined_value=combined_value.detach().clone(),
        frozen_loss_sse=frozen_loss,
        residual_projection_loss_sse=residual_projection_loss,
        full_oracle=full_oracle,
        rewrite_tax_raw_sse=raw_tax,
        rewrite_tax_sse=tax,
        nonnegative_tolerance=tolerance,
    )


__all__ = [
    "DEFAULT_RANK_RTOL",
    "FrozenPrefixExtension",
    "PairwiseValueTaxOracle",
    "ProjectionOracle",
    "fit_frozen_prefix_extension",
    "matrix_svd_stats",
    "nonnegative_penalty",
    "pairwise_shared_prefix_value_tax",
    "projection_oracle",
]
