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
    "ProjectionOracle",
    "fit_frozen_prefix_extension",
    "matrix_svd_stats",
    "nonnegative_penalty",
    "projection_oracle",
]
