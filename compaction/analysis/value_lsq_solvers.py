"""Shared Value LSQ solvers, spectra and FP64 evaluation; no experiment imports."""
from __future__ import annotations

import math

import torch

GELS = "gels_fp32"
SVD64 = "svd_fp64_eps64"
SVD32 = "svd_fp64_eps32"
SVD_METHODS = (SVD32, SVD64)
REGULARIZATION_FAMILIES = ("full_ls", "tsvd", "ridge")


def finite(value: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains NaN or Inf")
    return value


def methods_for(solver: str) -> tuple[str, ...]:
    if solver == GELS:
        return (GELS,)
    if solver == "svd_fp64":
        return (SVD64, SVD32)
    raise ValueError(f"unknown Value solver: {solver}")


def residual_components64(design, values, target):
    """CPU FP64 evaluation of already computed FP32 routing/teacher matrices."""
    a, x, y = [finite(t.detach().to(device="cpu", dtype=torch.float64), n)
               for t, n in ((design, "routing"), (values, "Value"), (target, "teacher"))]
    prediction = finite(a @ x, "FP64 prediction")
    if prediction.shape != y.shape:
        raise ValueError("prediction/teacher shape mismatch")
    sse = float(finite((prediction - y).square().sum(), "FP64 SSE"))
    energy = float(finite(y.square().sum(), "FP64 target energy"))
    return sse, energy


def spectral_diagnostics(s, shape):
    """Both numerical rank conventions use the same CPU FP64 singular values."""
    finite(s, "singular values")
    if s.ndim != 1 or not len(s):
        raise ValueError("empty singular spectrum")
    largest = float(s[0])
    summary = {"routing_rows": shape[0], "routing_width": shape[1],
               "sigma_max": largest, "sigma_min": float(s[-1])}
    masks = {}
    for label, dtype in (("eps64", torch.float64), ("eps32", torch.float32)):
        relative = max(shape) * torch.finfo(dtype).eps
        tolerance = largest * relative
        keep = s > tolerance
        rank = int(keep.sum())
        masks[label] = keep
        summary.update({f"rtol_{label}": relative, f"tau_{label}": tolerance,
                        f"rank_{label}": rank, f"rank_deficient_{label}": rank < shape[1],
                        f"kappa_eff_{label}": largest / float(s[keep][-1]) if rank else None})
    rows = [{"singular_index": i, "sigma": float(value),
             "relative_sigma": float(value) / largest if largest else 0.,
             "retained_eps64": bool(masks["eps64"][i]),
             "retained_eps32": bool(masks["eps32"][i])} for i, value in enumerate(s)]
    return summary, rows, masks


@torch.no_grad()
def solve_values(design, target, solver, *, solution_errors=None):
    """No fallback; optionally retain successful SVD thresholds after a sibling fails.

    The audit keeps its original fail-fast API when solution_errors is omitted.
    Shared input/decomposition failures always raise because neither solve is valid.
    """
    methods_for(solver)
    if design.dtype != torch.float32 or target.dtype != torch.float32:
        raise ValueError("Value solver inputs must be the existing FP32 matrices")
    if design.ndim != 2 or target.ndim != 2 or design.shape[0] != target.shape[0]:
        raise ValueError("invalid Value LSQ shapes")
    finite(design, "Value design")
    finite(target, "Value target")
    solutions = {}
    if solver == GELS:
        # Explicit driver preserves the CUDA default. CPU use is numerical testing only.
        solutions[GELS] = finite(torch.linalg.lstsq(design, target, driver="gels").solution,
                                 "gels Value solution")
    a64 = design.detach().to(device="cpu", dtype=torch.float64)
    if solver == "svd_fp64":
        u, s, vh = torch.linalg.svd(a64, full_matrices=False)
        finite(u, "SVD U")
        finite(vh, "SVD Vh")
    else:
        s = torch.linalg.svdvals(a64)
    summary, spectrum, masks = spectral_diagnostics(s, design.shape)
    if solver == "svd_fp64":
        y64 = target.detach().to(device="cpu", dtype=torch.float64)
        for method, label in ((SVD64, "eps64"), (SVD32, "eps32")):
            try:
                keep = masks[label]
                if bool(keep.any()):
                    values = vh[keep].T @ ((u[:, keep].T @ y64) / s[keep, None])
                else:
                    values = torch.zeros((a64.shape[1], y64.shape[1]), dtype=torch.float64)
                solutions[method] = finite(values, f"{method} Value solution")
            except Exception as exc:
                if solution_errors is None:
                    raise
                solution_errors[method] = f"{type(exc).__name__}: {exc}"
    return solutions, summary, spectrum


def _fro_norm(value: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(value).item())


def _scale_label(value: float | None) -> str:
    return "baseline" if value is None else f"{value:.0e}"


@torch.no_grad()
def solve_regularization_grid(
    design: torch.Tensor,
    target: torch.Tensor,
    relative_scales,
    *,
    epsilon: float = 1e-12,
):
    """Solve one FP64 SVD path containing full LS, TSVD, and ridge variants.

    ``relative_scales`` has matched spectral semantics: TSVD drops singular
    values at ``rho * sigma_max`` and ridge uses
    ``lambda = (rho * sigma_max) ** 2``. An empty sequence returns only Full LS.
    No fallback solver is used.
    Returned tensors stay on CPU in FP64; callers must not serialize them.
    """
    if design.device.type != "cpu" or target.device.type != "cpu":
        raise ValueError("regularization grid requires CPU inputs")
    if design.dtype != torch.float64 or target.dtype != torch.float64:
        raise ValueError("regularization grid requires FP64 inputs")
    if design.ndim != 2 or target.ndim != 2 or design.shape[0] != target.shape[0]:
        raise ValueError("invalid Value LSQ shapes")
    finite(design, "regularization routing")
    finite(target, "regularization teacher")
    scales = tuple(float(value) for value in relative_scales)
    if any(not math.isfinite(value) or value <= 0 or value >= 1 for value in scales):
        raise ValueError("relative scales must be finite values strictly between zero and one")
    if len(set(scales)) != len(scales):
        raise ValueError("relative scales must be unique")
    scales = tuple(sorted(scales))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    u, singular_values, vh = torch.linalg.svd(design, full_matrices=False)
    finite(u, "regularization SVD U")
    finite(singular_values, "regularization singular values")
    finite(vh, "regularization SVD Vh")
    if singular_values.numel() == 0:
        raise ValueError("empty singular spectrum")

    sigma_max = float(singular_values[0].item())
    rtol64 = max(design.shape) * torch.finfo(torch.float64).eps
    full_cutoff = rtol64 * sigma_max
    hard_mask = singular_values > full_cutoff
    hard_rank = int(hard_mask.sum().item())
    sigma_min_hard = (
        float(singular_values[hard_mask][-1].item()) if hard_rank else None
    )
    projected_target = u.T @ target
    at_target_norm = _fro_norm(design.T @ target)
    target_norm = _fro_norm(target)

    common = {
        "routing_rows": int(design.shape[0]),
        "routing_width": int(design.shape[1]),
        "target_width": int(target.shape[1]),
        "sigma_max": sigma_max,
        "sigma_min": float(singular_values[-1].item()),
        "fp64_rtol": float(rtol64),
        "fp64_cutoff": float(full_cutoff),
        "fp64_hard_rank": hard_rank,
        "fp64_rank_deficient": hard_rank < design.shape[1],
        "sigma_min_fp64_retained": sigma_min_hard,
        "kappa_fp64_retained": (
            sigma_max / sigma_min_hard if sigma_min_hard not in (None, 0.0) else None
        ),
    }
    spectrum = [
        {
            "singular_index": index,
            "sigma": float(value.item()),
            "relative_sigma": float(value.item()) / sigma_max if sigma_max else 0.0,
            "retained_full_ls": bool(hard_mask[index].item()),
        }
        for index, value in enumerate(singular_values)
    ]

    variants = []

    def append_variant(family, rho, values, retained_mask, cutoff, ridge_lambda, effective_rank):
        values = finite(values, f"{family} Value solution")
        residual = finite(design @ values - target, f"{family} residual")
        residual_norm = _fro_norm(residual)
        residual_sse = float(residual.square().sum().item())
        target_energy = float(target.square().sum().item())
        if family == "ridge":
            closure_numerator = _fro_norm(design.T @ residual + ridge_lambda * values)
            closure_denominator = at_target_norm + ridge_lambda * _fro_norm(values) + epsilon
        else:
            if bool(retained_mask.any()):
                closure_numerator = _fro_norm(u[:, retained_mask].T @ residual)
                closure_denominator = _fro_norm(projected_target[retained_mask]) + epsilon
            else:
                closure_numerator = 0.0
                closure_denominator = target_norm + epsilon
        retained_rank = int(retained_mask.sum().item())
        sigma_min_retained = (
            float(singular_values[retained_mask][-1].item()) if retained_rank else None
        )
        variants.append(
            {
                "solver_family": family,
                "method": family if rho is None else f"{family}_rho_{_scale_label(rho)}",
                "relative_scale": rho,
                "tsvd_cutoff": cutoff if family == "tsvd" else None,
                "ridge_lambda": ridge_lambda if family == "ridge" else None,
                "retained_rank": retained_rank,
                "effective_rank": float(effective_rank),
                "sigma_min_retained": sigma_min_retained,
                "value": values,
                "value_norm_fro": _fro_norm(values),
                "value_norm_inf": float(values.abs().max().item()) if values.numel() else 0.0,
                "proxy_residual_norm_fro": residual_norm,
                "proxy_sse": residual_sse,
                "proxy_target_energy": target_energy,
                "L_proxy": residual_sse / (target_energy + epsilon),
                "solver_closure_numerator": closure_numerator,
                "solver_closure_denominator": closure_denominator,
                "solver_closure_rel": closure_numerator / closure_denominator,
            }
        )

    if hard_rank:
        full_values = vh[hard_mask].T @ (
            projected_target[hard_mask] / singular_values[hard_mask, None]
        )
    else:
        full_values = torch.zeros(
            (design.shape[1], target.shape[1]), dtype=torch.float64
        )
    append_variant(
        "full_ls", None, full_values, hard_mask, full_cutoff, None, hard_rank
    )

    for rho in scales:
        cutoff = rho * sigma_max
        retained = singular_values > cutoff
        if bool(retained.any()):
            values = vh[retained].T @ (
                projected_target[retained] / singular_values[retained, None]
            )
        else:
            values = torch.zeros(
                (design.shape[1], target.shape[1]), dtype=torch.float64
            )
        append_variant(
            "tsvd", rho, values, retained, cutoff, None, int(retained.sum().item())
        )

    for rho in scales:
        ridge_lambda = (rho * sigma_max) ** 2
        denominator = singular_values.square() + ridge_lambda
        factors = torch.where(
            denominator > 0,
            singular_values / denominator,
            torch.zeros_like(singular_values),
        )
        values = vh.T @ (factors[:, None] * projected_target)
        effective_rank = float(
            torch.nan_to_num(singular_values.square() / denominator, nan=0.0).sum().item()
        )
        append_variant(
            "ridge", rho, values, hard_mask, None, ridge_lambda, effective_rank
        )

    return variants, common, spectrum
