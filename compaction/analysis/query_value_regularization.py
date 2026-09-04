"""Fixed-Support/beta Value regularization robustness experiment.

Model/query capture and OMP selection happen outside the FP64 Value problem.
Every persisted result is scalar metadata; solution tensors remain transient.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.value_lsq_solvers import finite, solve_regularization_grid


EXPERIMENT_VERSION = 1
SOURCES = ("prefill", "repeat", "questionq")
DEFAULT_RELATIVE_SCALES = (1e-8, 1e-6, 1e-4, 1e-2)
UNIT_FIELDS = (
    "article_index",
    "article_id",
    "layer_id",
    "kv_head_id",
    "seed",
    "source",
    "budget",
    "query_count",
)
INPUT_HASH_FIELDS = (
    "support_hash",
    "keys_hash",
    "beta_hash",
    "proxy_q_hash",
    "proxy_design_hash",
    "proxy_teacher_hash",
    "future_q_hash",
    "future_design_hash",
    "future_teacher_hash",
)


@dataclass(frozen=True)
class SupportBeta:
    indices: tuple[int, ...]
    keys: torch.Tensor
    beta: torch.Tensor
    support_hash: str
    keys_hash: str
    beta_hash: str
    elapsed_seconds: float


def tensor_hash(value: torch.Tensor) -> str:
    tensor = value.detach().contiguous().cpu()
    return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()


def metadata_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parameter_hash(keys: torch.Tensor, beta: torch.Tensor, values: torch.Tensor) -> str:
    return metadata_hash([tensor_hash(keys), tensor_hash(beta), tensor_hash(values)])


def _rank2(value: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 Tensor")
    return finite(value, name)


@torch.no_grad()
def fit_support_beta(
    *,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    q_fit: torch.Tensor,
    budget: int,
    attention_bias: Optional[torch.Tensor] = None,
) -> SupportBeta:
    """Run the existing staged AM-OMP in FP32 and discard its direct Value."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    k = _rank2(full_k, "full K").float().contiguous()
    v = _rank2(full_v, "full V").float().contiguous()
    q = _rank2(q_fit, "fit Q").float().contiguous()
    if k.shape != v.shape or q.shape[1] != k.shape[1]:
        raise ValueError("incompatible K/V/Q shapes")
    if budget > min(k.shape[0], q.shape[0]):
        raise ValueError("budget exceeds Key or query count")
    bias = attention_bias.float() if attention_bias is not None else None
    omp = OMPCompaction(
        nnls_iters=0,
        nnls_lower_bound=1e-12,
        nnls_upper_bound=math.exp(7),
        c2_method="direct",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=-7,
        progressive_schedule=None,
    )
    started = time.perf_counter()
    keys, beta, _, indices = omp.compute_compacted_cache(
        k, v, q, budget, attention_bias=bias
    )
    elapsed = time.perf_counter() - started
    if len(indices) != budget or len(set(map(int, indices))) != budget:
        raise RuntimeError("OMP did not return the requested unique Support")
    keys = finite(keys.float().contiguous(), "selected Keys")
    beta = finite(beta.float().contiguous(), "fitted beta")
    if beta.ndim != 1 or len(beta) != budget:
        raise RuntimeError("OMP returned an invalid beta")
    selected = tuple(map(int, indices))
    return SupportBeta(
        indices=selected,
        keys=keys,
        beta=beta,
        support_hash=metadata_hash(selected),
        keys_hash=tensor_hash(keys),
        beta_hash=tensor_hash(beta),
        elapsed_seconds=elapsed,
    )


def compact_design64(queries, keys, beta):
    q = _rank2(queries, "queries").detach().to(device="cpu", dtype=torch.float64)
    k = _rank2(keys, "compact Keys").detach().to(device="cpu", dtype=torch.float64)
    b = finite(beta.detach().to(device="cpu", dtype=torch.float64), "beta")
    if b.ndim != 1 or len(b) != len(k) or q.shape[1] != k.shape[1]:
        raise ValueError("invalid compact routing shapes")
    logits = q @ k.T / math.sqrt(k.shape[1]) + b
    return finite(torch.softmax(logits, dim=-1, dtype=torch.float64), "FP64 routing")


def _bias_chunk(attention_bias, start, end, total_rows, width):
    if attention_bias is None:
        return None
    bias = finite(
        attention_bias.detach().to(device="cpu", dtype=torch.float64),
        "attention bias",
    )
    if bias.ndim >= 2 and bias.shape[-2] == total_rows:
        bias = bias[..., start:end, :]
    return torch.broadcast_to(bias, (end - start, width))


@torch.no_grad()
def teacher_output64(
    queries,
    full_k,
    full_v,
    attention_bias=None,
    *,
    chunk_size=256,
):
    """Rebuild the FullKV teacher on CPU in FP64 with bounded score memory."""
    if chunk_size <= 0:
        raise ValueError("teacher chunk size must be positive")
    q = _rank2(queries, "queries").detach().to(device="cpu", dtype=torch.float64)
    k = _rank2(full_k, "full K").detach().to(device="cpu", dtype=torch.float64)
    v = _rank2(full_v, "full V").detach().to(device="cpu", dtype=torch.float64)
    if k.shape != v.shape or q.shape[1] != k.shape[1]:
        raise ValueError("incompatible FP64 teacher shapes")
    outputs = []
    scale = math.sqrt(k.shape[1])
    for start in range(0, len(q), chunk_size):
        end = min(start + chunk_size, len(q))
        logits = q[start:end] @ k.T / scale
        bias = _bias_chunk(attention_bias, start, end, len(q), len(k))
        if bias is not None:
            logits = logits + bias
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float64)
        outputs.append(finite(probabilities @ v, "FP64 teacher chunk"))
    return finite(torch.cat(outputs, dim=0), "FP64 teacher")


@torch.no_grad()
def fit_value_grid(
    *,
    support: SupportBeta,
    q_fit: torch.Tensor,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    relative_scales: Sequence[float],
    metadata: Mapping,
    attention_bias=None,
    proxy_target=None,
    teacher_chunk_size=256,
    epsilon=1e-12,
):
    """Build one FP64 proxy problem and solve all nine Value variants."""
    q64 = _rank2(q_fit, "fit Q").detach().to(device="cpu", dtype=torch.float64)
    design = compact_design64(q64, support.keys, support.beta)
    target = (
        teacher_output64(
            q64,
            full_k,
            full_v,
            attention_bias,
            chunk_size=teacher_chunk_size,
        )
        if proxy_target is None
        else _rank2(proxy_target, "proxy teacher").detach().to(
            device="cpu", dtype=torch.float64
        )
    )
    if target.shape[0] != design.shape[0]:
        raise ValueError("proxy teacher row count does not match proxy routing")
    variants, spectral, spectrum = solve_regularization_grid(
        design, target, relative_scales, epsilon=epsilon
    )
    common = {
        **dict(metadata),
        **spectral,
        "status": "fit_only",
        "support_hash": support.support_hash,
        "keys_hash": support.keys_hash,
        "beta_hash": support.beta_hash,
        "support_beta_elapsed_seconds": support.elapsed_seconds,
        "proxy_q_hash": tensor_hash(q64),
        "proxy_design_hash": tensor_hash(design),
        "proxy_teacher_hash": tensor_hash(target),
        "value_dtype": "torch.float64",
        "value_device": "cpu",
        "routing_dtype": "torch.float64",
        "teacher_dtype": "torch.float64",
        "solver_fallback_used": False,
        "q_future_used_for_value_fitting": dict(metadata).get("source") == "questionq",
        "oracle_control": dict(metadata).get("source") == "questionq",
    }
    states = []
    for variant in variants:
        value = variant.pop("value")
        record = {**common, **variant}
        record["parameter_hash"] = parameter_hash(support.keys, support.beta, value)
        states.append({"value": value, "record": record})
    spectrum_rows = [
        {
            **dict(metadata),
            "proxy_design_hash": common["proxy_design_hash"],
            **row,
        }
        for row in spectrum
    ]
    return states, spectrum_rows


@torch.no_grad()
def evaluate_future(
    *,
    states,
    support: SupportBeta,
    q_future,
    future_target,
    epsilon=1e-12,
):
    """Evaluate transient Value tensors on one frozen QuestionQ problem."""
    q64 = _rank2(q_future, "future Q").detach().to(device="cpu", dtype=torch.float64)
    target = _rank2(future_target, "future teacher").detach().to(
        device="cpu", dtype=torch.float64
    )
    design = compact_design64(q64, support.keys, support.beta)
    q_hash = tensor_hash(q64)
    design_hash = tensor_hash(design)
    target_hash = tensor_hash(target)
    completed = []
    for state in states:
        value, record = state["value"], dict(state["record"])
        before = parameter_hash(support.keys, support.beta, value)
        if before != record["parameter_hash"]:
            raise RuntimeError("fitted Value or frozen Support/beta changed before future evaluation")
        residual = finite(design @ value - target, "future residual")
        sse = float(residual.square().sum().item())
        energy = float(target.square().sum().item())
        after = parameter_hash(support.keys, support.beta, value)
        if after != before:
            raise RuntimeError("future evaluation mutated fitted parameters")
        record.update(
            status="success",
            future_q_hash=q_hash,
            future_design_hash=design_hash,
            future_teacher_hash=target_hash,
            future_residual_norm_fro=float(torch.linalg.vector_norm(residual).item()),
            future_sse=sse,
            future_target_energy=energy,
            L_future=sse / (energy + epsilon),
            parameter_hash_before_future=before,
            parameter_hash_after_future=after,
            future_refit=False,
        )
        record["qq_same_fit_future"] = (
            record.get("source") != "questionq"
            or (
                record["proxy_q_hash"] == record["future_q_hash"]
                and record["proxy_design_hash"] == record["future_design_hash"]
                and record["proxy_teacher_hash"] == record["future_teacher_hash"]
                and abs(float(record["L_proxy"]) - float(record["L_future"]))
                <= 1e-12 * max(1.0, abs(float(record["L_proxy"])))
            )
        )
        completed.append(record)
    return completed


def _unit_key(row):
    return tuple(row[field] for field in UNIT_FIELDS)


def _rho_key(row):
    value = row.get("relative_scale")
    if value in (None, "", "None"):
        return None
    return float(value)


def _ratio(numerator, denominator):
    numerator, denominator = float(numerator), float(denominator)
    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else None
    return numerator / denominator


def build_paired_tradeoffs(
    records,
    *,
    proxy_ratio_limit=1.01,
    future_gain_min=0.05,
    closure_tolerance=1e-8,
    optimum_tolerance=1e-8,
):
    """Pair every regularized solution with the exact-input full-LS baseline."""
    by_unit = defaultdict(list)
    for row in records:
        if row.get("status") == "success":
            by_unit[_unit_key(row)].append(row)
    pairs = []
    for key, unit_rows in sorted(by_unit.items()):
        baselines = [row for row in unit_rows if row["solver_family"] == "full_ls"]
        if len(baselines) != 1:
            continue
        baseline = baselines[0]
        for regularized in unit_rows:
            if regularized["solver_family"] == "full_ls":
                continue
            matches = all(
                str(baseline.get(field)) == str(regularized.get(field))
                and baseline.get(field) not in (None, "")
                for field in INPUT_HASH_FIELDS
            )
            proxy_ratio = _ratio(regularized["L_proxy"], baseline["L_proxy"])
            future_ratio = _ratio(regularized["L_future"], baseline["L_future"])
            proxy_safe = proxy_ratio is not None and proxy_ratio <= proxy_ratio_limit
            future_gain = None if future_ratio is None else 1.0 - future_ratio
            future_improved = future_gain is not None and future_gain >= future_gain_min
            base_loss, reg_loss = float(baseline["L_proxy"]), float(regularized["L_proxy"])
            allowance = max(1e-15, optimum_tolerance * max(abs(base_loss), abs(reg_loss)))
            full_ls_optimum_violation = reg_loss + allowance < base_loss
            closure_valid = (
                float(baseline["solver_closure_rel"]) <= closure_tolerance
                and float(regularized["solver_closure_rel"]) <= closure_tolerance
            )
            qq_valid = bool(baseline.get("qq_same_fit_future", True)) and bool(
                regularized.get("qq_same_fit_future", True)
            )
            numerical_valid = matches and closure_valid and qq_valid and not full_ls_optimum_violation
            pairs.append(
                {
                    **dict(zip(UNIT_FIELDS, key)),
                    "solver_family": regularized["solver_family"],
                    "relative_scale": _rho_key(regularized),
                    "method": regularized["method"],
                    "inputs_match": matches,
                    "L_proxy_ls": base_loss,
                    "L_proxy_reg": reg_loss,
                    "L_future_ls": float(baseline["L_future"]),
                    "L_future_reg": float(regularized["L_future"]),
                    "proxy_ratio": proxy_ratio,
                    "proxy_relative_change": None if proxy_ratio is None else proxy_ratio - 1.0,
                    "future_ratio": future_ratio,
                    "future_gain": future_gain,
                    "proxy_safe": proxy_safe,
                    "future_improved": future_improved,
                    "unit_pass": proxy_safe and future_improved,
                    "baseline_closure_rel": float(baseline["solver_closure_rel"]),
                    "regularized_closure_rel": float(regularized["solver_closure_rel"]),
                    "closure_valid": closure_valid,
                    "qq_same_fit_future": qq_valid,
                    "full_ls_optimum_violation": full_ls_optimum_violation,
                    "numerically_valid": numerical_valid,
                }
            )
    return pairs


def build_outlier_flags(records, *, threshold=3.5):
    """Flag log-scale modified-z outliers without removing any record."""
    metrics = (
        "L_proxy",
        "L_future",
        "value_norm_fro",
        "value_norm_inf",
        "kappa_fp64_retained",
        "solver_closure_rel",
    )
    strata = defaultdict(list)
    for row in records:
        if row.get("status") == "success":
            strata[
                (
                    int(row["layer_id"]),
                    row["source"],
                    row["solver_family"],
                    _rho_key(row),
                )
            ].append(row)
    flags = []
    for stratum, rows in sorted(strata.items(), key=str):
        for metric in metrics:
            available = []
            for row in rows:
                value = row.get(metric)
                if value is not None and math.isfinite(float(value)) and float(value) > 0:
                    available.append((row, math.log10(float(value))))
            if len(available) < 3:
                continue
            center = statistics.median(value for _, value in available)
            mad = statistics.median(abs(value - center) for _, value in available)
            for row, transformed in available:
                zero_mad = mad == 0
                score = (
                    math.copysign(threshold + 1.0, transformed - center)
                    if zero_mad and transformed != center
                    else (0.0 if zero_mad else 0.6745 * (transformed - center) / mad)
                )
                if abs(score) > threshold:
                    flags.append(
                        {
                            **{field: row[field] for field in UNIT_FIELDS},
                            "solver_family": row["solver_family"],
                            "relative_scale": _rho_key(row),
                            "method": row["method"],
                            "metric": metric,
                            "value": float(row[metric]),
                            "log10_value": transformed,
                            "stratum_median_log10": center,
                            "stratum_mad_log10": mad,
                            "modified_z": score,
                            "zero_mad_fallback": zero_mad,
                            "threshold": threshold,
                            "excluded_from_summary": False,
                        }
                    )
    return flags


def build_interaction_summary(
    pairs,
    records,
    failures,
    *,
    expected_records,
    expected_pairs,
    expected_heads=8,
    expected_cells=6,
    expected_regularization_configs=8,
    proxy_ratio_limit=1.01,
    future_gain_min=0.05,
    required_passing_cells=4,
):
    """Aggregate heads first and issue the pre-registered interaction verdict."""
    cell_groups = defaultdict(list)
    for row in pairs:
        cell_groups[
            (
                row["solver_family"],
                float(row["relative_scale"]),
                row["source"],
                int(row["article_index"]),
                row["article_id"],
                int(row["layer_id"]),
            )
        ].append(row)
    cell_rows = []
    for key, heads in sorted(cell_groups.items()):
        proxy_values = [row["proxy_ratio"] for row in heads if row["proxy_ratio"] is not None]
        gain_values = [row["future_gain"] for row in heads if row["future_gain"] is not None]
        proxy_median = statistics.median(proxy_values) if proxy_values else None
        gain_median = statistics.median(gain_values) if gain_values else None
        numerical_valid = len(heads) == expected_heads and all(
            row["numerically_valid"] for row in heads
        )
        cell_rows.append(
            {
                "row_type": "article_layer_cell",
                "solver_family": key[0],
                "relative_scale": key[1],
                "source": key[2],
                "article_index": key[3],
                "article_id": key[4],
                "layer_id": key[5],
                "num_heads": len(heads),
                "median_proxy_ratio": proxy_median,
                "median_future_gain": gain_median,
                "proxy_safe": proxy_median is not None and proxy_median <= proxy_ratio_limit,
                "future_improved": gain_median is not None and gain_median >= future_gain_min,
                "cell_pass": (
                    proxy_median is not None
                    and proxy_median <= proxy_ratio_limit
                    and gain_median is not None
                    and gain_median >= future_gain_min
                ),
                "numerically_valid": numerical_valid,
            }
        )

    source_groups = defaultdict(list)
    for row in cell_rows:
        source_groups[(row["solver_family"], row["relative_scale"], row["source"])].append(row)
    source_rows = []
    for key, cells in sorted(source_groups.items()):
        gains = [row["median_future_gain"] for row in cells if row["median_future_gain"] is not None]
        proxies = [row["median_proxy_ratio"] for row in cells if row["median_proxy_ratio"] is not None]
        source_rows.append(
            {
                "row_type": "source_config",
                "solver_family": key[0],
                "relative_scale": key[1],
                "source": key[2],
                "num_cells": len(cells),
                "passing_cells": sum(bool(row["cell_pass"]) for row in cells),
                "median_proxy_ratio": statistics.median(proxies) if proxies else None,
                "median_future_gain": statistics.median(gains) if gains else None,
                "all_cells_numerically_valid": all(row["numerically_valid"] for row in cells),
            }
        )

    by_config = defaultdict(dict)
    for row in source_rows:
        by_config[(row["solver_family"], row["relative_scale"])][row["source"]] = row
    config_rows = []
    for key, sources in sorted(by_config.items()):
        complete_sources = set(sources) == set(SOURCES)
        pf, rp, qq = (sources.get(name) for name in SOURCES)
        pf_pass = bool(
            pf and pf["num_cells"] == expected_cells and pf["passing_cells"] >= required_passing_cells
        )
        rp_pass = bool(
            rp and rp["num_cells"] == expected_cells and rp["passing_cells"] >= required_passing_cells
        )
        qq_not_pass = bool(
            qq and qq["num_cells"] == expected_cells and qq["passing_cells"] < required_passing_cells
        )
        gains_available = bool(
            pf
            and rp
            and qq
            and all(row["median_future_gain"] is not None for row in (pf, rp, qq))
        )
        qq_gain_weaker = bool(
            gains_available
            and qq["median_future_gain"]
            < 0.5 * min(pf["median_future_gain"], rp["median_future_gain"])
        )
        numerical_valid = complete_sources and all(
            row["all_cells_numerically_valid"] for row in sources.values()
        )
        config_rows.append(
            {
                "row_type": "interaction_config",
                "solver_family": key[0],
                "relative_scale": key[1],
                "complete_sources": complete_sources,
                "pf_passing_cells": pf["passing_cells"] if pf else None,
                "rp_passing_cells": rp["passing_cells"] if rp else None,
                "qq_passing_cells": qq["passing_cells"] if qq else None,
                "pf_median_future_gain": pf["median_future_gain"] if pf else None,
                "rp_median_future_gain": rp["median_future_gain"] if rp else None,
                "qq_median_future_gain": qq["median_future_gain"] if qq else None,
                "pf_pass": pf_pass,
                "rp_pass": rp_pass,
                "qq_not_pass": qq_not_pass,
                "qq_gain_weaker_than_half": qq_gain_weaker,
                "numerically_valid": numerical_valid,
                "interaction_pass": (
                    pf_pass and rp_pass and qq_not_pass and qq_gain_weaker and numerical_valid
                ),
            }
        )

    successful_records = [row for row in records if row.get("status") == "success"]
    incomplete = (
        bool(failures)
        or len(successful_records) != expected_records
        or len(pairs) != expected_pairs
        or len(config_rows) != expected_regularization_configs
        or any(not row["complete_sources"] for row in config_rows)
    )
    numerically_invalid = any(not row["numerically_valid"] for row in pairs)
    if incomplete:
        verdict = "incomplete"
    elif numerically_invalid:
        verdict = "numerically_invalid"
    elif any(row["interaction_pass"] for row in config_rows):
        verdict = "hypothesis_supported_in_screen"
    else:
        verdict = "hypothesis_not_supported_reassess_q_conditioning"
    verdict_row = {
        "row_type": "verdict",
        "verdict": verdict,
        "expected_solver_records": expected_records,
        "successful_solver_records": len(successful_records),
        "expected_paired_tradeoffs": expected_pairs,
        "actual_paired_tradeoffs": len(pairs),
        "failure_count": len(failures),
        "numerically_invalid_pair_count": sum(
            not row["numerically_valid"] for row in pairs
        ),
        "passing_interaction_configs": sum(row["interaction_pass"] for row in config_rows),
    }
    return [*cell_rows, *source_rows, *config_rows, verdict_row], verdict
