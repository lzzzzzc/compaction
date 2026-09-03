"""Value-only solver audit for independently regenerated content/position runs.

No model loading, tensor serialization, or Q-test access during fitting. Beta
is the existing compact_design log bias; its solver is never switched to SVD.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch

from compaction.analysis.query_content_position_control import (
    ControlConfig, StrictControlOMP, finite, metadata_hash, tensor_hash,
)
from compaction.analysis.query_source_control import (
    compact_design, frobenius_components, parameter_digest, teacher_output,
)

GELS = "gels_fp32"
SVD64 = "svd_fp64_eps64"
SVD32 = "svd_fp64_eps32"
METHODS = (GELS, SVD64, SVD32)
UNIT_KEYS = ("article_index", "layer_id", "kv_head_id", "group", "seed", "budget", "query_count")
DEFAULT_UNITS = ((0, 23, 2, "RF"), (0, 23, 2, "RP"), (2, 23, 2, "PF"),
                 (0, 23, 2, "PP"), (2, 23, 2, "PP"), (2, 23, 2, "RF"))
INPUT_FIELDS = (
    "article_id", "protocol_hash", "model_config_hash", "selection_pp_hash", "selection_rf_hash",
    "selected_pairs_hash", "fit_token_rows_hash", "selection_token_rows_hash",
    "prefill_positions_hash", "repeat_positions_hash", "prefill_phases_hash", "repeat_phases_hash",
    "support_hash", "keys_hash", "full_k_hash", "full_v_hash", "q_fit_hash", "beta_hash",
    "fit_routing_hash", "fit_teacher_hash", "question_ids_hash", "question_prompt_hash",
    "question_q_hash", "question_routing_hash", "question_teacher_hash", "num_questions", "num_test_queries",
)


@dataclass
class AuditState:
    keys: torch.Tensor
    beta: torch.Tensor
    values: dict[str, torch.Tensor]
    records: dict[str, dict]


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
def solve_values(design, target, solver):
    """No fallback; the SVD branch never calls lstsq or modifies routing."""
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
            keep = masks[label]
            if bool(keep.any()):
                values = vh[keep].T @ ((u[:, keep].T @ y64) / s[keep, None])
            else:
                values = torch.zeros((a64.shape[1], y64.shape[1]), dtype=torch.float64)
            solutions[method] = finite(values, f"{method} Value solution")
    return solutions, summary, spectrum


@torch.no_grad()
def fit_unit(*, full_k, full_v, q_fit, indices, config: ControlConfig,
             solver: str, metadata: Mapping):
    """Independently fit beta once, then solve Value for this run's method(s)."""
    methods_for(solver)
    if q_fit.ndim != 2 or len(q_fit) != config.fit_queries or len(indices) != config.budget:
        raise ValueError("fitting row/support count mismatch")
    k, v, q = [finite(t.float(), name) for t, name in
               ((full_k, "full K"), (full_v, "full V"), (q_fit, "fit Q"))]
    keys, beta = StrictControlOMP().fit_beta_for_indices(k, q, indices)
    target = teacher_output(q, k, v)
    design = compact_design(q, keys, beta)
    values, diagnostics, spectrum = solve_values(design, target, solver)
    common = {**metadata, **diagnostics, "value_solver": solver,
              "num_fit_queries": len(q), "support_hash": metadata_hash(indices),
              "keys_hash": tensor_hash(keys), "full_k_hash": tensor_hash(k), "full_v_hash": tensor_hash(v),
              "q_fit_hash": tensor_hash(q), "beta_hash": tensor_hash(beta),
              "fit_routing_hash": tensor_hash(design), "fit_teacher_hash": tensor_hash(target),
              "qtest_used_for_fitting": False, "solver_fallback_used": False,
              "evaluation_dtype": "float64", "evaluation_device": "cpu"}
    records = {}
    for method, value in values.items():
        sse, energy = residual_components64(design, value, target)
        norm2 = float(finite(value.to(device="cpu", dtype=torch.float64).square().sum(), "Value norm squared"))
        record = {**common, "method": method, "status": "fit_only",
                  "parameter_hash": parameter_digest(keys, beta, value),
                  "value_dtype": str(value.dtype), "value_device": str(value.device),
                  "fit_sse": sse, "fit_target_energy": energy,
                  "L_fit": sse / (energy + config.epsilon), "value_norm_fro": math.sqrt(norm2),
                  "value_amplification_ratio": norm2 / (energy + config.epsilon),
                  "R_amp": norm2 / (energy + config.epsilon) if method != GELS else None}
        if method == GELS:
            legacy_sse, legacy_energy = frobenius_components(design @ value, target)
            record.update(fit_sse_legacy_fp32=legacy_sse, fit_energy_legacy_fp32=legacy_energy,
                          L_fit_legacy_fp32=legacy_sse / (legacy_energy + config.epsilon))
        else:
            label = "eps64" if method == SVD64 else "eps32"
            record.update(svd_threshold=label, r_tau=diagnostics[f"rank_{label}"],
                          kappa_eff=diagnostics[f"kappa_eff_{label}"], tau=diagnostics[f"tau_{label}"])
        records[method] = record
    spectrum = [{**metadata, "value_solver": solver, "fit_routing_hash": common["fit_routing_hash"],
                 **row} for row in spectrum]
    return AuditState(keys, beta, values, records), spectrum


@torch.no_grad()
def evaluate_question(*, state: AuditState, q_test, target, metadata, epsilon=1e-12):
    """The caller computes the context teacher once per question/layer/head."""
    for method, value in state.values.items():
        if parameter_digest(state.keys, state.beta, value) != state.records[method]["parameter_hash"]:
            raise RuntimeError("fitted parameters changed before QuestionQ evaluation")
    design = compact_design(q_test, state.keys, state.beta)
    common = {**metadata, "num_test_queries": len(q_test), "qtest_used_for_fitting": False,
              "question_q_hash": tensor_hash(q_test), "question_routing_hash": tensor_hash(design),
              "question_teacher_hash": tensor_hash(target)}
    rows = []
    for method, value in state.values.items():
        sse, energy = residual_components64(design, value, target)
        before = state.records[method]["parameter_hash"]
        row = {**common, "method": method, "question_sse": sse, "question_target_energy": energy,
               "L_Question": sse / (energy + epsilon), "parameter_hash_before_test": before}
        if method == GELS:
            sse32, energy32 = frobenius_components(design @ value, target)
            row.update(question_sse_legacy_fp32=sse32, question_energy_legacy_fp32=energy32,
                       L_Question_legacy_fp32=sse32 / (energy32 + epsilon))
        after = parameter_digest(state.keys, state.beta, value)
        if before != after:
            raise RuntimeError("QuestionQ evaluation mutated fitted parameters")
        rows.append({**row, "parameter_hash_after_test": after})
    return rows


def aggregate_questions(fit_record, rows, expected_questions, epsilon=1e-12):
    """One method/unit; incomplete question sets never become successful records."""
    if any(unit_key(r) != unit_key(fit_record) or r["method"] != fit_record["method"] for r in rows):
        raise ValueError("mixed unit/method in question aggregation")
    ids = [r["question_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question evaluation")
    if expected_questions <= 0 or len(rows) != expected_questions:
        return {**fit_record, "status": "incomplete", "num_questions": len(rows),
                "expected_questions": expected_questions}
    if any(r["parameter_hash_before_test"] != fit_record["parameter_hash"] or
           r["parameter_hash_after_test"] != fit_record["parameter_hash"] for r in rows):
        raise ValueError("parameters changed during question evaluation")
    sse = math.fsum(r["question_sse"] for r in rows)
    energy = math.fsum(r["question_target_energy"] for r in rows)
    result = {**fit_record, "status": "success", "num_questions": len(rows),
              "expected_questions": expected_questions, "num_test_queries": sum(r["num_test_queries"] for r in rows),
              "question_sse": sse, "question_target_energy": energy,
              "L_Question": sse / (energy + epsilon), "parameters_unchanged": True,
              "question_ids_hash": metadata_hash(sorted(ids))}
    for name in ("question_prompt_hash", "question_q_hash", "question_routing_hash", "question_teacher_hash"):
        result[name] = metadata_hash(sorted((r["question_id"], r[name]) for r in rows))
    if fit_record["method"] == GELS:
        sse32 = math.fsum(r["question_sse_legacy_fp32"] for r in rows)
        energy32 = math.fsum(r["question_energy_legacy_fp32"] for r in rows)
        result.update(question_sse_legacy_fp32=sse32, question_energy_legacy_fp32=energy32,
                      L_Question_legacy_fp32=sse32 / (energy32 + epsilon))
    return result


def unit_key(row):
    # Normalize CSV strings and live records identically.
    return tuple(str(row[k]) if k == "group" else int(row[k]) for k in UNIT_KEYS)


def _ratio(numerator, denominator):
    return float(numerator) / float(denominator) if float(denominator) else None


def compare_runs(gels_rows, svd_rows, expected_keys=()):
    """Scalar-only merge; hash mismatch is reported, never silently filtered out."""
    indexed = {}
    for run, rows, allowed in (("gels", gels_rows, (GELS,)), ("svd", svd_rows, (SVD64, SVD32))):
        for row in rows:
            method = row["method"]
            key = unit_key(row)
            if method not in allowed or (key, method) in indexed:
                raise ValueError(f"unexpected/duplicate method in {run} run: {method}, {key}")
            indexed[key, method] = row
    keys = sorted(set(expected_keys) | {k for k, _ in indexed})
    checks, summaries = [], []
    for key in keys:
        meta = dict(zip(UNIT_KEYS, key))
        arms = {m: indexed.get((key, m)) for m in METHODS}
        if any(row is None or row.get("status") != "success" for row in arms.values()):
            missing = ",".join(m for m, row in arms.items() if row is None or row.get("status") != "success")
            summaries.append({**meta, "status": "incomplete", "missing_methods": missing})
            continue
        base = arms[GELS]
        for method in (SVD64, SVD32):
            other = arms[method]
            mismatches = []
            for field in INPUT_FIELDS:
                left, right = base.get(field), other.get(field)
                match = left is not None and right is not None and str(left) != "" and str(left) == str(right)
                checks.append({**meta, "method": method, "field": field,
                               "gels_value": left, "svd_value": right, "match": match})
                if not match:
                    mismatches.append(field)
            summary = {**meta, "method": method, "status": "success", "inputs_match": not mismatches,
                       "mismatched_fields": ",".join(mismatches),
                       "attribution_scope": "value_solver_comparison" if not mismatches else "upstream_inputs_differ",
                       "support_match": bool(base.get("support_hash")) and base.get("support_hash") == other.get("support_hash"),
                       "L_fit_gels": float(base["L_fit"]), "L_fit_svd": float(other["L_fit"]),
                       "L_Question_gels": float(base["L_Question"]), "L_Question_svd": float(other["L_Question"]),
                       "fit_loss_delta": float(other["L_fit"]) - float(base["L_fit"]),
                       "question_loss_delta": float(other["L_Question"]) - float(base["L_Question"]),
                       "question_loss_ratio_svd_over_gels": _ratio(other["L_Question"], base["L_Question"]),
                       "value_norm_ratio_svd_over_gels": _ratio(other["value_norm_fro"], base["value_norm_fro"]),
                       "amplification_ratio_svd_over_gels": _ratio(other["value_amplification_ratio"], base["value_amplification_ratio"]),
                       "L_Question_gels_legacy_fp32": float(base["L_Question_legacy_fp32"]),
                       "evaluation_precision_ratio_fp64_over_fp32": _ratio(base["L_Question"], base["L_Question_legacy_fp32"]),
                       "r_tau": int(other["r_tau"]), "kappa_eff": other.get("kappa_eff"),
                       "R_amp_svd": float(other["R_amp"])}
            for field in ("historical_L_Question", "historical_L_fit", "historical_support_match",
                          "historical_parameter_match", "historical_loss_reproduced"):
                if field in base:
                    summary[field] = base[field]
            summaries.append(summary)
    return checks, summaries
