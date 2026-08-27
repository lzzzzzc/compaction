#!/usr/bin/env python
"""Aggregate the minimal AM-OMP Value-conditioning mechanism audit.

The formal decision uses only the FP64 stored-design SVD arm.  The FP32 gels
arm is a production control: it is reported, but it cannot alter the formal
mechanism class.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


FP64_SOLVER = "fp64_numerical_rank_svd"
FP32_SOLVER = "fp32_gels_no_fallback"
METRICS = ("g_v", "g_fit", "g_test")


def _optional_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: object) -> int:
    return int(float(value))


def _truth(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_csv(path: Path, *, required: bool = True) -> List[Dict[str, object]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"missing required input: {path}")
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load_json(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(str(key))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    usable = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not usable:
        return None
    middle = len(usable) // 2
    return usable[middle] if len(usable) % 2 else 0.5 * (usable[middle - 1] + usable[middle])


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    usable = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not usable:
        return None
    if len(usable) == 1:
        return usable[0]
    location = (len(usable) - 1) * float(probability)
    lower = int(math.floor(location))
    upper = int(math.ceil(location))
    if lower == upper:
        return usable[lower]
    weight = location - lower
    return usable[lower] * (1.0 - weight) + usable[upper] * weight


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = 0.5 * (cursor + end - 1) + 1.0
        for position in order[cursor:end]:
            ranks[position] = rank
        cursor = end
    return ranks


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 3:
        return None
    ranked_left = _average_ranks(left)
    ranked_right = _average_ranks(right)
    mean_left = math.fsum(ranked_left) / len(ranked_left)
    mean_right = math.fsum(ranked_right) / len(ranked_right)
    numerator = math.fsum(
        (first - mean_left) * (second - mean_right)
        for first, second in zip(ranked_left, ranked_right)
    )
    denominator_left = math.sqrt(math.fsum((value - mean_left) ** 2 for value in ranked_left))
    denominator_right = math.sqrt(math.fsum((value - mean_right) ** 2 for value in ranked_right))
    if denominator_left == 0.0 or denominator_right == 0.0:
        return None
    return numerator / (denominator_left * denominator_right)


def _cell_key(row: Mapping[str, object]) -> Tuple[int, int, int, int, int, str, float]:
    return (
        _integer(row["dataset_index"]),
        _integer(row.get("fit_seed", 0)),
        _integer(row["layer_id"]),
        _integer(row["kv_head_id"]),
        _integer(row["budget"]),
        str(row.get("selection_role", "")),
        float(row["eta_requested"]),
    )


def _condition_key(row: Mapping[str, object]) -> Tuple[int, int, int, int, int, str]:
    return (
        _integer(row["dataset_index"]),
        _integer(row.get("fit_seed", 0)),
        _integer(row["layer_id"]),
        _integer(row["kv_head_id"]),
        _integer(row["budget"]),
        str(row.get("selection_role", "")),
    )


def _stratum_key(cell: Mapping[str, object]) -> Tuple[int, int, int, int, int]:
    return (
        int(cell["dataset_index"]),
        int(cell["fit_seed"]),
        int(cell["layer_id"]),
        int(cell["kv_head_id"]),
        int(cell["budget"]),
    )


def _expected_pair_strata(manifest: Sequence[Mapping[str, object]]) -> List[Tuple[int, int, int, int]]:
    grouped: Dict[Tuple[int, int, int], set] = defaultdict(set)
    for row in manifest:
        if not _truth(row.get("execution_selected", False)):
            continue
        if str(row.get("selection_status", "")) != "selected":
            continue
        role = str(row.get("selection_role", ""))
        if role not in {"low_condition", "high_condition"}:
            continue
        grouped[
            (_integer(row["budget"]), _integer(row["layer_id"]), _integer(row["kv_head_id"]))
        ].add(role)
    return [
        (budget, layer_id, head)
        for (budget, layer_id, head), roles in sorted(grouped.items())
        if roles == {"low_condition", "high_condition"}
    ]


def _condition_records(
    records: Sequence[Mapping[str, object]], solver: str
) -> Tuple[Dict[Tuple[int, int, int, int, int, str], Dict[str, object]], List[str]]:
    output: Dict[Tuple[int, int, int, int, int, str], Dict[str, object]] = {}
    problems: List[str] = []
    for raw in records:
        if str(raw.get("solver", "")) != solver:
            continue
        if str(raw.get("record_type", "")) != "baseline":
            continue
        role = str(raw.get("selection_role", ""))
        if role not in {"low_condition", "high_condition"}:
            continue
        try:
            key = _condition_key(raw)
        except (TypeError, ValueError):
            problems.append("malformed_conditioning_record")
            continue
        if str(raw.get("solver_status", "")) != "resolved":
            problems.append(f"{solver}_baseline_failed:{key}")
            continue
        condition = _optional_float(raw.get("stored_design_fp64_condition_number"))
        if condition is None or condition <= 0:
            problems.append(f"{solver}_condition_unavailable:{key}")
            continue
        if key in output:
            problems.append(f"duplicate_conditioning_baseline:{key}")
            continue
        output[key] = {
            "stored_design_fp64_condition_number": condition,
            "stored_design_fp64_numerical_rank": _optional_float(
                raw.get("stored_design_fp64_numerical_rank")
            ),
            "stored_design_fp64_rank_deficit": _optional_float(
                raw.get("stored_design_fp64_rank_deficit")
            ),
            "qtest_construction_status": str(raw.get("qtest_construction_status", "")),
            "source_condition_number": _optional_float(raw.get("source_condition_number")),
        }
    return output, problems


def _cell_medians(
    records: Sequence[Mapping[str, object]],
    *,
    solver: str,
    expected_noise_count: int,
    conditions: Mapping[Tuple[int, int, int, int, int, str], Mapping[str, object]],
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Median noise seeds per cell, retaining incomplete status explicitly."""

    grouped: Dict[Tuple[int, int, int, int, int, str, float], List[Mapping[str, object]]] = defaultdict(list)
    for row in records:
        if str(row.get("solver", "")) != solver:
            continue
        if str(row.get("record_type", "")) != "target_perturbation":
            continue
        role = str(row.get("selection_role", ""))
        if role not in {"low_condition", "high_condition"}:
            continue
        try:
            grouped[_cell_key(row)].append(row)
        except (TypeError, ValueError):
            continue
    output: List[Dict[str, object]] = []
    problems: List[str] = []
    for key, rows in sorted(grouped.items()):
        dataset_index, fit_seed, layer_id, head, budget, role, eta = key
        condition = conditions.get(key[:-1])
        row: Dict[str, object] = {
            "dataset_index": dataset_index,
            "fit_seed": fit_seed,
            "layer_id": layer_id,
            "kv_head_id": head,
            "budget": budget,
            "selection_role": role,
            "eta_requested": eta,
            "solver": solver,
            "noise_seed_count": len(rows),
            "expected_noise_seed_count": expected_noise_count,
            "cell_status": "resolved",
        }
        if condition is None:
            row["cell_status"] = "missing_conditioning_baseline"
            problems.append(f"missing_conditioning_baseline:{key}")
        else:
            row.update(condition)
            if str(condition.get("qtest_construction_status", "")) != "resolved":
                row["cell_status"] = "qtest_construction_failed"
                problems.append(f"qtest_construction_failed:{key}")
        seed_ids = {str(item.get("noise_seed", "")) for item in rows}
        if len(seed_ids) != expected_noise_count:
            row["cell_status"] = "missing_or_duplicate_noise_seed"
            problems.append(f"missing_or_duplicate_noise_seed:{key}")
        for metric in METRICS:
            values = [_optional_float(item.get(metric)) for item in rows]
            metric_statuses = {
                str(item.get(f"{metric}_status", item.get("metric_status", "")))
                for item in rows
            }
            resolved_values = [value for value in values if value is not None]
            if len(resolved_values) == len(rows) and len(rows) == expected_noise_count:
                row[metric] = _median(resolved_values)
                row[f"{metric}_median_status"] = "resolved"
            else:
                row[f"{metric}_median_status"] = "incomplete"
                if solver == FP64_SOLVER:
                    problems.append(f"{metric}_incomplete:{key}:{sorted(metric_statuses)}")
                row["cell_status"] = "metric_incomplete"
        output.append(row)
    return output, problems


def _build_matched_pairs(
    cells: Sequence[Mapping[str, object]],
    *,
    expected_strata: Sequence[Tuple[int, int, int]],
    strict: bool,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Join high/low rows and compute the pre-registered normalized contrast."""

    grouped: Dict[Tuple[int, int, int, int, float], Dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in cells:
        key = (
            int(row["budget"]),
            int(row["layer_id"]),
            int(row["kv_head_id"]),
            int(row["fit_seed"]),
            float(row["eta_requested"]),
        )
        grouped[key][str(row["selection_role"])] = row
    problems: List[str] = []
    pairs: List[Dict[str, object]] = []
    expected_set = set(expected_strata)
    present_by_stratum = defaultdict(set)
    for budget, layer_id, head, fit_seed, eta in grouped:
        present_by_stratum[(budget, layer_id, head)].add((fit_seed, eta))
    if strict:
        for stratum in sorted(expected_set):
            if stratum not in present_by_stratum:
                problems.append(f"missing_selected_matched_stratum:{stratum}")
    for key, roles in sorted(grouped.items()):
        budget, layer_id, head, fit_seed, eta = key
        low = roles.get("low_condition")
        high = roles.get("high_condition")
        if low is None or high is None:
            if strict and (budget, layer_id, head) in expected_set:
                problems.append(f"missing_high_or_low_cell:{key}")
            continue
        low_condition = _optional_float(low.get("stored_design_fp64_condition_number"))
        high_condition = _optional_float(high.get("stored_design_fp64_condition_number"))
        row: Dict[str, object] = {
            "dataset_index_low": low["dataset_index"],
            "dataset_index_high": high["dataset_index"],
            "fit_seed": fit_seed,
            "budget": budget,
            "layer_id": layer_id,
            "kv_head_id": head,
            "eta_requested": eta,
            "condition_low": low_condition,
            "condition_high": high_condition,
            "pair_status": "resolved",
        }
        if low_condition is None or high_condition is None or high_condition <= low_condition:
            row["pair_status"] = "recomputed_condition_ordering_reversed_or_tied"
            if strict:
                problems.append(f"recomputed_condition_ordering_reversed_or_tied:{key}")
        for metric in METRICS:
            low_value = _optional_float(low.get(metric))
            high_value = _optional_float(high.get(metric))
            row[f"{metric}_low"] = low_value
            row[f"{metric}_high"] = high_value
            if low_value is None or high_value is None:
                row[f"d_{metric}"] = None
                row[f"d_{metric}_status"] = "undefined_missing_metric"
                row["pair_status"] = "metric_incomplete"
                if strict:
                    problems.append(f"missing_{metric}_matched_value:{key}")
            elif low_value + high_value == 0.0:
                row[f"d_{metric}"] = None
                row[f"d_{metric}_status"] = "undefined_both_zero"
                row["pair_status"] = "metric_incomplete"
                if strict:
                    problems.append(f"both_zero_{metric}_matched_value:{key}")
            else:
                row[f"d_{metric}"] = (high_value - low_value) / (high_value + low_value)
                row[f"d_{metric}_status"] = "resolved"
        pairs.append(row)
    return pairs, problems


def _bootstrap_matched(
    pairs: Sequence[Mapping[str, object]],
    metric: str,
    *,
    samples: int,
    seed: int,
) -> Dict[str, object]:
    """Cluster-bootstrap article/layer/head/budget strata, keeping both eta arms paired."""

    groups: Dict[Tuple[int, int, int, int, int], List[float]] = defaultdict(list)
    field = f"d_{metric}"
    for row in pairs:
        value = _optional_float(row.get(field))
        if value is None:
            continue
        group = (
            _integer(row["dataset_index_low"]),
            _integer(row["dataset_index_high"]),
            _integer(row["layer_id"]),
            _integer(row["kv_head_id"]),
            _integer(row["budget"]),
        )
        groups[group].append(value)
    group_values = list(groups.values())
    flattened = [value for values in group_values for value in values]
    result: Dict[str, object] = {
        "metric": metric,
        "matched_stratum_count": len(group_values),
        "pair_observation_count": len(flattened),
        "median_d_g": _median(flattened),
        "bootstrap_samples": int(samples),
        "bootstrap_ci90_low": None,
        "bootstrap_ci90_high": None,
    }
    if not group_values:
        return result
    rng = random.Random(int(seed))
    draws = []
    for _ in range(int(samples)):
        sampled = [group_values[rng.randrange(len(group_values))] for _ in group_values]
        draws.append(_median(value for group in sampled for value in group))
    result["bootstrap_ci90_low"] = _quantile(draws, 0.05)
    result["bootstrap_ci90_high"] = _quantile(draws, 0.95)
    return result


def _by_budget_eta_rows(cells: Sequence[Mapping[str, object]], solver: str) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, float, str], List[Mapping[str, object]]] = defaultdict(list)
    for row in cells:
        grouped[(int(row["budget"]), float(row["eta_requested"]), str(row["selection_role"]))].append(row)
    output = []
    for (budget, eta, role), rows in sorted(grouped.items()):
        for metric in METRICS:
            output.append(
                {
                    "summary_kind": "high_low_group_median",
                    "solver": solver,
                    "budget": budget,
                    "eta_requested": eta,
                    "selection_role": role,
                    "metric": metric,
                    "observation_count": len(rows),
                    "median_gain": _median(_optional_float(row.get(metric)) for row in rows),
                }
            )
    return output


def _by_pair_rows(pairs: Sequence[Mapping[str, object]], solver: str) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, float], List[Mapping[str, object]]] = defaultdict(list)
    for row in pairs:
        grouped[(int(row["budget"]), float(row["eta_requested"]))].append(row)
    output = []
    for (budget, eta), rows in sorted(grouped.items()):
        for metric in METRICS:
            output.append(
                {
                    "summary_kind": "matched_contrast",
                    "solver": solver,
                    "budget": budget,
                    "eta_requested": eta,
                    "metric": metric,
                    "observation_count": len(rows),
                    "median_d_g": _median(_optional_float(row.get(f"d_{metric}")) for row in rows),
                }
            )
    return output


def _spearman_rows(cells: Sequence[Mapping[str, object]], solver: str) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, float], List[Mapping[str, object]]] = defaultdict(list)
    for row in cells:
        grouped[(int(row["budget"]), float(row["eta_requested"]))].append(row)
    output = []
    for (budget, eta), rows in sorted(grouped.items()):
        for metric in ("g_v", "g_test"):
            usable = []
            for row in rows:
                condition = _optional_float(row.get("stored_design_fp64_condition_number"))
                value = _optional_float(row.get(metric))
                if condition is not None and condition > 0 and value is not None:
                    usable.append((math.log(condition), value))
            output.append(
                {
                    "summary_kind": "fixed_budget_eta_spearman",
                    "solver": solver,
                    "budget": budget,
                    "eta_requested": eta,
                    "metric": metric,
                    "observation_count": len(usable),
                    "spearman_log_condition_vs_gain": _spearman(
                        [item[0] for item in usable], [item[1] for item in usable]
                    ),
                }
            )
    return output


def _eta_direction(pairs: Sequence[Mapping[str, object]], metric: str) -> Dict[float, Optional[float]]:
    grouped: Dict[float, List[float]] = defaultdict(list)
    for row in pairs:
        value = _optional_float(row.get(f"d_{metric}"))
        if value is not None:
            grouped[float(row["eta_requested"])].append(value)
    return {eta: _median(values) for eta, values in sorted(grouped.items())}


def _production_control_agreement(
    fp64_pairs: Sequence[Mapping[str, object]], fp32_pairs: Sequence[Mapping[str, object]]
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "summary_kind": "fp32_production_control",
        "solver": FP32_SOLVER,
        "formal_decision_input": False,
    }
    for metric in ("g_v", "g_test"):
        fp64_median = _median(_optional_float(item.get(f"d_{metric}")) for item in fp64_pairs)
        fp32_median = _median(_optional_float(item.get(f"d_{metric}")) for item in fp32_pairs)
        row[f"fp64_{metric}_median_d_g"] = fp64_median
        row[f"fp32_{metric}_median_d_g"] = fp32_median
        row[f"{metric}_direction_agrees"] = (
            None
            if fp64_median is None or fp32_median is None or fp64_median == 0 or fp32_median == 0
            else (fp64_median > 0) == (fp32_median > 0)
        )
    return row


def _decision(
    *,
    analysis_mode: str,
    bootstraps: Mapping[str, Mapping[str, object]],
    fatal_problems: Sequence[str],
    eta_directions: Mapping[float, Optional[float]],
) -> Dict[str, object]:
    gv = bootstraps["g_v"]
    gt = bootstraps["g_test"]
    gv_positive = (
        _optional_float(gv.get("bootstrap_ci90_low")) is not None
        and float(gv["bootstrap_ci90_low"]) > 0.0
    )
    gt_positive = (
        _optional_float(gt.get("bootstrap_ci90_low")) is not None
        and float(gt["bootstrap_ci90_low"]) > 0.0
    )
    usable_directions = [value for value in eta_directions.values() if value is not None]
    opposite_eta_directions = any(value > 0.0 for value in usable_directions) and any(
        value < 0.0 for value in usable_directions
    )
    if analysis_mode == "smoke":
        status = "smoke_only"
        next_branch = "implementation_verified_only"
    elif fatal_problems or opposite_eta_directions:
        status = "incomplete_or_heterogeneous"
        next_branch = "targeted_exception_review"
    elif gv_positive and gt_positive:
        status = "heldout_instability_leakage"
        next_branch = "fixed_budget_am_stability_and_stabilizer"
    elif gv_positive:
        status = "benign_non_identifiability"
        next_branch = "cross_budget_value_compatibility_and_elastic_shared_value"
    else:
        status = "no_detected_value_amplification"
        next_branch = "deprioritize_conditioning_mechanism"
    return {
        "analysis_mode": analysis_mode,
        "formal_mechanism_status": status,
        "next_research_branch": next_branch,
        "fp64_g_v_ci90_entirely_positive": gv_positive,
        "fp64_g_test_ci90_entirely_positive": gt_positive,
        "eta_d_g_v_medians": {str(key): value for key, value in eta_directions.items()},
        "systematically_opposite_eta_directions": opposite_eta_directions,
        "fatal_problem_count": len(fatal_problems),
        "fatal_problems": list(fatal_problems),
        "formal_solver": FP64_SOLVER,
        "fp32_role": "production_control_only",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze the scalar-only AM-OMP Value-conditioning mechanism audit."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = _load_json(run_dir / "run_config.json")
    analysis_mode = str(run_config.get("analysis_mode", "full"))
    conditioning = _load_csv(run_dir / "conditioning_records.csv")
    perturbations = _load_csv(run_dir / "target_perturbation_records.csv")
    manifest = _load_csv(run_dir / "selection_manifest.csv")
    failures = _load_csv(run_dir / "failures.csv", required=False)
    config = run_config.get("conditioning_config", {})
    expected_noise_count = len(config.get("noise_seeds", (0, 1, 2))) if isinstance(config, Mapping) else 3
    expected_strata = _expected_pair_strata(manifest)

    fp64_conditions, fp64_condition_problems = _condition_records(conditioning, FP64_SOLVER)
    fp32_conditions, _ = _condition_records(conditioning, FP32_SOLVER)
    fp64_cells, fp64_cell_problems = _cell_medians(
        perturbations,
        solver=FP64_SOLVER,
        expected_noise_count=expected_noise_count,
        conditions=fp64_conditions,
    )
    fp32_cells, _ = _cell_medians(
        perturbations,
        solver=FP32_SOLVER,
        expected_noise_count=expected_noise_count,
        conditions=fp32_conditions,
    )
    fp64_pairs, fp64_pair_problems = _build_matched_pairs(
        fp64_cells, expected_strata=expected_strata, strict=True
    )
    fp32_pairs, _ = _build_matched_pairs(
        fp32_cells, expected_strata=expected_strata, strict=False
    )
    # Generic runner failures may represent source/context generation failure;
    # do not automatically count the FP32 control failures twice, but any
    # failed selected trajectory leaves the formal FP64 mechanism incomplete.
    runner_fatal = [
        str(row.get("phase", "runner_failure"))
        for row in failures
        if str(row.get("solver", "")) != FP32_SOLVER
    ]
    fatal_problems = sorted(
        set(fp64_condition_problems + fp64_cell_problems + fp64_pair_problems + runner_fatal)
    )
    if analysis_mode == "full" and not expected_strata:
        fatal_problems.append("no_available_matched_high_low_strata")
        fatal_problems = sorted(set(fatal_problems))
    bootstraps = {
        metric: _bootstrap_matched(
            fp64_pairs, metric, samples=args.bootstrap_samples, seed=args.bootstrap_seed + position
        )
        for position, metric in enumerate(METRICS)
    }
    eta_directions = _eta_direction(fp64_pairs, "g_v")
    decision = _decision(
        analysis_mode=analysis_mode,
        bootstraps=bootstraps,
        fatal_problems=fatal_problems,
        eta_directions=eta_directions,
    )
    decision.update(
        {
            "run_dir": str(run_dir),
            "expected_matched_stratum_count": len(expected_strata),
            "fp64_cell_count": len(fp64_cells),
            "fp64_matched_pair_count": len(fp64_pairs),
            "source_failure_event_count": len(failures),
            "fp64_bootstrap": bootstraps,
        }
    )

    summary_rows: List[Dict[str, object]] = []
    summary_rows.extend(_by_budget_eta_rows(fp64_cells, FP64_SOLVER))
    summary_rows.extend(_by_budget_eta_rows(fp32_cells, FP32_SOLVER))
    summary_rows.extend(_by_pair_rows(fp64_pairs, FP64_SOLVER))
    summary_rows.extend(_by_pair_rows(fp32_pairs, FP32_SOLVER))
    summary_rows.extend(_spearman_rows(fp64_cells, FP64_SOLVER))
    for metric, bootstrap in bootstraps.items():
        summary_rows.append({"summary_kind": "pooled_matched_bootstrap", "solver": FP64_SOLVER, **bootstrap})
    summary_rows.append(_production_control_agreement(fp64_pairs, fp32_pairs))
    summary_rows.append(
        {
            "summary_kind": "formal_mechanism_decision",
            "solver": FP64_SOLVER,
            "formal_decision_input": True,
            "formal_mechanism_status": decision["formal_mechanism_status"],
            "next_research_branch": decision["next_research_branch"],
            "fatal_problem_count": decision["fatal_problem_count"],
            "systematically_opposite_eta_directions": decision[
                "systematically_opposite_eta_directions"
            ],
        }
    )
    _write_csv(output_dir / "mechanism_summary.csv", summary_rows)
    (output_dir / "mechanism_decision.json").write_text(
        json.dumps(_json_safe(decision), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"Analyzed {len(fp64_pairs)} FP64 matched observations; "
        f"status={decision['formal_mechanism_status']}; outputs={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
