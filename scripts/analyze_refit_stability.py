#!/usr/bin/env python
"""Aggregate and classify three-scale OMP refit-stability pilot records.

Only fixed-h=4 and dyadic routing/Value curves can create a candidate interval;
the 256 anchor is descriptive accumulated drift rather than a transition rule.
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

EPSILON = 1e-18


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


def _boolean(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_csv(path: Path) -> List[Dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing required input: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _value_metric_status(row: Mapping[str, object]) -> str:
    """Read new status rows while keeping complete legacy outputs readable."""

    explicit = str(row.get("value_metric_status", "")).strip()
    if explicit:
        return explicit
    # Runs written before status rows existed are complete only when they
    # actually carry a Value metric.  A sparse row without either is unknown,
    # never silently treated as an oracle-resolved observation.
    return (
        "resolved"
        if _optional_float(row.get("c_v_fit_relative_target")) is not None
        else "unknown"
    )


def _unresolved_value_pair_count(value_rows: Sequence[Mapping[str, object]]) -> int:
    return sum(
        1
        for row in value_rows
        if _value_metric_status(row) == "numerically_unresolved"
    )


def _unresolved_failure_count(failures: Sequence[Mapping[str, object]]) -> int:
    return sum(
        1
        for row in failures
        if str(row.get("failure_code", "")).strip() == "numerically_unresolved"
    )


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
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
    count = len(usable)
    middle = count // 2
    return usable[middle] if count % 2 else 0.5 * (usable[middle - 1] + usable[middle])


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    usable = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not usable:
        return None
    if len(usable) == 1:
        return usable[0]
    position = (len(usable) - 1) * probability
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return usable[low]
    weight = position - low
    return usable[low] * (1.0 - weight) + usable[high] * weight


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
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_rank, right_rank))
    denominator_left = math.sqrt(sum((a - left_mean) ** 2 for a in left_rank))
    denominator_right = math.sqrt(sum((b - right_mean) ** 2 for b in right_rank))
    if denominator_left == 0 or denominator_right == 0:
        return None
    return numerator / (denominator_left * denominator_right)


def _pearson(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 3:
        return None
    left_mean = math.fsum(left) / len(left)
    right_mean = math.fsum(right) / len(right)
    numerator = math.fsum(
        (first - left_mean) * (second - right_mean) for first, second in zip(left, right)
    )
    left_scale = math.sqrt(math.fsum((value - left_mean) ** 2 for value in left))
    right_scale = math.sqrt(math.fsum((value - right_mean) ** 2 for value in right))
    if left_scale <= EPSILON or right_scale <= EPSILON:
        return None
    return numerator / (left_scale * right_scale)


def _least_squares(design: Sequence[Sequence[float]], target: Sequence[float]) -> Tuple[List[float], float]:
    """Solve the tiny scalar regression systems without a Torch dependency.

    The transition fit has only two or three columns and uses scalar CSV
    records.  Pivoted elimination on its normal equations keeps the analysis
    script runnable on a CPU-only post-processing environment.
    """

    if not design or len(design) != len(target):
        raise ValueError("least-squares design and target must be non-empty and aligned")
    width = len(design[0])
    if width <= 0 or any(len(row) != width for row in design):
        raise ValueError("least-squares design has inconsistent width")
    gram = [
        [math.fsum(float(row[left]) * float(row[right]) for row in design) for right in range(width)]
        for left in range(width)
    ]
    rhs = [
        math.fsum(float(row[column]) * float(value) for row, value in zip(design, target))
        for column in range(width)
    ]
    for column in range(width):
        pivot = max(range(column, width), key=lambda row: abs(gram[row][column]))
        if abs(gram[pivot][column]) <= EPSILON:
            raise ValueError("least-squares design is rank deficient")
        if pivot != column:
            gram[column], gram[pivot] = gram[pivot], gram[column]
            rhs[column], rhs[pivot] = rhs[pivot], rhs[column]
        pivot_value = gram[column][column]
        for row in range(column + 1, width):
            scale = gram[row][column] / pivot_value
            gram[row][column] = 0.0
            for inner in range(column + 1, width):
                gram[row][inner] -= scale * gram[column][inner]
            rhs[row] -= scale * rhs[column]
    solution = [0.0] * width
    for row in range(width - 1, -1, -1):
        solution[row] = (
            rhs[row] - math.fsum(gram[row][column] * solution[column] for column in range(row + 1, width))
        ) / gram[row][row]
    rss = math.fsum(
        (math.fsum(float(coefficient) * float(value) for coefficient, value in zip(solution, row)) - float(observed)) ** 2
        for row, observed in zip(design, target)
    )
    return solution, rss


def _partial_spearman(
    left: Sequence[float],
    right: Sequence[float],
    controls: Sequence[Sequence[float]],
) -> Optional[float]:
    """Rank correlation after linearly residualizing rank-space controls."""

    if (
        len(left) != len(right)
        or len(left) < 5
        or any(len(control) != len(left) for control in controls)
    ):
        return None
    ranked_left = _average_ranks(left)
    ranked_right = _average_ranks(right)
    design = [[1.0, *values] for values in zip(*(_average_ranks(control) for control in controls))]
    try:
        left_coefficients, _ = _least_squares(design, ranked_left)
        right_coefficients, _ = _least_squares(design, ranked_right)
    except ValueError:
        return None
    left_residual = [
        value - math.fsum(coefficient * feature for coefficient, feature in zip(left_coefficients, row))
        for row, value in zip(design, ranked_left)
    ]
    right_residual = [
        value - math.fsum(coefficient * feature for coefficient, feature in zip(right_coefficients, row))
        for row, value in zip(design, ranked_right)
    ]
    return _pearson(left_residual, right_residual)


def _bic(rss: float, count: int, parameter_count: int) -> float:
    return count * math.log(max(rss / max(count, 1), EPSILON)) + parameter_count * math.log(max(count, 1))


def fit_transition_model(curve: Mapping[int, float]) -> Dict[str, object]:
    """Compare a log-linear null with a continuous two-slope model."""

    budgets = sorted(int(budget) for budget, value in curve.items() if value is not None and math.isfinite(value))
    if len(budgets) < 8:
        return {
            "model_available": False,
            "reason": "fewer_than_eight_budgets",
            "breakpoint_budget": None,
            "delta_bic": None,
            "supports_transition": False,
        }
    x = [math.log(float(budget)) for budget in budgets]
    # The requested coordinate transform is log(b), not a log-log fit: d_A
    # and C_V remain in their native, interpretable relative-error scale.
    y = [float(curve[budget]) for budget in budgets]
    coefficients0, rss0 = _least_squares([[1.0, item] for item in x], y)
    bic0 = _bic(rss0, len(x), 2)
    best = None
    # Keep at least three interior observations on both sides of a candidate.
    for index in range(3, len(budgets) - 3):
        breakpoint_x = x[index]
        design = [[1.0, item, max(0.0, item - breakpoint_x)] for item in x]
        coefficients, rss = _least_squares(design, y)
        bic = _bic(rss, len(x), 4)  # three coefficients plus selected breakpoint
        candidate = {
            "index": index,
            "breakpoint_budget": budgets[index],
            "coefficients": coefficients,
            "rss": rss,
            "bic": bic,
            "pre_slope": coefficients[1],
            "post_slope": coefficients[1] + coefficients[2],
        }
        if best is None or candidate["bic"] < best["bic"]:
            best = candidate
    assert best is not None
    delta_bic = bic0 - float(best["bic"])
    stabilization = (
        float(best["pre_slope"]) < 0.0
        and abs(float(best["post_slope"])) < abs(float(best["pre_slope"]))
    )
    return {
        "model_available": True,
        "budget_count": len(budgets),
        "null_rss": rss0,
        "null_bic": bic0,
        "null_slope": coefficients0[1],
        "segmented_rss": best["rss"],
        "segmented_bic": best["bic"],
        "breakpoint_budget": best["breakpoint_budget"],
        "pre_slope": best["pre_slope"],
        "post_slope": best["post_slope"],
        "delta_bic": delta_bic,
        "stabilization_slope_pattern": stabilization,
        "supports_transition": bool(delta_bic >= 10.0 and stabilization),
    }


def _bootstrap_transition(
    article_curves: Mapping[Tuple[object, ...], Mapping[int, float]],
    *,
    samples: int,
    seed: int,
) -> Dict[str, object]:
    article_keys = sorted(article_curves)
    if len(article_keys) < 2:
        return {
            "bootstrap_samples": samples,
            "bootstrap_article_count": len(article_keys),
            "bootstrap_support_fraction": None,
            "bootstrap_breakpoint_p05": None,
            "bootstrap_breakpoint_p50": None,
            "bootstrap_breakpoint_p95": None,
        }
    common_budgets = sorted(set.intersection(*(set(article_curves[key]) for key in article_keys)))
    if len(common_budgets) < 8:
        return {
            "bootstrap_samples": samples,
            "bootstrap_article_count": len(article_keys),
            "bootstrap_support_fraction": None,
            "bootstrap_breakpoint_p05": None,
            "bootstrap_breakpoint_p50": None,
            "bootstrap_breakpoint_p95": None,
        }
    generator = random.Random(seed)
    supported = 0
    breakpoints: List[float] = []
    for _ in range(samples):
        sampled = [article_keys[generator.randrange(len(article_keys))] for _ in article_keys]
        curve = {
            budget: _median(article_curves[key][budget] for key in sampled)
            for budget in common_budgets
        }
        model = fit_transition_model({budget: value for budget, value in curve.items() if value is not None})
        if bool(model.get("supports_transition")):
            supported += 1
            breakpoints.append(float(model["breakpoint_budget"]))
    return {
        "bootstrap_samples": samples,
        "bootstrap_article_count": len(article_keys),
        "bootstrap_support_fraction": supported / float(samples) if samples else None,
        "bootstrap_breakpoint_p05": _quantile(breakpoints, 0.05),
        "bootstrap_breakpoint_p50": _quantile(breakpoints, 0.50),
        "bootstrap_breakpoint_p95": _quantile(breakpoints, 0.95),
    }


def _unit_key(row: Mapping[str, object]) -> Tuple[object, ...]:
    return (
        str(row["sample_id"]),
        _integer(row["dataset_index"]),
        _integer(row["fit_seed"]),
        _integer(row["layer_id"]),
        _integer(row["kv_head_id"]),
    )


def _article_layer_key(unit_key: Tuple[object, ...]) -> Tuple[object, ...]:
    return unit_key[:4]


def _build_stability_curves(
    routing_rows: Sequence[Mapping[str, object]],
    value_rows: Sequence[Mapping[str, object]],
    *,
    include_value_metrics: bool = True,
) -> Tuple[List[Dict], Dict[int, Dict[Tuple[object, ...], Dict[int, Dict[str, float]]]]]:
    """Build head-median article/layer curves for model fitting and plots."""

    routing_roles = {
        "pair_is_local1": ("a_local1_fit", "a_local1_test", "d_beta_local1"),
        "pair_is_fixed_h4": ("a_fixed_h4_fit", "a_fixed_h4_test", "d_beta_fixed_h4"),
        "pair_is_dyadic": ("a_dyadic_fit", "a_dyadic_test", "d_beta_dyadic"),
        "pair_is_anchor": ("a_anchor_fit", "a_anchor_test", "d_beta_anchor"),
    }
    value_roles = {
        "pair_is_local1": ("v_local1_fit", "prefix_local1_fit", "v_local1_test_signed"),
        "pair_is_fixed_h4": ("v_fixed_h4_fit", "prefix_fixed_h4_fit", "v_fixed_h4_test_signed"),
        "pair_is_dyadic": ("v_dyadic_fit", "prefix_dyadic_fit", "v_dyadic_test_signed"),
        "pair_is_anchor": ("v_anchor_fit", "prefix_anchor_fit", "v_anchor_test_signed"),
    }
    head_values: Dict[Tuple[Tuple[object, ...], int], Dict[str, float]] = {}
    for row in routing_rows:
        key = _unit_key(row)
        budget = _integer(row["from_budget"])
        state = head_values.setdefault((key, budget), {})
        metric = _optional_float(row.get("d_a_relative_frobenius"))
        metric_test = _optional_float(row.get("d_a_test_relative_frobenius"))
        metric_beta = _optional_float(row.get("d_beta_centered_rms"))
        for role, (fit_name, test_name, beta_name) in routing_roles.items():
            if not _boolean(row.get(role)):
                continue
            if metric is not None:
                state[fit_name] = metric
            if metric_test is not None:
                state[test_name] = metric_test
            if metric_beta is not None:
                state[beta_name] = metric_beta
        state["boundary_transition_estimate"] = max(
            state.get("boundary_transition_estimate", 0.0),
            1.0 if _boolean(row.get("boundary_transition_estimate")) else 0.0,
        )

    if include_value_metrics:
        for row in value_rows:
            if _value_metric_status(row) != "resolved":
                continue
            key = _unit_key(row)
            budget = _integer(row["from_budget"])
            state = head_values.setdefault((key, budget), {})
            c_v = _optional_float(row.get("c_v_fit_relative_target"))
            c_prefix = _optional_float(row.get("c_prefix_fit_relative_target"))
            c_v_test = _optional_float(row.get("c_v_test_signed_relative_target"))
            for role, (value_name, prefix_name, test_name) in value_roles.items():
                if not _boolean(row.get(role)):
                    continue
                if c_v is not None:
                    state[value_name] = c_v
                if c_prefix is not None:
                    state[prefix_name] = c_prefix
                if c_v_test is not None:
                    state[test_name] = c_v_test

    grouped: Dict[Tuple[Tuple[object, ...], int], List[Dict[str, float]]] = defaultdict(list)
    for (key, budget), values in head_values.items():
        grouped[(_article_layer_key(key), budget)].append(values)

    curves: List[Dict] = []
    seed_curves: Dict[int, Dict[Tuple[object, ...], Dict[int, Dict[str, float]]]] = defaultdict(dict)
    per_layer: Dict[int, Dict[Tuple[object, ...], Dict[int, Dict[str, float]]]] = defaultdict(dict)
    metric_names = (
        "a_local1_fit", "a_fixed_h4_fit", "a_dyadic_fit", "a_anchor_fit",
        "a_local1_test", "a_fixed_h4_test", "a_dyadic_test", "a_anchor_test",
        "d_beta_local1", "d_beta_fixed_h4", "d_beta_dyadic", "d_beta_anchor",
        "boundary_transition_estimate",
    )
    if include_value_metrics:
        metric_names += (
            "v_local1_fit", "v_fixed_h4_fit", "v_dyadic_fit", "v_anchor_fit",
            "prefix_local1_fit", "prefix_fixed_h4_fit", "prefix_dyadic_fit", "prefix_anchor_fit",
            "v_local1_test_signed", "v_fixed_h4_test_signed", "v_dyadic_test_signed",
            "v_anchor_test_signed",
        )
    for (article_key, budget), values in sorted(grouped.items()):
        sample_id, dataset_index, fit_seed, layer_id = article_key
        summary: Dict[str, object] = {
            "record_level": "article_layer_seed_head_median",
            "sample_id": sample_id,
            "dataset_index": dataset_index,
            "fit_seed": fit_seed,
            "layer_id": layer_id,
            "budget": budget,
            "head_count": len(values),
        }
        numeric: Dict[str, float] = {}
        for metric in metric_names:
            value = _median(item.get(metric) for item in values)
            summary[metric] = value
            if value is not None:
                numeric[metric] = value
        curves.append(summary)
        seed_curves[int(layer_id)].setdefault(article_key, {})[budget] = numeric

    # A seed is a repeat within an article, not a new article cluster.  Median
    # it here before bootstrap so later confirmation runs cannot accidentally
    # inflate the apparent article count by adding more Q-fit seeds.
    for layer_id, layer_seed_curves in seed_curves.items():
        cluster_values: Dict[Tuple[object, ...], Dict[int, List[Dict[str, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for seed_key, curve in layer_seed_curves.items():
            sample_id, dataset_index, _, _ = seed_key
            cluster_key = (sample_id, dataset_index, layer_id)
            for budget, metrics in curve.items():
                cluster_values[cluster_key][budget].append(metrics)
        for cluster_key, budget_rows in sorted(cluster_values.items()):
            sample_id, dataset_index, _ = cluster_key
            for budget, values in sorted(budget_rows.items()):
                numeric = {}
                summary = {
                    "record_level": "article_cluster_seed_median",
                    "sample_id": sample_id,
                    "dataset_index": dataset_index,
                    "fit_seed": None,
                    "layer_id": layer_id,
                    "budget": budget,
                    "head_count": None,
                    "seed_count": len(values),
                }
                for metric in metric_names:
                    value = _median(item.get(metric) for item in values)
                    summary[metric] = value
                    if value is not None:
                        numeric[metric] = value
                curves.append(summary)
                per_layer[layer_id].setdefault(cluster_key, {})[budget] = numeric

    for layer_id, article_curves in per_layer.items():
        all_budgets = sorted({budget for curve in article_curves.values() for budget in curve})
        for budget in all_budgets:
            rows = [curve[budget] for curve in article_curves.values() if budget in curve]
            aggregate = {
                "record_level": "layer_article_median",
                "sample_id": None,
                "dataset_index": None,
                "fit_seed": None,
                "layer_id": layer_id,
                "budget": budget,
                "head_count": None,
                "article_count": len(rows),
            }
            for metric in metric_names:
                aggregate[metric] = _median(row.get(metric) for row in rows)
            curves.append(aggregate)
    return curves, per_layer


def _metric_article_curves(
    article_curves: Mapping[Tuple[object, ...], Mapping[int, Mapping[str, float]]],
    metric: str,
) -> Dict[Tuple[object, ...], Dict[int, float]]:
    result: Dict[Tuple[object, ...], Dict[int, float]] = {}
    for key, curve in article_curves.items():
        values = {
            budget: float(row[metric])
            for budget, row in curve.items()
            if metric in row and math.isfinite(float(row[metric]))
        }
        if values:
            result[key] = values
    return result


def _aggregate_curve(article_curves: Mapping[Tuple[object, ...], Mapping[int, float]]) -> Dict[int, float]:
    all_budgets = sorted({budget for curve in article_curves.values() for budget in curve})
    return {
        budget: _median(curve.get(budget) for curve in article_curves.values())
        for budget in all_budgets
        if _median(curve.get(budget) for curve in article_curves.values()) is not None
    }


def _interval_overlap(first: Mapping[str, object], second: Mapping[str, object]) -> bool:
    first_low = _optional_float(first.get("bootstrap_breakpoint_p05"))
    first_high = _optional_float(first.get("bootstrap_breakpoint_p95"))
    second_low = _optional_float(second.get("bootstrap_breakpoint_p05"))
    second_high = _optional_float(second.get("bootstrap_breakpoint_p95"))
    if None in (first_low, first_high, second_low, second_high):
        return False
    return max(first_low, second_low) <= min(first_high, second_high)


def _interval_intersection(intervals: Sequence[Mapping[str, object]]) -> Optional[Tuple[float, float]]:
    if not intervals:
        return None
    bounds = [
        (
            _optional_float(item.get("bootstrap_breakpoint_p05")),
            _optional_float(item.get("bootstrap_breakpoint_p95")),
        )
        for item in intervals
    ]
    if any(low is None or high is None for low, high in bounds):
        return None
    low = max(float(item[0]) for item in bounds)
    high = min(float(item[1]) for item in bounds)
    return (low, high) if low <= high else None


def _model_supported(model: Mapping[str, object], bootstrap: Mapping[str, object]) -> bool:
    support = bootstrap.get("bootstrap_support_fraction")
    return bool(model.get("supports_transition")) and support is not None and float(support) >= 0.5


def _boundary_fraction(
    routing_rows: Sequence[Mapping[str, object]],
    layer_id: int,
    interval: Optional[Tuple[float, float]],
) -> Optional[float]:
    if interval is None:
        return None
    low, high = interval
    values = [
        1.0 if _boolean(row.get("boundary_transition_estimate")) else 0.0
        for row in routing_rows
        if _integer(row["layer_id"]) == layer_id
        and low <= _integer(row["from_budget"]) <= high
        and (_boolean(row.get("pair_is_fixed_h4")) or _boolean(row.get("pair_is_dyadic")))
    ]
    return None if not values else sum(values) / len(values)


def _filter_article_curves(
    article_curves: Mapping[Tuple[object, ...], Mapping[int, float]],
    predicate,
) -> Dict[Tuple[object, ...], Dict[int, float]]:
    return {
        key: {budget: value for budget, value in curve.items() if predicate(int(budget))}
        for key, curve in article_curves.items()
        if any(predicate(int(budget)) for budget in curve)
    }


def _log_slope(curve: Mapping[int, float], predicate=lambda _budget: True) -> Tuple[Optional[float], int]:
    budgets = sorted(
        int(budget)
        for budget, value in curve.items()
        if predicate(int(budget)) and value is not None and math.isfinite(float(value))
    )
    if len(budgets) < 2:
        return None, len(budgets)
    try:
        coefficients, _ = _least_squares(
            [[1.0, math.log(float(budget))] for budget in budgets],
            [float(curve[budget]) for budget in budgets],
        )
    except ValueError:
        return None, len(budgets)
    return float(coefficients[1]), len(budgets)


def _bootstrap_late_slope(
    article_curves: Mapping[Tuple[object, ...], Mapping[int, float]],
    *,
    samples: int,
    seed: int,
) -> Dict[str, object]:
    article_keys = sorted(article_curves)
    if len(article_keys) < 2:
        return {
            "late_slope_bootstrap_samples": samples,
            "late_slope_bootstrap_article_count": len(article_keys),
            "late_log_b_slope_bootstrap_p05": None,
            "late_log_b_slope_bootstrap_p95": None,
        }
    generator = random.Random(seed)
    slopes: List[float] = []
    for _ in range(samples):
        sampled = [article_keys[generator.randrange(len(article_keys))] for _ in article_keys]
        budgets = sorted({budget for key in sampled for budget in article_curves[key] if budget >= 128})
        aggregate = {
            budget: _median(article_curves[key].get(budget) for key in sampled)
            for budget in budgets
        }
        slope, _ = _log_slope(aggregate, lambda budget: budget >= 128)
        if slope is not None:
            slopes.append(slope)
    return {
        "late_slope_bootstrap_samples": samples,
        "late_slope_bootstrap_article_count": len(article_keys),
        "late_log_b_slope_bootstrap_p05": _quantile(slopes, 0.05),
        "late_log_b_slope_bootstrap_p95": _quantile(slopes, 0.95),
    }


def _late_diagnostics(
    article_curves: Mapping[Tuple[object, ...], Mapping[int, float]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> Dict[str, object]:
    aggregate = _aggregate_curve(article_curves)
    early = [float(value) for budget, value in aggregate.items() if budget <= 32]
    late = [float(value) for budget, value in aggregate.items() if budget >= 128]
    early_magnitude = _median(abs(value) for value in early)
    late_magnitude = _median(abs(value) for value in late)
    late_slope, late_budget_count = _log_slope(aggregate, lambda budget: budget >= 128)
    return {
        "early_budget_count": len(early),
        "late_budget_count": late_budget_count,
        "early_magnitude_median": early_magnitude,
        "late_median": _median(late),
        "late_p90": _quantile(late, 0.90),
        "late_magnitude_median": late_magnitude,
        "early_to_late_magnitude_ratio": (
            early_magnitude / max(late_magnitude, EPSILON)
            if early_magnitude is not None and late_magnitude is not None
            else None
        ),
        "late_log_b_slope": late_slope,
        **_bootstrap_late_slope(
            article_curves,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
    }


def _curve_transition_analysis(
    raw_curves: Mapping[Tuple[object, ...], Mapping[int, Mapping[str, float]]],
    *,
    metric: str,
    density_predicate,
    bootstrap_samples: int,
    bootstrap_seed: int,
    infer_transition: bool = True,
) -> Dict[str, object]:
    article_curves = _metric_article_curves(raw_curves, metric)
    if infer_transition:
        model = fit_transition_model(_aggregate_curve(article_curves))
        bootstrap = _bootstrap_transition(
            article_curves,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
        density_curves = _filter_article_curves(article_curves, density_predicate)
        density_model = fit_transition_model(_aggregate_curve(density_curves))
        density_bootstrap = _bootstrap_transition(
            density_curves,
            samples=bootstrap_samples,
            seed=bootstrap_seed + 100_003,
        )
    else:
        model = {
            "model_available": False,
            "reason": "anchor_descriptive_only",
            "breakpoint_budget": None,
            "delta_bic": None,
            "supports_transition": False,
        }
        bootstrap = {
            "bootstrap_samples": 0,
            "bootstrap_article_count": len(article_curves),
            "bootstrap_support_fraction": None,
            "bootstrap_breakpoint_p05": None,
            "bootstrap_breakpoint_p50": None,
            "bootstrap_breakpoint_p95": None,
        }
        density_model = dict(model)
        density_bootstrap = dict(bootstrap)
    primary_supported = _model_supported(model, bootstrap)
    density_supported = _model_supported(density_model, density_bootstrap)
    return {
        "article_curves": article_curves,
        "model": model,
        "bootstrap": bootstrap,
        "density_model": density_model,
        "density_bootstrap": density_bootstrap,
        "primary_supported": primary_supported,
        "density_supported": density_supported,
        "density_ci_overlap": _interval_overlap(bootstrap, density_bootstrap),
        "density_passed": primary_supported and density_supported
        and _interval_overlap(bootstrap, density_bootstrap),
        "late": _late_diagnostics(
            article_curves,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 200_003,
        ),
    }


def _pair_correlations(value_rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[Dict[str, Optional[float]]]] = defaultdict(list)
    for row in value_rows:
        d_a = _optional_float(row.get("d_a_relative_frobenius"))
        c_v = _optional_float(row.get("c_v_fit_relative_target"))
        if d_a is None or c_v is None:
            continue
        suffix_mass = _optional_float(row.get("suffix_mass_mean"))
        condition = _optional_float(row.get("old_routing_condition_number"))
        base = (
            _integer(row["from_budget"]),
            _integer(row["to_budget"]),
            str(row.get("pair_kind", "")),
        )
        values = {
            "d_a": d_a,
            "c_v": c_v,
            "suffix_mass": suffix_mass,
            "log_condition": math.log(max(condition, EPSILON)) if condition is not None else None,
        }
        grouped[("all_layers", None, *base)].append(values)
        grouped[("layer", _integer(row["layer_id"]), *base)].append(values)
    output = []
    for (scope, layer_id, low, high, kind), pairs in sorted(grouped.items(), key=str):
        left = [float(pair["d_a"]) for pair in pairs]
        right = [float(pair["c_v"]) for pair in pairs]
        covariate_pairs = [
            pair
            for pair in pairs
            if pair["suffix_mass"] is not None and pair["log_condition"] is not None
        ]
        suffix = [float(pair["suffix_mass"]) for pair in covariate_pairs]
        condition = [float(pair["log_condition"]) for pair in covariate_pairs]
        partial_left = [float(pair["d_a"]) for pair in covariate_pairs]
        partial_right = [float(pair["c_v"]) for pair in covariate_pairs]
        output.append(
            {
                "scope": scope,
                "layer_id": layer_id,
                "from_budget": low,
                "to_budget": high,
                "pair_kind": kind,
                "unit_count": len(pairs),
                "d_a_c_v_spearman": _spearman(left, right),
                "covariate_complete_unit_count": len(covariate_pairs),
                "suffix_mass_median": _median(suffix),
                "log_old_routing_condition_median": _median(condition),
                "d_a_suffix_mass_spearman": _spearman(partial_left, suffix),
                "c_v_suffix_mass_spearman": _spearman(partial_right, suffix),
                "d_a_log_condition_spearman": _spearman(partial_left, condition),
                "c_v_log_condition_spearman": _spearman(partial_right, condition),
                "d_a_c_v_partial_spearman_suffix_condition": _partial_spearman(
                    partial_left,
                    partial_right,
                    (suffix, condition),
                ),
            }
        )
    # A compact, explicitly within-pair aggregate is useful for the pilot
    # narrative, but never pools raw observations across budgets.
    summary_scopes = sorted(
        {(str(row["scope"]), row["layer_id"]) for row in output},
        key=str,
    )
    for scope, layer_id in summary_scopes:
        values = [
            _optional_float(row.get("d_a_c_v_spearman"))
            for row in output
            if row["scope"] == scope and row["layer_id"] == layer_id
        ]
        output.append(
            {
                "scope": "within_pair_median_summary",
                "layer_id": layer_id,
                "from_budget": None,
                "to_budget": None,
                "pair_kind": "all_pair_kinds",
                "unit_count": sum(
                    int(row["unit_count"])
                    for row in output
                    if row["scope"] == scope and row["layer_id"] == layer_id
                ),
                "d_a_c_v_spearman": _median(values),
            }
        )
    return output


def _disabled_pair_correlation_rows(
    *,
    failure_count: int,
    unresolved_value_pair_count: int,
    unresolved_failure_count: int,
) -> List[Dict[str, object]]:
    """Emit an explicit availability row instead of selected-subset correlations."""

    return [
        {
            "record_level": "analysis_availability",
            "analysis_status": "disabled_incomplete_numeric",
            "failure_count": failure_count,
            "unresolved_value_pair_count": unresolved_value_pair_count,
            "unresolved_failure_count": unresolved_failure_count,
        }
    ]


def _analyze_layers(
    per_layer: Mapping[int, Mapping[Tuple[object, ...], Mapping[int, Mapping[str, float]]]],
    routing_rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    routing_only: bool = False,
) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for layer_id, raw_curves in sorted(per_layer.items()):
        fixed_density = lambda budget: 4 <= budget <= 252 and budget % 4 == 0
        dyadic_density = lambda budget: 4 <= budget <= 128 and budget % 4 == 0
        if routing_only:
            # Numerical incompleteness makes every C_V-derived curve a
            # selected subset of pairs.  Keep routing evidence visible, but
            # never turn it into a substitute joint transition claim.
            routing_specifications = (
                ("a_fixed_h4", "a_fixed_h4_fit", fixed_density, True),
                ("a_dyadic", "a_dyadic_fit", dyadic_density, True),
                ("a_anchor", "a_anchor_fit", lambda _budget: False, False),
            )
            analyses = {
                name: _curve_transition_analysis(
                    raw_curves,
                    metric=metric,
                    density_predicate=predicate,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=bootstrap_seed + layer_id * 1009 + position * 37,
                    infer_transition=infer_transition,
                )
                for position, (name, metric, predicate, infer_transition) in enumerate(
                    routing_specifications, start=1
                )
            }
            primary = [analyses["a_fixed_h4"], analyses["a_dyadic"]]
            primary_supported = all(bool(item["primary_supported"]) for item in primary)
            primary_intersection = _interval_intersection(
                [item["bootstrap"] for item in primary]
            )
            density_passed = all(bool(item["density_passed"]) for item in primary)
            model_available = all(bool(item["model"].get("model_available")) for item in primary)
            signals = [bool(item["model"].get("supports_transition")) for item in primary]
            if primary_supported and primary_intersection is not None and density_passed:
                routing_status = "routing_change_point_evidence"
            elif not model_available:
                routing_status = "routing_model_unavailable"
            elif not any(signals):
                routing_status = "routing_no_detected_change_point"
            else:
                routing_status = "routing_scale_dependent_or_mixed"
            row: Dict[str, object] = {
                "layer_id": layer_id,
                "transition_status": "incomplete_numeric",
                "candidate_b0_interval": None,
                "candidate_b0_interval_low": None,
                "candidate_b0_interval_high": None,
                "routing_descriptive_only": True,
                "routing_descriptive_status": routing_status,
                "routing_fixed_dyadic_primary_ci_intersection": primary_intersection is not None,
                "routing_density_sensitivity_failed": bool(
                    primary_supported and primary_intersection is not None and not density_passed
                ),
                "four_curve_primary_ci_intersection": None,
                "density_sensitivity_failed": None,
                "boundary_fraction_in_candidate_interval": None,
                "fixed_h4_joint_primary_support": None,
                "dyadic_joint_primary_support": None,
            }
            for name, analysis in analyses.items():
                row[f"article_curve_count_{name}"] = len(analysis["article_curves"])
                row.update({f"{name}_{key}": value for key, value in analysis["model"].items()})
                row.update({f"{name}_{key}": value for key, value in analysis["bootstrap"].items()})
                row.update(
                    {
                        f"{name}_density_{key}": value
                        for key, value in analysis["density_model"].items()
                    }
                )
                row.update(
                    {
                        f"{name}_density_{key}": value
                        for key, value in analysis["density_bootstrap"].items()
                    }
                )
                row[f"{name}_density_ci_overlap"] = analysis["density_ci_overlap"]
                row[f"{name}_density_passed"] = analysis["density_passed"]
                row.update({f"{name}_{key}": value for key, value in analysis["late"].items()})
            output.append(row)
            continue

        specifications = (
            ("a_fixed_h4", "a_fixed_h4_fit", fixed_density, True),
            ("v_fixed_h4", "v_fixed_h4_fit", fixed_density, True),
            ("a_dyadic", "a_dyadic_fit", dyadic_density, True),
            ("v_dyadic", "v_dyadic_fit", dyadic_density, True),
            # Anchor curves remain outputs for accumulated-drift description;
            # they are intentionally excluded from candidate_b0 inference.
            ("a_anchor", "a_anchor_fit", lambda _budget: False, False),
            ("v_anchor", "v_anchor_fit", lambda _budget: False, False),
        )
        analyses = {
            name: _curve_transition_analysis(
                raw_curves,
                metric=metric,
                density_predicate=predicate,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + layer_id * 1009 + position * 37,
                infer_transition=infer_transition,
            )
            for position, (name, metric, predicate, infer_transition) in enumerate(
                specifications, start=1
            )
        }
        primary_names = ("a_fixed_h4", "v_fixed_h4", "a_dyadic", "v_dyadic")
        primary = [analyses[name] for name in primary_names]
        primary_supported = all(bool(item["primary_supported"]) for item in primary)
        primary_intersection = _interval_intersection(
            [item["bootstrap"] for item in primary]
        )
        density_passed = all(bool(item["density_passed"]) for item in primary)
        primary_model_available = all(
            bool(item["model"].get("model_available")) for item in primary
        )
        primary_signals = [bool(item["model"].get("supports_transition")) for item in primary]

        fixed_joint = (
            bool(analyses["a_fixed_h4"]["primary_supported"])
            and bool(analyses["v_fixed_h4"]["primary_supported"])
            and _interval_overlap(
                analyses["a_fixed_h4"]["bootstrap"],
                analyses["v_fixed_h4"]["bootstrap"],
            )
        )
        dyadic_joint = (
            bool(analyses["a_dyadic"]["primary_supported"])
            and bool(analyses["v_dyadic"]["primary_supported"])
            and _interval_overlap(
                analyses["a_dyadic"]["bootstrap"],
                analyses["v_dyadic"]["bootstrap"],
            )
        )
        density_sensitivity_failed = bool(
            primary_supported and primary_intersection is not None and not density_passed
        )
        if primary_supported and primary_intersection is not None and density_passed:
            status = "joint_transition_candidate"
        elif density_sensitivity_failed:
            status = "heterogeneous_or_unresolved"
        elif not primary_model_available:
            status = "heterogeneous_or_unresolved"
        elif not any(primary_signals):
            # Absence of a fitted breakpoint is deliberately not labelled
            # stability; late magnitude/slope diagnostics below remain visible.
            status = "no_detected_transition"
        elif fixed_joint != dyadic_joint:
            status = "scale_dependent_stabilization"
        else:
            status = "heterogeneous_or_unresolved"

        boundary_fraction = _boundary_fraction(routing_rows, layer_id, primary_intersection)
        if (
            status == "joint_transition_candidate"
            and boundary_fraction is not None
            and boundary_fraction > 0.5
        ):
            status = "boundary_dominated"
        candidate_interval = (
            list(primary_intersection)
            if status in {"joint_transition_candidate", "boundary_dominated"}
            and primary_intersection is not None
            else None
        )
        row: Dict[str, object] = {
            "layer_id": layer_id,
            "transition_status": status,
            "candidate_b0_interval": candidate_interval,
            "candidate_b0_interval_low": (
                primary_intersection[0] if candidate_interval is not None else None
            ),
            "candidate_b0_interval_high": (
                primary_intersection[1] if candidate_interval is not None else None
            ),
            "four_curve_primary_ci_intersection": primary_intersection is not None,
            "density_sensitivity_failed": density_sensitivity_failed,
            "boundary_fraction_in_candidate_interval": boundary_fraction,
            "fixed_h4_joint_primary_support": fixed_joint,
            "dyadic_joint_primary_support": dyadic_joint,
        }
        for name, analysis in analyses.items():
            row[f"article_curve_count_{name}"] = len(analysis["article_curves"])
            row.update({f"{name}_{key}": value for key, value in analysis["model"].items()})
            row.update({f"{name}_{key}": value for key, value in analysis["bootstrap"].items()})
            row.update(
                {
                    f"{name}_density_{key}": value
                    for key, value in analysis["density_model"].items()
                }
            )
            row.update(
                {
                    f"{name}_density_{key}": value
                    for key, value in analysis["density_bootstrap"].items()
                }
            )
            row[f"{name}_density_ci_overlap"] = analysis["density_ci_overlap"]
            row[f"{name}_density_passed"] = analysis["density_passed"]
            row.update({f"{name}_{key}": value for key, value in analysis["late"].items()})
        output.append(row)
    return output


def _apply_run_completeness(
    summaries: Sequence[Dict[str, object]],
    *,
    failure_count: int,
    unresolved_value_pair_count: int = 0,
) -> str:
    """Apply the run-level numerical-completeness gate to layer diagnostics."""

    statuses = [str(row["transition_status"]) for row in summaries]
    numerically_incomplete = bool(failure_count or unresolved_value_pair_count)
    if numerically_incomplete:
        overall = "incomplete_numeric"
    elif "joint_transition_candidate" in statuses:
        overall = "joint_transition_candidate"
    elif "boundary_dominated" in statuses:
        overall = "boundary_dominated"
    elif "scale_dependent_stabilization" in statuses:
        overall = "scale_dependent_stabilization"
    elif statuses and all(status == "no_detected_transition" for status in statuses):
        overall = "no_detected_transition"
    else:
        overall = "heterogeneous_or_unresolved"
    for summary in summaries:
        if numerically_incomplete:
            # Preserve successful-unit curves/models as descriptive evidence,
            # but never leave a candidate interval looking like a formal result
            # when a preset unit has a numerical failure.
            if not bool(summary.get("routing_descriptive_only")):
                summary["descriptive_transition_status"] = summary["transition_status"]
                summary["descriptive_candidate_b0_interval"] = summary.get(
                    "candidate_b0_interval"
                )
            summary["transition_status"] = "incomplete_numeric"
            summary["candidate_b0_interval"] = None
            summary["candidate_b0_interval_low"] = None
            summary["candidate_b0_interval_high"] = None
        summary["formal_transition_status"] = summary["transition_status"]
        summary["formal_transition_eligible"] = not numerically_incomplete
    return overall


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze scalar-only OMP independent-refit stability records."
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
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing run_config.json in {run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("experiment") != "omp_independent_refit_transition_stability":
        raise ValueError("run directory is not a refit-stability audit")
    routing_rows = _load_csv(run_dir / "routing_stability_records.csv")
    value_rows = _load_csv(run_dir / "value_compatibility_records.csv")
    _load_csv(run_dir / "budget_records.csv")  # Explicitly require the residual guardrail input.
    failure_path = run_dir / "failures.csv"
    failures = _load_csv(failure_path) if failure_path.is_file() else []
    configured_failure_count = _optional_float(config.get("failure_count"))
    failure_count = max(
        len(failures),
        int(configured_failure_count) if configured_failure_count is not None else 0,
    )
    unresolved_value_pair_count = _unresolved_value_pair_count(value_rows)
    unresolved_failure_count = _unresolved_failure_count(failures)
    numerically_incomplete = bool(
        failure_count or unresolved_value_pair_count or unresolved_failure_count
    )
    value_metric_aggregation_enabled = not numerically_incomplete
    curves, per_layer = _build_stability_curves(
        routing_rows,
        value_rows,
        include_value_metrics=value_metric_aggregation_enabled,
    )
    summaries = _analyze_layers(
        per_layer,
        routing_rows,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        routing_only=numerically_incomplete,
    )
    if value_metric_aggregation_enabled:
        correlations = _pair_correlations(value_rows)
        pair_correlation_status = "enabled"
    else:
        correlations = _disabled_pair_correlation_rows(
            failure_count=failure_count,
            unresolved_value_pair_count=unresolved_value_pair_count,
            unresolved_failure_count=unresolved_failure_count,
        )
        pair_correlation_status = "disabled_incomplete_numeric"
    _write_csv(output_dir / "stability_curves.csv", curves)
    _write_csv(output_dir / "transition_model_summary.csv", summaries)
    _write_csv(output_dir / "pair_correlation_summary.csv", correlations)
    overall = _apply_run_completeness(
        summaries,
        failure_count=failure_count,
        unresolved_value_pair_count=unresolved_value_pair_count,
    )
    # The CSV was already written above so it must include the formal status as
    # well; rewrite after the run-level numerical-completeness gate is known.
    _write_csv(output_dir / "transition_model_summary.csv", summaries)
    decision = {
        "experiment": "omp_independent_refit_transition_stability",
        "claim_boundary": (
            "Pilot candidate only: b0 is OMP/current-fitter conditioned, not an "
            "intrinsic response-geometry estimate or a strict Elastic guarantee."
        ),
        "run_dir": str(run_dir),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "overall_transition_status": overall,
        "failure_count": failure_count,
        "unresolved_value_pair_count": unresolved_value_pair_count,
        "unresolved_failure_count": unresolved_failure_count,
        "numerically_incomplete": numerically_incomplete,
        "routing_descriptive_only": numerically_incomplete,
        "value_metric_aggregation_enabled": value_metric_aggregation_enabled,
        "pair_correlation_status": pair_correlation_status,
        "formal_transition_eligible": not numerically_incomplete,
        "failure_file": "failures.csv" if failure_path.is_file() else None,
        "layer_summaries": summaries,
        "pair_correlation_file": "pair_correlation_summary.csv",
        "next_step_if_joint_candidate": (
            "Run fixed-support permutation, solver, and independent article/seed "
            "confirmation before interpreting candidate_b0_interval as a paper result."
        ),
    }
    (output_dir / "transition_decision.json").write_text(
        json.dumps(_json_safe(decision), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"Analyzed {len(summaries)} layers; overall={overall}; outputs={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
