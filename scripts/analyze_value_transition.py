#!/usr/bin/env python
"""Analyze dense Elastic-prefix tax and causal Value-transition diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


FROZEN_PREFIX = "frozen_vp_greedy_top"
MASS_SELECTOR = "mass_omp"
WINDOW_STARTS = frozenset((8, 9, 10, 11))
JUMP_RELATIVE_THRESHOLD = 0.01
POSITIVE_HEAD_FRACTION_THRESHOLD = 0.75
LOCALIZED_SLOPE_RATIO_THRESHOLD = 2.0
SELECTOR_DIFFERENCE_THRESHOLD = 0.005
SELECTOR_SPEARMAN_THRESHOLD = 0.7
MECHANISM_SPEARMAN_THRESHOLD = 0.7
CONDITION_SPEARMAN_THRESHOLD = 0.5
SHARING_TAX_FIT_MODES = (
    "independent_refit",
    "shared_beta_only",
    "shared_value_only",
    "joint_shared_sum",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze dense direct-prefix tax and Value-transition causal records."
        )
    )
    parser.add_argument("--discovery-run-dir", type=Path, required=True)
    parser.add_argument("--confirmation-run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def _optional_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _integer(value: object) -> int:
    return int(str(value))


def _load_csv(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if not rows:
        raise ValueError(f"CSV contains no records: {path}")
    return rows


def _load_run(run_dir: Path, cohort: str) -> Dict[str, object]:
    resolved = run_dir.resolve()
    config_path = resolved / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not bool(config.get("value_transition_audit")):
        raise ValueError(f"run did not enable Value-transition audit: {resolved}")
    dense = _load_csv(resolved / "dense_prefix_tax_records.csv")
    transitions = _load_csv(resolved / "value_transition_records.csv")
    _validate_exact_records(config, dense, transitions, resolved)
    for row in dense:
        row["cohort"] = cohort
    for row in transitions:
        row["cohort"] = cohort
    return {
        "run_dir": resolved,
        "config": config,
        "dense": dense,
        "transitions": transitions,
    }


def _assert_unique_records(
    rows: Sequence[Mapping[str, object]],
    fields: Sequence[str],
    label: str,
) -> None:
    seen = set()
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        if any(value is None or value == "" for value in key):
            raise ValueError(f"{label} record is missing an exact-unit field: {key}")
        if key in seen:
            raise ValueError(f"duplicate {label} exact-unit record: {key}")
        seen.add(key)


def _validate_exact_records(
    config: Mapping[str, object],
    dense: Sequence[Mapping[str, object]],
    transitions: Sequence[Mapping[str, object]],
    run_dir: Path,
) -> None:
    """Reject incomplete inputs before any hierarchical aggregation."""

    evaluation_budgets = tuple(int(value) for value in config["evaluation_budgets"])
    beta_regimes = tuple(str(value) for value in config["value_transition_beta_regimes"])
    if len(evaluation_budgets) < 2:
        raise ValueError(f"invalid evaluation budget grid in {run_dir}")
    adjacent = tuple(zip(evaluation_budgets, evaluation_budgets[1:]))
    common = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
        "selector_id",
    )
    _assert_unique_records(
        dense,
        (*common, "fit_mode", "budget_tokens"),
        "dense-prefix",
    )
    _assert_unique_records(
        transitions,
        (*common, "beta_regime", "from_budget", "to_budget"),
        "Value-transition",
    )
    dense_units = _group_rows(dense, common)
    transition_units = _group_rows(transitions, common)
    if set(dense_units) != set(transition_units):
        raise ValueError(
            f"dense/transition exact-unit sets differ in {run_dir}: "
            f"dense={len(dense_units)}, transition={len(transition_units)}"
        )
    expected_dense = {
        (mode, budget)
        for mode in SHARING_TAX_FIT_MODES
        for budget in evaluation_budgets
    }
    expected_transitions = {
        (regime, low, high)
        for regime in beta_regimes
        for low, high in adjacent
    }
    for unit, rows in dense_units.items():
        observed = {
            (str(row["fit_mode"]), _integer(row["budget_tokens"]))
            for row in rows
        }
        if observed != expected_dense:
            raise ValueError(
                f"incomplete dense-prefix exact unit {unit}: "
                f"expected={len(expected_dense)}, observed={len(observed)}"
            )
    for unit, rows in transition_units.items():
        observed = {
            (
                str(row["beta_regime"]),
                _integer(row["from_budget"]),
                _integer(row["to_budget"]),
            )
            for row in rows
        }
        if observed != expected_transitions:
            raise ValueError(
                f"incomplete Value-transition exact unit {unit}: "
                f"expected={len(expected_transitions)}, observed={len(observed)}"
            )


def _compatibility_signature(config: Mapping[str, object]) -> Dict[str, object]:
    arguments = dict(config.get("arguments") or {})
    return {
        "model_name": arguments.get("model_name"),
        "dataset": arguments.get("dataset"),
        "questions_per_article": arguments.get("questions_per_article"),
        "question_seed": arguments.get("question_seed"),
        "query_config": arguments.get("query_config"),
        "queries_per_kv_head": arguments.get("queries_per_kv_head"),
        "fit_budgets": config.get("budgets"),
        "evaluation_budgets": config.get("evaluation_budgets"),
        "budget_weights": config.get("normalized_budget_weights"),
        "candidate_pool_size": arguments.get("candidate_pool_size"),
        "dtype": arguments.get("dtype"),
        "selector_kinds": config.get("selector_kinds"),
        "fit_modes": config.get("fit_modes"),
        "beta_regimes": config.get("value_transition_beta_regimes"),
    }


def _validate_compatible(
    discovery: Mapping[str, object], confirmation: Mapping[str, object]
) -> None:
    left = _compatibility_signature(discovery["config"])
    right = _compatibility_signature(confirmation["config"])
    if left != right:
        differing = sorted(key for key in left if left[key] != right[key])
        raise ValueError(
            f"discovery and confirmation configs differ: {differing}"
        )
    discovery_units = {
        (
            row.get("sample_id"),
            row.get("dataset_index"),
            row.get("fit_seed"),
            row.get("layer_id"),
            row.get("kv_head_id"),
        )
        for row in discovery["transitions"]
    }
    confirmation_units = {
        (
            row.get("sample_id"),
            row.get("dataset_index"),
            row.get("fit_seed"),
            row.get("layer_id"),
            row.get("kv_head_id"),
        )
        for row in confirmation["transitions"]
    }
    overlap = discovery_units & confirmation_units
    if overlap:
        raise ValueError(
            "confirmation must be disjoint from discovery; "
            f"overlapping units={len(overlap)}"
        )


def _validate_confirmation_scope(
    confirmation: Mapping[str, object], selected_layers: Sequence[int]
) -> None:
    config = confirmation["config"]
    arguments = dict(config.get("arguments") or {})
    expected_arguments = {
        "start_article": 1,
        "n_articles": 4,
        "seeds": [1, 2],
        "kv_heads": "all",
    }
    mismatched = {
        key: {"expected": expected, "observed": arguments.get(key)}
        for key, expected in expected_arguments.items()
        if arguments.get(key) != expected
    }
    rows = confirmation["transitions"]
    observed_articles = {_integer(row["dataset_index"]) for row in rows}
    observed_seeds = {_integer(row["fit_seed"]) for row in rows}
    observed_layers = {_integer(row["layer_id"]) for row in rows}
    if observed_articles != {1, 2, 3, 4}:
        mismatched["dataset_indices"] = {
            "expected": [1, 2, 3, 4],
            "observed": sorted(observed_articles),
        }
    if observed_seeds != {1, 2}:
        mismatched["fit_seeds"] = {
            "expected": [1, 2],
            "observed": sorted(observed_seeds),
        }
    if observed_layers != set(selected_layers):
        mismatched["layers"] = {
            "expected": sorted(selected_layers),
            "observed": sorted(observed_layers),
        }
    if mismatched:
        raise ValueError(
            "confirmation run does not match the preregistered scope: "
            f"{mismatched}"
        )


def _group_rows(
    rows: Iterable[Mapping[str, object]], keys: Sequence[str]
) -> Dict[Tuple[object, ...], List[Mapping[str, object]]]:
    grouped: Dict[Tuple[object, ...], List[Mapping[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(name) for name in keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def _median_field(rows: Sequence[Mapping[str, object]], field: str) -> Optional[float]:
    values = [
        value
        for value in (_optional_float(row.get(field)) for row in rows)
        if value is not None
    ]
    return median(values) if values else None


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        stop = start + 1
        while stop < len(indexed) and indexed[stop][1] == indexed[start][1]:
            stop += 1
        rank = (start + 1 + stop) / 2.0
        for original, _ in indexed[start:stop]:
            ranks[original] = rank
        start = stop
    return ranks


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum(
        (l_value - left_mean) * (r_value - right_mean)
        for l_value, r_value in zip(left_rank, right_rank)
    )
    left_scale = math.sqrt(
        sum((value - left_mean) ** 2 for value in left_rank)
    )
    right_scale = math.sqrt(
        sum((value - right_mean) ** 2 for value in right_rank)
    )
    if left_scale == 0.0 or right_scale == 0.0:
        return None
    return numerator / (left_scale * right_scale)


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


DENSE_METRICS = (
    "l_output_fit",
    "l_output_test",
    "independent_loss_fit",
    "independent_loss_test",
    "joint_tax_absolute_fit",
    "joint_tax_relative_fit",
    "joint_tax_absolute_test",
    "joint_tax_relative_test",
    "shared_beta_tax_absolute_fit",
    "shared_beta_tax_relative_fit",
    "shared_beta_tax_absolute_test",
    "shared_beta_tax_relative_test",
    "shared_value_increment_absolute_fit",
    "shared_value_increment_relative_fit",
    "shared_value_increment_absolute_test",
    "shared_value_increment_relative_test",
)

TRANSITION_METRICS = (
    "joint_tax_absolute_fit_jump",
    "joint_tax_relative_fit_jump",
    "joint_tax_absolute_test_jump",
    "joint_tax_relative_test_jump",
    "shared_value_increment_absolute_fit_high",
    "shared_value_increment_relative_fit_high",
    "shared_value_increment_absolute_test_high",
    "shared_value_increment_relative_test_high",
    "suffix_mass_mean",
    "suffix_mass_std",
    "suffix_mass_max",
    "prefix_deformation_relative_frobenius",
    "suffix_projection_overlap_fraction",
    "conditional_prefix_numerical_rank",
    "conditional_prefix_sigma_min_positive",
    "conditional_prefix_condition_number",
    "conditional_prefix_log10_condition_number",
    "p_normalization_relative_target",
    "p_suffix_competition_relative_target",
    "p_full_relative_target",
    "shapley_normalization_fraction",
    "shapley_suffix_competition_fraction",
    "valid_frozen_prefix_residual_penalty_fit",
    "valid_frozen_prefix_residual_penalty_test",
    "normalization_value_drift_relative",
    "competition_value_drift_relative",
    "full_value_drift_relative",
    "low_fp32_minus_fp64_oracle_relative_target",
    "normalization_fp32_minus_fp64_oracle_relative_target",
    "suffix_counterfactual_fp32_minus_fp64_oracle_relative_target",
    "full_fp32_minus_fp64_oracle_relative_target",
)


def _dense_layer_summary(
    dense_rows: Sequence[Mapping[str, object]], cohort: str
) -> List[Dict[str, object]]:
    selected = [
        row
        for row in dense_rows
        if row.get("fit_mode") == "joint_shared_sum"
    ]
    head_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "selector_id",
        "budget_tokens",
    )
    head_rows: List[Dict[str, object]] = []
    for key, rows in _group_rows(selected, head_keys).items():
        item = {name: value for name, value in zip(head_keys, key)}
        item["head_count"] = len(rows)
        for metric in DENSE_METRICS:
            item[f"head_median_{metric}"] = _median_field(rows, metric)
        head_rows.append(item)

    seed_keys = ("sample_id", "dataset_index", "layer_id", "selector_id", "budget_tokens")
    seed_rows: List[Dict[str, object]] = []
    for key, rows in _group_rows(head_rows, seed_keys).items():
        item = {name: value for name, value in zip(seed_keys, key)}
        item["seed_count"] = len(rows)
        for metric in DENSE_METRICS:
            item[f"seed_median_{metric}"] = _median_field(
                rows, f"head_median_{metric}"
            )
        seed_rows.append(item)

    layer_keys = ("layer_id", "selector_id", "budget_tokens")
    result: List[Dict[str, object]] = []
    for key, rows in _group_rows(seed_rows, layer_keys).items():
        item: Dict[str, object] = {
            "record_level": "layer_budget_summary",
            "cohort": cohort,
            **{name: value for name, value in zip(layer_keys, key)},
            "article_count": len(rows),
        }
        for metric in DENSE_METRICS:
            item[f"article_median_{metric}"] = _median_field(
                rows, f"seed_median_{metric}"
            )
        result.append(item)
    return result


def _transition_hierarchy(
    transition_rows: Sequence[Mapping[str, object]], cohort: str
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    head_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "selector_id",
        "beta_regime",
        "from_budget",
        "to_budget",
    )
    head_rows: List[Dict[str, object]] = []
    for key, rows in _group_rows(transition_rows, head_keys).items():
        item = {name: value for name, value in zip(head_keys, key)}
        item["head_count"] = len(rows)
        for metric in TRANSITION_METRICS:
            item[f"head_median_{metric}"] = _median_field(rows, metric)
        jump_values = [
            value
            for value in (
                _optional_float(row.get("joint_tax_relative_test_jump"))
                for row in rows
            )
            if value is not None
        ]
        item["positive_head_fraction_joint_tax_relative_test_jump"] = (
            None
            if not jump_values
            else sum(value > 0.0 for value in jump_values) / len(jump_values)
        )
        head_rows.append(item)

    seed_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "selector_id",
        "beta_regime",
        "from_budget",
        "to_budget",
    )
    article_rows: List[Dict[str, object]] = []
    for key, rows in _group_rows(head_rows, seed_keys).items():
        item = {name: value for name, value in zip(seed_keys, key)}
        item["seed_count"] = len(rows)
        for metric in TRANSITION_METRICS:
            item[f"seed_median_{metric}"] = _median_field(
                rows, f"head_median_{metric}"
            )
        item[
            "seed_median_positive_head_fraction_joint_tax_relative_test_jump"
        ] = _median_field(
            rows, "positive_head_fraction_joint_tax_relative_test_jump"
        )
        article_rows.append(item)

    layer_keys = (
        "layer_id",
        "selector_id",
        "beta_regime",
        "from_budget",
        "to_budget",
    )
    layer_rows: List[Dict[str, object]] = []
    for key, rows in _group_rows(article_rows, layer_keys).items():
        item: Dict[str, object] = {
            "record_level": "layer_transition_summary",
            "cohort": cohort,
            **{name: value for name, value in zip(layer_keys, key)},
            "article_count": len(rows),
        }
        for metric in TRANSITION_METRICS:
            item[f"article_median_{metric}"] = _median_field(
                rows, f"seed_median_{metric}"
            )
        item[
            "article_median_positive_head_fraction_joint_tax_relative_test_jump"
        ] = _median_field(
            rows,
            "seed_median_positive_head_fraction_joint_tax_relative_test_jump",
        )
        layer_rows.append(item)
    return layer_rows, article_rows


def _frozen_selector(rows: Sequence[Mapping[str, object]]) -> str:
    selectors = sorted(
        {
            str(row["selector_id"])
            for row in rows
            if str(row.get("selector_id", "")).startswith(FROZEN_PREFIX)
        }
    )
    if len(selectors) != 1:
        raise ValueError(f"expected one Frozen-VP selector, found {selectors}")
    return selectors[0]


def _row_metric(row: Mapping[str, object], metric: str) -> Optional[float]:
    return _optional_float(row.get(f"article_median_{metric}"))


def _layer_jump_scores(
    layer_rows: Sequence[Mapping[str, object]], selector_id: str
) -> List[Dict[str, object]]:
    selected = [
        row
        for row in layer_rows
        if row.get("selector_id") == selector_id
        and row.get("beta_regime") == "shared_beta"
    ]
    result: List[Dict[str, object]] = []
    for (layer_value,), rows in _group_rows(selected, ("layer_id",)).items():
        window = [row for row in rows if _integer(row["from_budget"]) in WINDOW_STARTS]
        if not window:
            continue
        best = max(
            window,
            key=lambda row: (
                _row_metric(row, "joint_tax_relative_test_jump")
                if _row_metric(row, "joint_tax_relative_test_jump") is not None
                else -math.inf,
                -_integer(row["from_budget"]),
            ),
        )
        best_relative = _row_metric(best, "joint_tax_relative_test_jump")
        best_absolute = _row_metric(best, "joint_tax_absolute_test_jump")
        positive_fraction = _optional_float(
            best.get(
                "article_median_positive_head_fraction_joint_tax_relative_test_jump"
            )
        )
        outside = [
            abs(value)
            for row in rows
            if _integer(row["from_budget"]) not in WINDOW_STARTS
            for value in [_row_metric(row, "joint_tax_relative_test_jump")]
            if value is not None
        ]
        outside_slope = median(outside) if outside else 0.0
        slope_ratio = (
            None
            if best_relative is None
            else max(0.0, best_relative) / max(outside_slope, 1e-12)
        )
        all_changes = [
            abs(value)
            for row in rows
            for value in [_row_metric(row, "joint_tax_relative_test_jump")]
            if value is not None
        ]
        relative_gate = bool(
            best_relative is not None
            and best_relative >= JUMP_RELATIVE_THRESHOLD
        )
        absolute_gate = bool(best_absolute is not None and best_absolute > 0.0)
        head_gate = bool(
            positive_fraction is not None
            and positive_fraction >= POSITIVE_HEAD_FRACTION_THRESHOLD
        )
        localization_gate = bool(
            slope_ratio is not None
            and slope_ratio >= LOCALIZED_SLOPE_RATIO_THRESHOLD
        )
        passes = relative_gate and absolute_gate and head_gate and localization_gate
        result.append(
            {
                "layer_id": _integer(layer_value),
                "selector_id": selector_id,
                "best_from_budget": _integer(best["from_budget"]),
                "best_to_budget": _integer(best["to_budget"]),
                "best_relative_jump_test": best_relative,
                "best_absolute_jump_test": best_absolute,
                "positive_head_fraction": positive_fraction,
                "outside_median_absolute_slope": outside_slope,
                "localized_slope_ratio": slope_ratio,
                "maximum_absolute_one_step_change": max(all_changes, default=0.0),
                "relative_jump_gate": relative_gate,
                "absolute_direction_gate": absolute_gate,
                "positive_head_gate": head_gate,
                "localized_slope_gate": localization_gate,
                "passes_real_jump_gate": passes,
            }
        )
    return sorted(result, key=lambda row: int(row["layer_id"]))


def _correlation_from_rows(
    rows: Sequence[Mapping[str, object]], left_field: str, right_field: str
) -> Optional[float]:
    pairs = [
        (left, right)
        for row in rows
        for left, right in [
            (_row_metric(row, left_field), _row_metric(row, right_field))
        ]
        if left is not None and right is not None
    ]
    return _spearman(
        [left for left, _ in pairs], [right for _, right in pairs]
    )


def _paired_selector_dense_spearman(
    rows: Sequence[Mapping[str, object]], frozen_selector: str
) -> Optional[float]:
    indexed = {
        (
            _integer(row["layer_id"]),
            _integer(row["budget_tokens"]),
            str(row["selector_id"]),
        ): _row_metric(row, "joint_tax_relative_test")
        for row in rows
        if 8 <= _integer(row["budget_tokens"]) <= 12
    }
    pairs = []
    for layer, budget, selector in indexed:
        if selector != MASS_SELECTOR:
            continue
        mass = indexed[(layer, budget, MASS_SELECTOR)]
        frozen = indexed.get((layer, budget, frozen_selector))
        if mass is not None and frozen is not None:
            pairs.append((mass, frozen))
    return _spearman(
        [left for left, _ in pairs], [right for _, right in pairs]
    )


def _paired_jump_difference_at_events(
    rows: Sequence[Mapping[str, object]],
    frozen_selector: str,
    events: Sequence[Mapping[str, object]],
) -> Optional[float]:
    indexed = {
        (
            _integer(row["layer_id"]),
            _integer(row["from_budget"]),
            str(row["selector_id"]),
        ): _row_metric(row, "joint_tax_relative_test_jump")
        for row in rows
        if row.get("beta_regime") == "shared_beta"
    }
    differences = []
    for event in events:
        layer = int(event["layer_id"])
        start = int(event["best_from_budget"])
        frozen = indexed.get((layer, start, frozen_selector))
        mass = indexed.get((layer, start, MASS_SELECTOR))
        if frozen is not None and mass is not None:
            differences.append(frozen - mass)
    return median(differences) if differences else None


def _classify_selector_signal(
    *,
    frozen_pass: bool,
    mass_pass: bool,
    local_curve_spearman: Optional[float],
    paired_jump_difference: Optional[float],
) -> str:
    if (
        frozen_pass
        and not mass_pass
        and paired_jump_difference is not None
        and paired_jump_difference >= SELECTOR_DIFFERENCE_THRESHOLD
    ):
        return "frozen_specific_candidate"
    if (frozen_pass and mass_pass) or (
        local_curve_spearman is not None
        and local_curve_spearman >= SELECTOR_SPEARMAN_THRESHOLD
    ):
        return "selector_independent"
    return "inconclusive"


def _hard_control_layer_differences(
    rows: Sequence[Mapping[str, object]],
    events: Sequence[Mapping[str, object]],
    control_layer: Optional[int],
    selector_id: str,
    metric: str,
) -> List[Dict[str, object]]:
    if control_layer is None:
        return []
    indexed = {
        (
            _integer(row["layer_id"]),
            _integer(row["from_budget"]),
            _integer(row["to_budget"]),
        ): _row_metric(row, metric)
        for row in rows
        if row.get("selector_id") == selector_id
        and row.get("beta_regime") == "shared_beta"
    }
    result = []
    for event in events:
        layer = int(event["layer_id"])
        start = int(event["best_from_budget"])
        stop = int(event["best_to_budget"])
        hard_value = indexed.get((layer, start, stop))
        control_value = indexed.get((control_layer, start, stop))
        result.append(
            {
                "layer_id": layer,
                "control_layer_id": control_layer,
                "from_budget": start,
                "to_budget": stop,
                "hard_value": hard_value,
                "control_value": control_value,
                "hard_minus_control": (
                    None
                    if hard_value is None or control_value is None
                    else hard_value - control_value
                ),
            }
        )
    return result


def _mechanism_decision(
    layer_rows: Sequence[Mapping[str, object]],
    frozen_selector: str,
    selected_events: Sequence[Mapping[str, object]] = (),
    control_layer: Optional[int] = None,
) -> Dict[str, object]:
    primary = [
        row
        for row in layer_rows
        if row.get("selector_id") == frozen_selector
        and row.get("beta_regime") == "shared_beta"
    ]
    mechanism_rho = _correlation_from_rows(
        primary,
        "p_full_relative_target",
        # l_output is SSE / target SSE, so this absolute loss increment is
        # on the same normalization as p_full_relative_target.
        "shared_value_increment_absolute_fit_high",
    )
    selector_mechanism_rho = {
        selector_id: _correlation_from_rows(
            [
                row
                for row in layer_rows
                if row.get("selector_id") == selector_id
                and row.get("beta_regime") == "shared_beta"
            ],
            "p_full_relative_target",
            "shared_value_increment_absolute_fit_high",
        )
        for selector_id in sorted(
            {str(row["selector_id"]) for row in layer_rows}
        )
    }
    condition_rho = _correlation_from_rows(
        primary,
        "conditional_prefix_log10_condition_number",
        "p_full_relative_target",
    )
    normalization = [
        value
        for row in primary
        for value in [_row_metric(row, "shapley_normalization_fraction")]
        if value is not None
    ]
    suffix = [
        value
        for row in primary
        for value in [_row_metric(row, "shapley_suffix_competition_fraction")]
        if value is not None
    ]
    normalization_median = median(normalization) if normalization else None
    suffix_median = median(suffix) if suffix else None
    if normalization_median is not None and normalization_median >= 0.6:
        attribution = "normalization_dominated"
    elif suffix_median is not None and suffix_median >= 0.6:
        attribution = "suffix_competition_dominated"
    else:
        attribution = "mixed"

    by_key = {
        (
            _integer(row["layer_id"]),
            str(row["selector_id"]),
            _integer(row["from_budget"]),
            str(row["beta_regime"]),
        ): _row_metric(row, "p_full_relative_target")
        for row in layer_rows
        if row.get("selector_id") == frozen_selector
    }
    retained = []
    for layer, selector, start, regime in by_key:
        if regime != "shared_beta":
            continue
        shared = by_key[(layer, selector, start, "shared_beta")]
        zero = by_key.get((layer, selector, start, "zero_beta"))
        if shared is not None and zero is not None and shared > 1e-12:
            retained.append(zero / shared)
    zero_retained = median(retained) if retained else None
    if zero_retained is None:
        beta_boundary = "unavailable"
    elif zero_retained >= 0.5:
        beta_boundary = "intrinsic_softmax_key_geometry_supported"
    elif zero_retained < 0.25:
        beta_boundary = "fitted_beta_routing_amplified"
    else:
        beta_boundary = "inconclusive"

    qtest_penalties = [
        value
        for row in primary
        for value in [
            _row_metric(row, "valid_frozen_prefix_residual_penalty_test")
        ]
        if value is not None
    ]
    qtest_penalty_median = median(qtest_penalties) if qtest_penalties else None
    pfull_hard_control = _hard_control_layer_differences(
        layer_rows,
        selected_events,
        control_layer,
        frozen_selector,
        "p_full_relative_target",
    )
    qtest_hard_control = _hard_control_layer_differences(
        layer_rows,
        selected_events,
        control_layer,
        frozen_selector,
        "valid_frozen_prefix_residual_penalty_test",
    )

    def all_positive(comparisons: Sequence[Mapping[str, object]]) -> Optional[bool]:
        if not comparisons:
            return None
        differences = [row.get("hard_minus_control") for row in comparisons]
        if any(value is None for value in differences):
            return False
        return all(float(value) > 0.0 for value in differences)

    pfull_hard_control_gate = all_positive(pfull_hard_control)
    qtest_hard_control_gate = all_positive(qtest_hard_control)
    return {
        "pfull_vs_shared_value_tax_fit_spearman": mechanism_rho,
        "pfull_vs_shared_value_tax_fit_spearman_by_selector": (
            selector_mechanism_rho
        ),
        "mechanism_correlation_gate": bool(
            mechanism_rho is not None
            and mechanism_rho >= MECHANISM_SPEARMAN_THRESHOLD
        ),
        "condition_vs_pfull_spearman": condition_rho,
        "conditioning_amplifier": bool(
            condition_rho is not None
            and condition_rho >= CONDITION_SPEARMAN_THRESHOLD
        ),
        "median_shapley_normalization_fraction": normalization_median,
        "median_shapley_suffix_competition_fraction": suffix_median,
        "mechanism_attribution": attribution,
        "median_zero_beta_retained_pfull_fraction": zero_retained,
        "beta_boundary": beta_boundary,
        "median_valid_frozen_prefix_penalty_test": qtest_penalty_median,
        "heldout_direction_supported": bool(
            qtest_penalty_median is not None and qtest_penalty_median > 0.0
        ),
        "hard_control_pfull_comparisons": pfull_hard_control,
        "hard_control_pfull_direction_supported": pfull_hard_control_gate,
        "hard_control_qtest_penalty_comparisons": qtest_hard_control,
        "hard_control_qtest_direction_supported": qtest_hard_control_gate,
        "frozen_selector": frozen_selector,
    }


def _confirmation_article_support(
    article_rows: Sequence[Mapping[str, object]],
    selected_layers: Sequence[Mapping[str, object]],
    frozen_selector: str,
) -> Dict[str, object]:
    per_layer: List[Dict[str, object]] = []
    for selected in selected_layers:
        layer = int(selected["layer_id"])
        start = int(selected["best_from_budget"])
        stop = int(selected["best_to_budget"])
        rows = [
            row
            for row in article_rows
            if _integer(row["layer_id"]) == layer
            and row.get("selector_id") == frozen_selector
            and row.get("beta_regime") == "shared_beta"
            and _integer(row["from_budget"]) == start
            and _integer(row["to_budget"]) == stop
        ]
        values = [
            value
            for row in rows
            for value in [
                _optional_float(
                    row.get("seed_median_joint_tax_relative_test_jump")
                )
            ]
            if value is not None
        ]
        per_layer.append(
            {
                "layer_id": layer,
                "from_budget": start,
                "to_budget": stop,
                "article_count": len(values),
                "positive_article_count": sum(value > 0.0 for value in values),
                "at_least_3_of_4_articles_positive": len(values) == 4
                and sum(value > 0.0 for value in values) >= 3,
            }
        )
    return {
        "per_layer": per_layer,
        "all_transition_hard_layers_confirmed": bool(per_layer)
        and all(row["at_least_3_of_4_articles_positive"] for row in per_layer),
    }


def _confirmation_hard_control_support(
    article_rows: Sequence[Mapping[str, object]],
    selected_layers: Sequence[Mapping[str, object]],
    control_layer: int,
    frozen_selector: str,
    metric: str,
) -> Dict[str, object]:
    selected_rows = [
        row
        for row in article_rows
        if row.get("selector_id") == frozen_selector
        and row.get("beta_regime") == "shared_beta"
    ]
    indexed = {
        (
            row.get("sample_id"),
            row.get("dataset_index"),
            _integer(row["layer_id"]),
            _integer(row["from_budget"]),
            _integer(row["to_budget"]),
        ): _optional_float(row.get(f"seed_median_{metric}"))
        for row in selected_rows
    }
    per_layer = []
    for event in selected_layers:
        layer = int(event["layer_id"])
        start = int(event["best_from_budget"])
        stop = int(event["best_to_budget"])
        differences = []
        article_keys = {
            (row.get("sample_id"), row.get("dataset_index"))
            for row in selected_rows
            if _integer(row["layer_id"]) == layer
            and _integer(row["from_budget"]) == start
            and _integer(row["to_budget"]) == stop
        }
        for sample_id, dataset_index in article_keys:
            hard_value = indexed.get(
                (sample_id, dataset_index, layer, start, stop)
            )
            control_value = indexed.get(
                (sample_id, dataset_index, control_layer, start, stop)
            )
            if hard_value is not None and control_value is not None:
                differences.append(hard_value - control_value)
        per_layer.append(
            {
                "layer_id": layer,
                "control_layer_id": control_layer,
                "from_budget": start,
                "to_budget": stop,
                "paired_article_count": len(differences),
                "positive_hard_minus_control_article_count": sum(
                    value > 0.0 for value in differences
                ),
                "at_least_3_of_4_articles_hard_above_control": (
                    len(differences) == 4
                    and sum(value > 0.0 for value in differences) >= 3
                ),
            }
        )
    return {
        "metric": metric,
        "per_layer": per_layer,
        "all_transition_hard_layers_confirmed": bool(per_layer)
        and all(
            row["at_least_3_of_4_articles_hard_above_control"]
            for row in per_layer
        ),
    }


def _confirmation_command(
    discovery: Mapping[str, object], selected_layers: Sequence[int]
) -> Tuple[str, str]:
    config = discovery["config"]
    args = dict(config.get("arguments") or {})
    layer_csv = ",".join(str(value) for value in selected_layers)
    output_dir = Path(discovery["run_dir"]).parent / (
        f"value_transition_confirmation_l{layer_csv.replace(',', '_')}_a1_4_s1_2_v1"
    )
    weights = args.get("budget_weights") or [1.0 for _ in config["budgets"]]
    command = [
        "python",
        "scripts/run_output_greedy_audit.py",
        "--model-name",
        str(args.get("model_name")),
        "--dataset",
        str(args.get("dataset", "quality")),
        "--start-article",
        "1",
        "--n-articles",
        "4",
        "--questions-per-article",
        str(args.get("questions_per_article", 3)),
        "--question-seed",
        str(args.get("question_seed", 0)),
        "--seeds",
        "1,2",
        "--layers",
        layer_csv,
        "--kv-heads",
        "all",
        "--query-config",
        str(args.get("query_config", "repeat")),
        "--queries-per-kv-head",
        str(args.get("queries_per_kv_head", 2048)),
        "--budgets",
        ",".join(str(value) for value in config["budgets"]),
        "--vp-joint-budget",
        "--joint-selectors",
        ",".join(str(value) for value in config["selector_kinds"]),
        "--joint-fit-modes",
        ",".join(str(value) for value in config["fit_modes"]),
        "--budget-weights",
        ",".join(f"{float(value):.17g}" for value in weights),
        "--joint-value-transition-audit",
        "--joint-eval-budgets",
        ",".join(str(value) for value in config["evaluation_budgets"]),
        "--value-transition-beta-regimes",
        ",".join(str(value) for value in config["value_transition_beta_regimes"]),
        "--candidate-pool-size",
        str(args.get("candidate_pool_size", 32)),
        "--nnls-iters",
        "0",
        "--device",
        str(args.get("device") or "cuda"),
        "--dtype",
        str(args.get("dtype", "bfloat16")),
        "--output-dir",
        str(output_dir),
    ]
    standalone = {"--vp-joint-budget", "--joint-value-transition-audit"}
    lines = [
        f"{shlex.quote(command[0])} {shlex.quote(command[1])}"
    ]
    index = 2
    while index < len(command):
        option = command[index]
        if option in standalone:
            lines.append(option)
            index += 1
        else:
            lines.append(
                f"{shlex.quote(option)} {shlex.quote(command[index + 1])}"
            )
            index += 2
    return " \\\n  ".join(lines), str(output_dir)


def _plot_optional(
    output_dir: Path,
    dense_summary: Sequence[Mapping[str, object]],
    transition_summary: Sequence[Mapping[str, object]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"[warning] matplotlib unavailable; plots skipped: {exc}")
        return
    frozen = _frozen_selector(dense_summary)
    figure, axis = plt.subplots(figsize=(9, 5))
    for layer in sorted({_integer(row["layer_id"]) for row in dense_summary}):
        rows = sorted(
            (
                row
                for row in dense_summary
                if _integer(row["layer_id"]) == layer
                and row.get("selector_id") == frozen
            ),
            key=lambda row: _integer(row["budget_tokens"]),
        )
        axis.plot(
            [_integer(row["budget_tokens"]) for row in rows],
            [
                100.0
                * float(row["article_median_joint_tax_relative_test"])
                for row in rows
            ],
            marker="o",
            label=f"L{layer}",
        )
    axis.set_xlabel("Budget tokens")
    axis.set_ylabel("Joint Q-test tax (%)")
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "dense_joint_tax_curves.png", dpi=180)
    plt.close(figure)

    primary = [
        row
        for row in transition_summary
        if row.get("selector_id") == frozen
        and row.get("beta_regime") == "shared_beta"
        and _integer(row["from_budget"]) in WINDOW_STARTS
    ]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        [float(row["article_median_p_full_relative_target"]) for row in primary],
        [
            float(row["article_median_shared_value_increment_absolute_fit_high"])
            for row in primary
        ],
        s=18,
    )
    axis.set_xlabel("Frozen-prefix penalty / target SSE")
    axis.set_ylabel("Shared-Value fit tax")
    figure.tight_layout()
    figure.savefig(output_dir / "pfull_vs_shared_value_tax.png", dpi=180)
    plt.close(figure)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    discovery = _load_run(args.discovery_run_dir, "discovery")
    confirmation = (
        None
        if args.confirmation_run_dir is None
        else _load_run(args.confirmation_run_dir, "confirmation")
    )
    if confirmation is not None:
        _validate_compatible(discovery, confirmation)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    discovery_dense = _dense_layer_summary(discovery["dense"], "discovery")
    discovery_transitions, _ = _transition_hierarchy(
        discovery["transitions"], "discovery"
    )
    all_summary = [*discovery_dense, *discovery_transitions]
    confirmation_dense: List[Dict[str, object]] = []
    confirmation_transitions: List[Dict[str, object]] = []
    confirmation_articles: List[Dict[str, object]] = []
    if confirmation is not None:
        confirmation_dense = _dense_layer_summary(
            confirmation["dense"], "confirmation"
        )
        all_summary.extend(confirmation_dense)
        confirmation_transitions, confirmation_articles = _transition_hierarchy(
            confirmation["transitions"], "confirmation"
        )
        all_summary.extend(confirmation_transitions)
    _write_csv(output_dir / "value_transition_summary.csv", all_summary)

    frozen_selector = _frozen_selector(discovery_transitions)
    if not any(
        row.get("selector_id") == MASS_SELECTOR
        for row in discovery_transitions
    ):
        raise ValueError("discovery analysis requires the mass_omp control")
    jump_scores = _layer_jump_scores(discovery_transitions, frozen_selector)
    passing = [row for row in jump_scores if row["passes_real_jump_gate"]]
    if len(jump_scores) < 3:
        raise ValueError(
            "Value-transition analysis requires at least three layers "
            "to select two transition-hard layers and one control"
        )

    def jump_value(row: Mapping[str, object]) -> float:
        value = _optional_float(row.get("best_relative_jump_test"))
        return -math.inf if value is None else value

    hard = sorted(
        jump_scores,
        key=lambda row: (
            -jump_value(row),
            int(row["layer_id"]),
        ),
    )[:2]
    hard_ids = {int(row["layer_id"]) for row in hard}
    control_candidates = [
        row for row in jump_scores if int(row["layer_id"]) not in hard_ids
    ]
    control = min(
        control_candidates,
        key=lambda row: (
            float(row["maximum_absolute_one_step_change"]),
            int(row["layer_id"]),
        ),
    )
    selected_ids = [int(row["layer_id"]) for row in hard] + [
        int(control["layer_id"])
    ]
    if confirmation is not None:
        _validate_confirmation_scope(confirmation, selected_ids)
    confirmation_command, confirmation_output_dir = _confirmation_command(
        discovery, selected_ids
    )
    replication_plan = {
        "run_confirmation": bool(passing) and confirmation is None,
        "stop_reason": (
            "no_real_dense_transition_jump"
            if not passing
            else (
                "confirmation_already_supplied"
                if confirmation is not None
                else None
            )
        ),
        "transition_hard_layers": [int(row["layer_id"]) for row in hard],
        "control_layer": int(control["layer_id"]),
        "validation_layers": selected_ids,
        "confirmation_articles": [1, 2, 3, 4],
        "confirmation_seeds": [1, 2],
        "confirmation_output_dir": confirmation_output_dir,
        "confirmation_command": (
            confirmation_command
            if passing and confirmation is None
            else None
        ),
    }
    (output_dir / "replication_plan.json").write_text(
        json.dumps(replication_plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    confirmation_support = None
    confirmation_mechanism = None
    if confirmation is not None:
        confirmation_support = _confirmation_article_support(
            confirmation_articles, hard, frozen_selector
        )
        confirmation_mechanism = {
            "pfull_hard_vs_control": _confirmation_hard_control_support(
                confirmation_articles,
                hard,
                int(control["layer_id"]),
                frozen_selector,
                "p_full_relative_target",
            ),
            "qtest_penalty_hard_vs_control": (
                _confirmation_hard_control_support(
                    confirmation_articles,
                    hard,
                    int(control["layer_id"]),
                    frozen_selector,
                    "valid_frozen_prefix_residual_penalty_test",
                )
            ),
        }

    mechanism = _mechanism_decision(
        discovery_transitions,
        frozen_selector,
        selected_events=hard,
        control_layer=int(control["layer_id"]),
    )
    discovery_mechanism_gate = bool(
        passing
        and mechanism["mechanism_correlation_gate"]
        and mechanism["hard_control_pfull_direction_supported"]
        and mechanism["hard_control_qtest_direction_supported"]
    )
    if not discovery_mechanism_gate:
        mechanism_status = "rejected_by_discovery"
    elif confirmation is None:
        mechanism_status = "candidate_pending_confirmation"
    else:
        mechanism_confirmation_gate = bool(
            confirmation_support
            and confirmation_support["all_transition_hard_layers_confirmed"]
            and confirmation_mechanism[
                "pfull_hard_vs_control"
            ]["all_transition_hard_layers_confirmed"]
            and confirmation_mechanism[
                "qtest_penalty_hard_vs_control"
            ]["all_transition_hard_layers_confirmed"]
        )
        mechanism_status = (
            "supported"
            if mechanism_confirmation_gate
            else "rejected_by_confirmation"
        )
    mechanism["confirmation"] = confirmation_mechanism
    mechanism["status"] = mechanism_status
    mechanism["hypothesis_supported"] = mechanism_status == "supported"

    mass_jump_scores = _layer_jump_scores(
        discovery_transitions, MASS_SELECTOR
    )
    mass_passing = [
        row for row in mass_jump_scores if row["passes_real_jump_gate"]
    ]
    selector_rho = _paired_selector_dense_spearman(
        discovery_dense, frozen_selector
    )
    selector_difference = _paired_jump_difference_at_events(
        discovery_transitions,
        frozen_selector,
        passing,
    )
    both_selectors_pass = bool(passing) and bool(mass_passing)
    selector_classification = _classify_selector_signal(
        frozen_pass=bool(passing),
        mass_pass=bool(mass_passing),
        local_curve_spearman=selector_rho,
        paired_jump_difference=selector_difference,
    )
    confirmation_selector = None
    if confirmation is not None:
        confirmation_frozen_scores = _layer_jump_scores(
            confirmation_transitions, frozen_selector
        )
        confirmation_mass_scores = _layer_jump_scores(
            confirmation_transitions, MASS_SELECTOR
        )
        confirmation_frozen_passing = [
            row
            for row in confirmation_frozen_scores
            if row["passes_real_jump_gate"]
        ]
        confirmation_mass_passing = [
            row
            for row in confirmation_mass_scores
            if row["passes_real_jump_gate"]
        ]
        confirmation_selector_rho = _paired_selector_dense_spearman(
            confirmation_dense, frozen_selector
        )
        confirmation_selector_difference = (
            _paired_jump_difference_at_events(
                confirmation_transitions,
                frozen_selector,
                hard,
            )
        )
        confirmation_selector = {
            "frozen_real_jump_layers": [
                int(row["layer_id"])
                for row in confirmation_frozen_passing
            ],
            "mass_real_jump_layers": [
                int(row["layer_id"])
                for row in confirmation_mass_passing
            ],
            "local_dense_curve_spearman": confirmation_selector_rho,
            "median_frozen_minus_mass_jump_at_discovery_events": (
                confirmation_selector_difference
            ),
            "classification": _classify_selector_signal(
                frozen_pass=bool(confirmation_frozen_passing),
                mass_pass=bool(confirmation_mass_passing),
                local_curve_spearman=confirmation_selector_rho,
                paired_jump_difference=confirmation_selector_difference,
            ),
        }

    jump_classification = (
        (
            "real_localized_transition_candidate"
            if confirmation is None
            else (
                "confirmed_real_localized_transition"
                if confirmation_support
                and confirmation_support[
                    "all_transition_hard_layers_confirmed"
                ]
                else "localized_transition_failed_confirmation"
            )
        )
        if passing
        else (
            "relative_denominator_artifact"
            if any(
                row["relative_jump_gate"]
                and row["positive_head_gate"]
                and row["localized_slope_gate"]
                and not row["absolute_direction_gate"]
                for row in jump_scores
            )
            else "sparse_budget_grid_artifact"
        )
    )
    decision = {
        "jump_classification": jump_classification,
        "frozen_selector": frozen_selector,
        "layer_jump_scores": jump_scores,
        "mass_layer_jump_scores": mass_jump_scores,
        "real_jump_layers": [int(row["layer_id"]) for row in passing],
        "mass_real_jump_layers": [
            int(row["layer_id"]) for row in mass_passing
        ],
        "selector_local_dense_curve_spearman": selector_rho,
        "median_frozen_minus_mass_jump_at_frozen_events": selector_difference,
        "both_selectors_pass_transition_gate": both_selectors_pass,
        "selector_classification": selector_classification,
        "selector_confirmation": confirmation_selector,
        "mechanism": mechanism,
        "confirmation": confirmation_support,
        "replication": replication_plan,
        "thresholds": {
            "relative_one_step_jump": JUMP_RELATIVE_THRESHOLD,
            "positive_head_fraction": POSITIVE_HEAD_FRACTION_THRESHOLD,
            "localized_slope_ratio": LOCALIZED_SLOPE_RATIO_THRESHOLD,
            "selector_difference": SELECTOR_DIFFERENCE_THRESHOLD,
            "selector_spearman": SELECTOR_SPEARMAN_THRESHOLD,
            "mechanism_spearman": MECHANISM_SPEARMAN_THRESHOLD,
            "condition_spearman": CONDITION_SPEARMAN_THRESHOLD,
            "confirmation_positive_articles": 3,
            "confirmation_article_count": 4,
        },
    }
    (output_dir / "value_transition_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.skip_plots:
        _plot_optional(output_dir, discovery_dense, discovery_transitions)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
