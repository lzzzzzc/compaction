#!/usr/bin/env python
"""Analyze layer-by-budget Elastic tax summaries and select validation layers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


PRIMARY_SELECTOR = "mass_omp"
PRIMARY_METRIC = "article_median_relative_delta_joint_test"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build layer difficulty rankings, representative-layer choices, "
            "decision diagnostics, and plots from layer_budget_tax_summary.csv."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary", type=Path)
    source.add_argument("--method-records", type=Path, nargs="+")
    parser.add_argument(
        "--run-configs",
        type=Path,
        nargs="+",
        help=(
            "Optional run_config.json files aligned with --method-records; "
            "scientific settings must match before records are merged."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--primary-selector", default=PRIMARY_SELECTOR)
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def _optional_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _load_summary(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if not rows:
        raise ValueError(f"summary contains no rows: {path}")
    return rows


def _load_csv_rows(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _compatibility_signature(config: Mapping[str, object]) -> Dict[str, object]:
    arguments = dict(config.get("arguments") or {})
    return {
        "model_name": arguments.get("model_name"),
        "dataset": arguments.get("dataset"),
        "questions_per_article": arguments.get("questions_per_article"),
        "question_seed": arguments.get("question_seed"),
        "query_config": arguments.get("query_config"),
        "queries_per_kv_head": arguments.get("queries_per_kv_head"),
        "budgets": config.get("budgets", arguments.get("budgets")),
        "budget_weights": config.get(
            "normalized_budget_weights", arguments.get("budget_weights")
        ),
        "candidate_pool_size": arguments.get("candidate_pool_size"),
        "dtype": arguments.get("dtype"),
    }


def _validate_run_configs(paths: Sequence[Path]) -> None:
    signatures = []
    for path in paths:
        config = json.loads(path.read_text(encoding="utf-8"))
        signatures.append((path, _compatibility_signature(config)))
    reference_path, reference = signatures[0]
    for path, signature in signatures[1:]:
        if signature != reference:
            differing = sorted(
                key for key in reference if reference[key] != signature[key]
            )
            raise ValueError(
                "incompatible run configs for record reuse: "
                f"{reference_path} vs {path}; differing fields={differing}"
            )


def _merge_method_records(paths: Sequence[Path]) -> List[Dict[str, object]]:
    key_names = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
        "selector_id",
        "fit_mode",
        "budget_tokens",
    )
    comparison_names = (
        "support_hash",
        "qfit_digest",
        "l_output_fit",
        "l_output_test",
    )
    merged: Dict[Tuple[object, ...], Dict[str, object]] = {}
    for path in paths:
        for row in _load_csv_rows(path):
            key = tuple(row.get(name) for name in key_names)
            previous = merged.get(key)
            if previous is None:
                merged[key] = row
                continue
            if any(previous.get(name) != row.get(name) for name in comparison_names):
                raise ValueError(
                    f"conflicting duplicate method record key={key} in {path}"
                )
    return list(merged.values())


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        for original_index, _ in indexed[index:end]:
            ranks[original_index] = average_rank
        index = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (l_value - left_mean) * (r_value - right_mean)
        for l_value, r_value in zip(left, right)
    )
    left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left))
    right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right))
    if left_scale == 0 or right_scale == 0:
        return None
    return numerator / (left_scale * right_scale)


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    return _pearson(_average_ranks(left), _average_ranks(right))


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _layer_budget_rows(
    rows: Sequence[Mapping[str, object]], selector_id: str
) -> List[Dict[str, object]]:
    selected = []
    for row in rows:
        if row.get("record_level") != "layer_budget_summary":
            continue
        if row.get("selector_id") != selector_id:
            continue
        value = _optional_float(row.get(PRIMARY_METRIC))
        if value is None:
            continue
        selected.append(
            {
                **row,
                "layer_id": int(row["layer_id"]),
                "budget_tokens": int(row["budget_tokens"]),
                PRIMARY_METRIC: value,
            }
        )
    return selected


def _rank_layers(
    rows: Sequence[Mapping[str, object]], selector_id: str
) -> List[Dict[str, object]]:
    layer_rows = [
        row
        for row in rows
        if row.get("record_level") == "layer_summary"
        and row.get("selector_id") == selector_id
    ]
    ranking = []
    for row in layer_rows:
        worst = _optional_float(
            row.get("worst_prefix_relative_delta_joint_test")
        )
        max_abs = _optional_float(
            row.get("max_abs_prefix_relative_delta_joint_test")
        )
        crossover = _optional_float(
            row.get("crossover_range_relative_delta_joint_test")
        )
        low = _optional_float(
            row.get("low_budget_median_relative_delta_joint_test")
        )
        high = _optional_float(
            row.get("high_budget_median_relative_delta_joint_test")
        )
        if None in (worst, max_abs, crossover, low, high):
            continue
        ranking.append(
            {
                "selector_id": selector_id,
                "layer_id": int(row["layer_id"]),
                "worst_prefix_tax": worst,
                "worst_prefix_tax_pct": 100.0 * worst,
                "max_abs_prefix_tax": max_abs,
                "max_abs_prefix_tax_pct": 100.0 * max_abs,
                "crossover_range": crossover,
                "crossover_range_pct": 100.0 * crossover,
                "low_budget_median_tax": low,
                "low_budget_median_tax_pct": 100.0 * low,
                "high_budget_median_tax": high,
                "high_budget_median_tax_pct": 100.0 * high,
                "affected_budget_count": int(
                    float(row.get("affected_budget_count_1pct_75pct_heads") or 0)
                ),
            }
        )
    ranking.sort(key=lambda row: (-float(row["worst_prefix_tax"]), int(row["layer_id"])))
    for index, row in enumerate(ranking, start=1):
        row["difficulty_rank"] = index
    return ranking


def _representatives(ranking: Sequence[Mapping[str, object]]) -> Dict[str, List[int]]:
    hard = sorted(
        ranking,
        key=lambda row: (-float(row["worst_prefix_tax"]), int(row["layer_id"])),
    )[:2]
    selected = {int(row["layer_id"]) for row in hard}
    easy_candidates = [row for row in ranking if int(row["layer_id"]) not in selected]
    easy = sorted(
        easy_candidates,
        key=lambda row: (float(row["max_abs_prefix_tax"]), int(row["layer_id"])),
    )[:2]
    selected.update(int(row["layer_id"]) for row in easy)
    crossover_candidates = [
        row for row in ranking if int(row["layer_id"]) not in selected
    ]
    crossover = sorted(
        crossover_candidates,
        key=lambda row: (-float(row["crossover_range"]), int(row["layer_id"])),
    )[:2]
    result = {
        "hard": [int(row["layer_id"]) for row in hard],
        "easy": [int(row["layer_id"]) for row in easy],
        "crossover": [int(row["layer_id"]) for row in crossover],
    }
    result["validation_layers"] = sorted(
        result["hard"] + result["easy"] + result["crossover"]
    )
    return result


def _selector_similarity(
    rows: Sequence[Mapping[str, object]], left: str, right: str
) -> Optional[float]:
    by_selector: Dict[str, Dict[Tuple[int, int], float]] = {}
    for selector in (left, right):
        by_selector[selector] = {
            (int(row["layer_id"]), int(row["budget_tokens"])): float(
                row[PRIMARY_METRIC]
            )
            for row in _layer_budget_rows(rows, selector)
        }
    common = sorted(set(by_selector[left]) & set(by_selector[right]))
    return _spearman(
        [by_selector[left][key] for key in common],
        [by_selector[right][key] for key in common],
    )


def _decision(
    all_rows: Sequence[Mapping[str, object]],
    ranking: Sequence[Mapping[str, object]],
    selector_id: str,
) -> Dict[str, object]:
    affected_count = sum(int(row["affected_budget_count"]) >= 2 for row in ranking)
    affected_fraction = affected_count / len(ranking) if ranking else 0.0
    if affected_fraction >= 0.8:
        prevalence = "candidate_universal_sharing_problem"
    elif affected_fraction <= 0.3:
        prevalence = "candidate_sparse_hard_layer_problem"
    else:
        prevalence = "candidate_mixed_layer_problem"

    low = [float(row["low_budget_median_tax"]) for row in ranking]
    high = [float(row["high_budget_median_tax"]) for row in ranking]
    low_high_spearman = _spearman(low, high)
    layer_budget_interaction = (
        low_high_spearman is not None and low_high_spearman < 0.7
    )

    layer_budget = _layer_budget_rows(all_rows, selector_id)
    beta_values = [
        value
        for row in layer_budget
        if (value := _optional_float(
            row.get("article_median_relative_delta_beta_test")
        ))
        is not None
    ]
    value_values = [
        value
        for row in layer_budget
        if (value := _optional_float(
            row.get("article_median_relative_delta_value_test")
        ))
        is not None
    ]
    beta_median = median(beta_values) if beta_values else None
    value_median = median(value_values) if value_values else None
    if beta_median is None or value_median is None:
        sharing_driver = "insufficient_data"
    elif value_median > 0 and value_median >= 1.5 * max(beta_median, 1e-12):
        sharing_driver = "value_dominated"
    elif beta_median > 0 and beta_median >= 1.5 * max(value_median, 1e-12):
        sharing_driver = "beta_dominated"
    else:
        sharing_driver = "mixed_or_coupled"

    selectors = sorted(
        {
            str(row.get("selector_id"))
            for row in all_rows
            if row.get("record_level") == "layer_budget_summary"
        }
    )
    selector_agreement = None
    if len(selectors) >= 2:
        selector_agreement = _selector_similarity(
            all_rows, selectors[0], selectors[1]
        )

    return {
        "primary_selector": selector_id,
        "layer_count": len(ranking),
        "affected_layer_count": affected_count,
        "affected_layer_fraction": affected_fraction,
        "prevalence_classification": prevalence,
        "low_high_budget_rank_spearman": low_high_spearman,
        "layer_budget_interaction": layer_budget_interaction,
        "median_relative_beta_tax_test": beta_median,
        "median_relative_value_tax_test": value_median,
        "sharing_driver": sharing_driver,
        "available_selectors": selectors,
        "selector_layer_budget_spearman": selector_agreement,
        "selector_independent_signal": (
            selector_agreement is not None and selector_agreement >= 0.7
        ),
        "thresholds": {
            "affected_tax": 0.01,
            "affected_positive_head_fraction": 0.75,
            "affected_budget_count": 2,
            "universal_layer_fraction": 0.8,
            "sparse_layer_fraction": 0.3,
            "interaction_spearman": 0.7,
            "selector_agreement_spearman": 0.7,
        },
    }


def _plot(
    rows: Sequence[Mapping[str, object]], selector_id: str, output_dir: Path
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"[warning] matplotlib unavailable; plots skipped: {exc}", file=sys.stderr)
        return

    selected = _layer_budget_rows(rows, selector_id)
    layers = sorted({int(row["layer_id"]) for row in selected})
    budgets = sorted({int(row["budget_tokens"]) for row in selected})
    lookup = {
        (int(row["layer_id"]), int(row["budget_tokens"])): row
        for row in selected
    }

    matrix = [
        [100.0 * float(lookup[(layer, budget)][PRIMARY_METRIC]) for budget in budgets]
        for layer in layers
    ]
    fig, axis = plt.subplots(figsize=(8, max(5, 0.22 * len(layers))))
    image = axis.imshow(matrix, aspect="auto", cmap="coolwarm")
    axis.set_xticks(range(len(budgets)), budgets)
    axis.set_yticks(range(len(layers)), layers)
    axis.set_xlabel("Budget tokens")
    axis.set_ylabel("Layer")
    axis.set_title(f"Q-test joint Elastic tax (%) — {selector_id}")
    fig.colorbar(image, ax=axis, label="Relative tax (%)")
    fig.tight_layout()
    fig.savefig(output_dir / "joint_tax_heatmap_qtest.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 6))
    for layer in layers:
        values = [100.0 * float(lookup[(layer, budget)][PRIMARY_METRIC]) for budget in budgets]
        q25 = [
            100.0
            * float(
                lookup[(layer, budget)][
                    "article_median_head_q25_relative_delta_joint_test"
                ]
            )
            for budget in budgets
        ]
        q75 = [
            100.0
            * float(
                lookup[(layer, budget)][
                    "article_median_head_q75_relative_delta_joint_test"
                ]
            )
            for budget in budgets
        ]
        line = axis.plot(
            budgets,
            values,
            marker="o",
            linewidth=1.0,
            alpha=0.7,
            label=str(layer),
        )[0]
        axis.fill_between(
            budgets, q25, q75, color=line.get_color(), alpha=0.06, linewidth=0
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Budget tokens")
    axis.set_ylabel("Relative joint tax (%)")
    axis.set_title(f"Layer difficulty curves — {selector_id}")
    if len(layers) <= 16:
        axis.legend(title="Layer", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "layer_budget_curves_qtest.png", dpi=180)
    plt.close(fig)

    component_fields = (
        ("Beta", "article_median_relative_delta_beta_test"),
        ("Value", "article_median_relative_delta_value_test"),
        ("Joint", PRIMARY_METRIC),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, max(5, 0.20 * len(layers))))
    for axis, (title, field_name) in zip(axes, component_fields):
        component = [
            [
                100.0 * float(lookup[(layer, budget)][field_name])
                for budget in budgets
            ]
            for layer in layers
        ]
        image = axis.imshow(component, aspect="auto", cmap="coolwarm")
        axis.set_xticks(range(len(budgets)), budgets)
        axis.set_yticks(range(len(layers)), layers)
        axis.set_xlabel("Budget")
        axis.set_ylabel("Layer")
        axis.set_title(f"{title} tax (%)")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "beta_value_joint_tax_qtest.png", dpi=180)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summary is not None:
        if args.run_configs:
            raise ValueError("--run-configs requires --method-records")
        rows = _load_summary(args.summary)
    else:
        if args.run_configs:
            if len(args.run_configs) != len(args.method_records):
                raise ValueError(
                    "--run-configs must contain one path per --method-records file"
                )
            _validate_run_configs(args.run_configs)
        from compaction.analysis.vp_joint_budget import (
            build_layer_budget_tax_summary,
        )

        method_records = _merge_method_records(args.method_records)
        rows = build_layer_budget_tax_summary(method_records)
        _write_csv(args.output_dir / "layer_budget_tax_summary.csv", rows)
    ranking = _rank_layers(rows, args.primary_selector)
    if not ranking:
        raise ValueError(
            f"no layer summaries found for selector={args.primary_selector!r}"
        )
    representatives = _representatives(ranking)
    decision = _decision(rows, ranking, args.primary_selector)
    _write_csv(args.output_dir / "layer_difficulty_ranking.csv", ranking)
    (args.output_dir / "representative_layers.json").write_text(
        json.dumps(representatives, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "layer_difficulty_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not args.skip_plots:
        _plot(rows, args.primary_selector, args.output_dir)
    print(
        json.dumps(
            {
                "representatives": representatives,
                "decision": decision,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
