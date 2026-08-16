#!/usr/bin/env python
"""Run the scalar-only fixed-support Key-order score audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.key_order_audit import (
    KeyOrderAuditConfig,
    KeyOrderAuditProblem,
    TestQueryGroup,
    run_key_order_audit,
    spearman_correlation,
    stable_seed,
)
from compaction.analysis.multi_budget_kv import compute_budgets
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _capture_question_queries,
    _dtype,
    _fork_seed,
    _head_bias,
    _head_tensor,
    _json_safe,
    _layer_components,
    _scalar_stats,
    _stable_question_sample,
    _validate_scalar_output_dir,
)


AUDIT_OUTPUT_FILES = {
    "progress.jsonl",
    "move_fit_records.jsonl",
    "move_fit_records.csv",
    "qtest_records.jsonl",
    "qtest_records.csv",
    "capacity_sensitivity.jsonl",
    "capacity_sensitivity.csv",
    "candidate_scores.jsonl",
    "candidate_scores.csv",
    "selected_moves.jsonl",
    "selected_moves.csv",
    "boundary_summary.jsonl",
    "boundary_summary.csv",
    "diagnostics.jsonl",
    "sample_metadata.jsonl",
    "failures.jsonl",
    "aggregate_summary.json",
    "run_config.json",
}


def _comma_floats(value: str) -> Tuple[float, ...]:
    try:
        parsed = tuple(
            float(part.strip()) for part in value.split(",") if part.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated floats") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("at least one float is required")
    return parsed


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether fixed-support Key moves change shared-Value compatibility "
            "and whether a Q-fit-only score predicts the gain."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=3)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument(
        "--budget-ratios", type=_comma_floats, default=(0.05, 0.075, 0.10)
    )
    parser.add_argument("--layers", default="representative3")
    parser.add_argument("--heads-per-layer", type=int, default=2)
    parser.add_argument(
        "--kv-heads",
        type=_comma_ints,
        default=None,
        help="Optional explicit KV heads shared by every selected layer.",
    )
    parser.add_argument("--head-seed", type=int, default=17)
    parser.add_argument("--move-seed", type=int, default=23)
    parser.add_argument("--bootstrap-seed", type=int, default=29)
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--moves-per-stratum", type=int, default=4)
    parser.add_argument(
        "--capacity-taus",
        type=_comma_floats,
        default=(0.001, 0.0025, 0.005),
    )
    parser.add_argument("--primary-capacity-tau", type=float, default=0.001)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--numerical-repeats", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start-article must be non-negative and n-articles positive")
    if args.questions_per_article <= 0:
        raise ValueError("questions-per-article must be positive")
    if tuple(args.budget_ratios) != tuple(sorted(set(args.budget_ratios))):
        raise ValueError("budget-ratios must be strictly increasing and unique")
    if len(args.budget_ratios) != 3:
        raise ValueError("the audit requires exactly three budget ratios")
    if any(value <= 0 or value > 1 for value in args.budget_ratios):
        raise ValueError("budget-ratios must lie in (0,1]")
    if args.heads_per_layer <= 0:
        raise ValueError("heads-per-layer must be positive")
    if args.queries_per_kv_head != 2048:
        raise ValueError("the locked audit protocol requires exactly 2048 Q-fit queries")
    if args.moves_per_stratum <= 0:
        raise ValueError("moves-per-stratum must be positive")
    if tuple(args.capacity_taus) != (0.001, 0.0025, 0.005):
        raise ValueError(
            "the locked audit protocol requires capacity-taus=0.001,0.0025,0.005"
        )
    if float(args.primary_capacity_tau) != 0.001:
        raise ValueError("the locked audit protocol requires primary-capacity-tau=0.001")
    if args.bootstrap_reps < 0 or args.numerical_repeats < 0:
        raise ValueError("bootstrap/numerical repeats must be non-negative")
    if args.progress_every <= 0:
        raise ValueError("progress-every must be positive")
    KeyOrderAuditConfig(
        budgets=(1, 2, 3),
        budget_ratios=tuple(args.budget_ratios),
        moves_per_stratum=args.moves_per_stratum,
        capacity_taus=tuple(args.capacity_taus),
        primary_capacity_tau=args.primary_capacity_tau,
        bootstrap_reps=args.bootstrap_reps,
        numerical_repeats=args.numerical_repeats,
    )


def _select_layers(selector: str, global_layers: Sequence[int]) -> List[int]:
    if not global_layers:
        raise ValueError("model exposes no global-attention layers")
    if selector == "representative3":
        positions = (0, len(global_layers) // 2, len(global_layers) - 1)
        selected = []
        for position in positions:
            layer = int(global_layers[position])
            if layer not in selected:
                selected.append(layer)
        return selected
    explicit = list(_comma_ints(selector))
    invalid = sorted(set(explicit) - set(global_layers))
    if invalid:
        raise ValueError(
            f"requested invalid/sliding layers {invalid}; global layers={list(global_layers)}"
        )
    return explicit


def _select_head_map(
    layers: Sequence[int],
    num_kv_heads: int,
    heads_per_layer: int,
    head_seed: int,
    explicit_heads: Optional[Sequence[int]] = None,
) -> Dict[int, List[int]]:
    if explicit_heads is not None:
        heads = [int(head) for head in explicit_heads]
        invalid = [head for head in heads if head < 0 or head >= num_kv_heads]
        if invalid:
            raise ValueError(
                f"invalid KV heads {invalid}; expected [0, {num_kv_heads})"
            )
        if len(set(heads)) != len(heads):
            raise ValueError("explicit KV heads must be unique")
        return {int(layer): list(heads) for layer in layers}
    if heads_per_layer > num_kv_heads:
        raise ValueError(
            f"heads-per-layer={heads_per_layer} exceeds num_kv_heads={num_kv_heads}"
        )
    result = {}
    for layer in layers:
        rng = random.Random(stable_seed(head_seed, "head", int(layer)))
        result[int(layer)] = sorted(rng.sample(range(num_kv_heads), heads_per_layer))
    return result


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    _json_safe(dict(row)),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_safe(row.get(key)) for key in fieldnames})


class AuditOutputWriter:
    """Crash-visible append-only records plus concise live console output."""

    def __init__(self, output_dir: Path, progress_every: int) -> None:
        self.output_dir = output_dir
        self.progress_every = int(progress_every)
        output_dir.mkdir(parents=True, exist_ok=True)
        _validate_scalar_output_dir(output_dir)
        existing = sorted(
            path.name for path in output_dir.iterdir() if path.name in AUDIT_OUTPUT_FILES
        )
        if existing:
            raise ValueError(
                "audit output directory already contains result files; use a clean "
                f"directory: {existing[:3]}"
            )

    def append(self, filename: str, row: Mapping[str, object]) -> None:
        path = self.output_dir / filename
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    _json_safe(dict(row)),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            handle.flush()

    def failure(self, row: Mapping[str, object]) -> None:
        payload = dict(row)
        payload.setdefault("stage", "failure")
        self.append("failures.jsonl", payload)
        self.append("progress.jsonl", payload)
        print(
            f"[failure] sample={payload.get('sample_id')} "
            f"layer={payload.get('layer_id')} head={payload.get('kv_head_id')} "
            f"phase={payload.get('phase')} error={payload.get('error')}",
            flush=True,
        )

    def handle(self, event: Mapping[str, object]) -> None:
        row = dict(event)
        stage = str(row.get("stage"))
        self.append("progress.jsonl", row)
        if stage == "move_fit":
            self.append("move_fit_records.jsonl", row)
            if int(row.get("move_index", 0)) % self.progress_every == 0:
                print(
                    f"[fit {int(row['move_index']):02d}/{int(row['move_count']):02d}] "
                    f"sample={row['sample_id']} layer={row['layer_id']} "
                    f"head={row['kv_head_id']} boundary={row['boundary_tokens']} "
                    f"source_pos={row['source_position']} stratum={row['stratum']} "
                    f"score={float(row['combined_score']):.6g}\n"
                    f"  L_ind={float(row['l_ind']):.8g} "
                    f"L_shared={float(row['l_shared']):.8g} "
                    f"chi_V={float(row['chi_v']):.8g}\n"
                    f"  delta_L_ind={float(row['delta_l_ind']):+.6g} "
                    f"delta_L_shared={float(row['delta_l_shared']):+.6g} "
                    f"delta_chi_V={float(row['delta_chi_v']):+.6g}\n"
                    f"  max_capacity_delta={float(row['max_capacity_delta']):+.6g} "
                    f"matched@0.001={str(bool(row['matched_tau_0p001'])).lower()} "
                    f"matched@0.0025={str(bool(row['matched_tau_0p0025'])).lower()} "
                    f"matched@0.005={str(bool(row['matched_tau_0p005'])).lower()} "
                    f"kkt_residual={float(row['kkt_residual']):.3e} "
                    f"elapsed_s={float(row['elapsed_seconds']):.2f}",
                    flush=True,
                )
        elif stage == "qtest":
            self.append("qtest_records.jsonl", row)
        elif stage == "baseline_fit":
            print(
                f"[baseline] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} budgets={row['budgets']} "
                f"support={row['support_size']} L_ind={float(row['l_ind']):.8g} "
                f"L_shared={float(row['l_shared']):.8g} "
                f"chi_V={float(row['chi_v']):.8g} "
                f"elapsed_s={float(row['elapsed_seconds']):.2f}",
                flush=True,
            )
        elif stage == "qtest_summary":
            print(
                f"[qtest] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} boundary={row['boundary_tokens']} "
                f"role={row['role']} budget={row['budget_tokens']} "
                f"shared_ind_gap={float(row['shared_ind_gap']):.8g} "
                f"shared_to_y={float(row['shared_to_y']):.8g} "
                f"independent_to_y={float(row['independent_to_y']):.8g}",
                flush=True,
            )
        elif stage == "boundary_complete":
            for sensitivity in row.get("capacity_sensitivity", []):
                enriched = dict(sensitivity)
                for key in ("dataset_index", "fit_seed"):
                    if key in row:
                        enriched[key] = row[key]
                self.append("capacity_sensitivity.jsonl", enriched)
            print(
                f"[boundary] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} boundary={row['boundary_tokens']} "
                f"score_best={row['score_best_source_position']} "
                f"oracle={row['primary_oracle_source_position']} "
                f"fallback={str(bool(row['primary_oracle_fallback'])).lower()} "
                f"rho={float(row['spearman_score_vs_oracle_gain']):.4f} "
                f"chi_range={float(row['chi_v_range']):.6g} "
                f"bootstrap95={float(row['bootstrap_noise_p95']):.6g} "
                f"numerical_floor={float(row['numerical_floor']):.3e} "
                f"noise={float(row['noise_threshold']):.6g}\n"
                + "  gates "
                + " ".join(
                    f"tau={float(item['tau']):g}:"
                    f"matched={int(item['matched_move_count'])}/"
                    f"improved={int(item['improved_move_count'])}"
                    for item in row.get("capacity_sensitivity", [])
                ),
                flush=True,
            )
        elif stage == "omp_start":
            print(
                f"[omp] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} max_budget={row['maximum_budget']} "
                f"Q_fit={row['qfit_rows']} starting",
                flush=True,
            )
        elif stage == "candidate_scoring_start":
            print(
                f"[score] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} boundary={row['boundary_tokens']} "
                f"candidates={row['candidate_count']} starting",
                flush=True,
            )
        elif stage == "candidate_scoring_complete":
            print(
                f"[score] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} boundary={row['boundary_tokens']} "
                f"selected={row['selected_move_count']} ready",
                flush=True,
            )
        elif stage == "numerical_check_start":
            print(
                f"[numeric] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} scope={row['scope']} "
                f"repeats={row['repeats']} starting",
                flush=True,
            )
        elif stage == "numerical_check_complete":
            print(
                f"[numeric] sample={row['sample_id']} layer={row['layer_id']} "
                f"head={row['kv_head_id']} scope={row['scope']} "
                f"spread={float(row['numerical_spread']):.3e} complete",
                flush=True,
            )


def _rank_values(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: float(values[index]))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and float(values[order[end]]) == float(values[order[cursor]]):
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[order[position]] = rank
        cursor = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return float("nan")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left, right)
    )
    left_norm = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_norm = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    return 0.0 if left_norm == 0 or right_norm == 0 else numerator / (left_norm * right_norm)


def _boundary_groups(move_records: Sequence[Mapping[str, object]]) -> List[List[Mapping[str, object]]]:
    grouped: Dict[Tuple, List[Mapping[str, object]]] = {}
    for row in move_records:
        key = (
            row["sample_id"],
            int(row["layer_id"]),
            int(row["kv_head_id"]),
            int(row["boundary_tokens"]),
        )
        grouped.setdefault(key, []).append(row)
    return list(grouped.values())


def _pooled_rank_correlation(groups: Sequence[Sequence[Mapping[str, object]]]) -> float:
    score_ranks: List[float] = []
    gain_ranks: List[float] = []
    for rows in groups:
        score_ranks.extend(_rank_values([float(row["combined_score"]) for row in rows]))
        gain_ranks.extend(_rank_values([float(row["oracle_gain"]) for row in rows]))
    return _pearson(score_ranks, gain_ranks)


def _bootstrap_group_correlation(
    groups: Sequence[Sequence[Mapping[str, object]]], reps: int, seed: int
) -> Tuple[float, float]:
    if not groups or reps <= 0:
        value = _pooled_rank_correlation(groups)
        return value, value
    rng = random.Random(int(seed))
    values = []
    for _ in range(reps):
        sampled = [groups[rng.randrange(len(groups))] for _ in groups]
        values.append(_pooled_rank_correlation(sampled))
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return float("nan"), float("nan")
    return (
        values[int(0.025 * (len(values) - 1))],
        values[int(0.975 * (len(values) - 1))],
    )


def _paired_bootstrap_mean(
    values: Sequence[float], reps: int, seed: int
) -> Tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    estimate = sum(values) / len(values)
    if reps <= 0:
        return estimate, estimate, estimate
    rng = random.Random(int(seed))
    samples = []
    for _ in range(reps):
        samples.append(
            sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        )
    samples.sort()
    return (
        estimate,
        samples[int(0.025 * (len(samples) - 1))],
        samples[int(0.975 * (len(samples) - 1))],
    )


def _qtest_deltas(qtest_records: Sequence[Mapping[str, object]]) -> Tuple[List[float], List[float]]:
    indexed = {}
    for row in qtest_records:
        key = (
            row["sample_id"],
            int(row["layer_id"]),
            int(row["kv_head_id"]),
            int(row["boundary_tokens"]),
            row["question_id"],
            int(row["query_head_id"]),
            int(row["budget_tokens"]),
        )
        indexed[(key, row["role"])] = row
    gap_deltas = []
    shared_y_deltas = []
    keys = sorted({key for key, role in indexed if role == "score_best"})
    for key in keys:
        score = indexed.get((key, "score_best"))
        baseline = indexed.get((key, "omp"))
        if score is None or baseline is None:
            continue
        gap_deltas.append(
            float(score["shared_ind_gap"]) - float(baseline["shared_ind_gap"])
        )
        shared_y_deltas.append(
            float(score["shared_to_y"]) - float(baseline["shared_to_y"])
        )
    return gap_deltas, shared_y_deltas


def _aggregate_summary(
    move_records: Sequence[Mapping[str, object]],
    qtest_records: Sequence[Mapping[str, object]],
    sensitivity_records: Sequence[Mapping[str, object]],
    boundary_summaries: Sequence[Mapping[str, object]],
    failures: Sequence[Mapping[str, object]],
    args: argparse.Namespace,
) -> Dict:
    groups = _boundary_groups(move_records)
    pooled_rho = _pooled_rank_correlation(groups)
    rho_lower, rho_upper = _bootstrap_group_correlation(
        groups, args.bootstrap_reps, args.bootstrap_seed
    )
    signal_fraction = (
        sum(bool(row["signal_above_noise"]) for row in boundary_summaries)
        / len(boundary_summaries)
        if boundary_summaries
        else 0.0
    )
    primary_improvement = any(
        not bool(row["primary_oracle_fallback"])
        and float(row["primary_oracle_delta_chi_v"]) < 0
        and float(row["primary_oracle_bootstrap_upper"]) < 0
        for row in boundary_summaries
    )
    gap_deltas, shared_y_deltas = _qtest_deltas(qtest_records)
    gap_mean, gap_lower, gap_upper = _paired_bootstrap_mean(
        gap_deltas, args.bootstrap_reps, stable_seed(args.bootstrap_seed, "qtest_gap")
    )
    shared_y_mean, shared_y_lower, shared_y_upper = _paired_bootstrap_mean(
        shared_y_deltas,
        args.bootstrap_reps,
        stable_seed(args.bootstrap_seed, "qtest_shared_y"),
    )
    improvement_by_tau = {}
    for tau in args.capacity_taus:
        improvement_by_tau[str(tau)] = any(
            float(row["tau"]) == float(tau)
            and bool(row["best_improved_after_bootstrap"])
            for row in sensitivity_records
        )
    evidence_level = "no evidence"
    if improvement_by_tau.get(str(args.capacity_taus[0]), False):
        evidence_level = "strong evidence"
    elif len(args.capacity_taus) > 1 and improvement_by_tau.get(
        str(args.capacity_taus[1]), False
    ):
        evidence_level = "moderate evidence"
    elif improvement_by_tau.get(str(args.capacity_taus[-1]), False):
        evidence_level = "weak evidence"
    complete_protocol = bool(boundary_summaries) and not failures and all(
        bool(row["complete_twelve_move_protocol"]) for row in boundary_summaries
    )
    gates = {
        "complete_protocol": complete_protocol,
        "ordering_signal": signal_fraction >= 0.5,
        "primary_capacity_improvement": primary_improvement,
        "positive_score_ranking": bool(
            math.isfinite(pooled_rho)
            and pooled_rho > 0
            and math.isfinite(rho_lower)
            and rho_lower > 0
        ),
        "qtest_score_best": bool(
            math.isfinite(gap_mean)
            and gap_mean < 0
            and math.isfinite(shared_y_mean)
            and shared_y_mean <= args.primary_capacity_tau
        ),
    }
    return {
        "experiment": "fixed_support_key_order_score_audit",
        "evidence_level": evidence_level,
        "passed": all(gates.values()),
        "gates": gates,
        "successful_boundary_count": len(boundary_summaries),
        "move_fit_count": len(move_records),
        "qtest_record_count": len(qtest_records),
        "failure_count": len(failures),
        "signal_fraction": signal_fraction,
        "pooled_within_boundary_spearman": pooled_rho,
        "spearman_bootstrap_lower": rho_lower,
        "spearman_bootstrap_upper": rho_upper,
        "qtest_gap_delta_mean": gap_mean,
        "qtest_gap_delta_lower": gap_lower,
        "qtest_gap_delta_upper": gap_upper,
        "qtest_shared_y_delta_mean": shared_y_mean,
        "qtest_shared_y_delta_lower": shared_y_lower,
        "qtest_shared_y_delta_upper": shared_y_upper,
        "improvement_by_tau": improvement_by_tau,
        "weak_evidence_only": bool(
            not improvement_by_tau.get(str(args.capacity_taus[0]), False)
            and not improvement_by_tau.get(str(args.capacity_taus[1]), False)
            and improvement_by_tau.get(str(args.capacity_taus[-1]), False)
        ),
    }


def _git_state() -> Dict[str, object]:
    state: Dict[str, object] = {}
    try:
        state["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        state["branch"] = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        state["dirty_paths"] = status
    except (OSError, subprocess.CalledProcessError) as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
    return state


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    output_dir = Path(args.output_dir).resolve()
    writer = AuditOutputWriter(output_dir, args.progress_every)

    print("[setup] importing model/dataset dependencies", flush=True)
    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset)
    end = min(args.start_article + args.n_articles, len(dataset))
    articles = dataset[args.start_article:end]
    print(
        f"[setup] loading model={args.model_name} device={device} articles={len(articles)}",
        flush=True,
    )
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        device=device,
        dtype=_dtype(args.dtype),
        max_model_len=args.max_model_len,
    )
    sliding_layers, sliding_window = get_sliding_layer_info(model)
    num_layers = int(model.config.num_hidden_layers)
    global_layers = [layer for layer in range(num_layers) if layer not in sliding_layers]
    selected_layers = _select_layers(args.layers, global_layers)
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    heads_per_kv_head = num_attention_heads // num_kv_heads
    head_map = _select_head_map(
        selected_layers,
        num_kv_heads,
        args.heads_per_layer,
        args.head_seed,
        args.kv_heads,
    )

    query_config = load_query_config(args.query_config)
    query_config.max_query_vectors_per_kv_head = args.queries_per_kv_head
    query_config.verbose = bool(args.verbose_queries)
    generator = QueryGenerator(
        model=model,
        tokenizer=tokenizer,
        config=query_config,
        device=device,
        dtype=next(model.parameters()).dtype,
        vllm_model=None,
    )
    omp = OMPCompaction(
        nnls_iters=args.nnls_iters,
        nnls_lower_bound=args.nnls_lower_bound,
        nnls_upper_bound=args.nnls_upper_bound,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    candidate_records: List[Dict] = []
    move_records: List[Dict] = []
    selected_move_records: List[Dict] = []
    qtest_records: List[Dict] = []
    sensitivity_records: List[Dict] = []
    boundary_summaries: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []

    print(
        f"[setup] layers={selected_layers} head_map={head_map} "
        f"Q_fit={args.queries_per_kv_head} ratios={list(args.budget_ratios)}",
        flush=True,
    )
    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        print(f"[article] id={article_id} extracting FullKV/Q-test", flush=True)
        try:
            seq_len, full_cache, article_indices, formatted_context, original_length = (
                extract_full_kv_cache(
                    model=model,
                    tokenizer=tokenizer,
                    article_text=str(article["article"]),
                    device=device,
                    system_prompt=args.system_prompt,
                    model_name=args.model_name,
                )
            )
            selected_questions = _stable_question_sample(
                article.get("questions", []),
                args.questions_per_article,
                article_id,
                args.question_seed,
            )
            if not selected_questions:
                raise ValueError("article contains no questions")
            captured_questions = []
            for question in selected_questions:
                queries, last_index, _ = _capture_question_queries(
                    model,
                    tokenizer,
                    full_cache,
                    seq_len,
                    question,
                    args.model_name,
                    device,
                )
                captured_questions.append(
                    {"question": question, "queries": queries, "last_index": last_index}
                )
        except Exception as exc:
            failure = {
                "sample_id": article_id,
                "dataset_index": dataset_index,
                "phase": "context_or_qtest",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            writer.failure(failure)
            continue

        try:
            with _fork_seed(args.fit_seed, device):
                q_fit_all, query_stats, _ = generator.generate_queries(
                    formatted_context=formatted_context,
                    past_key_values=full_cache,
                    indices=article_indices,
                )
            print(
                f"[article] id={article_id} Q_fit ready rows={args.queries_per_kv_head}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "sample_id": article_id,
                "dataset_index": dataset_index,
                "fit_seed": args.fit_seed,
                "phase": "qfit",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            writer.failure(failure)
            continue

        for layer_id in selected_layers:
            keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
            for kv_head_id in head_map[layer_id]:
                unit_context = {
                    "sample_id": article_id,
                    "dataset_index": dataset_index,
                    "fit_seed": args.fit_seed,
                    "layer_id": layer_id,
                    "kv_head_id": kv_head_id,
                }
                try:
                    full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                    full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                    budgets = compute_budgets(
                        int(full_k.shape[0]), args.budget_ratios
                    )
                    q_fit = q_fit_all[layer_id, kv_head_id]
                    if int(q_fit.shape[0]) != args.queries_per_kv_head:
                        raise ValueError(
                            "qfit_row_count_mismatch: "
                            f"expected 2048 rows, got {int(q_fit.shape[0])}"
                        )
                    if budgets[-1] > args.queries_per_kv_head or budgets[-1] > q_fit.shape[0]:
                        raise ValueError(
                            "max_budget_exceeds_qfit: "
                            f"maximum budget {budgets[-1]} exceeds 2048 Q-fit rows"
                        )
                    q_head_start = kv_head_id * heads_per_kv_head
                    q_head_end = q_head_start + heads_per_kv_head
                    test_groups = [
                        TestQueryGroup(
                            question_id=str(
                                captured["question"].get(
                                    "question_unique_id",
                                    f"{article_id}_q{question_index}",
                                )
                            ),
                            queries=captured["queries"][
                                layer_id, q_head_start:q_head_end
                            ],
                            query_head_indices=range(q_head_start, q_head_end),
                            last_question_token_index=captured["last_index"],
                        )
                        for question_index, captured in enumerate(captured_questions)
                    ]
                    problem = KeyOrderAuditProblem(
                        sample_id=article_id,
                        layer_id=layer_id,
                        kv_head_id=kv_head_id,
                        full_k=full_k,
                        full_v=full_v,
                        q_fit=q_fit,
                        test_query_groups=test_groups,
                        attention_bias_fit=_head_bias(
                            bias_layer, kv_head_id, num_kv_heads
                        ),
                    )
                    config = KeyOrderAuditConfig(
                        budgets=budgets,
                        budget_ratios=tuple(args.budget_ratios),
                        moves_per_stratum=args.moves_per_stratum,
                        capacity_taus=tuple(args.capacity_taus),
                        primary_capacity_tau=args.primary_capacity_tau,
                        move_seed=args.move_seed,
                        bootstrap_seed=args.bootstrap_seed,
                        bootstrap_reps=args.bootstrap_reps,
                        numerical_repeats=args.numerical_repeats,
                    )

                    def progress(event, context=unit_context):
                        writer.handle({**dict(event), **context})

                    result = run_key_order_audit(problem, omp, config, progress)

                    def enrich(rows):
                        return [{**dict(row), **unit_context} for row in rows]

                    candidate_records.extend(enrich(result.candidate_score_records))
                    move_records.extend(enrich(result.move_fit_records))
                    selected_move_records.extend(enrich(result.selected_move_records))
                    qtest_records.extend(enrich(result.qtest_records))
                    sensitivity_records.extend(
                        enrich(result.capacity_sensitivity_records)
                    )
                    boundary_summaries.extend(enrich(result.boundary_summaries))
                    diagnostics.append({**result.diagnostics, **unit_context})
                    sample_metadata.append(
                        {
                            **unit_context,
                            "context_tokens": int(full_k.shape[0]),
                            "original_token_length": original_length,
                            "budget_tokens": list(budgets),
                            "budget_ratios": list(args.budget_ratios),
                            "qfit_rows": int(q_fit.shape[0]),
                            "question_ids": [group.question_id for group in test_groups],
                            "query_stats": _scalar_stats(query_stats),
                        }
                    )
                except Exception as exc:
                    failure = {
                        **unit_context,
                        "phase": (
                            "max_budget_exceeds_qfit"
                            if "max_budget_exceeds_qfit" in str(exc)
                            else "key_order_audit"
                        ),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures.append(failure)
                    writer.failure(failure)

        del full_cache, q_fit_all, captured_questions
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_jsonl(output_dir / "candidate_scores.jsonl", candidate_records)
    _write_csv(output_dir / "candidate_scores.csv", candidate_records)
    _write_jsonl(output_dir / "move_fit_records.jsonl", move_records)
    _write_csv(output_dir / "move_fit_records.csv", move_records)
    _write_jsonl(output_dir / "selected_moves.jsonl", selected_move_records)
    _write_csv(output_dir / "selected_moves.csv", selected_move_records)
    _write_jsonl(output_dir / "qtest_records.jsonl", qtest_records)
    _write_csv(output_dir / "qtest_records.csv", qtest_records)
    _write_jsonl(output_dir / "capacity_sensitivity.jsonl", sensitivity_records)
    _write_csv(output_dir / "capacity_sensitivity.csv", sensitivity_records)
    _write_jsonl(output_dir / "boundary_summary.jsonl", boundary_summaries)
    _write_csv(output_dir / "boundary_summary.csv", boundary_summaries)
    _write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    if not (output_dir / "failures.jsonl").exists():
        _write_jsonl(output_dir / "failures.jsonl", failures)

    aggregate = _aggregate_summary(
        move_records,
        qtest_records,
        sensitivity_records,
        boundary_summaries,
        failures,
        args,
    )
    (output_dir / "aggregate_summary.json").write_text(
        json.dumps(_json_safe(aggregate), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    run_config = {
        "experiment": "fixed_support_key_order_score_audit",
        "claim_boundary": (
            "Q-fit ordering mechanism and held-out attention-output only; no "
            "downstream, beta refit per move, or shared-beta optimization."
        ),
        "arguments": vars(args),
        "device": device,
        "selected_layers": selected_layers,
        "head_map": head_map,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "successful_units": len(sample_metadata),
        "failure_count": len(failures),
        "tensor_artifacts_saved": False,
        "torch_version": torch.__version__,
        "git": _git_state(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"[done] units={len(sample_metadata)} failures={len(failures)} "
        f"evidence={aggregate['evidence_level']} passed={aggregate['passed']} "
        f"outputs={output_dir}",
        flush=True,
    )
    return 0 if sample_metadata and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
