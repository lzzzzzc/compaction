#!/usr/bin/env python
"""Run Mass-OMP, VP-Routing, Post-Refit-Mass, and Output-Greedy audits."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.output_greedy import (
    FROZEN_VP_SELECTOR_KIND,
    HYBRID_FULL_GAIN_MIN_RELATIVE,
    MASS_METHOD_ID,
    VP_FULL_GAIN_MIN_RELATIVE,
    OutputGreedyConfig,
    OutputGreedyProblem,
    TestQueryGroup,
    build_hybrid_summary,
    build_mass_selector_gap_summary,
    build_output_greedy_paired_summary,
    build_two_step_lookahead_summary,
    build_vp_routing_summary,
    run_output_greedy_audit,
    tensor_digest,
    tensor_row_multiset_digest,
)
from compaction.analysis.vp_joint_budget import (
    JOINT_FIT_MODES,
    JOINT_SELECTOR_KINDS,
    VALUE_TRANSITION_BETA_REGIMES,
    VPJointBudgetConfig,
    build_layer_budget_tax_summary,
    build_pairwise_value_tax_summary,
    build_parameter_sharing_summary,
    build_selector_joint_summary,
    run_vp_joint_budget_experiment,
)
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _capture_question_queries,
    _comma_ints,
    _dtype,
    _fork_seed,
    _head_bias,
    _head_tensor,
    _json_safe,
    _layer_components,
    _progress,
    _scalar_stats,
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
)


DEFAULT_BUDGETS = (4, 8, 16, 32)
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_LOOKAHEAD_CHECKPOINTS = (2, 6, 14)
OUTPUT_FILES = {
    "candidate_records.csv",
    "candidate_records.jsonl",
    "mass_refit_candidate_records.csv",
    "mass_refit_candidate_records.jsonl",
    "vp_candidate_records.csv",
    "vp_candidate_records.jsonl",
    "lookahead_records.csv",
    "lookahead_records.jsonl",
    "lookahead_candidate_records.csv",
    "lookahead_candidate_records.jsonl",
    "lookahead_summary.csv",
    "lookahead_summary.jsonl",
    "selector_timing_records.csv",
    "selector_timing_records.jsonl",
    "trajectory_records.csv",
    "trajectory_records.jsonl",
    "support_overlap.csv",
    "support_overlap.jsonl",
    "method_records.csv",
    "method_records.jsonl",
    "paired_summary.csv",
    "paired_summary.jsonl",
    "hybrid_summary.csv",
    "hybrid_summary.jsonl",
    "selector_gap_summary.csv",
    "selector_gap_summary.jsonl",
    "vp_routing_summary.csv",
    "vp_routing_summary.jsonl",
    "joint_budget_method_records.csv",
    "joint_budget_method_records.jsonl",
    "joint_objective_records.csv",
    "joint_objective_records.jsonl",
    "selector_joint_summary.csv",
    "selector_joint_summary.jsonl",
    "parameter_sharing_summary.csv",
    "parameter_sharing_summary.jsonl",
    "layer_budget_tax_summary.csv",
    "layer_budget_tax_summary.jsonl",
    "dense_prefix_tax_records.csv",
    "dense_prefix_tax_records.jsonl",
    "value_transition_records.csv",
    "value_transition_records.jsonl",
    "pairwise_value_tax_records.csv",
    "pairwise_value_tax_records.jsonl",
    "pairwise_value_tax_summary.csv",
    "pairwise_value_tax_summary.jsonl",
    "sample_metadata.jsonl",
    "diagnostics.jsonl",
    "gate_summary.json",
    "failures.jsonl",
    "run_config.json",
}


def _comma_floats(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not result:
        raise argparse.ArgumentTypeError("expected at least one number")
    return result


def _comma_strings(value: str) -> Tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare canonical mass-residual OMP with optional mass-screened "
            "Post-Refit-Mass and Output-Greedy Key orders under shared mass "
            "beta and LS Value fitting semantics."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=DEFAULT_SEEDS)
    parser.add_argument("--layers", default="18")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--budgets", type=_comma_ints, default=DEFAULT_BUDGETS)
    parser.add_argument("--candidate-pool-size", type=int, default=32)
    parser.add_argument(
        "--two-step-lookahead-audit",
        action="store_true",
        help=(
            "Audit frozen Output-Greedy prefixes with a dynamic Top-k by "
            "Top-k conditional two-step AM oracle."
        ),
    )
    parser.add_argument(
        "--lookahead-checkpoints",
        type=_comma_ints,
        default=DEFAULT_LOOKAHEAD_CHECKPOINTS,
        help="Comma-separated frozen prefix sizes for the two-step audit.",
    )
    parser.add_argument(
        "--post-refit-mass-greedy",
        action="store_true",
        help=(
            "Add an independent Top-k trajectory that selects the candidate "
            "with minimum post-refit unnormalized mass relative SSE."
        ),
    )
    parser.add_argument(
        "--vp-routing",
        action="store_true",
        help=(
            "Add independent Frozen-VP and Rerouting-VP Top-k trajectories "
            "with frozen old beta during candidate scoring."
        ),
    )
    parser.add_argument(
        "--hybrid-cutoffs",
        type=_comma_ints,
        default=(),
        help=(
            "Comma-separated Output-Greedy prefix lengths for Hybrid "
            "Output-Greedy-then-Mass-OMP trajectories."
        ),
    )
    parser.add_argument(
        "--near-tie-relative-tolerance", type=float, default=1e-6
    )
    parser.add_argument(
        "--vp-joint-budget",
        action="store_true",
        help=(
            "Run selected Mass-OMP/Frozen-VP orders, then evaluate the "
            "registered multi-budget closed-form beta/Value sharing modes."
        ),
    )
    parser.add_argument(
        "--joint-fit-modes",
        type=_comma_strings,
        default=JOINT_FIT_MODES,
        help="Comma-separated joint-budget fit modes.",
    )
    parser.add_argument(
        "--joint-selectors",
        type=_comma_strings,
        default=JOINT_SELECTOR_KINDS,
        help=(
            "Comma-separated joint-budget selectors from "
            "{mass_omp,frozen_vp}."
        ),
    )
    parser.add_argument(
        "--budget-weights",
        type=_comma_floats,
        default=None,
        help=(
            "Positive comma-separated multi-budget weights; omitted means "
            "equal normalized weights."
        ),
    )
    parser.add_argument(
        "--joint-value-transition-audit",
        action="store_true",
        help=(
            "After fitting the registered joint budgets, freeze all shared "
            "parameters and audit dense prefixes plus adjacent Value transitions."
        ),
    )
    parser.add_argument(
        "--pairwise-value-tax-audit",
        action="store_true",
        help=(
            "Run the Q-fit-only 32..512 pairwise fixed-routing shared-prefix "
            "Value-tax and parallel-sum geometry audit."
        ),
    )
    parser.add_argument(
        "--joint-eval-budgets",
        type=_comma_ints,
        default=(),
        help=(
            "Optional dense evaluation-only budgets; these never enter the "
            "joint fitting objective."
        ),
    )
    parser.add_argument(
        "--value-transition-beta-regimes",
        type=_comma_strings,
        default=VALUE_TRANSITION_BETA_REGIMES,
        help="Comma-separated transition controls from {shared_beta,zero_beta}.",
    )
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
    gate_group = parser.add_mutually_exclusive_group()
    gate_group.add_argument(
        "--mechanism-gate",
        action="store_true",
        help=(
            "Freeze the preregistered one-article/layer-18/all-heads, "
            "three-Q-fit-seed, budgets 4,8,16,32, Top-32 configuration."
        ),
    )
    gate_group.add_argument(
        "--early-hybrid-gate",
        action="store_true",
        help=(
            "Freeze the one-article/layer-18/all-heads, three-Q-fit-seed, "
            "budgets 4,8,16, Top-32 Early Output-Greedy Hybrid smoke "
            "configuration with cutoffs 2,4,8."
        ),
    )
    gate_group.add_argument(
        "--mass-selector-gap-gate",
        action="store_true",
        help=(
            "Freeze the one-article/layer-18/all-heads, three-Q-fit-seed, "
            "budgets 4,8,16, Top-32 Mass-OMP versus Post-Refit-Mass versus "
            "Output-Greedy selector-gap smoke configuration."
        ),
    )
    gate_group.add_argument(
        "--vp-routing-gate",
        action="store_true",
        help=(
            "Freeze the one-article/layer-18/all-heads, three-Q-fit-seed, "
            "budgets 4,8,16, Top-32 fixed-budget VP-Routing smoke."
        ),
    )
    gate_group.add_argument(
        "--vp-joint-budget-gate",
        action="store_true",
        help=(
            "Freeze the article-0/layer-18/all-heads technical smoke for "
            "Mass-OMP versus Frozen-VP with six-budget joint LS fitting."
        ),
    )
    gate_group.add_argument(
        "--two-step-lookahead-gate",
        action="store_true",
        help=(
            "Freeze the article-0/layer-18/all-heads, three-seed, "
            "Q-fit-2048, checkpoints 2,6,14, dynamic Top-32 squared "
            "two-step lookahead audit."
        ),
    )
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _apply_mechanism_gate(args: argparse.Namespace) -> None:
    if (
        not args.mechanism_gate
        and not args.early_hybrid_gate
        and not args.mass_selector_gap_gate
        and not args.vp_routing_gate
        and not args.vp_joint_budget_gate
        and not args.two_step_lookahead_gate
    ):
        return
    args.start_article = 0
    args.n_articles = 1
    args.questions_per_article = 3
    args.question_seed = 0
    args.seeds = DEFAULT_SEEDS
    args.layers = "18"
    args.kv_heads = "all"
    args.query_config = "repeat"
    args.queries_per_kv_head = 2048
    args.candidate_pool_size = 32
    args.near_tie_relative_tolerance = 1e-6
    args.nnls_iters = 0
    args.post_refit_mass_greedy = bool(args.mass_selector_gap_gate)
    args.vp_routing = bool(args.vp_routing_gate)
    args.vp_joint_budget = bool(args.vp_joint_budget_gate)
    args.pairwise_value_tax_audit = False
    args.two_step_lookahead_audit = bool(args.two_step_lookahead_gate)
    args.lookahead_checkpoints = DEFAULT_LOOKAHEAD_CHECKPOINTS
    if args.vp_joint_budget_gate:
        args.budgets = (2, 4, 6, 8, 12, 16)
        args.hybrid_cutoffs = ()
        args.joint_fit_modes = JOINT_FIT_MODES
        args.joint_selectors = JOINT_SELECTOR_KINDS
        args.budget_weights = (1.0,) * 6
        args.joint_value_transition_audit = False
        args.joint_eval_budgets = ()
        args.value_transition_beta_regimes = VALUE_TRANSITION_BETA_REGIMES
    elif args.early_hybrid_gate:
        args.budgets = (4, 8, 16)
        args.hybrid_cutoffs = (2, 4, 8)
    elif (
        args.mass_selector_gap_gate
        or args.vp_routing_gate
        or args.two_step_lookahead_gate
    ):
        args.budgets = (4, 8, 16)
        args.hybrid_cutoffs = ()
    else:
        args.budgets = DEFAULT_BUDGETS
        args.hybrid_cutoffs = ()


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be positive")
    if tuple(args.seeds) != tuple(dict.fromkeys(args.seeds)):
        raise ValueError("Q-fit seeds must be unique")
    if len(args.seeds) < 1:
        raise ValueError("at least one Q-fit seed is required")
    if args.queries_per_kv_head != 2048:
        raise ValueError("the formal audit requires exactly 2048 Q-fit rows")
    budgets = tuple(int(value) for value in args.budgets)
    if not budgets or budgets[0] <= 1 or any(
        left >= right for left, right in zip(budgets, budgets[1:])
    ):
        raise ValueError("budgets must be strictly increasing and larger than one")
    if args.candidate_pool_size <= 0:
        raise ValueError("candidate-pool-size must be positive")
    lookahead_checkpoints = tuple(
        int(value) for value in args.lookahead_checkpoints
    )
    if any(
        left >= right
        for left, right in zip(
            lookahead_checkpoints, lookahead_checkpoints[1:]
        )
    ):
        raise ValueError("lookahead-checkpoints must be strictly increasing")
    if args.two_step_lookahead_audit:
        if not lookahead_checkpoints or lookahead_checkpoints[0] < 1:
            raise ValueError(
                "lookahead-checkpoints must be non-empty and positive"
            )
        if lookahead_checkpoints[-1] + 2 > budgets[-1]:
            raise ValueError(
                "lookahead checkpoints must leave room for two Keys"
            )
    hybrid_cutoffs = tuple(int(value) for value in args.hybrid_cutoffs)
    if any(
        left >= right
        for left, right in zip(hybrid_cutoffs, hybrid_cutoffs[1:])
    ):
        raise ValueError("hybrid-cutoffs must be strictly increasing")
    if any(cutoff < 2 or cutoff > budgets[-1] for cutoff in hybrid_cutoffs):
        raise ValueError("hybrid-cutoffs must lie in [2, maximum budget]")
    if args.near_tie_relative_tolerance < 0:
        raise ValueError("near-tie-relative-tolerance must be non-negative")
    if args.nnls_iters != 0:
        raise ValueError(
            "the controlled audit uses the current lstsq+clamp mass solver; "
            "--nnls-iters must remain 0"
        )
    if (
        args.nnls_lower_bound is not None
        and args.nnls_upper_bound is not None
        and args.nnls_upper_bound <= args.nnls_lower_bound
    ):
        raise ValueError("nnls-upper-bound must exceed nnls-lower-bound")
    joint_modes = tuple(str(value) for value in args.joint_fit_modes)
    if not joint_modes or len(set(joint_modes)) != len(joint_modes):
        raise ValueError("joint-fit-modes must be non-empty and unique")
    unknown_joint_modes = sorted(set(joint_modes) - set(JOINT_FIT_MODES))
    if unknown_joint_modes:
        raise ValueError(f"unknown joint fit modes: {unknown_joint_modes}")
    joint_selectors = tuple(str(value) for value in args.joint_selectors)
    if not joint_selectors or len(set(joint_selectors)) != len(joint_selectors):
        raise ValueError("joint-selectors must be non-empty and unique")
    unknown_joint_selectors = sorted(
        set(joint_selectors) - set(JOINT_SELECTOR_KINDS)
    )
    if unknown_joint_selectors:
        raise ValueError(
            f"unknown joint-budget selectors: {unknown_joint_selectors}"
        )
    if args.budget_weights is not None:
        weights = tuple(float(value) for value in args.budget_weights)
        if len(weights) != len(budgets):
            raise ValueError("budget-weights must contain one value per budget")
        if any(value <= 0 or not math.isfinite(value) for value in weights):
            raise ValueError("budget-weights must be finite and positive")
    eval_budgets = tuple(int(value) for value in args.joint_eval_budgets)
    if eval_budgets:
        if eval_budgets[0] <= 1 or any(
            left >= right for left, right in zip(eval_budgets, eval_budgets[1:])
        ):
            raise ValueError(
                "joint-eval-budgets must be strictly increasing and larger than one"
            )
        if eval_budgets[-1] > budgets[-1]:
            raise ValueError("joint-eval-budgets cannot exceed the fit maximum")
        if not set(budgets).issubset(set(eval_budgets)):
            raise ValueError("joint-eval-budgets must contain every fit budget")
    beta_regimes = tuple(str(value) for value in args.value_transition_beta_regimes)
    if not beta_regimes or len(set(beta_regimes)) != len(beta_regimes):
        raise ValueError(
            "value-transition-beta-regimes must be non-empty and unique"
        )
    unknown_beta_regimes = sorted(
        set(beta_regimes) - set(VALUE_TRANSITION_BETA_REGIMES)
    )
    if unknown_beta_regimes:
        raise ValueError(
            f"unknown value-transition beta regimes: {unknown_beta_regimes}"
        )
    if args.joint_value_transition_audit:
        if not args.vp_joint_budget:
            raise ValueError(
                "joint-value-transition-audit requires --vp-joint-budget"
            )
        if not set(
            (
                "independent_refit",
                "shared_beta_only",
                "shared_value_only",
                "joint_shared_sum",
            )
        ).issubset(set(joint_modes)):
            raise ValueError(
                "joint-value-transition-audit requires all four sharing-tax modes"
            )
    elif eval_budgets:
        raise ValueError(
            "joint-eval-budgets require --joint-value-transition-audit"
        )
    if args.pairwise_value_tax_audit:
        if not args.vp_joint_budget:
            raise ValueError(
                "pairwise-value-tax-audit requires --vp-joint-budget"
            )
        if args.joint_value_transition_audit:
            raise ValueError(
                "pairwise-value-tax-audit cannot be combined with "
                "joint-value-transition-audit"
            )
        if budgets != tuple(range(32, 513, 32)):
            raise ValueError(
                "pairwise-value-tax-audit locks --budgets=32,64,...,512"
            )
        if args.query_config != "repeat":
            raise ValueError(
                "pairwise-value-tax-audit locks --query-config=repeat"
            )
        if joint_selectors != (MASS_METHOD_ID,):
            raise ValueError(
                "pairwise-value-tax-audit locks --joint-selectors=mass_omp"
            )
        if joint_modes != ("independent_refit",):
            raise ValueError(
                "pairwise-value-tax-audit locks "
                "--joint-fit-modes=independent_refit"
            )
    if args.vp_joint_budget:
        if (
            args.post_refit_mass_greedy
            or args.vp_routing
            or args.two_step_lookahead_audit
            or hybrid_cutoffs
        ):
            raise ValueError(
                "vp-joint-budget cannot enable PRM, fixed-budget VP audit, "
                "two-step lookahead, or Hybrid trajectories"
            )


def _git_state() -> Dict[str, object]:
    try:
        return {
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "branch": subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "dirty_paths": subprocess.run(
                ["git", "status", "--short"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _finite_median(values) -> Optional[float]:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return None if not finite else float(median(finite))


def _gate_summary(
    paired_summary: Sequence[Mapping],
    candidate_records: Sequence[Mapping],
    support_overlap: Sequence[Mapping],
    failures: Sequence[Mapping],
    qfit_digest_registry: Mapping[Tuple, Mapping[int, str]],
    expected_seeds: Sequence[int],
    candidate_pool_size: int,
) -> Dict:
    pair_rows = [row for row in paired_summary if row["record_type"] == "pair_unit"]
    budget_rows = [
        row for row in paired_summary if row["record_type"] == "budget_seed_summary"
    ]
    step_rows = [
        row for row in candidate_records if int(row["candidate_mass_rank"]) == 1
    ]
    unit_ao = {}
    for row in support_overlap:
        key = (
            row.get("sample_id"),
            row.get("dataset_index"),
            row.get("layer_id"),
            row.get("kv_head_id"),
            row.get("fit_seed"),
        )
        unit_ao[key] = float(row["ao_at_max_budget"])

    digest_checks = []
    for key, by_seed in qfit_digest_registry.items():
        complete = set(by_seed) == set(expected_seeds)
        distinct = len(set(by_seed.values())) == len(expected_seeds)
        digest_checks.append(
            {
                "unit": list(key),
                "observed_seed_count": len(by_seed),
                "complete": complete,
                "distinct": distinct,
            }
        )
    qfit_distinct = bool(digest_checks) and all(
        row["complete"] and row["distinct"] for row in digest_checks
    )
    median_spearman = _finite_median(
        row["mass_output_spearman"] for row in step_rows
    )
    median_ao = _finite_median(unit_ao.values())
    test_relative_deltas = [
        row["delta_output_test_relative"]
        for row in pair_rows
        if row.get("delta_output_test_relative") is not None
    ]
    all_test_within_one_percent = bool(test_relative_deltas) and all(
        abs(float(value)) <= 0.01 for value in test_relative_deltas
    )
    proxy_good = (
        median_spearman is not None
        and median_spearman >= 0.7
        and median_ao is not None
        and median_ao >= 0.75
        and all_test_within_one_percent
    )

    budget_groups: Dict[int, List[Mapping]] = {}
    for row in budget_rows:
        budget_groups.setdefault(int(row["budget_tokens"]), []).append(row)
    budget_cell_summaries = []
    for budget, rows in sorted(budget_groups.items()):
        test_values = [
            row.get("median_seed_head_median_delta_output_test_relative")
            for row in rows
        ]
        direction_cells = sum(
            bool(row.get("at_least_two_of_three_test_directions_negative"))
            for row in rows
        )
        budget_cell_summaries.append(
            {
                "budget_tokens": budget,
                "cell_count": len(rows),
                "median_seed_head_median_delta_output_fit_relative": _finite_median(
                    row.get("median_seed_head_median_delta_output_fit_relative")
                    for row in rows
                ),
                "median_seed_head_median_delta_output_test_relative": _finite_median(
                    test_values
                ),
                "negative_direction_cell_count": int(direction_cells),
                "majority_cells_at_least_two_of_three_negative": (
                    direction_cells * 2 >= len(rows)
                ),
            }
        )
    by_budget = {
        int(row["budget_tokens"]): row for row in budget_cell_summaries
    }
    early_opportunity = any(
        budget in by_budget
        and by_budget[budget].get(
            "median_seed_head_median_delta_output_test_relative"
        )
        is not None
        and float(
            by_budget[budget][
                "median_seed_head_median_delta_output_test_relative"
            ]
        )
        <= -0.02
        and bool(by_budget[budget]["majority_cells_at_least_two_of_three_negative"])
        for budget in (4, 8)
    )
    high_budget_not_reversed = all(
        budget not in by_budget
        or by_budget[budget].get(
            "median_seed_head_median_delta_output_test_relative"
        )
        is None
        or float(
            by_budget[budget][
                "median_seed_head_median_delta_output_test_relative"
            ]
        )
        <= 0.01
        for budget in (16, 32)
    )
    selector_opportunity = early_opportunity and high_budget_not_reversed
    qfit_overfit = any(
        row.get("median_seed_head_median_delta_output_fit_relative") is not None
        and float(row["median_seed_head_median_delta_output_fit_relative"]) <= -0.02
        and row.get("median_seed_head_median_delta_output_test_relative") is not None
        and float(row["median_seed_head_median_delta_output_test_relative"]) >= 0.0
        for row in budget_rows
    )
    multiple_equivalent_supports = (
        median_ao is not None
        and median_ao < 0.5
        and all_test_within_one_percent
    )
    if selector_opportunity:
        conclusion = "selector_opportunity_run_top64"
    elif qfit_overfit:
        conclusion = "qfit_overfit_do_not_modify_omp"
    elif proxy_good:
        conclusion = "mass_is_good_proxy_stop_output_greedy"
    elif multiple_equivalent_supports:
        conclusion = "different_but_output_equivalent_supports"
    else:
        conclusion = "inconclusive"
    median_ao_at_32 = _finite_median(
        row.get("ao_at_32") for row in support_overlap
    )
    return {
        "experiment": f"mass_omp_vs_output_greedy_top{candidate_pool_size}",
        "execution_complete": len(failures) == 0 and qfit_distinct,
        "failure_count": len(failures),
        "qfit_realizations_complete_and_distinct": qfit_distinct,
        "qfit_row_multiset_digest_checks": digest_checks,
        "median_candidate_mass_output_spearman": median_spearman,
        "median_conditional_ao_at_max_budget": median_ao,
        "median_conditional_ao_at_32": median_ao_at_32,
        "budget_cell_summaries": budget_cell_summaries,
        "all_paired_qtest_deltas_within_one_percent": all_test_within_one_percent,
        "proxy_good_gate": proxy_good,
        "selector_opportunity_gate": selector_opportunity,
        "qfit_overfit_gate": qfit_overfit,
        "multiple_equivalent_supports_gate": multiple_equivalent_supports,
        "top64_saturation_evaluated": False,
        "conclusion": conclusion,
        "strict_elastic": False,
    }


def _early_hybrid_gate(
    hybrid_summary: Sequence[Mapping],
    execution_complete: bool,
    n_articles: int,
    selected_layers: Sequence[int],
    early_hybrid_smoke: bool,
    expected_unit_count: int,
    observed_unit_count: int,
) -> Optional[Dict]:
    """Apply the preregistered early-output-aware Hybrid decision gate."""

    cell_rows = [
        row
        for row in hybrid_summary
        if row.get("record_type") == "hybrid_budget_seed_summary"
    ]
    if not cell_rows:
        return None

    primary_cutoff = 4
    primary_budget = 16
    b8_budget = 8
    expected_cells = 1 if early_hybrid_smoke else n_articles * len(selected_layers)
    primary_rows = [
        row
        for row in cell_rows
        if int(row["hybrid_cutoff"]) == primary_cutoff
        and int(row["budget_tokens"]) == primary_budget
        and bool(row["is_post_switch_budget"])
    ]
    b8_rows = [
        row
        for row in cell_rows
        if int(row["hybrid_cutoff"]) == primary_cutoff
        and int(row["budget_tokens"]) == b8_budget
        and bool(row["is_post_switch_budget"])
    ]
    primary_full_gains = [
        row.get("median_seed_head_median_full_output_gain_test_relative")
        for row in primary_rows
    ]
    primary_hybrid_gains = [
        row.get("median_seed_head_median_hybrid_gain_test_relative")
        for row in primary_rows
    ]
    primary_retentions = [
        row.get("median_seed_head_median_hybrid_retention_test")
        for row in primary_rows
    ]
    b8_hybrid_gains = [
        row.get("median_seed_head_median_hybrid_gain_test_relative")
        for row in b8_rows
    ]
    observed_primary_cells = len(primary_rows)
    observed_b8_cells = len(b8_rows)
    base = {
        "enabled": True,
        "mode": "smoke" if early_hybrid_smoke else "formal",
        "primary_cutoff": primary_cutoff,
        "primary_budget": primary_budget,
        "full_gain_min_relative": HYBRID_FULL_GAIN_MIN_RELATIVE,
        "expected_primary_cell_count": expected_cells,
        "observed_primary_cell_count": observed_primary_cells,
        "observed_b8_cell_count": observed_b8_cells,
        "expected_unit_count": int(expected_unit_count),
        "observed_unit_count": int(observed_unit_count),
        "median_primary_full_output_gain_test_relative": _finite_median(
            primary_full_gains
        ),
        "median_primary_hybrid_gain_test_relative": _finite_median(
            primary_hybrid_gains
        ),
        "median_primary_hybrid_retention_test": _finite_median(
            primary_retentions
        ),
        "median_b8_hybrid_gain_test_relative": _finite_median(
            b8_hybrid_gains
        ),
        "primary_positive_hybrid_cell_count": sum(
            value is not None and float(value) > 0.0
            for value in primary_hybrid_gains
        ),
        "valid_primary_retention_cell_count": sum(
            value is not None for value in primary_retentions
        ),
    }
    if (
        not execution_complete
        or observed_unit_count != expected_unit_count
        or observed_primary_cells != expected_cells
        or observed_b8_cells != expected_cells
    ):
        return {
            **base,
            "passed": False,
            "status": "execution_incomplete",
            "recommendation": "repair_runner_or_rerun_same_protocol",
        }

    all_primary_have_full_gap = all(
        value is not None and float(value) > HYBRID_FULL_GAIN_MIN_RELATIVE
        for value in primary_full_gains
    )
    if not all_primary_have_full_gap:
        return {
            **base,
            "passed": False,
            "status": "inconclusive_no_full_og_gap",
            "recommendation": "do_not_interpret_retention_or_scale_hybrid",
        }

    if early_hybrid_smoke:
        primary = primary_rows[0]
        b8 = b8_rows[0]
        passes = (
            primary.get("median_seed_head_median_hybrid_retention_test") is not None
            and float(primary["median_seed_head_median_hybrid_retention_test"])
            >= 0.70
            and int(primary["positive_hybrid_gain_seed_count"]) >= 2
            and b8.get("median_seed_head_median_hybrid_gain_test_relative") is not None
            and float(b8["median_seed_head_median_hybrid_gain_test_relative"]) >= 0.0
        )
        return {
            **base,
            "through4_positive_hybrid_gain_seed_count": int(
                primary["positive_hybrid_gain_seed_count"]
            ),
            "through4_b8_nonreversed": bool(
                b8.get("median_seed_head_median_hybrid_gain_test_relative") is not None
                and float(b8["median_seed_head_median_hybrid_gain_test_relative"])
                >= 0.0
            ),
            "passed": passes,
            "status": "pass" if passes else "fail",
            "recommendation": (
                "run_formal_five_article_hybrid_scale"
                if passes
                else "stop_early_hybrid_and_run_mass_refit_greedy"
            ),
        }

    layer_medians = {}
    for layer_id in selected_layers:
        layer_medians[int(layer_id)] = _finite_median(
            row.get("median_seed_head_median_hybrid_gain_test_relative")
            for row in primary_rows
            if int(row["layer_id"]) == int(layer_id)
        )
    median_retention = _finite_median(primary_retentions)
    median_b8_gain = _finite_median(b8_hybrid_gains)
    passes = (
        sum(value is not None and float(value) > 0.0 for value in primary_hybrid_gains)
        >= 12
        and median_retention is not None
        and median_retention >= 0.70
        and all(
            value is not None and float(value) > 0.0
            for value in layer_medians.values()
        )
        and median_b8_gain is not None
        and median_b8_gain >= 0.0
    )
    return {
        **base,
        "required_positive_primary_cell_count": 12,
        "layer_median_primary_hybrid_gains": layer_medians,
        "passed": passes,
        "status": "pass" if passes else "fail",
        "recommendation": (
            "plan_strict_zero_refit_elastic_validation"
            if passes
            else "stop_early_hybrid_and_run_mass_refit_greedy"
        ),
    }


def _mass_selector_gap_gate(
    selector_gap_summary: Sequence[Mapping],
    execution_complete: bool,
    expected_unit_count: int,
    observed_unit_count: int,
) -> Dict:
    """Classify the B16 Output-Greedy gap using the preregistered smoke."""

    budget_rows = [
        row
        for row in selector_gap_summary
        if row.get("record_type") == "selector_gap_budget_seed_summary"
    ]
    by_budget = {
        int(row["budget_tokens"]): row
        for row in budget_rows
    }
    primary = by_budget.get(16)
    base = {
        "enabled": True,
        "mode": "smoke",
        "primary_budget": 16,
        "full_gain_min_relative": HYBRID_FULL_GAIN_MIN_RELATIVE,
        "proxy_dominated_min_recovery": 0.70,
        "objective_dominated_max_recovery": 0.30,
        "required_valid_proxy_recovery_seed_count": 2,
        "expected_unit_count": int(expected_unit_count),
        "observed_unit_count": int(observed_unit_count),
        "budget_summaries": {
            str(budget): {
                "median_full_output_gain_test_relative": row.get(
                    "median_seed_head_median_full_output_gain_test_relative"
                ),
                "median_post_refit_mass_gain_test_relative": row.get(
                    "median_seed_head_median_post_refit_mass_gain_test_relative"
                ),
                "median_proxy_recovery_test": row.get(
                    "median_seed_proxy_recovery_test"
                ),
                "positive_post_refit_mass_gain_seed_count": row.get(
                    "positive_post_refit_mass_gain_seed_count"
                ),
                "mechanism_classification": row.get(
                    "mechanism_classification"
                ),
            }
            for budget, row in sorted(by_budget.items())
        },
    }
    if (
        not execution_complete
        or observed_unit_count != expected_unit_count
        or primary is None
    ):
        return {
            **base,
            "classified": False,
            "status": "execution_incomplete",
            "recommendation": "repair_runner_or_rerun_same_protocol",
        }

    valid_seed_count = int(primary["valid_proxy_recovery_seed_count"])
    classification = str(primary["mechanism_classification"])
    primary_fields = {
        "valid_proxy_recovery_seed_count": valid_seed_count,
        "positive_post_refit_mass_gain_seed_count": int(
            primary["positive_post_refit_mass_gain_seed_count"]
        ),
        "median_primary_full_output_gain_test_relative": primary.get(
            "median_seed_head_median_full_output_gain_test_relative"
        ),
        "median_primary_post_refit_mass_gain_test_relative": primary.get(
            "median_seed_head_median_post_refit_mass_gain_test_relative"
        ),
        "median_primary_proxy_recovery_test": primary.get(
            "median_seed_proxy_recovery_test"
        ),
        "median_primary_mass_objective_gain_fit_relative": primary.get(
            "median_seed_head_median_mass_objective_gain_fit_relative"
        ),
        "median_primary_correlation_top1_agreement_rate": primary.get(
            "median_seed_head_median_prm_correlation_top1_agreement_rate"
        ),
        "median_primary_local_mass_improvement_relative": primary.get(
            "median_seed_head_median_prm_local_mass_improvement_relative"
        ),
    }
    if valid_seed_count < 2:
        return {
            **base,
            **primary_fields,
            "classified": False,
            "status": "inconclusive_no_full_og_gap",
            "recommendation": "do_not_attribute_the_selector_gap",
        }

    recommendations = {
        "correlation_proxy_dominated": (
            "develop_or_approximate_post_refit_mass_selector"
        ),
        "mass_output_objective_dominated": (
            "stop_mass_selector_optimization_and_seek_output_aware_proxy"
        ),
        "mixed_proxy_and_objective_gap": (
            "study_both_post_refit_mass_and_output_aware_selector_terms"
        ),
    }
    if classification not in recommendations:
        raise ValueError(
            f"unexpected selector-gap classification: {classification}"
        )
    return {
        **base,
        **primary_fields,
        "classified": True,
        "status": classification,
        "recommendation": recommendations[classification],
    }


def _vp_routing_gate(
    vp_summary: Sequence[Mapping],
    execution_complete: bool,
    expected_unit_count: int,
    observed_unit_count: int,
) -> Dict:
    """Classify the preregistered fixed-budget VP-Routing smoke."""

    budget_rows = [
        row
        for row in vp_summary
        if row.get("record_type") == "vp_budget_seed_summary"
    ]
    by_budget = {int(row["budget_tokens"]): row for row in budget_rows}
    primary = by_budget.get(16)
    all_band_rows = [
        row
        for row in vp_summary
        if row.get("record_type") == "vp_candidate_band_seed_summary"
        and row.get("step_band") == "all_2_16"
    ]
    candidate = all_band_rows[0] if len(all_band_rows) == 1 else None
    timing_rows = [
        row
        for row in vp_summary
        if row.get("record_type") == "vp_timing_seed_summary"
    ]
    timing = timing_rows[0] if len(timing_rows) == 1 else None
    base = {
        "enabled": True,
        "mode": "smoke",
        "primary_budget": 16,
        "full_gain_min_relative": VP_FULL_GAIN_MIN_RELATIVE,
        "strong_recovery_min": 0.70,
        "partial_recovery_min": 0.50,
        "local_top4_recall_min": 0.75,
        "local_normalized_regret_max": 0.25,
        "required_valid_recovery_seed_count": 2,
        "required_positive_gain_seed_count": 2,
        "expected_unit_count": int(expected_unit_count),
        "observed_unit_count": int(observed_unit_count),
        "budget_summaries": {
            str(budget): {
                "median_full_output_gain_test_relative": row.get(
                    "median_seed_head_median_full_output_gain_test_relative"
                ),
                "median_frozen_vp_gain_test_relative": row.get(
                    "median_seed_head_median_frozen_vp_gain_test_relative"
                ),
                "median_rerouting_vp_gain_test_relative": row.get(
                    "median_seed_head_median_rerouting_vp_gain_test_relative"
                ),
                "median_frozen_vp_recovery_test": row.get(
                    "median_seed_frozen_vp_recovery_test"
                ),
                "median_rerouting_vp_recovery_test": row.get(
                    "median_seed_rerouting_vp_recovery_test"
                ),
            }
            for budget, row in sorted(by_budget.items())
        },
    }
    if (
        not execution_complete
        or observed_unit_count != expected_unit_count
        or primary is None
        or candidate is None
        or timing is None
    ):
        return {
            **base,
            "classified": False,
            "status": "execution_incomplete",
            "recommendation": "repair_runner_or_rerun_same_protocol",
        }

    valid_seed_count = int(primary["valid_recovery_seed_count"])
    frozen_positive = int(primary["positive_frozen_vp_gain_seed_count"])
    rerouting_positive = int(primary["positive_rerouting_vp_gain_seed_count"])
    frozen_recovery = primary.get("median_seed_frozen_vp_recovery_test")
    rerouting_recovery = primary.get("median_seed_rerouting_vp_recovery_test")
    primary_fields = {
        "valid_recovery_seed_count": valid_seed_count,
        "positive_frozen_vp_gain_seed_count": frozen_positive,
        "positive_rerouting_vp_gain_seed_count": rerouting_positive,
        "median_primary_full_output_gain_test_relative": primary.get(
            "median_seed_head_median_full_output_gain_test_relative"
        ),
        "median_primary_frozen_vp_gain_test_relative": primary.get(
            "median_seed_head_median_frozen_vp_gain_test_relative"
        ),
        "median_primary_rerouting_vp_gain_test_relative": primary.get(
            "median_seed_head_median_rerouting_vp_gain_test_relative"
        ),
        "median_primary_frozen_vp_recovery_test": frozen_recovery,
        "median_primary_rerouting_vp_recovery_test": rerouting_recovery,
        "median_frozen_vp_output_top4_recall": candidate.get(
            "median_seed_head_median_frozen_vp_output_top4_recall"
        ),
        "median_rerouting_vp_output_top4_recall": candidate.get(
            "median_seed_head_median_rerouting_vp_output_top4_recall"
        ),
        "median_frozen_vp_normalized_regret": candidate.get(
            "median_seed_head_median_frozen_vp_normalized_regret"
        ),
        "median_rerouting_vp_normalized_regret": candidate.get(
            "median_seed_head_median_rerouting_vp_normalized_regret"
        ),
        "median_frozen_vp_speedup_vs_output": timing.get(
            "median_seed_head_median_frozen_vp_speedup_vs_output"
        ),
        "median_rerouting_vp_speedup_vs_output": timing.get(
            "median_seed_head_median_rerouting_vp_speedup_vs_output"
        ),
    }
    if valid_seed_count < 2:
        return {
            **base,
            **primary_fields,
            "classified": False,
            "status": "inconclusive_no_full_og_gap",
            "recommendation": "do_not_judge_vp_without_output_greedy_headroom",
        }

    def at_least(value, threshold: float) -> bool:
        return value is not None and float(value) >= threshold

    def at_most(value, threshold: float) -> bool:
        return value is not None and float(value) <= threshold

    frozen_viable = at_least(frozen_recovery, 0.50) and frozen_positive >= 2
    rerouting_viable = (
        at_least(rerouting_recovery, 0.50) and rerouting_positive >= 2
    )
    frozen_local_good = at_least(
        primary_fields["median_frozen_vp_output_top4_recall"], 0.75
    ) and at_most(primary_fields["median_frozen_vp_normalized_regret"], 0.25)
    rerouting_local_good = at_least(
        primary_fields["median_rerouting_vp_output_top4_recall"], 0.75
    ) and at_most(
        primary_fields["median_rerouting_vp_normalized_regret"], 0.25
    )

    if frozen_viable:
        if at_least(frozen_recovery, 0.70):
            status = "frozen_vp_strong"
        else:
            status = "frozen_vp_partial"
        recommendation = "advance_frozen_vp_to_medium_scale_fixed_budget"
    elif rerouting_viable:
        status = "softmax_rerouting_required"
        recommendation = "retain_softmax_rerouting_and_reduce_its_value_lsq_cost"
    elif frozen_local_good or rerouting_local_good:
        status = "path_divergence_detected"
        recommendation = "study_compounding_selection_error_before_scale_up"
    else:
        status = "vp_proxy_fail"
        recommendation = "add_beta_refit_or_higher_order_routing_terms"
    return {
        **base,
        **primary_fields,
        "classified": True,
        "status": status,
        "frozen_local_proxy_good": frozen_local_good,
        "rerouting_local_proxy_good": rerouting_local_good,
        "recommendation": recommendation,
    }


def _vp_joint_budget_execution_summary(
    *,
    failures: Sequence[Mapping],
    diagnostics: Sequence[Mapping],
    qfit_digest_registry: Mapping[Tuple, Mapping[int, str]],
    seeds: Sequence[int],
    expected_unit_count: int,
    method_record_count: int,
    objective_record_count: int,
    trajectory_record_count: int,
    budgets: Sequence[int],
    fit_modes: Sequence[str],
    selector_ids: Sequence[str],
    dense_prefix_record_count: int = 0,
    value_transition_record_count: int = 0,
    value_transition_audit: bool = False,
    evaluation_budgets: Sequence[int] = (),
    value_transition_beta_regimes: Sequence[str] = (),
    pairwise_value_tax_record_count: int = 0,
    pairwise_value_tax_audit: bool = False,
) -> Dict:
    """Technical completeness check; deliberately no scientific threshold."""

    expected_method_records = (
        expected_unit_count * len(selector_ids) * len(fit_modes) * len(budgets)
    )
    expected_objective_records = (
        expected_unit_count * len(selector_ids) * len(fit_modes)
    )
    expected_trajectory_records = (
        expected_unit_count * len(selector_ids) * max(budgets)
    )
    expected_dense_prefix_records = (
        expected_unit_count
        * len(selector_ids)
        * 4
        * len(evaluation_budgets)
        if value_transition_audit
        else 0
    )
    expected_value_transition_records = (
        expected_unit_count
        * len(selector_ids)
        * len(value_transition_beta_regimes)
        * max(0, len(evaluation_budgets) - 1)
        if value_transition_audit
        else 0
    )
    expected_pairwise_value_tax_records = (
        expected_unit_count * len(selector_ids) * 36
        if pairwise_value_tax_audit
        else 0
    )
    digests_complete_and_distinct = bool(qfit_digest_registry) and all(
        set(by_seed) == set(seeds)
        and len(set(by_seed.values())) == len(seeds)
        for by_seed in qfit_digest_registry.values()
    )
    parameters_finite = bool(diagnostics) and all(
        bool(row.get("parameters_finite")) for row in diagnostics
    )
    strict_prefix_consistent = bool(diagnostics) and all(
        bool(row.get("strict_mode_prefix_consistent")) for row in diagnostics
    )
    order_only_boundary = bool(diagnostics) and all(
        row.get("output_greedy_executed") is False
        and row.get("rerouting_vp_executed") is False
        for row in diagnostics
    )
    transition_invariants = bool(diagnostics) and all(
        bool(row.get("dense_parameter_digests_unchanged", True))
        and (
            not value_transition_audit
            or (
                row.get("shared_parameter_digests_before_dense_evaluation")
                is not None
                and set(
                    row.get(
                        "shared_parameter_digests_before_dense_evaluation"
                    )
                )
                == set(selector_ids)
                and row.get(
                    "shared_parameter_digests_before_dense_evaluation"
                )
                == row.get(
                    "shared_parameter_digests_after_dense_evaluation"
                )
                and bool(
                    row.get("heldout_targets_never_passed_to_solver")
                )
            )
        )
        and float(
            row.get("maximum_prefix_scaling_identity_relative_error", 0.0)
        )
        < 1e-6
        and float(row.get("maximum_shapley_closure_relative_error", 0.0))
        < 1e-8
        for row in diagnostics
    )
    pairwise_invariants = bool(diagnostics) and all(
        not pairwise_value_tax_audit
        or (
            bool(row.get("pairwise_value_tax_qfit_only"))
            and int(row.get("heldout_teacher_target_cache_entries", -1)) == 0
            and int(row.get("pairwise_value_tax_pair_count", 0)) == 36
            and int(row.get("pairwise_value_tax_record_count", 0)) == 36
            and float(
                row.get(
                    "maximum_pairwise_decomposition_error_relative_target",
                    float("inf"),
                )
            )
            <= 1e-9
            and float(
                row.get(
                    "maximum_pairwise_residualized_identity_error_relative_target",
                    float("inf"),
                )
            )
            <= 1e-9
            and bool(row.get("pairwise_value_tax_scalar_records_only"))
            and bool(row.get("pairwise_value_tax_nested_support_verified"))
        )
        for row in diagnostics
    )
    execution_complete = all(
        (
            len(failures) == 0,
            len(diagnostics) == expected_unit_count,
            method_record_count == expected_method_records,
            objective_record_count == expected_objective_records,
            trajectory_record_count == expected_trajectory_records,
            dense_prefix_record_count == expected_dense_prefix_records,
            value_transition_record_count == expected_value_transition_records,
            pairwise_value_tax_record_count
            == expected_pairwise_value_tax_records,
            digests_complete_and_distinct,
            parameters_finite,
            strict_prefix_consistent,
            order_only_boundary,
            transition_invariants,
            pairwise_invariants,
        )
    )
    return {
        "status": (
            "descriptive_complete" if execution_complete else "execution_incomplete"
        ),
        "scientific_pass_fail_applied": False,
        "execution_complete": execution_complete,
        "failure_count": len(failures),
        "expected_unit_count": expected_unit_count,
        "observed_unit_count": len(diagnostics),
        "selector_ids": list(selector_ids),
        "selector_count": len(selector_ids),
        "expected_method_record_count": expected_method_records,
        "observed_method_record_count": method_record_count,
        "expected_joint_objective_record_count": expected_objective_records,
        "observed_joint_objective_record_count": objective_record_count,
        "expected_trajectory_record_count": expected_trajectory_records,
        "observed_trajectory_record_count": trajectory_record_count,
        "value_transition_audit": bool(value_transition_audit),
        "evaluation_budgets": list(evaluation_budgets),
        "value_transition_beta_regimes": list(value_transition_beta_regimes),
        "expected_dense_prefix_record_count": expected_dense_prefix_records,
        "observed_dense_prefix_record_count": dense_prefix_record_count,
        "expected_value_transition_record_count": expected_value_transition_records,
        "observed_value_transition_record_count": value_transition_record_count,
        "pairwise_value_tax_audit": bool(pairwise_value_tax_audit),
        "expected_pairwise_value_tax_record_count": (
            expected_pairwise_value_tax_records
        ),
        "observed_pairwise_value_tax_record_count": (
            pairwise_value_tax_record_count
        ),
        "qfit_seed_digests_complete_and_distinct": digests_complete_and_distinct,
        "parameters_finite": parameters_finite,
        "strict_mode_prefix_consistent": strict_prefix_consistent,
        "order_only_boundary_verified": order_only_boundary,
        "value_transition_invariants_verified": transition_invariants,
        "pairwise_value_tax_invariants_verified": pairwise_invariants,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _apply_mechanism_gate(args)
    _validate_args(args)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _validate_scalar_output_dir(output_dir)
    existing = sorted(path.name for path in output_dir.iterdir() if path.name in OUTPUT_FILES)
    if existing:
        raise ValueError(
            f"output directory already contains audit results: {existing[:3]}"
        )

    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset)
    articles = dataset[
        args.start_article : args.start_article + args.n_articles
    ]
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        device=device,
        dtype=_dtype(args.dtype),
        max_model_len=args.max_model_len,
    )
    sliding_layers, _ = get_sliding_layer_info(model)
    global_layers = [
        layer
        for layer in range(int(model.config.num_hidden_layers))
        if layer not in sliding_layers
    ]
    selected_layers = _select_layers(args.layers, global_layers)
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    selected_heads = _select_heads(args.kv_heads, num_kv_heads)
    heads_per_kv_head = num_attention_heads // num_kv_heads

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
        nnls_iters=0,
        nnls_lower_bound=args.nnls_lower_bound,
        nnls_upper_bound=args.nnls_upper_bound,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_solver="lstsq",
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        use_abs_corr=False,
        normalize_exp_scores=False,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )
    config = OutputGreedyConfig(
        budgets=tuple(args.budgets),
        candidate_pool_size=args.candidate_pool_size,
        include_post_refit_mass_greedy=bool(
            args.post_refit_mass_greedy
        ),
        include_vp_routing=bool(args.vp_routing),
        include_two_step_lookahead=bool(args.two_step_lookahead_audit),
        lookahead_checkpoints=tuple(args.lookahead_checkpoints),
        hybrid_cutoffs=tuple(args.hybrid_cutoffs),
        near_tie_relative_tolerance=args.near_tie_relative_tolerance,
    )
    joint_config = (
        VPJointBudgetConfig(
            budgets=tuple(args.budgets),
            candidate_pool_size=args.candidate_pool_size,
            selector_kinds=tuple(args.joint_selectors),
            fit_modes=tuple(args.joint_fit_modes),
            budget_weights=(
                None
                if args.budget_weights is None
                else tuple(args.budget_weights)
            ),
            value_transition_audit=bool(args.joint_value_transition_audit),
            evaluation_budgets=tuple(args.joint_eval_budgets),
            value_transition_beta_regimes=tuple(
                args.value_transition_beta_regimes
            ),
            pairwise_value_tax_audit=bool(args.pairwise_value_tax_audit),
        )
        if args.vp_joint_budget
        else None
    )
    joint_selector_ids = (
        tuple(
            MASS_METHOD_ID
            if selector_kind == MASS_METHOD_ID
            else config.frozen_vp_method_id
            for selector_kind in joint_config.selector_kinds
        )
        if joint_config is not None
        else ()
    )

    candidate_records: List[Dict] = []
    mass_refit_candidate_records: List[Dict] = []
    vp_candidate_records: List[Dict] = []
    lookahead_records: List[Dict] = []
    lookahead_candidate_records: List[Dict] = []
    selector_timing_records: List[Dict] = []
    trajectory_records: List[Dict] = []
    support_overlap: List[Dict] = []
    method_records: List[Dict] = []
    joint_budget_method_records: List[Dict] = []
    joint_objective_records: List[Dict] = []
    dense_prefix_tax_records: List[Dict] = []
    value_transition_records: List[Dict] = []
    pairwise_value_tax_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []
    qfit_digest_registry: Dict[Tuple, Dict[int, str]] = {}

    _progress(
        f"[setup] articles={len(articles)} layers={selected_layers} "
        f"kv_heads={selected_heads} seeds={list(args.seeds)} "
        f"budgets={list(args.budgets)} top={args.candidate_pool_size}"
    )
    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_prefix = f"[article index={dataset_index} id={article_id}]"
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
            questions = _stable_question_sample(
                article.get("questions", []),
                args.questions_per_article,
                article_id,
                args.question_seed,
            )
            if not questions:
                raise ValueError("article contains no held-out questions")
            captured_questions = []
            for question in questions:
                queries, last_index, token_ids = _capture_question_queries(
                    model,
                    tokenizer,
                    full_cache,
                    seq_len,
                    question,
                    args.model_name,
                    device,
                )
                captured_questions.append(
                    {
                        "question": question,
                        "queries": queries,
                        "last_index": last_index,
                        "token_count": len(token_ids),
                    }
                )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": article_id,
                    "dataset_index": dataset_index,
                    "phase": "context_or_qtest",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        for fit_seed in args.seeds:
            seed_prefix = f"{article_prefix}[fit_seed={fit_seed}]"
            try:
                with _fork_seed(fit_seed, device):
                    q_fit_all, query_stats, _ = generator.generate_queries(
                        formatted_context=formatted_context,
                        past_key_values=full_cache,
                        indices=article_indices,
                    )
            except Exception as exc:
                failures.append(
                    {
                        "sample_id": article_id,
                        "dataset_index": dataset_index,
                        "fit_seed": fit_seed,
                        "phase": "qfit_generation",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            for layer_id in selected_layers:
                keys_layer, bias_layer, values_layer = _layer_components(
                    full_cache, layer_id
                )
                for kv_head_id in selected_heads:
                    unit_prefix = (
                        f"{seed_prefix}[layer={layer_id}][kv_head={kv_head_id}]"
                    )
                    try:
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                        if args.budgets[-1] > full_k.shape[0]:
                            raise ValueError(
                                "maximum fixed budget exceeds FullKV token count"
                            )
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if q_fit.shape[0] != args.queries_per_kv_head:
                            raise ValueError(
                                f"expected {args.queries_per_kv_head} Q-fit rows, "
                                f"got {q_fit.shape[0]}"
                            )
                        qfit_hash = tensor_digest(q_fit)
                        qfit_multiset_hash = tensor_row_multiset_digest(q_fit)
                        digest_key = (
                            article_id,
                            dataset_index,
                            layer_id,
                            kv_head_id,
                        )
                        by_seed = qfit_digest_registry.setdefault(digest_key, {})
                        if qfit_multiset_hash in by_seed.values():
                            duplicate_seed = next(
                                seed
                                for seed, digest in by_seed.items()
                                if digest == qfit_multiset_hash
                            )
                            raise ValueError(
                                "Q-fit row multiset duplicates seed "
                                f"{duplicate_seed}; realizations are not distinct"
                            )
                        by_seed[int(fit_seed)] = qfit_multiset_hash

                        q_head_start = kv_head_id * heads_per_kv_head
                        q_head_stop = q_head_start + heads_per_kv_head
                        test_groups = [
                            TestQueryGroup(
                                question_id=str(
                                    captured["question"].get(
                                        "question_unique_id",
                                        f"{article_id}_q{question_index}",
                                    )
                                ),
                                queries=captured["queries"][
                                    layer_id, q_head_start:q_head_stop
                                ],
                                query_head_indices=range(q_head_start, q_head_stop),
                                last_question_token_index=captured["last_index"],
                            )
                            for question_index, captured in enumerate(
                                captured_questions
                            )
                        ]
                        problem = OutputGreedyProblem(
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
                        _progress(f"{unit_prefix} starting selection audit")
                        if joint_config is not None:
                            result = run_vp_joint_budget_experiment(
                                problem,
                                omp,
                                joint_config,
                                progress=lambda message, prefix=unit_prefix: _progress(
                                    f"{prefix} {message}"
                                ),
                            )
                        else:
                            result = run_output_greedy_audit(
                                problem,
                                omp,
                                config,
                                progress=lambda message, prefix=unit_prefix: _progress(
                                    f"{prefix} {message}"
                                ),
                            )
                        provenance = {
                            "dataset_index": dataset_index,
                            "fit_seed": int(fit_seed),
                        }
                        if joint_config is not None:
                            joint_budget_method_records.extend(
                                {**row, **provenance}
                                for row in result.method_records
                            )
                            joint_objective_records.extend(
                                {**row, **provenance}
                                for row in result.joint_objective_records
                            )
                            dense_prefix_tax_records.extend(
                                {**row, **provenance}
                                for row in result.dense_prefix_tax_records
                            )
                            value_transition_records.extend(
                                {**row, **provenance}
                                for row in result.value_transition_records
                            )
                            pairwise_value_tax_records.extend(
                                {**row, **provenance}
                                for row in result.pairwise_value_tax_records
                            )
                        else:
                            candidate_records.extend(
                                {**row, **provenance}
                                for row in result.candidate_records
                            )
                            mass_refit_candidate_records.extend(
                                {**row, **provenance}
                                for row in result.mass_refit_candidate_records
                            )
                            vp_candidate_records.extend(
                                {**row, **provenance}
                                for row in result.vp_candidate_records
                            )
                            lookahead_records.extend(
                                {**row, **provenance}
                                for row in result.lookahead_records
                            )
                            lookahead_candidate_records.extend(
                                {**row, **provenance}
                                for row in result.lookahead_candidate_records
                            )
                            selector_timing_records.extend(
                                {**row, **provenance}
                                for row in result.selector_timing_records
                            )
                        trajectory_records.extend(
                            {**row, **provenance}
                            for row in result.trajectory_records
                        )
                        if joint_config is None:
                            support_overlap.extend(
                                {
                                    **row,
                                    **provenance,
                                    "qfit_digest": qfit_hash,
                                    "qfit_multiset_digest": qfit_multiset_hash,
                                }
                                for row in result.support_overlap
                            )
                            method_records.extend(
                                {**row, **provenance}
                                for row in result.method_records
                            )
                        diagnostics.append(
                            {**result.diagnostics, **provenance}
                        )
                        sample_metadata.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": int(fit_seed),
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "context_tokens": int(full_k.shape[0]),
                                "original_token_length": original_length,
                                "budgets": list(args.budgets),
                                "candidate_pool_size": args.candidate_pool_size,
                                "include_post_refit_mass_greedy": bool(
                                    args.post_refit_mass_greedy
                                ),
                                "include_vp_routing": bool(args.vp_routing),
                                "vp_joint_budget": bool(args.vp_joint_budget),
                                "joint_fit_modes": list(args.joint_fit_modes),
                                "budget_weights": (
                                    list(joint_config.budget_weights)
                                    if joint_config is not None
                                    else None
                                ),
                                "hybrid_cutoffs": list(args.hybrid_cutoffs),
                                "n_fit_queries": int(q_fit.shape[0]),
                                "qfit_digest": qfit_hash,
                                "qfit_multiset_digest": qfit_multiset_hash,
                                "question_ids": [
                                    group.question_id for group in test_groups
                                ],
                                "question_token_counts": [
                                    captured["token_count"]
                                    for captured in captured_questions
                                ],
                                "query_stats": _scalar_stats(query_stats),
                            }
                        )
                        _progress(f"{unit_prefix} complete")
                        del result, problem, test_groups, full_k, full_v, q_fit
                    except Exception as exc:
                        failures.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": int(fit_seed),
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "phase": (
                                    "vp_joint_budget_audit"
                                    if joint_config is not None
                                    else "output_greedy_audit"
                                ),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        _progress(
                            f"{unit_prefix} FAILED {type(exc).__name__}: {exc}"
                        )
            del q_fit_all
        del full_cache, captured_questions

    for key, by_seed in qfit_digest_registry.items():
        if set(by_seed) != set(args.seeds) or len(set(by_seed.values())) != len(args.seeds):
            failures.append(
                {
                    "sample_id": key[0],
                    "dataset_index": key[1],
                    "layer_id": key[2],
                    "kv_head_id": key[3],
                    "phase": "qfit_digest_validation",
                    "error": "Q-fit realizations are incomplete or non-distinct",
                }
            )

    paired_summary = build_output_greedy_paired_summary(
        method_records, candidate_records, support_overlap
    )
    hybrid_summary = build_hybrid_summary(method_records)
    selector_gap_summary = build_mass_selector_gap_summary(
        method_records, mass_refit_candidate_records
    )
    vp_routing_summary = build_vp_routing_summary(
        method_records,
        candidate_records,
        vp_candidate_records,
        selector_timing_records,
    )
    lookahead_summary = build_two_step_lookahead_summary(
        lookahead_records
    )
    selector_joint_summary = build_selector_joint_summary(
        joint_objective_records
    )
    parameter_sharing_summary = build_parameter_sharing_summary(
        joint_objective_records
    )
    layer_budget_tax_summary = build_layer_budget_tax_summary(
        joint_budget_method_records
    )
    pairwise_value_tax_summary = build_pairwise_value_tax_summary(
        pairwise_value_tax_records
    )
    gate_summary = _gate_summary(
        paired_summary,
        candidate_records,
        support_overlap,
        failures,
        qfit_digest_registry,
        args.seeds,
        args.candidate_pool_size,
    )
    lookahead_execution = None
    if config.include_two_step_lookahead:
        expected_unit_count = (
            len(articles)
            * len(selected_layers)
            * len(selected_heads)
            * len(args.seeds)
        )
        expected_record_count = expected_unit_count * len(
            config.lookahead_checkpoints
        )
        observed_units = {
            (
                row.get("sample_id"),
                row.get("dataset_index"),
                row.get("layer_id"),
                row.get("kv_head_id"),
                row.get("fit_seed"),
            )
            for row in lookahead_records
        }
        observed_unit_checkpoints = {
            (
                row.get("sample_id"),
                row.get("dataset_index"),
                row.get("layer_id"),
                row.get("kv_head_id"),
                row.get("fit_seed"),
                int(row["checkpoint"]),
            )
            for row in lookahead_records
        }
        observed_checkpoints = {
            int(row["checkpoint"]) for row in lookahead_records
        }
        recorded_outer_count = sum(
            int(row["outer_candidate_count"]) for row in lookahead_records
        )
        recorded_second_order_count = sum(
            int(row["second_order_refit_count"])
            for row in lookahead_records
        )
        candidate_second_order_count = sum(
            int(row["conditional_inner_candidate_count"])
            for row in lookahead_candidate_records
        )
        complete = (
            len(failures) == 0
            and len(observed_units) == expected_unit_count
            and len(lookahead_records) == expected_record_count
            and len(observed_unit_checkpoints) == expected_record_count
            and observed_checkpoints == set(config.lookahead_checkpoints)
            and len(lookahead_candidate_records) == recorded_outer_count
            and candidate_second_order_count == recorded_second_order_count
        )
        lookahead_execution = {
            "status": "complete" if complete else "incomplete",
            "execution_complete": complete,
            "scientific_pass_fail_applied": False,
            "candidate_pool_size": config.candidate_pool_size,
            "checkpoints": list(config.lookahead_checkpoints),
            "endpoint_budgets": [
                checkpoint + 2
                for checkpoint in config.lookahead_checkpoints
            ],
            "expected_unit_count": expected_unit_count,
            "observed_unit_count": len(observed_units),
            "expected_record_count": expected_record_count,
            "observed_record_count": len(lookahead_records),
            "observed_unique_unit_checkpoint_count": len(
                observed_unit_checkpoints
            ),
            "outer_candidate_record_count": len(
                lookahead_candidate_records
            ),
            "recorded_outer_candidate_count": recorded_outer_count,
            "recorded_second_order_refit_count": (
                recorded_second_order_count
            ),
            "candidate_implied_second_order_refit_count": (
                candidate_second_order_count
            ),
            "summary_record_count": len(lookahead_summary),
        }
        if args.two_step_lookahead_gate:
            gate_summary.update(
                {
                    "experiment": "two_step_am_lookahead_top32",
                    "conclusion": (
                        "two_step_lookahead_execution_complete"
                        if complete
                        else "two_step_lookahead_execution_incomplete"
                    ),
                    "execution_complete": complete,
                    "scientific_pass_fail_applied": False,
                }
            )
    gate_summary["two_step_lookahead_gate"] = lookahead_execution
    early_hybrid_gate = None
    if {2, 4, 8}.issubset(set(config.hybrid_cutoffs)):
        observed_unit_count = len(
            {
                (
                    row.get("sample_id"),
                    row.get("dataset_index"),
                    row.get("layer_id"),
                    row.get("kv_head_id"),
                    row.get("fit_seed"),
                )
                for row in method_records
            }
        )
        early_hybrid_gate = _early_hybrid_gate(
            hybrid_summary,
            execution_complete=bool(gate_summary["execution_complete"]),
            n_articles=len(articles),
            selected_layers=selected_layers,
            early_hybrid_smoke=bool(args.early_hybrid_gate),
            expected_unit_count=(
                len(articles) * len(selected_layers) * len(selected_heads) * len(args.seeds)
            ),
            observed_unit_count=observed_unit_count,
        )
    gate_summary["early_hybrid_gate"] = early_hybrid_gate
    if early_hybrid_gate is not None:
        gate_summary["conclusion"] = (
            f"early_hybrid_{early_hybrid_gate['status']}"
        )

    mass_selector_gate = None
    if args.mass_selector_gap_gate:
        observed_unit_count = len(
            {
                (
                    row.get("sample_id"),
                    row.get("dataset_index"),
                    row.get("layer_id"),
                    row.get("kv_head_id"),
                    row.get("fit_seed"),
                )
                for row in method_records
            }
        )
        mass_selector_gate = _mass_selector_gap_gate(
            selector_gap_summary,
            execution_complete=bool(gate_summary["execution_complete"]),
            expected_unit_count=(
                len(articles) * len(selected_layers) * len(selected_heads) * len(args.seeds)
            ),
            observed_unit_count=observed_unit_count,
        )
        gate_summary["experiment"] = (
            f"mass_selector_gap_decomposition_top{args.candidate_pool_size}"
        )
        gate_summary["conclusion"] = (
            f"mass_selector_gap_{mass_selector_gate['status']}"
        )
    gate_summary["mass_selector_gap_gate"] = mass_selector_gate

    vp_gate = None
    if args.vp_routing_gate:
        observed_unit_count = len(
            {
                (
                    row.get("sample_id"),
                    row.get("dataset_index"),
                    row.get("layer_id"),
                    row.get("kv_head_id"),
                    row.get("fit_seed"),
                )
                for row in method_records
            }
        )
        vp_gate = _vp_routing_gate(
            vp_routing_summary,
            execution_complete=bool(gate_summary["execution_complete"]),
            expected_unit_count=(
                len(articles)
                * len(selected_layers)
                * len(selected_heads)
                * len(args.seeds)
            ),
            observed_unit_count=observed_unit_count,
        )
        gate_summary["experiment"] = (
            f"fixed_budget_vp_routing_top{args.candidate_pool_size}"
        )
        gate_summary["conclusion"] = f"vp_routing_{vp_gate['status']}"
    elif config.include_vp_routing:
        gate_summary["experiment"] = (
            f"fixed_budget_vp_routing_top{args.candidate_pool_size}"
        )
        gate_summary["conclusion"] = "vp_routing_descriptive_no_gate"
    gate_summary["vp_routing_gate"] = vp_gate

    vp_joint_budget_gate = None
    if joint_config is not None:
        expected_unit_count = (
            len(articles)
            * len(selected_layers)
            * len(selected_heads)
            * len(args.seeds)
        )
        vp_joint_budget_gate = _vp_joint_budget_execution_summary(
            failures=failures,
            diagnostics=diagnostics,
            qfit_digest_registry=qfit_digest_registry,
            seeds=args.seeds,
            expected_unit_count=expected_unit_count,
            method_record_count=len(joint_budget_method_records),
            objective_record_count=len(joint_objective_records),
            trajectory_record_count=len(trajectory_records),
            budgets=joint_config.budgets,
            fit_modes=joint_config.fit_modes,
            selector_ids=joint_selector_ids,
            dense_prefix_record_count=len(dense_prefix_tax_records),
            value_transition_record_count=len(value_transition_records),
            value_transition_audit=joint_config.value_transition_audit,
            evaluation_budgets=joint_config.evaluation_budgets,
            value_transition_beta_regimes=(
                joint_config.value_transition_beta_regimes
            ),
            pairwise_value_tax_record_count=len(pairwise_value_tax_records),
            pairwise_value_tax_audit=joint_config.pairwise_value_tax_audit,
        )
        gate_summary = {
            "experiment": (
                "mass_omp_pairwise_fixed_routing_value_tax"
                if joint_config.pairwise_value_tax_audit
                else (
                    "frozen_vp_multi_budget_joint_lsq"
                    if FROZEN_VP_SELECTOR_KIND in joint_config.selector_kinds
                    else "mass_omp_multi_budget_joint_lsq"
                )
            ),
            "conclusion": vp_joint_budget_gate["status"],
            "execution_complete": vp_joint_budget_gate["execution_complete"],
            "scientific_pass_fail_applied": False,
            "vp_joint_budget_gate": vp_joint_budget_gate,
            "mechanism_gate": None,
            "early_hybrid_gate": None,
            "mass_selector_gap_gate": None,
            "vp_routing_gate": None,
        }
    else:
        gate_summary["vp_joint_budget_gate"] = None

    if joint_config is None:
        _write_jsonl(output_dir / "candidate_records.jsonl", candidate_records)
        _write_csv(output_dir / "candidate_records.csv", candidate_records)
        _write_jsonl(
            output_dir / "mass_refit_candidate_records.jsonl",
            mass_refit_candidate_records,
        )
        _write_csv(
            output_dir / "mass_refit_candidate_records.csv",
            mass_refit_candidate_records,
        )
        _write_jsonl(
            output_dir / "vp_candidate_records.jsonl", vp_candidate_records
        )
        _write_csv(output_dir / "vp_candidate_records.csv", vp_candidate_records)
        if config.include_two_step_lookahead:
            _write_jsonl(
                output_dir / "lookahead_records.jsonl", lookahead_records
            )
            _write_csv(
                output_dir / "lookahead_records.csv", lookahead_records
            )
            _write_jsonl(
                output_dir / "lookahead_candidate_records.jsonl",
                lookahead_candidate_records,
            )
            _write_csv(
                output_dir / "lookahead_candidate_records.csv",
                lookahead_candidate_records,
            )
            _write_jsonl(
                output_dir / "lookahead_summary.jsonl", lookahead_summary
            )
            _write_csv(
                output_dir / "lookahead_summary.csv", lookahead_summary
            )
        _write_jsonl(
            output_dir / "selector_timing_records.jsonl",
            selector_timing_records,
        )
        _write_csv(
            output_dir / "selector_timing_records.csv",
            selector_timing_records,
        )
    _write_jsonl(output_dir / "trajectory_records.jsonl", trajectory_records)
    _write_csv(output_dir / "trajectory_records.csv", trajectory_records)
    if joint_config is None:
        _write_jsonl(output_dir / "support_overlap.jsonl", support_overlap)
        _write_csv(output_dir / "support_overlap.csv", support_overlap)
        _write_jsonl(output_dir / "method_records.jsonl", method_records)
        _write_csv(output_dir / "method_records.csv", method_records)
        _write_jsonl(output_dir / "paired_summary.jsonl", paired_summary)
        _write_csv(output_dir / "paired_summary.csv", paired_summary)
        _write_jsonl(output_dir / "hybrid_summary.jsonl", hybrid_summary)
        _write_csv(output_dir / "hybrid_summary.csv", hybrid_summary)
        _write_jsonl(
            output_dir / "selector_gap_summary.jsonl", selector_gap_summary
        )
        _write_csv(output_dir / "selector_gap_summary.csv", selector_gap_summary)
        _write_jsonl(
            output_dir / "vp_routing_summary.jsonl", vp_routing_summary
        )
        _write_csv(output_dir / "vp_routing_summary.csv", vp_routing_summary)
    else:
        _write_jsonl(
            output_dir / "joint_budget_method_records.jsonl",
            joint_budget_method_records,
        )
        _write_csv(
            output_dir / "joint_budget_method_records.csv",
            joint_budget_method_records,
        )
        _write_jsonl(
            output_dir / "joint_objective_records.jsonl",
            joint_objective_records,
        )
        _write_csv(
            output_dir / "joint_objective_records.csv",
            joint_objective_records,
        )
        _write_jsonl(
            output_dir / "selector_joint_summary.jsonl",
            selector_joint_summary,
        )
        _write_csv(
            output_dir / "selector_joint_summary.csv",
            selector_joint_summary,
        )
        _write_jsonl(
            output_dir / "parameter_sharing_summary.jsonl",
            parameter_sharing_summary,
        )
        _write_csv(
            output_dir / "parameter_sharing_summary.csv",
            parameter_sharing_summary,
        )
        _write_jsonl(
            output_dir / "layer_budget_tax_summary.jsonl",
            layer_budget_tax_summary,
        )
        _write_csv(
            output_dir / "layer_budget_tax_summary.csv",
            layer_budget_tax_summary,
        )
        if joint_config.value_transition_audit:
            _write_jsonl(
                output_dir / "dense_prefix_tax_records.jsonl",
                dense_prefix_tax_records,
            )
            _write_csv(
                output_dir / "dense_prefix_tax_records.csv",
                dense_prefix_tax_records,
            )
            _write_jsonl(
                output_dir / "value_transition_records.jsonl",
                value_transition_records,
            )
            _write_csv(
                output_dir / "value_transition_records.csv",
                value_transition_records,
            )
        if joint_config.pairwise_value_tax_audit:
            _write_jsonl(
                output_dir / "pairwise_value_tax_records.jsonl",
                pairwise_value_tax_records,
            )
            _write_csv(
                output_dir / "pairwise_value_tax_records.csv",
                pairwise_value_tax_records,
            )
            _write_jsonl(
                output_dir / "pairwise_value_tax_summary.jsonl",
                pairwise_value_tax_summary,
            )
            _write_csv(
                output_dir / "pairwise_value_tax_summary.csv",
                pairwise_value_tax_summary,
            )
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    (output_dir / "gate_summary.json").write_text(
        json.dumps(_json_safe(gate_summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_config = {
        "experiment": (
            "two_step_am_lookahead_topk"
            if config.include_two_step_lookahead
            else (
                "fixed_budget_vp_routing"
                if config.include_vp_routing
                else (
                    "mass_selector_gap_decomposition"
                    if config.include_post_refit_mass_greedy
                    else (
                        "mass_omp_vs_output_greedy_early_hybrid"
                        if config.hybrid_cutoffs
                        else "mass_omp_vs_output_greedy"
                    )
                )
            )
        ),
        "arguments": vars(args),
        "device": device,
        "layers": selected_layers,
        "kv_heads": selected_heads,
        "method_ids": [
            "mass_omp",
            *(
                [config.post_refit_mass_method_id]
                if config.include_post_refit_mass_greedy
                else []
            ),
            *[
                config.hybrid_method_id(cutoff)
                for cutoff in config.hybrid_cutoffs
            ],
            *(
                [
                    config.frozen_vp_method_id,
                    config.rerouting_vp_method_id,
                ]
                if config.include_vp_routing
                else []
            ),
            config.output_method_id,
        ],
        "hybrid_cutoffs": list(config.hybrid_cutoffs),
        "include_post_refit_mass_greedy": bool(
            config.include_post_refit_mass_greedy
        ),
        "include_vp_routing": bool(config.include_vp_routing),
        "include_two_step_lookahead": bool(
            config.include_two_step_lookahead
        ),
        "lookahead_checkpoints": list(config.lookahead_checkpoints),
        "lookahead_endpoint_budgets": [
            checkpoint + 2 for checkpoint in config.lookahead_checkpoints
        ],
        "lookahead_oracle_scope": (
            "dynamic_mass_screened_topk_squared"
            if config.include_two_step_lookahead
            else None
        ),
        "vp_candidate_beta_mode": (
            "frozen_old_plus_scalar_mass_residual_lstsq_clamp"
            if config.include_vp_routing
            else None
        ),
        "mass_solver": "lstsq_clamp",
        "value_solver": "ordinary_lstsq",
        "strict_elastic": False,
        "multi_budget_loss": False,
        "budget_objective": "independent_checkpoint_refit",
        "git": _git_state(),
    }
    if joint_config is not None:
        run_config.update(
            {
                "experiment": (
                    "mass_omp_pairwise_fixed_routing_value_tax"
                    if joint_config.pairwise_value_tax_audit
                    else (
                        "frozen_vp_multi_budget_joint_lsq"
                        if FROZEN_VP_SELECTOR_KIND in joint_config.selector_kinds
                        else "mass_omp_multi_budget_joint_lsq"
                    )
                ),
                "method_ids": list(joint_selector_ids),
                "selector_ids": list(joint_selector_ids),
                "selector_kinds": list(joint_config.selector_kinds),
                "fit_modes": list(joint_config.fit_modes),
                "budgets": list(joint_config.budgets),
                "normalized_budget_weights": list(
                    joint_config.budget_weights
                ),
                "value_transition_audit": bool(
                    joint_config.value_transition_audit
                ),
                "evaluation_budgets": list(joint_config.evaluation_budgets),
                "value_transition_beta_regimes": list(
                    joint_config.value_transition_beta_regimes
                ),
                "pairwise_value_tax_audit": bool(
                    joint_config.pairwise_value_tax_audit
                ),
                "pairwise_value_tax_qfit_only": bool(
                    joint_config.pairwise_value_tax_audit
                ),
                "pairwise_value_tax_pair_families": (
                    ["adjacent", "doubling", "anchor32"]
                    if joint_config.pairwise_value_tax_audit
                    else []
                ),
                "pairwise_value_tax_expected_pairs_per_unit": (
                    36 if joint_config.pairwise_value_tax_audit else 0
                ),
                "pairwise_value_tax_rank_rtol": float(
                    joint_config.pairwise_value_tax_rank_rtol
                ),
                "pairwise_value_tax_low_curvature_relative_cutoff": float(
                    joint_config.pairwise_value_tax_low_curvature_relative_cutoff
                ),
                "pairwise_value_tax_normalization": (
                    "single_target_energy_sum_of_two_budget_regrets"
                    if joint_config.pairwise_value_tax_audit
                    else None
                ),
                "include_vp_routing": False,
                "output_greedy_executed": False,
                "rerouting_vp_executed": False,
                "strict_elastic_fit_modes": [
                    mode
                    for mode in ("joint_shared_sum", "max_budget_anchor")
                    if mode in joint_config.fit_modes
                ],
                "strict_elastic": (
                    "value_prefix_only"
                    if joint_config.pairwise_value_tax_audit
                    else "mode_dependent"
                ),
                "multi_budget_loss": not joint_config.pairwise_value_tax_audit,
                "budget_objective": (
                    "pairwise_equal_sum_value_tax"
                    if joint_config.pairwise_value_tax_audit
                    else "weighted_budget_sum"
                ),
                "beta_solver": "lstsq_clamp",
                "value_solver": "stacked_or_independent_ordinary_lstsq",
                "gradient_optimizer_used": False,
                "nnls_iters": 0,
            }
        )
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _validate_scalar_output_dir(output_dir)
    if joint_config is not None:
        _progress(
            f"[done] joint_budget_method_records="
            f"{len(joint_budget_method_records)} "
            f"joint_objective_records={len(joint_objective_records)} "
            f"trajectory_records={len(trajectory_records)} "
            f"selector_joint_summary={len(selector_joint_summary)} "
            f"parameter_sharing_summary={len(parameter_sharing_summary)} "
            f"layer_budget_tax_summary={len(layer_budget_tax_summary)} "
            f"dense_prefix_tax_records={len(dense_prefix_tax_records)} "
            f"value_transition_records={len(value_transition_records)} "
            f"pairwise_value_tax_records={len(pairwise_value_tax_records)} "
            f"pairwise_value_tax_summary={len(pairwise_value_tax_summary)} "
            f"failures={len(failures)} "
            f"conclusion={gate_summary['conclusion']}"
        )
    else:
        _progress(
            f"[done] method_records={len(method_records)} "
            f"candidate_records={len(candidate_records)} "
            f"mass_refit_candidate_records={len(mass_refit_candidate_records)} "
            f"vp_candidate_records={len(vp_candidate_records)} "
            f"lookahead_records={len(lookahead_records)} "
            f"lookahead_candidate_records={len(lookahead_candidate_records)} "
            f"lookahead_summary={len(lookahead_summary)} "
            f"selector_timing_records={len(selector_timing_records)} "
            f"trajectory_records={len(trajectory_records)} "
            f"hybrid_summary={len(hybrid_summary)} "
            f"selector_gap_summary={len(selector_gap_summary)} "
            f"vp_routing_summary={len(vp_routing_summary)} "
            f"failures={len(failures)} "
            f"conclusion={gate_summary['conclusion']}"
        )
    return 0 if gate_summary["execution_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
