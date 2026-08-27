#!/usr/bin/env python
"""Run the minimal AM-OMP Value-conditioning mechanism audit.

This runner selects high/low Q-fit conditioning strata from an existing
scalar-only ``budget_records.csv`` and then rebuilds the selected AM-OMP
cells.  It never reads a source-run Value, routing tensor, or Q-test metric.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.am_value_conditioning import (
    DEFAULT_AM_VALUE_CONDITIONING_BUDGETS,
    DEFAULT_NOISE_LEVELS,
    DEFAULT_NOISE_SEEDS,
    DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS,
    AMValueConditioningConfig,
    AMValueConditioningError,
    run_am_value_conditioning_audit,
    select_conditioning_strata,
)
from compaction.analysis.multi_budget_kv import MultiBudgetProblem, TestQueryGroup
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _capture_question_queries,
    _comma_floats,
    _comma_ints,
    _dtype,
    _fork_seed,
    _head_bias,
    _head_tensor,
    _json_safe,
    _layer_components,
    _scalar_stats,
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
)


def _progress(message: str) -> None:
    print(message, flush=True)


def _load_csv(path: Path) -> List[Dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing required source scalar file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load_json(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _source_checkpoint_grid(
    source_dir: Path,
    *,
    audit_budgets: Sequence[int],
    trajectory_maximum_budget: int,
) -> Tuple[int, ...]:
    """Recover the exact checkpoint schedule that generated source OMP prefixes."""

    source_config = _load_json(source_dir / "run_config.json")
    nested = source_config.get("refit_stability_config", {})
    candidates = nested.get("budgets") if isinstance(nested, Mapping) else None
    if candidates is None:
        arguments = source_config.get("arguments", {})
        candidates = arguments.get("budgets") if isinstance(arguments, Mapping) else None
    if candidates is None:
        candidates = DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS
    try:
        grid = tuple(int(value) for value in candidates)
    except (TypeError, ValueError) as error:
        raise ValueError("source run config has an invalid checkpoint budget grid") from error
    if not grid or grid[-1] != int(trajectory_maximum_budget):
        raise ValueError(
            "source checkpoint grid must end at --trajectory-maximum-budget; "
            f"got max={grid[-1] if grid else None}, requested={trajectory_maximum_budget}"
        )
    if not set(int(value) for value in audit_budgets).issubset(grid):
        raise ValueError("source checkpoint grid does not contain every requested audit budget")
    return grid


def _integer(value: object) -> int:
    return int(float(value))


def _row_context(article_id: str, dataset_index: int, fit_seed: int) -> Dict[str, object]:
    return {
        "sample_id": article_id,
        "dataset_index": int(dataset_index),
        "fit_seed": int(fit_seed),
    }


def _manifest_key(row: Mapping[str, object]) -> Tuple[int, int, int, int, int]:
    return (
        _integer(row["dataset_index"]),
        _integer(row.get("source_fit_seed", row.get("fit_seed", 0))),
        _integer(row["layer_id"]),
        _integer(row["kv_head_id"]),
        _integer(row["budget"]),
    )


def _explicit_manifest(
    *,
    article_indices: Sequence[int],
    layers: Sequence[int],
    heads: Sequence[int],
    budgets: Sequence[int],
    fit_seed: int,
) -> List[Dict[str, object]]:
    return [
        {
            "dataset_index": int(dataset_index),
            "source_fit_seed": int(fit_seed),
            "budget": int(budget),
            "layer_id": int(layer_id),
            "kv_head_id": int(kv_head_id),
            "selection_status": "selected",
            "selection_role": "explicit",
            "selection_mode": "explicit",
            "condition_field": "not_used_explicit_smoke",
            "execution_selected": True,
        }
        for dataset_index in article_indices
        for layer_id in layers
        for kv_head_id in heads
        for budget in budgets
    ]


def _mark_execution_scope(
    manifest: Sequence[Dict[str, object]], mode: str) -> List[Dict[str, object]]:
    """Mark full matched scope or a deterministic first matched analyzer smoke."""

    output = [dict(row) for row in manifest]
    for row in output:
        row["selection_mode"] = mode
        row["execution_selected"] = False
    selected = [row for row in output if row.get("selection_status") == "selected"]
    if mode == "matched":
        for row in selected:
            row["execution_selected"] = True
        return output
    if mode != "first_valid_matched":
        raise ValueError(f"unsupported matched selection mode: {mode}")
    grouped: Dict[Tuple[int, int, int], List[Dict[str, object]]] = defaultdict(list)
    for row in selected:
        grouped[
            (_integer(row["budget"]), _integer(row["layer_id"]), _integer(row["kv_head_id"]))
        ].append(row)
    for key in sorted(grouped):
        rows = grouped[key]
        roles = {str(row.get("selection_role", "")) for row in rows}
        if roles == {"low_condition", "high_condition"}:
            for row in rows:
                row["execution_selected"] = True
            return output
    return output


def _selected_unit_budget_map(
    manifest: Sequence[Mapping[str, object]],
) -> Dict[Tuple[int, int, int, int], Dict[int, Dict[str, object]]]:
    output: Dict[Tuple[int, int, int, int], Dict[int, Dict[str, object]]] = {}
    for raw in manifest:
        if not bool(raw.get("execution_selected", False)):
            continue
        if str(raw.get("selection_status", "")) != "selected":
            continue
        key = (
            _integer(raw["dataset_index"]),
            _integer(raw.get("source_fit_seed", 0)),
            _integer(raw["layer_id"]),
            _integer(raw["kv_head_id"]),
        )
        budget = _integer(raw["budget"])
        if budget in output.setdefault(key, {}):
            raise ValueError(f"duplicate executable selection cell: {key} budget={budget}")
        output[key][budget] = dict(raw)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled Y_fit perturbation audit for frozen AM-OMP support, beta, "
            "A_fit and A_test. It reconstructs attention outputs only; it does not "
            "run QA, PPL, decode, Ridge, or a Value fallback."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=5)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=(0,))
    parser.add_argument(
        "--budgets", type=_comma_ints, default=DEFAULT_AM_VALUE_CONDITIONING_BUDGETS
    )
    parser.add_argument(
        "--noise-levels", type=_comma_floats, default=DEFAULT_NOISE_LEVELS
    )
    parser.add_argument("--noise-seeds", type=_comma_ints, default=DEFAULT_NOISE_SEEDS)
    parser.add_argument("--trajectory-maximum-budget", type=int, default=256)
    parser.add_argument("--layers", default="representative4")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--selection-mode",
        choices=("matched", "first_valid_matched", "explicit"),
        default="matched",
        help=(
            "matched selects source high/low condition articles; "
            "first_valid_matched executes exactly the first valid pair for analyzer smoke; "
            "explicit ignores matching and runs the requested article range."
        ),
    )
    parser.add_argument(
        "--source-run-dir",
        default=None,
        help="Prior refit-stability run containing budget_records.csv; required for matched modes.",
    )
    parser.add_argument("--source-fit-seed", type=int, default=0)
    parser.add_argument(
        "--analysis-mode",
        choices=("full", "smoke"),
        default="full",
        help="Smoke output is implementation-only and the analyzer suppresses scientific classification.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    budgets = tuple(int(value) for value in args.budgets)
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.questions_per_article <= 0 or args.queries_per_kv_head <= 0:
        raise ValueError("question and Q_fit counts must be positive")
    AMValueConditioningConfig(
        budgets=budgets,
        noise_levels=tuple(float(value) for value in args.noise_levels),
        noise_seeds=tuple(int(value) for value in args.noise_seeds),
        trajectory_maximum_budget=args.trajectory_maximum_budget,
    )
    if args.nnls_iters != 0:
        raise ValueError("the conditioning pilot locks --nnls-iters=0")
    if args.nnls_lower_bound is not None and args.nnls_lower_bound <= 0:
        raise ValueError("nnls_lower_bound must be positive")
    if args.nnls_upper_bound is not None:
        lower = 1e-12 if args.nnls_lower_bound is None else args.nnls_lower_bound
        if args.nnls_upper_bound <= lower:
            raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
    if args.selection_mode != "explicit" and not args.source_run_dir:
        raise ValueError("--source-run-dir is required for matched selection")
    if args.selection_mode != "explicit" and args.source_fit_seed not in args.seeds:
        raise ValueError("--seeds must include --source-fit-seed for matched selection")


def _context_with_selection(
    *,
    article_id: str,
    dataset_index: int,
    fit_seed: int,
    selection: Mapping[str, object],
) -> Dict[str, object]:
    return {
        **_row_context(article_id, dataset_index, fit_seed),
        "selection_mode": selection.get("selection_mode"),
        "selection_role": selection.get("selection_role"),
        "selection_status": selection.get("selection_status"),
        "source_sample_id": selection.get("source_sample_id"),
        "source_fit_seed": selection.get("source_fit_seed"),
        "source_condition_number": selection.get("source_condition_number"),
        "source_condition_min": selection.get("source_condition_min"),
        "source_condition_max": selection.get("source_condition_max"),
        "source_condition_ratio_high_over_low": selection.get(
            "source_condition_ratio_high_over_low"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    _progress("[setup] importing experiment dependencies")
    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _validate_scalar_output_dir(output_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    full_config = AMValueConditioningConfig(
        budgets=tuple(int(value) for value in args.budgets),
        noise_levels=tuple(float(value) for value in args.noise_levels),
        noise_seeds=tuple(int(value) for value in args.noise_seeds),
        trajectory_maximum_budget=args.trajectory_maximum_budget,
    )
    _progress(
        f"[setup] loading dataset={args.dataset} model={args.model_name} device={device} "
        f"budgets={list(full_config.budgets)}"
    )
    dataset = load_dataset(args.dataset)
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
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_attention_heads))
    selected_heads = _select_heads(args.kv_heads, num_kv_heads)
    heads_per_kv_head = num_attention_heads // num_kv_heads
    requested_articles = set(
        range(args.start_article, min(args.start_article + args.n_articles, len(dataset)))
    )

    if args.selection_mode == "explicit":
        manifest = _explicit_manifest(
            article_indices=sorted(requested_articles),
            layers=selected_layers,
            heads=selected_heads,
            budgets=full_config.budgets,
            fit_seed=int(args.seeds[0]),
        )
        source_provenance = None
        trajectory_checkpoint_budgets = (
            DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS
            if int(args.trajectory_maximum_budget) == DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS[-1]
            else tuple(
                sorted({*full_config.budgets, int(args.trajectory_maximum_budget)})
            )
        )
    else:
        source_dir = Path(args.source_run_dir).resolve()
        source_rows = _load_csv(source_dir / "budget_records.csv")
        trajectory_checkpoint_budgets = _source_checkpoint_grid(
            source_dir,
            audit_budgets=full_config.budgets,
            trajectory_maximum_budget=int(full_config.trajectory_maximum_budget),
        )
        filtered_source_rows = []
        for row in source_rows:
            try:
                if _integer(row.get("dataset_index")) in requested_articles:
                    filtered_source_rows.append(row)
            except (TypeError, ValueError):
                continue
        manifest = select_conditioning_strata(
            filtered_source_rows,
            budgets=full_config.budgets,
            layer_ids=selected_layers,
            kv_head_ids=selected_heads,
            source_fit_seed=args.source_fit_seed,
        )
        manifest = _mark_execution_scope(manifest, args.selection_mode)
        source_provenance = str(source_dir)

    units = _selected_unit_budget_map(manifest)
    for row in manifest:
        row.setdefault("execution_selected", False)
        row["analysis_mode"] = args.analysis_mode
    _write_jsonl(output_dir / "selection_manifest.jsonl", manifest)
    _write_csv(output_dir / "selection_manifest.csv", manifest)
    if not units:
        run_config = {
            "experiment": "am_omp_value_conditioning_minimal_mechanism",
            "arguments": vars(args),
            "source_run_dir": source_provenance,
            "selection_manifest_count": len(manifest),
            "executed_cell_count": 0,
            "failure_count": 0,
            "analysis_mode": args.analysis_mode,
            "tensor_artifacts_saved": False,
        }
        (output_dir / "run_config.json").write_text(
            json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _progress("No executable selected cells; wrote selection manifest only.")
        return 1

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
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    conditioning_records: List[Dict] = []
    perturbation_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []
    completed_units = 0
    _progress(
        f"[setup] matched selected_cells={sum(len(value) for value in units.values())} "
        f"unit_trajectories={len(units)} layers={selected_layers} heads={selected_heads}"
    )

    units_by_article_seed: Dict[Tuple[int, int], List[Tuple[int, int, Dict[int, Dict[str, object]]]]] = defaultdict(list)
    for (dataset_index, fit_seed, layer_id, kv_head_id), by_budget in units.items():
        units_by_article_seed[(dataset_index, fit_seed)].append((layer_id, kv_head_id, by_budget))

    for (dataset_index, fit_seed), article_units in sorted(units_by_article_seed.items()):
        article = dataset[dataset_index]
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_prefix = f"[article {dataset_index} id={article_id}][seed={fit_seed}]"
        _progress(f"{article_prefix} preparing context and Q_test")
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
            with _fork_seed(fit_seed, device):
                q_fit_all, query_stats, _ = generator.generate_queries(
                    formatted_context=formatted_context,
                    past_key_values=full_cache,
                    indices=article_indices,
                )
        except Exception as error:
            rendered = f"{type(error).__name__}: {error}"
            _progress(f"{article_prefix} FAILED context_qtest_or_qfit: {rendered}")
            failures.append(
                {
                    **_row_context(article_id, dataset_index, fit_seed),
                    "phase": "context_qtest_or_qfit",
                    "error": rendered,
                }
            )
            continue

        for layer_id, kv_head_id, by_budget in sorted(article_units):
            unit_prefix = f"{article_prefix}[layer={layer_id}][kv-head={kv_head_id}]"
            budgets = tuple(sorted(by_budget))
            try:
                source_ids = {
                    str(selection["source_sample_id"])
                    for selection in by_budget.values()
                    if selection.get("source_sample_id") not in (None, "")
                }
                if source_ids and source_ids != {article_id}:
                    raise ValueError(
                        "source selection sample_id does not match the rebuilt dataset article: "
                        f"source={sorted(source_ids)}, rebuilt={article_id}"
                    )
                keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
                full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                if int(full_k.shape[0]) < int(full_config.trajectory_maximum_budget):
                    raise ValueError(
                        f"context has {full_k.shape[0]} tokens but trajectory maximum is "
                        f"{full_config.trajectory_maximum_budget}"
                    )
                q_fit = q_fit_all[layer_id, kv_head_id]
                if int(q_fit.shape[0]) < int(full_config.trajectory_maximum_budget):
                    raise ValueError(
                        f"Q_fit has {q_fit.shape[0]} rows but trajectory maximum is "
                        f"{full_config.trajectory_maximum_budget}"
                    )
                q_head_start = kv_head_id * heads_per_kv_head
                q_head_end = q_head_start + heads_per_kv_head
                test_groups = [
                    TestQueryGroup(
                        question_id=str(
                            captured["question"].get(
                                "question_unique_id", f"{article_id}_q{question_index}"
                            )
                        ),
                        queries=captured["queries"][layer_id, q_head_start:q_head_end],
                        query_head_indices=range(q_head_start, q_head_end),
                        last_question_token_index=captured["last_index"],
                    )
                    for question_index, captured in enumerate(captured_questions)
                ]
                problem = MultiBudgetProblem(
                    sample_id=article_id,
                    layer_id=layer_id,
                    kv_head_id=kv_head_id,
                    full_k=full_k,
                    full_v=full_v,
                    q_fit=q_fit,
                    test_query_groups=test_groups,
                    attention_bias_fit=_head_bias(bias_layer, kv_head_id, num_kv_heads),
                )
                local_config = AMValueConditioningConfig(
                    budgets=budgets,
                    noise_levels=full_config.noise_levels,
                    noise_seeds=full_config.noise_seeds,
                    trajectory_maximum_budget=full_config.trajectory_maximum_budget,
                    trajectory_checkpoint_budgets=trajectory_checkpoint_budgets,
                )
                _progress(f"{unit_prefix} starting frozen Value-conditioning audit budgets={list(budgets)}")
                result = run_am_value_conditioning_audit(
                    problem,
                    omp,
                    local_config,
                    progress=lambda message, prefix=unit_prefix: _progress(f"{prefix} {message}"),
                )
                for source_failure in result.failures:
                    budget = source_failure.get("budget")
                    selection = by_budget.get(int(budget)) if budget is not None else None
                    failure_context = (
                        _context_with_selection(
                            article_id=article_id,
                            dataset_index=dataset_index,
                            fit_seed=fit_seed,
                            selection=selection,
                        )
                        if selection is not None
                        else _row_context(article_id, dataset_index, fit_seed)
                    )
                    failures.append(
                        {**failure_context, "layer_id": layer_id, "kv_head_id": kv_head_id, **_json_safe(source_failure)}
                    )
                for target_rows, result_rows in (
                    (conditioning_records, result.conditioning_records),
                    (perturbation_records, result.target_perturbation_records),
                ):
                    for row in result_rows:
                        budget = int(row["budget"])
                        selection = by_budget[budget]
                        target_rows.append(
                            {
                                **row,
                                **_context_with_selection(
                                    article_id=article_id,
                                    dataset_index=dataset_index,
                                    fit_seed=fit_seed,
                                    selection=selection,
                                ),
                            }
                        )
                diagnostics.append(
                    {
                        **_row_context(article_id, dataset_index, fit_seed),
                        "layer_id": layer_id,
                        "kv_head_id": kv_head_id,
                        "audited_budgets": list(budgets),
                        **_json_safe(result.diagnostics),
                    }
                )
                sample_metadata.append(
                    {
                        **_row_context(article_id, dataset_index, fit_seed),
                        "layer_id": layer_id,
                        "kv_head_id": kv_head_id,
                        "context_tokens": int(full_k.shape[0]),
                        "original_token_length": original_length,
                        "audited_budgets": list(budgets),
                        "n_fit_queries": int(q_fit.shape[0]),
                        "question_ids": [group.question_id for group in test_groups],
                        "query_stats": _scalar_stats(query_stats),
                    }
                )
                completed_units += 1
            except Exception as error:
                rendered = f"{type(error).__name__}: {error}"
                _progress(f"{unit_prefix} FAILED conditioning_audit: {rendered}")
                failure = {
                    **_row_context(article_id, dataset_index, fit_seed),
                    "layer_id": layer_id,
                    "kv_head_id": kv_head_id,
                    "phase": "conditioning_audit",
                    "error": rendered,
                }
                if isinstance(error, AMValueConditioningError):
                    failure.update(_json_safe(error.details))
                failures.append(failure)

    outputs = {
        "conditioning_records": conditioning_records,
        "target_perturbation_records": perturbation_records,
        "diagnostics": diagnostics,
        "sample_metadata": sample_metadata,
        "failures": failures,
    }
    for name, rows in outputs.items():
        _write_jsonl(output_dir / f"{name}.jsonl", rows)
        _write_csv(output_dir / f"{name}.csv", rows)
    run_config = {
        "experiment": "am_omp_value_conditioning_minimal_mechanism",
        "claim_boundary": (
            "Frozen current AM-OMP prefix/support/beta/routing controlled target-perturbation "
            "mechanism audit; no strict Elastic, global-optimality, QA, PPL, decode, "
            "or stabilizer claim."
        ),
        "arguments": vars(args),
        "source_run_dir": source_provenance,
        "analysis_mode": args.analysis_mode,
        "conditioning_config": {
            "budgets": list(full_config.budgets),
            "noise_levels": list(full_config.noise_levels),
            "noise_seeds": list(full_config.noise_seeds),
            "trajectory_maximum_budget": full_config.trajectory_maximum_budget,
            "trajectory_checkpoint_budgets": list(trajectory_checkpoint_budgets),
            "fp64_rank_rule": "eps_fp64*max(n,b)*sigma_max",
            "fp64_rank_interpretation": (
                "FP64 SVD conditions the stored production FP32 design matrix only; "
                "it is not a physical-identifiability rank."
            ),
            "value_solvers": ["fp64_numerical_rank_svd", "fp32_gels_no_fallback"],
            "ridge_permitted": False,
            "value_solver_fallback_permitted": False,
        },
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "selection_manifest_count": len(manifest),
        "selected_cell_count": sum(len(value) for value in units.values()),
        "completed_unit_trajectories": completed_units,
        "failure_count": len(failures),
        "conditioning_record_count": len(conditioning_records),
        "target_perturbation_record_count": len(perturbation_records),
        "tensor_artifacts_saved": False,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _progress(
        f"Completed {completed_units} AM-OMP trajectories with {len(failures)} failure events. "
        f"Outputs: {output_dir}"
    )
    return 0 if completed_units else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
