#!/usr/bin/env python
"""Run the scalar-only AM Value appendability / rewrite-tax audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.am_value_appendability import (
    AMValueAppendabilityConfig,
    AMValueAppendabilityError,
    DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS,
    build_appendability_article_summary,
    run_am_value_appendability_audit,
)
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _capture_question_queries,
    _comma_ints,
    _dtype,
    _fork_seed,
    _head_bias,
    _head_tensor,
    _layer_components,
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
    _json_safe,
    _scalar_stats,
)


def _progress(message: str) -> None:
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure whether a frozen lower-budget AM Value can be extended by "
            "new suffix Values alone under one maximum OMP K/beta prefix path. "
            "It reconstructs attention outputs only; it does not run QA, PPL, "
            "decode, per-budget beta, or solution-set rescue."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=(0, 1))
    parser.add_argument(
        "--budgets", type=_comma_ints, default=DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS
    )
    parser.add_argument("--layers", default="representative1")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> AMValueAppendabilityConfig:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be positive")
    if args.questions_per_article != 3:
        raise ValueError("appendability protocol locks --questions-per-article=3")
    if args.query_config != "repeat":
        raise ValueError("appendability protocol locks --query-config=repeat")
    if args.kv_heads != "all":
        raise ValueError("appendability protocol locks --kv-heads=all")
    if args.layers not in {"representative1", "representative4"}:
        raise ValueError(
            "appendability protocol requires --layers=representative1 or representative4"
        )
    if args.queries_per_kv_head != 2048:
        raise ValueError("appendability protocol locks --queries-per-kv-head=2048")
    if args.nnls_iters != 0:
        raise ValueError("appendability protocol locks --nnls-iters=0")
    if args.nnls_lower_bound is not None and args.nnls_lower_bound <= 0:
        raise ValueError("nnls_lower_bound must be positive")
    if args.nnls_upper_bound is not None:
        lower = 1e-12 if args.nnls_lower_bound is None else args.nnls_lower_bound
        if args.nnls_upper_bound <= lower:
            raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if args.bootstrap_replicates != 10_000:
        raise ValueError("appendability protocol locks --bootstrap-replicates=10000")
    seeds = tuple(int(value) for value in args.seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if seeds != (0, 1):
        raise ValueError("appendability protocol locks --seeds=0,1")
    budgets = tuple(int(value) for value in args.budgets)
    if budgets != DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS:
        raise ValueError(
            "appendability protocol locks --budgets="
            + ",".join(str(value) for value in DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS)
        )
    return AMValueAppendabilityConfig(budgets=budgets)


def _context(article_id: str, dataset_index: int, fit_seed: int) -> Dict[str, object]:
    return {
        "article_id": str(article_id),
        "dataset_index": int(dataset_index),
        "fit_seed": int(fit_seed),
    }


def _scalar_text(value: object) -> object:
    """Serialize nested provenance as text so row outputs stay scalar-only."""

    safe = _json_safe(value)
    if isinstance(safe, (dict, list, tuple, set)):
        return json.dumps(safe, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if safe is None or isinstance(safe, (str, int, float, bool)):
        return safe
    return str(safe)


def _scalar_text_row(row: Mapping[str, object]) -> Dict[str, object]:
    return {str(key): _scalar_text(value) for key, value in row.items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = _validate_args(args)
    _progress("[setup] importing model and dataset dependencies")
    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _validate_scalar_output_dir(output_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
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

    fit_records: List[Dict] = []
    test_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []
    completed_units = 0
    stop = min(args.start_article + args.n_articles, len(dataset))
    _progress(
        f"[setup] dataset={args.dataset} model={args.model_name} device={device} "
        f"articles={args.start_article}:{stop} budgets={list(config.budgets)} "
        f"layers={selected_layers} kv_heads={selected_heads} seeds={list(args.seeds)}"
    )

    for dataset_index in range(args.start_article, stop):
        article = dataset[dataset_index]
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_prefix = f"[article {dataset_index} id={article_id}]"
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
                raise ValueError("article contains no questions")
            captured_questions = []
            for question in questions:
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
        except Exception as error:
            rendered = f"{type(error).__name__}: {error}"
            _progress(f"{article_prefix} FAILED context_or_qtest: {rendered}")
            failures.append(
                {
                    **_context(article_id, dataset_index, 0),
                    "phase": "context_or_qtest",
                    "error": rendered,
                }
            )
            continue

        for fit_seed in args.seeds:
            seed_prefix = f"{article_prefix}[seed={fit_seed}]"
            try:
                with _fork_seed(int(fit_seed), device):
                    q_fit_all, query_stats, _ = generator.generate_queries(
                        formatted_context=formatted_context,
                        past_key_values=full_cache,
                        indices=article_indices,
                    )
            except Exception as error:
                rendered = f"{type(error).__name__}: {error}"
                _progress(f"{seed_prefix} FAILED qfit_generation: {rendered}")
                failures.append(
                    {
                        **_context(article_id, dataset_index, int(fit_seed)),
                        "phase": "qfit_generation",
                        "error": rendered,
                    }
                )
                continue

            for layer_id in selected_layers:
                for kv_head_id in selected_heads:
                    unit_prefix = f"{seed_prefix}[layer={layer_id}][kv-head={kv_head_id}]"
                    try:
                        keys_layer, bias_layer, values_layer = _layer_components(
                            full_cache, layer_id
                        )
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                        if int(full_k.shape[0]) < config.budgets[-1]:
                            raise ValueError(
                                f"context has {full_k.shape[0]} tokens but maximum budget is "
                                f"{config.budgets[-1]}"
                            )
                        q_fit = q_fit_all[layer_id, kv_head_id]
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
                                queries=captured["queries"][layer_id, q_head_start:q_head_end],
                                query_head_indices=range(q_head_start, q_head_end),
                                last_question_token_index=captured["last_index"],
                            )
                            for question_index, captured in enumerate(captured_questions)
                        ]
                        problem = DualBudgetProblem(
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
                        result = run_am_value_appendability_audit(
                            problem,
                            omp,
                            config,
                            progress=lambda message, prefix=unit_prefix: _progress(
                                f"{prefix} {message}"
                            ),
                        )
                        row_context = _context(article_id, dataset_index, int(fit_seed))
                        fit_records.extend({**row, **row_context} for row in result.fit_records)
                        test_records.extend({**row, **row_context} for row in result.test_records)
                        diagnostics.append(
                            {
                                **row_context,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                **_json_safe(result.diagnostics),
                            }
                        )
                        completed_units += 1
                    except Exception as error:
                        rendered = f"{type(error).__name__}: {error}"
                        _progress(f"{unit_prefix} FAILED appendability_audit: {rendered}")
                        failure = {
                            **_context(article_id, dataset_index, int(fit_seed)),
                            "layer_id": layer_id,
                            "kv_head_id": kv_head_id,
                            "phase": "appendability_audit",
                            "error": rendered,
                        }
                        if isinstance(error, AMValueAppendabilityError):
                            failure.update(_scalar_text_row(error.details))
                        failures.append(failure)
            sample_metadata.append(
                {
                    **_context(article_id, dataset_index, int(fit_seed)),
                    "context_tokens": int(seq_len),
                    "original_token_length": original_length,
                    "n_fit_queries": int(q_fit_all.shape[2]),
                    "question_ids_text": "|".join(
                        str(question.get("question_unique_id", ""))
                        for question in questions
                    ),
                    "query_stats_json": _scalar_text(_scalar_stats(query_stats)),
                }
            )

    article_summary = build_appendability_article_summary(
        test_records,
        bootstrap_replicates=args.bootstrap_replicates,
        expected_seed_count=len(args.seeds),
        expected_kv_head_count=len(selected_heads),
    )
    protocol_stage = (
        "smoke"
        if args.n_articles == 1 and args.layers == "representative1"
        else (
            "confirmation"
            if args.n_articles == 5 and args.layers == "representative4"
            else "partial_or_custom_scope"
        )
    )
    outputs = {
        "appendability_records": fit_records,
        "appendability_test_records": test_records,
        "article_summary": article_summary,
        "diagnostics": diagnostics,
        "sample_metadata": sample_metadata,
        "failures": failures,
    }
    scalar_outputs = {
        name: [_scalar_text_row(row) for row in rows] for name, rows in outputs.items()
    }
    for name, rows in scalar_outputs.items():
        _write_jsonl(output_dir / f"{name}.jsonl", rows)
        _write_csv(output_dir / f"{name}.csv", rows)
    run_config = {
        "experiment": "am_value_appendability_rewrite_tax",
        "protocol_stage": protocol_stage,
        "claim_boundary": (
            "Fixed maximum AM-OMP Key/beta direct-prefix Value appendability "
            "audit. It measures attention-output rewrite tax only; it makes no "
            "QA, decode, Key-order, condition-number-causality, or global-chain claim."
        ),
        "arguments": vars(args),
        "appendability_config": {
            "budgets": list(config.budgets),
            "trajectory_checkpoint_budgets": list(config.trajectory_checkpoint_budgets),
            "include_maximum_anchor_transitions": config.include_maximum_anchor_transitions,
            "epsilon": config.epsilon,
            "rank_rtol": config.rank_rtol,
            "beta_contract": "maximum_budget_omp_checkpoint_prefix",
            "value_solver": "fp64_truncated_svd",
            "ridge": 0.0,
            "qtest_used_for_fitting": False,
        },
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "completed_unit_count": completed_units,
        "fit_record_count": len(fit_records),
        "test_record_count": len(test_records),
        "article_summary_count": len(article_summary),
        "failure_count": len(failures),
        "row_outputs_scalar_text_only": True,
        "tensor_artifacts_saved": False,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _progress(
        f"Completed {completed_units} appendability units; fit_records={len(fit_records)} "
        f"test_records={len(test_records)} failures={len(failures)} outputs={output_dir}"
    )
    return 0 if completed_units else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
