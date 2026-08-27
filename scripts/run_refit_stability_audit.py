#!/usr/bin/env python
"""Run the scalar-only OMP independent-refit transition-stability pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.multi_budget_kv import MultiBudgetProblem, TestQueryGroup
from compaction.analysis.refit_stability import (
    DEFAULT_REFIT_STABILITY_BUDGETS,
    RefitStabilityConfig,
    RefitStabilityNumericalError,
    run_refit_stability_audit,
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
    _scalar_stats,
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
)


DEFAULT_BUDGETS = DEFAULT_REFIT_STABILITY_BUDGETS


def _progress(message: str) -> None:
    print(message, flush=True)


def _append_audit_result(
    result,
    *,
    context: Dict,
    layer_id: int,
    kv_head_id: int,
    budget_records: List[Dict],
    routing_records: List[Dict],
    value_records: List[Dict],
    diagnostics: List[Dict],
    failures: List[Dict],
) -> int:
    """Persist one completed audit and return unresolved Value-pair count.

    ``numerically_unresolved`` is deliberately a pair-level event, not an
    exception that erases the routing records already computed for the unit.
    The failure log remains the authoritative run-completeness gate consumed
    by the analysis script.
    """

    budget_records.extend({**row, **context} for row in result.budget_records)
    routing_records.extend({**row, **context} for row in result.routing_records)
    value_records.extend({**row, **context} for row in result.value_records)
    diagnostics.append({**result.diagnostics, **context, "layer_id": layer_id, "kv_head_id": kv_head_id})
    numerical_failures = list(result.numerical_failures)
    for numerical_failure in numerical_failures:
        failure = {
            **context,
            "layer_id": layer_id,
            "kv_head_id": kv_head_id,
            "phase": "refit_stability_value_pair",
            "error": str(numerical_failure.get("error", "numerically unresolved Value pair")),
            **_json_safe(numerical_failure),
        }
        # The audit currently exposes only this recoverable class.  Preserve
        # an explicit marker here instead of relying on an exception string.
        failure["phase"] = "refit_stability_value_pair"
        failures.append(failure)
    return len(numerical_failures)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit independent beta/Value refit stability on one strict OMP "
            "support trajectory. It measures attention-output reconstruction, "
            "not QA, PPL, or compressed decode."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=5)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=(0,))
    parser.add_argument("--budgets", type=_comma_ints, default=DEFAULT_BUDGETS)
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
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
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
    if len(budgets) < 2 or budgets[0] < 2:
        raise ValueError("budgets need at least two strictly increasing values from two")
    if any(left >= right for left, right in zip(budgets, budgets[1:])):
        raise ValueError("budgets must be strictly increasing and unique")
    if args.nnls_iters != 0:
        raise ValueError("the pilot locks --nnls-iters=0 (lstsq + clamp)")
    if args.nnls_lower_bound is not None and args.nnls_lower_bound <= 0:
        raise ValueError("nnls_lower_bound must be positive")
    if args.nnls_upper_bound is not None:
        if args.nnls_upper_bound <= 0:
            raise ValueError("nnls_upper_bound must be positive")
        lower = 1e-12 if args.nnls_lower_bound is None else args.nnls_lower_bound
        if args.nnls_upper_bound <= lower:
            raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")


def _row_context(article_id: str, dataset_index: int, fit_seed: int) -> Dict[str, object]:
    return {
        "sample_id": article_id,
        "dataset_index": dataset_index,
        "fit_seed": fit_seed,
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
    budgets = tuple(int(value) for value in args.budgets)
    config = RefitStabilityConfig(budgets=budgets)

    _progress(
        f"[setup] loading dataset={args.dataset} model={args.model_name} "
        f"device={device} budgets={list(budgets)}"
    )
    dataset = load_dataset(args.dataset)
    end = min(args.start_article + args.n_articles, len(dataset))
    articles = dataset[args.start_article:end]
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

    budget_records: List[Dict] = []
    routing_records: List[Dict] = []
    value_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []
    fully_resolved_layer_heads = 0
    numerically_incomplete_layer_heads = 0
    numerically_unresolved_pair_count = 0
    _progress(
        f"[setup] ready: articles={len(articles)} seeds={list(args.seeds)} "
        f"layers={selected_layers} kv_heads={selected_heads}"
    )

    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_prefix = f"[article {dataset_index} id={article_id}]"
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
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _progress(f"{article_prefix} FAILED context_or_qtest: {error}")
            failures.append(
                {
                    "sample_id": article_id,
                    "dataset_index": dataset_index,
                    "phase": "context_or_qtest",
                    "error": error,
                }
            )
            continue

        for fit_seed in args.seeds:
            seed_prefix = f"{article_prefix}[seed={fit_seed}]"
            try:
                with _fork_seed(fit_seed, device):
                    q_fit_all, query_stats, _ = generator.generate_queries(
                        formatted_context=formatted_context,
                        past_key_values=full_cache,
                        indices=article_indices,
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                _progress(f"{seed_prefix} FAILED qfit: {error}")
                failures.append(
                    {
                        **_row_context(article_id, dataset_index, fit_seed),
                        "phase": "qfit",
                        "error": error,
                    }
                )
                continue

            for layer_id in selected_layers:
                keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
                for kv_head_id in selected_heads:
                    unit_prefix = f"{seed_prefix}[layer={layer_id}][kv-head={kv_head_id}]"
                    try:
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                        if full_k.shape[0] < budgets[-1]:
                            raise ValueError(
                                f"context has {full_k.shape[0]} tokens but maximum budget is {budgets[-1]}"
                            )
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if q_fit.shape[0] < budgets[-1]:
                            raise ValueError(
                                f"Q_fit has {q_fit.shape[0]} rows but maximum budget is {budgets[-1]}"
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
                        _progress(f"{unit_prefix} starting refit-stability audit")
                        result = run_refit_stability_audit(
                            problem,
                            omp,
                            config,
                            progress=lambda message, prefix=unit_prefix: _progress(f"{prefix} {message}"),
                        )
                        context = _row_context(article_id, dataset_index, fit_seed)
                        unresolved_pairs = _append_audit_result(
                            result,
                            context=context,
                            layer_id=layer_id,
                            kv_head_id=kv_head_id,
                            budget_records=budget_records,
                            routing_records=routing_records,
                            value_records=value_records,
                            diagnostics=diagnostics,
                            failures=failures,
                        )
                        numerically_unresolved_pair_count += unresolved_pairs
                        if unresolved_pairs:
                            numerically_incomplete_layer_heads += 1
                            _progress(
                                f"{unit_prefix} completed routing audit with {unresolved_pairs} "
                                "numerically unresolved Value pairs; formal joint result is incomplete_numeric"
                            )
                        else:
                            fully_resolved_layer_heads += 1
                        sample_metadata.append(
                            {
                                **context,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "context_tokens": int(full_k.shape[0]),
                                "original_token_length": original_length,
                                "budget_tokens": list(budgets),
                                "n_fit_queries": int(q_fit.shape[0]),
                                "question_ids": [group.question_id for group in test_groups],
                                "query_stats": _scalar_stats(query_stats),
                            }
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        _progress(f"{unit_prefix} FAILED refit_stability: {error}")
                        failure = {
                            **_row_context(article_id, dataset_index, fit_seed),
                            "layer_id": layer_id,
                            "kv_head_id": kv_head_id,
                            "phase": "refit_stability",
                            "error": error,
                        }
                        if isinstance(exc, RefitStabilityNumericalError):
                            # Preserve the exact numerical-rank counterexample
                            # in scalar/text failure logs.  It is evidence for
                            # incomplete_numeric, not a value to clamp away.
                            failure.update(_json_safe(exc.details))
                        failures.append(failure)

    outputs = {
        "budget_records": budget_records,
        "routing_stability_records": routing_records,
        "value_compatibility_records": value_records,
        "diagnostics": diagnostics,
        "sample_metadata": sample_metadata,
        "failures": failures,
    }
    for name, rows in outputs.items():
        _write_jsonl(output_dir / f"{name}.jsonl", rows)
        _write_csv(output_dir / f"{name}.csv", rows)
    run_config = {
        "experiment": "omp_independent_refit_transition_stability",
        "claim_boundary": (
            "OMP-conditioned current-fitter stability pilot; no strict Elastic, "
            "global-optimality, QA, PPL, or compressed-decode claim."
        ),
        "arguments": vars(args),
        "refit_stability_config": {
            "budgets": list(config.budgets),
            "epsilon": config.epsilon,
            "clamp_tolerance": config.clamp_tolerance,
            "modeling_rank_rtol_diagnostic_only": config.modeling_rank_rtol,
            "oracle_dominance_rtol": config.oracle_dominance_rtol,
            "projection_numerical_rank_rule": "eps_fp64*max(n,b)*sigma_max",
        },
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "successful_layer_heads": len(sample_metadata),
        "routing_complete_layer_heads": len(sample_metadata),
        "fully_resolved_layer_heads": fully_resolved_layer_heads,
        "numerically_incomplete_layer_heads": numerically_incomplete_layer_heads,
        "numerically_unresolved_pair_count": numerically_unresolved_pair_count,
        "failure_count": len(failures),
        "budget_record_count": len(budget_records),
        "routing_record_count": len(routing_records),
        "value_record_count": len(value_records),
        "tensor_artifacts_saved": False,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _progress(
        f"Completed {len(sample_metadata)} routing-complete layer/head audits "
        f"({fully_resolved_layer_heads} fully resolved; {numerically_incomplete_layer_heads} "
        f"numerically incomplete) with {len(failures)} failure events. "
        f"Outputs: {output_dir}"
    )
    return 0 if sample_metadata else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
