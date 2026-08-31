#!/usr/bin/env python
"""Run the scalar-only canonical OMP rewrite scaling audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.am_omp_rewrite_scaling import (
    AMOMPRewriteScalingConfig,
    AMOMPRewriteScalingError,
    build_omp_rewrite_scaling_summary,
    run_am_omp_rewrite_scaling_audit,
)
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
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
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
)


PROTOCOLS = {
    "smoke": {
        "n_articles": 1,
        "layers": "representative1",
        "seeds": (0, 1),
    },
    "confirmation": {
        "n_articles": 5,
        "layers": "representative4",
        "seeds": (0, 1),
    },
}


def _progress(message: str) -> None:
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one standard OMP trajectory through budgets 4,8,16,32,64 "
            "and measure FP32 Value rewrite scaling on adjacent doublings."
        )
    )
    parser.add_argument(
        "--protocol-stage", choices=tuple(PROTOCOLS), default="smoke"
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(
    args: argparse.Namespace,
) -> Tuple[AMOMPRewriteScalingConfig, Dict[str, object]]:
    if args.start_article < 0:
        raise ValueError("start_article must be non-negative")
    if args.nnls_lower_bound is not None and args.nnls_lower_bound <= 0:
        raise ValueError("nnls_lower_bound must be positive")
    if args.nnls_upper_bound is not None:
        lower = 1e-12 if args.nnls_lower_bound is None else args.nnls_lower_bound
        if args.nnls_upper_bound <= lower:
            raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
    return AMOMPRewriteScalingConfig(), dict(PROTOCOLS[args.protocol_stage])


def _context(article_id: str, dataset_index: int, fit_seed: int) -> Dict[str, object]:
    return {
        "article_id": str(article_id),
        "dataset_index": int(dataset_index),
        "fit_seed": int(fit_seed),
    }


def _scalar_text(value: object) -> object:
    safe = _json_safe(value)
    if isinstance(safe, (dict, list, tuple, set)):
        return json.dumps(safe, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if safe is None or isinstance(safe, (str, int, float, bool)):
        return safe
    return str(safe)


def _scalar_text_row(row: Mapping[str, object]) -> Dict[str, object]:
    return {str(key): _scalar_text(value) for key, value in row.items()}


def _build_decision(
    records: Sequence[Mapping[str, object]],
    checkpoints: Sequence[Mapping[str, object]],
    summary: Sequence[Mapping[str, object]],
    diagnostics: Sequence[Mapping[str, object]],
    failures: Sequence[Mapping[str, object]],
    protocol_stage: str,
) -> Dict[str, object]:
    transition_bootstrap = [
        row
        for row in summary
        if row.get("summary_level") == "article_bootstrap_transition"
    ]
    execution_complete = bool(diagnostics) and not failures
    prefix_pass = bool(diagnostics) and all(
        bool(row.get("support_prefix_exact")) for row in diagnostics
    )
    beta_pass = bool(diagnostics) and all(
        bool(row.get("per_budget_beta_refit")) for row in diagnostics
    )
    algebraic_pass = bool(records) and all(
        bool(row.get("fit_invariants_passed")) for row in records
    )
    frozen_pass = bool(records) and all(
        bool(row.get("frozen_tensors_unchanged_during_qtest"))
        and not bool(row.get("qtest_used_for_fitting"))
        for row in records
    )
    scalar_pass = bool(diagnostics) and all(
        bool(row.get("scalar_records_only")) for row in diagnostics
    )
    record_shape_pass = bool(diagnostics) and all(
        int(row.get("transition_count", -1)) == 4
        and int(row.get("checkpoint_count", -1)) == 5
        for row in diagnostics
    ) and len(records) == 4 * len(diagnostics) and len(checkpoints) == 5 * len(
        diagnostics
    )
    confirmation_coverage = bool(transition_bootstrap) and all(
        bool(row.get("article_count_complete")) for row in transition_bootstrap
    )
    engineering_pass = all(
        (
            execution_complete,
            prefix_pass,
            beta_pass,
            algebraic_pass,
            frozen_pass,
            scalar_pass,
            record_shape_pass,
        )
    )
    if not execution_complete:
        status = "execution_failed_or_incomplete"
    elif not engineering_pass:
        status = "engineering_invariant_failed"
    elif protocol_stage == "smoke":
        status = "smoke_complete_no_confirmation_claim"
    elif not confirmation_coverage:
        status = "confirmation_coverage_incomplete"
    else:
        status = "confirmation_complete_descriptive_scaling"
    return {
        "protocol_stage": protocol_stage,
        "status": status,
        "engineering_pass": engineering_pass,
        "scientific_pass": None,
        "scientific_classification": "continuous_descriptive_scaling_no_hard_threshold",
        "execution_complete": execution_complete,
        "failure_count": len(failures),
        "completed_unit_count": len(diagnostics),
        "transition_record_count": len(records),
        "checkpoint_record_count": len(checkpoints),
        "support_prefix_exact_all_units": prefix_pass,
        "per_budget_beta_refit_all_units": beta_pass,
        "fit_algebraic_invariants_all_passed": algebraic_pass,
        "frozen_qtest_all_passed": frozen_pass,
        "scalar_records_only": scalar_pass,
        "four_transitions_five_checkpoints_all_units": record_shape_pass,
        "confirmation_article_coverage_complete": confirmation_coverage,
        "effect_size_threshold": None,
        "claim_boundary": (
            "Canonical OMP 4->8->16->32->64 attention-output rewrite scaling "
            "with independent per-budget beta and default FP32 Torch Value LS; "
            "no candidate oracle, per-token localization, solver-stability, QA, "
            "PPL, decode, or global Key-order claim."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config, protocol = _validate_args(args)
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
    selected_layers = _select_layers(str(protocol["layers"]), global_layers)
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_attention_heads))
    selected_heads = _select_heads("all", num_kv_heads)
    heads_per_kv_head = num_attention_heads // num_kv_heads
    query_config = load_query_config("repeat")
    query_config.max_query_vectors_per_kv_head = 2048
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

    records: List[Dict] = []
    checkpoint_records: List[Dict] = []
    diagnostics: List[Dict] = []
    failures: List[Dict] = []
    sample_metadata: List[Dict] = []
    completed_units = 0
    n_articles = int(protocol["n_articles"])
    seeds = tuple(int(value) for value in protocol["seeds"])
    stop = min(args.start_article + n_articles, len(dataset))
    _progress(
        f"[setup] stage={args.protocol_stage} articles={args.start_article}:{stop} "
        f"layers={selected_layers} kv_heads={selected_heads} budgets={config.budgets}"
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
                article.get("questions", []), 3, article_id, args.question_seed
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

        for fit_seed in seeds:
            seed_prefix = f"{article_prefix}[seed={fit_seed}]"
            try:
                with _fork_seed(fit_seed, device):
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
                        **_context(article_id, dataset_index, fit_seed),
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
                                f"context has {full_k.shape[0]} tokens but maximum "
                                f"budget is {config.budgets[-1]}"
                            )
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if int(q_fit.shape[0]) < config.budgets[-1]:
                            raise ValueError(
                                f"Q-fit has {q_fit.shape[0]} rows but maximum budget "
                                f"is {config.budgets[-1]}"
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
                        result = run_am_omp_rewrite_scaling_audit(
                            problem,
                            omp,
                            config,
                            progress=lambda message, prefix=unit_prefix: _progress(
                                f"{prefix} {message}"
                            ),
                        )
                        row_context = _context(article_id, dataset_index, fit_seed)
                        records.extend({**row, **row_context} for row in result.records)
                        checkpoint_records.extend(
                            {**row, **row_context} for row in result.checkpoint_records
                        )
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
                        _progress(f"{unit_prefix} FAILED scaling_audit: {rendered}")
                        failure = {
                            **_context(article_id, dataset_index, fit_seed),
                            "layer_id": layer_id,
                            "kv_head_id": kv_head_id,
                            "phase": "omp_rewrite_scaling_audit",
                            "error": rendered,
                        }
                        if isinstance(error, AMOMPRewriteScalingError):
                            failure.update(_scalar_text_row(error.details))
                        failures.append(failure)
            sample_metadata.append(
                {
                    **_context(article_id, dataset_index, fit_seed),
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

    summary = build_omp_rewrite_scaling_summary(
        records,
        bootstrap_replicates=10_000,
        expected_seed_count=len(seeds),
        expected_kv_head_count=len(selected_heads),
        expected_article_count=n_articles,
    )
    decision = _build_decision(
        records,
        checkpoint_records,
        summary,
        diagnostics,
        failures,
        args.protocol_stage,
    )
    outputs = {
        "omp_rewrite_scaling_records": records,
        "omp_checkpoint_records": checkpoint_records,
        "omp_rewrite_scaling_summary": summary,
        "diagnostics": diagnostics,
        "sample_metadata": sample_metadata,
        "failures": failures,
    }
    for name, rows in outputs.items():
        scalar_rows = [_scalar_text_row(row) for row in rows]
        _write_jsonl(output_dir / f"{name}.jsonl", scalar_rows)
        _write_csv(output_dir / f"{name}.csv", scalar_rows)
    (output_dir / "omp_rewrite_scaling_decision.json").write_text(
        json.dumps(_json_safe(decision), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    run_config = {
        "experiment": "am_canonical_omp_rewrite_scaling_audit",
        "protocol_stage": args.protocol_stage,
        "arguments": vars(args),
        "protocol": protocol,
        "scaling_config": {
            "budgets": list(config.budgets),
            "transitions": [
                f"{left}->{right}"
                for left, right in zip(config.budgets, config.budgets[1:])
            ],
            "fp32_tolerance_rtol": config.fp32_tolerance_rtol,
            "beta_contract": "independent_per_budget",
            "value_solver": "torch.linalg.lstsq",
            "value_solver_driver": "default",
            "value_solver_dtype": "float32",
            "ridge": 0.0,
            "solver_fallback": False,
            "qtest_used_for_fitting": False,
        },
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "device": device,
        "completed_unit_count": completed_units,
        "transition_record_count": len(records),
        "checkpoint_record_count": len(checkpoint_records),
        "failure_count": len(failures),
        "tensor_artifacts_saved": False,
        "row_outputs_scalar_text_only": True,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(_json_safe(run_config), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _progress(
        f"Completed {completed_units} units; transitions={len(records)} "
        f"checkpoints={len(checkpoint_records)} failures={len(failures)} "
        f"outputs={output_dir}"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
