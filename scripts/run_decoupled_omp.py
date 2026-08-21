#!/usr/bin/env python
"""Run the scalar-only Original-OMP versus Decoupled-OMP experiment."""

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
from compaction.analysis.decoupled_omp import (
    DecoupledOMPConfig,
    DecoupledOMPProblem,
    TestQueryGroup,
    build_paired_summary,
    build_routing_paired_summary,
    compute_budgets,
    run_decoupled_omp_experiment,
)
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
    _progress,
    _scalar_stats,
    _select_heads,
    _select_layers,
    _stable_question_sample,
    _validate_scalar_output_dir,
    _write_csv,
    _write_jsonl,
)


DEFAULT_BUDGET_RATIOS = (0.05, 0.10)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare current AM-OMP against a fully staged unit-weight Key "
            "selector. Both arms fit beta and Value per budget after support "
            "selection and are evaluated on held-out question queries."
        )
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Model name or local Hugging Face directory. Default: {DEFAULT_MODEL_NAME}",
    )
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=10)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=(0, 1, 2))
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument(
        "--budget-ratios",
        type=_comma_floats,
        default=None,
        help="Strictly increasing cache ratios in (0,1]. Default: 0.05,0.10.",
    )
    budget_group.add_argument(
        "--budget-tokens",
        type=_comma_ints,
        default=None,
        help=(
            "Strictly increasing fixed token budgets per KV head, for example "
            "4,8,16,32. Actual per-article ratios remain recorded as provenance."
        ),
    )
    parser.add_argument("--layers", default="representative4")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument(
        "--ridge",
        type=float,
        default=0.0,
        help="Must remain 0 for the controlled ordinary-LSQ Value fit.",
    )
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=29)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--mechanism-gate",
        action="store_true",
        help=(
            "Run the fixed minimal routing-mechanism gate: one article from "
            "--start-article, the middle global layer, all KV heads, and seeds 0,1,2."
        ),
    )
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must not contain duplicates")
    if args.budget_ratios is None and args.budget_tokens is None:
        args.budget_ratios = DEFAULT_BUDGET_RATIOS
    if args.budget_tokens is not None:
        budgets = tuple(int(value) for value in args.budget_tokens)
        if len(budgets) < 2:
            raise ValueError("at least two fixed token budgets are required")
        if any(value <= 0 for value in budgets):
            raise ValueError("fixed token budgets must be positive")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("fixed token budgets must be strictly increasing")
        args.budget_tokens = budgets
    else:
        ratios = tuple(float(value) for value in args.budget_ratios)
        if len(ratios) < 2:
            raise ValueError("at least two budget ratios are required")
        if any(value <= 0 or value > 1 for value in ratios):
            raise ValueError("budget ratios must lie in (0,1]")
        if any(left >= right for left, right in zip(ratios, ratios[1:])):
            raise ValueError("budget ratios must be strictly increasing")
        args.budget_ratios = ratios
    if args.ridge != 0:
        raise ValueError("the controlled experiment requires --ridge 0")
    if args.nnls_iters != 0:
        raise ValueError("the controlled experiment requires --nnls-iters 0")
    if (
        args.nnls_lower_bound is not None
        and args.nnls_upper_bound is not None
        and args.nnls_upper_bound <= args.nnls_lower_bound
    ):
        raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
    if args.bootstrap_reps < 0:
        raise ValueError("bootstrap_reps must be non-negative")


def _apply_mechanism_gate(args: argparse.Namespace) -> None:
    """Freeze the pre-registered small routing diagnostic configuration."""

    if not args.mechanism_gate:
        return
    args.n_articles = 1
    args.layers = "representative1"
    args.kv_heads = "all"
    args.seeds = (0, 1, 2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _apply_mechanism_gate(args)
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

    _progress(
        f"[setup] loading dataset={args.dataset} and model={args.model_name} "
        f"on device={device}"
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
        nnls_iters=args.nnls_iters,
        nnls_lower_bound=args.nnls_lower_bound,
        nnls_upper_bound=args.nnls_upper_bound,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        use_abs_corr=False,
        normalize_exp_scores=False,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    fit_records: List[Dict] = []
    test_records: List[Dict] = []
    support_diagnostics: List[Dict] = []
    routing_diagnostics: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []

    _progress(
        f"[setup] ready: articles={len(articles)}, seeds={list(args.seeds)}, "
        f"layers={selected_layers}, kv_heads={selected_heads}, "
        f"budget_{'tokens' if args.budget_tokens is not None else 'ratios'}="
        f"{list(args.budget_tokens or args.budget_ratios)}"
    )

    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_position = dataset_index - args.start_article + 1
        article_prefix = f"[article {article_position}/{len(articles)} id={article_id}]"
        _progress(f"{article_prefix} preparing context and held-out Q_test")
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
                    {
                        "question": question,
                        "queries": queries,
                        "last_index": last_index,
                    }
                )
            _progress(
                f"{article_prefix} context/Q_test ready: "
                f"questions={len(captured_questions)}, context_tokens={seq_len}"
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

        for seed_position, fit_seed in enumerate(args.seeds, start=1):
            seed_prefix = (
                f"{article_prefix}[seed {seed_position}/{len(args.seeds)}={fit_seed}]"
            )
            _progress(f"{seed_prefix} generating Q_fit")
            try:
                with _fork_seed(fit_seed, device):
                    q_fit_all, query_stats, _ = generator.generate_queries(
                        formatted_context=formatted_context,
                        past_key_values=full_cache,
                        indices=article_indices,
                    )
                _progress(
                    f"{seed_prefix} Q_fit ready: "
                    f"queries_per_kv_head={args.queries_per_kv_head}"
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                _progress(f"{seed_prefix} FAILED qfit: {error}")
                failures.append(
                    {
                        "sample_id": article_id,
                        "dataset_index": dataset_index,
                        "fit_seed": fit_seed,
                        "phase": "qfit",
                        "error": error,
                    }
                )
                continue

            for layer_position, layer_id in enumerate(selected_layers, start=1):
                keys_layer, bias_layer, values_layer = _layer_components(
                    full_cache, layer_id
                )
                for head_position, kv_head_id in enumerate(selected_heads, start=1):
                    fit_prefix = (
                        f"{seed_prefix}"
                        f"[layer {layer_position}/{len(selected_layers)}={layer_id}]"
                        f"[kv-head {head_position}/{len(selected_heads)}={kv_head_id}]"
                    )
                    try:
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                        token_count = int(full_k.shape[0])
                        if args.budget_tokens is not None:
                            budgets = tuple(args.budget_tokens)
                            if budgets[-1] > token_count:
                                raise ValueError(
                                    f"fixed maximum budget {budgets[-1]} exceeds "
                                    f"the {token_count}-token FullKV context"
                                )
                            budget_ratios = tuple(
                                budget / token_count for budget in budgets
                            )
                        else:
                            budgets = compute_budgets(
                                token_count, args.budget_ratios
                            )
                            budget_ratios = tuple(args.budget_ratios)
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if q_fit.shape[0] < budgets[-1]:
                            raise ValueError(
                                f"q_fit has {q_fit.shape[0]} queries but maximum "
                                f"budget is {budgets[-1]}"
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
                            for question_index, captured in enumerate(
                                captured_questions
                            )
                        ]
                        problem = DecoupledOMPProblem(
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
                        config = DecoupledOMPConfig(
                            budgets=budgets,
                            budget_ratios=budget_ratios,
                            ridge=args.ridge,
                        )
                        _progress(
                            f"{fit_prefix} starting comparison: budgets={list(budgets)}"
                        )
                        result = run_decoupled_omp_experiment(
                            problem,
                            omp,
                            config,
                            progress=lambda message, prefix=fit_prefix: _progress(
                                f"{prefix} {message}"
                            ),
                        )
                        provenance = {
                            "dataset_index": dataset_index,
                            "fit_seed": fit_seed,
                        }
                        fit_records.extend(
                            {**row, **provenance} for row in result.fit_records
                        )
                        test_records.extend(
                            {**row, **provenance} for row in result.test_records
                        )
                        support_diagnostics.extend(
                            {**row, **provenance}
                            for row in result.support_diagnostics
                        )
                        routing_diagnostics.extend(
                            {**row, **provenance}
                            for row in result.routing_diagnostics
                        )
                        diagnostics.append({**result.diagnostics, **provenance})
                        sample_metadata.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "context_tokens": token_count,
                                "original_token_length": original_length,
                                "budget_mode": (
                                    "fixed_tokens"
                                    if args.budget_tokens is not None
                                    else "ratios"
                                ),
                                "budget_ratios": list(budget_ratios),
                                "budget_tokens": list(budgets),
                                "n_fit_queries": int(q_fit.shape[0]),
                                "question_ids": [
                                    group.question_id for group in test_groups
                                ],
                                "query_stats": _scalar_stats(query_stats),
                            }
                        )
                        _progress(
                            f"{fit_prefix} complete: caches={len(result.caches)}, "
                            "scalar_metrics_only=True"
                        )
                        del result, problem, full_k, full_v, q_fit, test_groups
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        _progress(f"{fit_prefix} FAILED decoupled_omp_fit: {error}")
                        failures.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "phase": "decoupled_omp_fit",
                                "error": error,
                            }
                        )
            del q_fit_all

        del full_cache, captured_questions

    paired_summary = build_paired_summary(
        fit_records,
        test_records,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
    )
    routing_paired_summary = build_routing_paired_summary(
        routing_diagnostics,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
    )
    _write_jsonl(output_dir / "fit_records.jsonl", fit_records)
    _write_jsonl(output_dir / "test_records.jsonl", test_records)
    _write_jsonl(
        output_dir / "support_diagnostics.jsonl", support_diagnostics
    )
    _write_jsonl(output_dir / "routing_diagnostics.jsonl", routing_diagnostics)
    _write_jsonl(output_dir / "paired_summary.jsonl", paired_summary)
    _write_jsonl(
        output_dir / "routing_paired_summary.jsonl", routing_paired_summary
    )
    _write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    _write_csv(output_dir / "fit_records.csv", fit_records)
    _write_csv(output_dir / "test_records.csv", test_records)
    _write_csv(output_dir / "support_diagnostics.csv", support_diagnostics)
    _write_csv(output_dir / "routing_diagnostics.csv", routing_diagnostics)
    _write_csv(output_dir / "paired_summary.csv", paired_summary)
    _write_csv(
        output_dir / "routing_paired_summary.csv", routing_paired_summary
    )

    run_config = {
        "experiment": "decoupled_omp_comparison",
        "definition": {
            "original": (
                "Current AM-OMP with interim lstsq+clamp beta refits during Key "
                "selection."
            ),
            "decoupled": (
                "Unit-weight residual greedy Key selection with beta fixed at zero; "
                "the full maximum-budget order is frozen before per-budget beta and "
                "Value fits. This selector is not classical orthogonal matching pursuit."
            ),
        },
        "claim_boundary": (
            "Fit and held-out attention-output reconstruction only; no QA accuracy, "
            "perplexity, or compressed-decode validation."
        ),
        "routing_diagnostic_definition": {
            "split": "held-out Q_test only",
            "beta": "frozen exact-budget beta; no diagnostic beta refit",
            "value": "not used by distribution/routing-space metrics",
            "b_compact": "D_S exp(beta) / Z_full",
            "a_compact": "D_S exp(beta) / Z_compact",
            "oracle_routing_space": (
                "L_Y is fixed-routing least-squares capacity against FullKV "
                "output Y, not deployed compact-Value loss."
            ),
        },
        "mechanism_gate": bool(args.mechanism_gate),
        "arguments": vars(args),
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "successful_layer_heads": len(sample_metadata),
        "failure_count": len(failures),
        "fit_record_count": len(fit_records),
        "test_record_count": len(test_records),
        "routing_diagnostic_count": len(routing_diagnostics),
        "paired_summary_count": len(paired_summary),
        "routing_paired_summary_count": len(routing_paired_summary),
        "tensor_artifacts_saved": False,
        "qtest_used_for_fitting": False,
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(
            _json_safe(run_config),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    _progress(
        f"Completed {len(sample_metadata)} layer/head fits with "
        f"{len(failures)} failures. Outputs: {output_dir}"
    )
    return 0 if sample_metadata else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
