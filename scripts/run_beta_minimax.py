#!/usr/bin/env python
"""Run the Q_fit-only multi-budget minimax beta/mass audit."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# beta_minimax imports NumPy before Torch; preserve that order because some
# Windows Conda environments otherwise load two incompatible OpenMP runtimes.
from compaction.analysis.beta_minimax import (
    DEFAULT_WEIGHT_MULTIPLIERS,
    BetaMinimaxConfig,
    BetaMinimaxProblem,
    compute_budgets,
    run_beta_minimax_audit,
)
from compaction.algorithms.omp import OMPCompaction
import torch


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated integer values"
        ) from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _comma_floats(value: str) -> Tuple[float, ...]:
    try:
        values = tuple(
            float(item.strip()) for item in value.split(",") if item.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated floating-point values"
        ) from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether one fixed-order shared beta vector is compatible with "
            "multiple cache budgets. This is Q_fit attention-mass fitting only: "
            "it does not fit Value or run held-out/QA evaluation."
        )
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument(
        "--n-articles",
        type=int,
        default=10,
        help="Number of articles; -1 means all articles from --start-article.",
    )
    parser.add_argument("--seeds", type=_comma_ints, default=(0, 1, 2))
    parser.add_argument(
        "--budget-ratios",
        type=_comma_floats,
        default=(0.05, 0.10),
        help="Strictly increasing cache ratios in (0,1].",
    )
    parser.add_argument(
        "--weight-multipliers",
        type=_comma_floats,
        default=DEFAULT_WEIGHT_MULTIPLIERS,
        help="Coordinate multipliers used only with --run-weighted-sweep.",
    )
    parser.add_argument(
        "--run-weighted-sweep",
        action="store_true",
        help="Opt in to joint-weighted coordinate scans (disabled by default).",
    )
    parser.add_argument(
        "--compute-support-gap",
        action="store_true",
        help="Opt in to separate per-budget OMP SupportGap runs (disabled by default).",
    )
    parser.add_argument("--layers", default="representative4")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument("--omp-nnls-iters", type=int, default=0)
    parser.add_argument("--omp-nnls-lower-bound", type=float, default=None)
    parser.add_argument("--omp-nnls-upper-bound", type=float, default=None)
    parser.add_argument("--regret-epsilon", type=float, default=1e-12)
    parser.add_argument("--solver-tolerance", type=float, default=1e-8)
    parser.add_argument("--feasibility-tolerance", type=float, default=1e-7)
    parser.add_argument("--solver-max-iters", type=int, default=500)
    parser.add_argument(
        "--inactive-relative-tolerance", type=float, default=1e-8
    )
    parser.add_argument("--pareto-tolerance", type=float, default=1e-8)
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
    if args.start_article < 0:
        raise ValueError("start_article must be non-negative")
    if args.n_articles == 0 or args.n_articles < -1:
        raise ValueError("n_articles must be positive or -1")
    if len(args.budget_ratios) < 2:
        raise ValueError("at least two budget ratios are required")
    if any(value <= 0 or value > 1 for value in args.budget_ratios):
        raise ValueError("budget ratios must lie in (0,1]")
    if any(
        left >= right
        for left, right in zip(args.budget_ratios, args.budget_ratios[1:])
    ):
        raise ValueError("budget ratios must be strictly increasing")
    if any(value <= 0 for value in args.weight_multipliers):
        raise ValueError("weight multipliers must be positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")
    if args.omp_nnls_iters < 0:
        raise ValueError("omp_nnls_iters must be non-negative")
    if (
        args.omp_nnls_lower_bound is not None
        and args.omp_nnls_upper_bound is not None
        and args.omp_nnls_upper_bound <= args.omp_nnls_lower_bound
    ):
        raise ValueError("OMP NNLS upper bound must exceed lower bound")


def _metadata(
    sample_id: str,
    dataset_index: int,
    fit_seed: int,
    layer_id: int,
    kv_head_id: int,
) -> Dict:
    return {
        "sample_id": sample_id,
        "dataset_index": int(dataset_index),
        "fit_seed": int(fit_seed),
        "layer_id": int(layer_id),
        "kv_head_id": int(kv_head_id),
    }


def _prefix_records(
    rows: Sequence[Mapping],
    metadata: Mapping,
    budgets: Sequence[int],
    budget_ratios: Sequence[float],
) -> List[Dict]:
    ratio_by_budget = {
        int(budget): float(ratio)
        for budget, ratio in zip(budgets, budget_ratios)
    }
    result = []
    for row in rows:
        item = {**metadata, **row}
        if "budget" in row:
            item["budget_ratio"] = ratio_by_budget[int(row["budget"])]
        if "from_budget" in row:
            item["from_budget_ratio"] = ratio_by_budget[int(row["from_budget"])]
        if "to_budget" in row:
            item["to_budget_ratio"] = ratio_by_budget[int(row["to_budget"])]
        if "regret_vector" in row:
            item["budget_order"] = list(int(value) for value in budgets)
            item["budget_ratio_order"] = list(
                float(value) for value in budget_ratios
            )
        result.append(item)
    return result


def _progress(message: str) -> None:
    print(message, flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    # Keep --help and parser tests lightweight; model/dataset dependencies are
    # required only after the CLI arguments have been accepted.
    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info
    from scripts.run_dual_budget_kv import (
        _fork_seed,
        _head_bias,
        _head_tensor,
        _json_safe,
        _layer_components,
        _select_heads,
        _select_layers,
        _write_csv,
        _write_jsonl,
    )

    config = BetaMinimaxConfig(
        run_weighted_sweep=bool(args.run_weighted_sweep),
        compute_support_gap=bool(args.compute_support_gap),
        weight_multipliers=tuple(args.weight_multipliers),
        regret_epsilon=args.regret_epsilon,
        solver_tolerance=args.solver_tolerance,
        feasibility_tolerance=args.feasibility_tolerance,
        solver_max_iters=args.solver_max_iters,
        inactive_relative_tolerance=args.inactive_relative_tolerance,
        pareto_tolerance=args.pareto_tolerance,
    )
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset(args.dataset)
    end = (
        len(dataset)
        if args.n_articles == -1
        else min(args.start_article + args.n_articles, len(dataset))
    )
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
    selection_omp = OMPCompaction(
        nnls_iters=args.omp_nnls_iters,
        nnls_lower_bound=args.omp_nnls_lower_bound,
        nnls_upper_bound=args.omp_nnls_upper_bound,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    regret_records: List[Dict] = []
    transition_records: List[Dict] = []
    support_gap_records: List[Dict] = []
    pareto_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    artifact_manifest: List[Dict] = []
    failures: List[Dict] = []

    total_fits = (
        len(articles) * len(args.seeds) * len(selected_layers) * len(selected_heads)
    )
    fit_number = 0
    _progress(
        f"Starting beta minimax audit: {len(articles)} articles, "
        f"{total_fits} layer/head fits, "
        f"weighted_sweep={config.run_weighted_sweep}, "
        f"support_gap={config.compute_support_gap}"
    )
    for article_position, (dataset_index, article) in enumerate(
        enumerate(articles, start=args.start_article), start=1
    ):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_prefix = (
            f"[article {article_position}/{len(articles)} id={article_id} "
            f"dataset_index={dataset_index}]"
        )
        _progress(f"{article_prefix} extracting context KV cache")
        try:
            _, full_cache, article_indices, formatted_context, original_length = (
                extract_full_kv_cache(
                    model=model,
                    tokenizer=tokenizer,
                    article_text=str(article["article"]),
                    device=device,
                    system_prompt=args.system_prompt,
                    model_name=args.model_name,
                )
            )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": article_id,
                    "dataset_index": dataset_index,
                    "phase": "context",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            _progress(f"{article_prefix} FAILED: {type(exc).__name__}: {exc}")
            continue

        for fit_seed in args.seeds:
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
                        "phase": "qfit",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                _progress(
                    f"{article_prefix}[seed {fit_seed}] FAILED Q_fit: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue

            for layer_id in selected_layers:
                keys_layer, bias_layer, _ = _layer_components(full_cache, layer_id)
                for kv_head_id in selected_heads:
                    fit_number += 1
                    metadata = _metadata(
                        article_id,
                        dataset_index,
                        fit_seed,
                        layer_id,
                        kv_head_id,
                    )
                    fit_prefix = (
                        f"[fit {fit_number}/{total_fits}]"
                        f"[article {article_position}/{len(articles)} id={article_id}]"
                        f"[seed {fit_seed} layer {layer_id} head {kv_head_id}]"
                    )
                    _progress(f"{fit_prefix} start")
                    try:
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        token_count = int(full_k.shape[0])
                        budgets = compute_budgets(token_count, args.budget_ratios)
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if q_fit.shape[0] < budgets[-1]:
                            raise ValueError(
                                f"q_fit has {q_fit.shape[0]} rows but max budget "
                                f"is {budgets[-1]}"
                            )
                        problem = BetaMinimaxProblem(
                            sample_id=article_id,
                            layer_id=layer_id,
                            kv_head_id=kv_head_id,
                            full_k=full_k,
                            q_fit=q_fit,
                            attention_bias_fit=_head_bias(
                                bias_layer, kv_head_id, num_kv_heads
                            ),
                        )
                        with _fork_seed(fit_seed, device):
                            result = run_beta_minimax_audit(
                                problem, selection_omp, budgets, config
                            )
                        regret_records.extend(
                            _prefix_records(
                                result.regret_records,
                                metadata,
                                budgets,
                                args.budget_ratios,
                            )
                        )
                        transition_records.extend(
                            _prefix_records(
                                result.transition_records,
                                metadata,
                                budgets,
                                args.budget_ratios,
                            )
                        )
                        support_gap_records.extend(
                            _prefix_records(
                                result.support_gap_records,
                                metadata,
                                budgets,
                                args.budget_ratios,
                            )
                        )
                        pareto_records.extend(
                            _prefix_records(
                                result.pareto_records,
                                metadata,
                                budgets,
                                args.budget_ratios,
                            )
                        )
                        diagnostics.append({**metadata, **result.diagnostics})
                        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", article_id)
                        artifact_path = artifact_dir / (
                            f"{safe_id}_seed{fit_seed}_L{layer_id}_H{kv_head_id}.pt"
                        )
                        torch.save(
                            {
                                "metadata": metadata,
                                "budget_ratios": tuple(args.budget_ratios),
                                **result.artifacts,
                            },
                            artifact_path,
                        )
                        artifact_manifest.append(
                            {**metadata, "path": str(artifact_path)}
                        )
                        sample_metadata.append(
                            {
                                **metadata,
                                "context_tokens": token_count,
                                "original_token_length": original_length,
                                "n_fit_queries": int(q_fit.shape[0]),
                                "budget_ratios": list(args.budget_ratios),
                                "budgets": list(budgets),
                                "query_stats": query_stats,
                            }
                        )
                        _progress(f"{fit_prefix} complete")
                    except Exception as exc:
                        failures.append(
                            {
                                **metadata,
                                "phase": "beta_minimax_fit",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        _progress(
                            f"{fit_prefix} FAILED: {type(exc).__name__}: {exc}"
                        )

    _write_jsonl(output_dir / "regret_records.jsonl", regret_records)
    _write_jsonl(output_dir / "transition_records.jsonl", transition_records)
    _write_jsonl(output_dir / "support_gap.jsonl", support_gap_records)
    _write_jsonl(output_dir / "pareto_records.jsonl", pareto_records)
    _write_jsonl(output_dir / "solver_diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "artifact_manifest.jsonl", artifact_manifest)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    _write_csv(output_dir / "regret_records.csv", regret_records)
    _write_csv(output_dir / "transition_records.csv", transition_records)
    _write_csv(output_dir / "support_gap.csv", support_gap_records)
    _write_csv(output_dir / "pareto_records.csv", pareto_records)

    run_config = {
        "experiment": "multi_budget_minimax_beta_audit",
        "claim_boundary": (
            "Q_fit-only attention-mass beta diagnostics on fixed OMP Key prefixes. "
            "No Value fitting, Q_test, QA, perplexity, or compressed-decode validation."
        ),
        "arguments": vars(args),
        "beta_minimax_config": asdict(config),
        "unused_arguments": (
            [] if args.run_weighted_sweep else ["weight_multipliers"]
        ),
        "solver_definition": (
            "Every reported independent, weighted, and minimax beta/mass fit uses "
            "CVXPY with CLARABEL on CPU float64. OMP's internal beta solver is used "
            "only to produce the fixed Key order."
        ),
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "successful_layer_heads": len(sample_metadata),
        "failure_count": len(failures),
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
    print(
        f"Completed {len(sample_metadata)} layer/head fits with "
        f"{len(failures)} failures. Outputs: {output_dir}"
    )
    return 0 if sample_metadata else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
