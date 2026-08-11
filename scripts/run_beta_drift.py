#!/usr/bin/env python
"""Run clamped-LSQ beta drift and maximum-beta prefix sharing analysis."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.beta_drift import (
    BetaMassProblem,
    BetaDriftConfig,
    budget_checkpoints,
    classify_structure,
    run_beta_drift_analysis,
    summarize_beta_sharing,
    summarize_low_rank,
)
from compaction.query_generation import QueryGenerator
from evaluation.configs.utils import load_query_config
from evaluation.datasets import load_dataset
from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
from models.generate import get_sliding_layer_info
from scripts.run_dual_budget_kv import (
    _comma_ints,
    _dtype,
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


CHECKPOINT_FIELDS = (
    "sample_id",
    "dataset_index",
    "fit_seed",
    "layer_id",
    "kv_head_id",
    "budget",
    "key_position",
    "source_token_index",
    "block_id",
    "beta",
    "weight",
    "raw_lstsq_weight",
    "weight_at_floor",
    "lower_clamped",
    "upper_clamped",
)
BUDGET_SUMMARY_FIELDS = (
    "sample_id",
    "dataset_index",
    "fit_seed",
    "layer_id",
    "kv_head_id",
    "budget",
    "solver_mode",
    "raw_lstsq_relative_residual",
    "clamped_relative_residual",
    "raw_lstsq_squared_residual",
    "clamped_squared_residual",
    "clamp_squared_residual_penalty",
    "lower_clamped_count",
    "lower_clamped_fraction",
    "upper_clamped_count",
    "upper_clamped_fraction",
    "free_weight_count",
    "free_weight_fraction",
)
DRIFT_VALUE_FIELDS = (
    "sample_id",
    "dataset_index",
    "fit_seed",
    "layer_id",
    "kv_head_id",
    "m_r",
    "m_next",
    "key_position",
    "source_token_index",
    "block_id",
    "beta_r",
    "beta_next",
    "delta_beta",
    "centered_delta_beta",
    "weight_r",
    "weight_next",
    "delta_weight",
    "lower_clamped_r",
    "lower_clamped_next",
    "upper_clamped_r",
    "upper_clamped_next",
    "active_transition",
)
BLOCK_FIELDS = (
    "sample_id",
    "dataset_index",
    "fit_seed",
    "layer_id",
    "kv_head_id",
    "m_r",
    "m_next",
    "block_id",
    "key_start",
    "key_end",
    "block_mean",
    "block_std",
    "block_rms",
)


def _comma_floats(value: str) -> Tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated ratio")
    return values


class _CsvSink:
    """Incremental CSV writer for the large per-key result tables."""

    def __init__(self, path: Path, fieldnames: Sequence[str]):
        self._handle = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=fieldnames)
        self._writer.writeheader()

    def rows(self, rows: Sequence[Mapping], metadata: Mapping) -> None:
        for row in rows:
            self._writer.writerow({**metadata, **row})

    def close(self) -> None:
        self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def _progress(message: str) -> None:
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze independently refit clamped-LSQ beta across one fixed OMP "
            "key trajectory. Outputs are mass-fit diagnostics only."
        )
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=10)
    parser.add_argument("--seeds", type=_comma_ints, default=(0, 1, 2))
    parser.add_argument(
        "--layers",
        default="representative4",
        help="representative1, representative4, or comma-separated global layer IDs",
    )
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--min-budget", type=int, default=256)
    parser.add_argument("--max-budget", type=int, default=2048)
    parser.add_argument("--budget-step", type=int, default=256)
    parser.add_argument(
        "--budget-ratios",
        type=_comma_floats,
        default=None,
        help=(
            "Optional strictly increasing cache ratios. When supplied, ratio-derived "
            "budgets replace min/max/step checkpoints."
        ),
    )
    parser.add_argument("--nnls-lower-bound", type=float, default=1e-12)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--noise-bootstrap-samples", type=int, default=4)
    parser.add_argument("--noise-bootstrap-queries", type=int, default=4096)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--sharing-bootstrap-samples", type=int, default=2000)
    parser.add_argument("--shift-threshold", type=float, default=0.90)
    parser.add_argument("--block-threshold", type=float, default=0.80)
    parser.add_argument("--low-rank-threshold", type=float, default=0.90)
    parser.add_argument("--unstructured-rank-threshold", type=float, default=0.80)
    parser.add_argument("--boundary-fraction-threshold", type=float, default=0.10)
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


def _validate_args(args) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")
    if args.sharing_bootstrap_samples <= 0:
        raise ValueError("sharing_bootstrap_samples must be positive")


def _metadata(
    article_id: str,
    dataset_index: int,
    fit_seed: int,
    layer_id: int,
    kv_head_id: int,
) -> Dict:
    return {
        "sample_id": article_id,
        "dataset_index": dataset_index,
        "fit_seed": fit_seed,
        "layer_id": layer_id,
        "kv_head_id": kv_head_id,
    }


def _select_beta_layers(selector: str, global_layers: Sequence[int]) -> Sequence[int]:
    if selector == "representative1":
        if not global_layers:
            raise ValueError("model exposes no global-attention layers")
        return [global_layers[len(global_layers) // 2]]
    return _select_layers(selector, global_layers)


def _metric_distribution(values: Sequence[float]) -> Dict:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    tensor = torch.tensor(finite, dtype=torch.float64)
    return {
        "count": len(finite),
        "mean": float(tensor.mean().item()),
        "median": float(tensor.median().item()),
        "p10": float(torch.quantile(tensor, 0.10).item()),
        "p90": float(torch.quantile(tensor, 0.90).item()),
    }


def _build_overview(summary_rows: Sequence[Mapping]) -> Sequence[Dict]:
    groups: Dict[Tuple[Optional[int], Optional[int]], list] = {(None, None): []}
    for row in summary_rows:
        groups[(None, None)].append(row)
        groups.setdefault((int(row["m_r"]), int(row["m_next"])), []).append(row)
    labels = (
        "no_change",
        "common_shift",
        "block_change",
        "low_rank_change",
        "unstructured_change",
        "mixed_or_uncertain",
        "boundary_or_clamp_dominated",
    )
    metrics = (
        "drift_rms",
        "shift_energy_ratio",
        "block_r2",
        "validation_rank4_energy",
        "active_retention",
        "active_jaccard_old_prefix",
        "delta_weight_relative_l2",
        "old_mass_rerouting_relative_l2",
        "new_block_mass_relative_l2",
        "residual_squared_gain_normalized",
    )
    output = []
    for (m_r, m_next), rows in sorted(
        groups.items(), key=lambda item: (-1, -1) if item[0][0] is None else item[0]
    ):
        result = {
            "scope": "overall" if m_r is None else "transition",
            "m_r": m_r,
            "m_next": m_next,
            "n_records": len(rows),
        }
        for label in labels:
            count = sum(row["structure_label"] == label for row in rows)
            result[f"{label}_count"] = count
            result[f"{label}_fraction"] = count / len(rows) if rows else None
        for metric in metrics:
            distribution = _metric_distribution(
                [row[metric] for row in rows if row.get(metric) is not None]
            )
            for statistic, value in distribution.items():
                result[f"{metric}_{statistic}"] = value
        worsened = sum(bool(row.get("residual_worsened", False)) for row in rows)
        result["residual_worsened_count"] = worsened
        result["residual_worsened_fraction"] = worsened / len(rows) if rows else None
        output.append(result)
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    config = BetaDriftConfig(
        block_size=args.block_size,
        min_budget=args.min_budget,
        max_budget=args.max_budget,
        budget_step=args.budget_step,
        budget_ratios=args.budget_ratios,
        nnls_lower_bound=args.nnls_lower_bound,
        nnls_upper_bound=args.nnls_upper_bound,
        noise_bootstrap_samples=args.noise_bootstrap_samples,
        noise_bootstrap_queries=args.noise_bootstrap_queries,
        bootstrap_seed=args.bootstrap_seed,
        shift_threshold=args.shift_threshold,
        block_threshold=args.block_threshold,
        low_rank_threshold=args.low_rank_threshold,
        unstructured_rank_threshold=args.unstructured_rank_threshold,
        boundary_fraction_threshold=args.boundary_fraction_threshold,
    )
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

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
    selected_layers = list(_select_beta_layers(args.layers, global_layers))
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    selected_heads = _select_heads(args.kv_heads, num_kv_heads)
    total_fits = (
        len(articles) * len(args.seeds) * len(selected_layers) * len(selected_heads)
    )
    fit_number = 0
    _progress(
        f"Starting clamped-LSQ beta drift: {len(articles)} articles, "
        f"{total_fits} layer/head fits"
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
    selection_omp = OMPCompaction(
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

    summary_rows = []
    drift_vectors = []
    sharing_rows = []
    failures = []
    sample_metadata = []
    with (
        _CsvSink(output_dir / "beta_checkpoints.csv", CHECKPOINT_FIELDS) as checkpoint_sink,
        _CsvSink(
            output_dir / "beta_budget_summary.csv", BUDGET_SUMMARY_FIELDS
        ) as budget_summary_sink,
        _CsvSink(output_dir / "beta_drift_values.csv", DRIFT_VALUE_FIELDS) as drift_sink,
        _CsvSink(output_dir / "beta_drift_blocks.csv", BLOCK_FIELDS) as block_sink,
    ):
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
                _progress(
                    f"{article_prefix} context KV ready: "
                    f"{int(seq_len)} tokens"
                )
            except Exception as exc:
                _progress(
                    f"{article_prefix} FAILED during context extraction: "
                    f"{type(exc).__name__}: {exc}"
                )
                failures.append(
                    {
                        "sample_id": article_id,
                        "dataset_index": dataset_index,
                        "phase": "context",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            for fit_seed in args.seeds:
                seed_prefix = f"{article_prefix}[seed {fit_seed}]"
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
                        f"{int(q_fit_all.shape[-2])} queries per selected head"
                    )
                except Exception as exc:
                    _progress(
                        f"{seed_prefix} FAILED during Q_fit generation: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    failures.append(
                        {
                            "sample_id": article_id,
                            "dataset_index": dataset_index,
                            "fit_seed": fit_seed,
                            "phase": "qfit",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue

                for layer_id in selected_layers:
                    keys_layer, bias_layer, _ = _layer_components(
                        full_cache, layer_id
                    )
                    for kv_head_id in selected_heads:
                        fit_number += 1
                        fit_prefix = (
                            f"[fit {fit_number}/{total_fits}]"
                            f"[article {article_position}/{len(articles)} id={article_id}]"
                            f"[seed {fit_seed} layer {layer_id} head {kv_head_id}]"
                        )
                        _progress(f"{fit_prefix} start")
                        metadata = _metadata(
                            article_id,
                            dataset_index,
                            fit_seed,
                            layer_id,
                            kv_head_id,
                        )
                        try:
                            full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                            token_count = int(full_k.shape[0])
                            budgets = budget_checkpoints(token_count, config)
                            if len(budgets) < 2:
                                raise ValueError(
                                    f"context has {token_count} keys and yields fewer "
                                    f"than two checkpoints: {list(budgets)}"
                                )
                            q_fit = q_fit_all[layer_id, kv_head_id]
                            if q_fit.shape[0] < budgets[-1]:
                                raise ValueError(
                                    f"q_fit has {q_fit.shape[0]} queries but maximum "
                                    f"budget is {budgets[-1]}"
                                )
                            problem = BetaMassProblem(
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
                                result = run_beta_drift_analysis(
                                    problem,
                                    selection_omp,
                                    config,
                                    progress=lambda message, prefix=fit_prefix: _progress(
                                        f"{prefix} {message}"
                                    ),
                                )
                            checkpoint_sink.rows(result.checkpoint_rows, metadata)
                            budget_summary_sink.rows(
                                result.budget_summary_rows, metadata
                            )
                            drift_sink.rows(result.drift_value_rows, metadata)
                            block_sink.rows(result.block_rows, metadata)
                            summary_rows.extend(
                                [{**metadata, **row} for row in result.summary_rows]
                            )
                            drift_vectors.extend(
                                [
                                    {**metadata, **row}
                                    for row in result.drift_vectors
                                ]
                            )
                            if args.budget_ratios is not None:
                                sharing_rows.extend(
                                    [
                                        {**metadata, **row}
                                        for row in result.sharing_rows
                                    ]
                                )
                            sample_metadata.append(
                                {
                                    **metadata,
                                    "context_tokens": token_count,
                                    "original_token_length": original_length,
                                    "n_fit_queries": int(q_fit.shape[0]),
                                    "budgets": list(budgets),
                                    "query_stats": query_stats,
                                }
                            )
                            _progress(f"{fit_prefix} complete")
                        except Exception as exc:
                            _progress(
                                f"{fit_prefix} FAILED: {type(exc).__name__}: {exc}"
                            )
                            failures.append(
                                {
                                    **metadata,
                                    "phase": "beta_drift_fit",
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
            _progress(f"{article_prefix} complete")

    _progress("[summary] aggregating low-rank and structure diagnostics")
    low_rank_rows, low_rank_lookup = summarize_low_rank(
        drift_vectors,
        boundary_fraction_threshold=config.boundary_fraction_threshold,
    )
    for row in summary_rows:
        low_rank = low_rank_lookup.get((int(row["m_r"]), int(row["m_next"])))
        row["validation_rank4_energy"] = (
            low_rank["validation_rank4_energy"] if low_rank else None
        )
        row["structure_label"] = classify_structure(row, config)

    _progress("[summary] writing compact CSV and JSON outputs")
    _write_csv(output_dir / "beta_drift_summary.csv", summary_rows)
    _write_csv(output_dir / "beta_drift_lowrank.csv", low_rank_rows)
    _write_csv(output_dir / "beta_drift_overview.csv", _build_overview(summary_rows))
    sharing_summary_rows = []
    sharing_verdict = {}
    if sharing_rows:
        sharing_summary_rows, sharing_verdict = summarize_beta_sharing(
            sharing_rows,
            bootstrap_samples=args.sharing_bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        _write_csv(output_dir / "beta_sharing_records.csv", sharing_rows)
        _write_csv(output_dir / "beta_sharing_summary.csv", sharing_summary_rows)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    run_config = {
        "experiment": (
            "m8_max_beta_prefix_sharing"
            if args.budget_ratios is not None
            else "clamped_lsq_beta_drift"
        ),
        "solver_mode": "clamped_lstsq",
        "claim_boundary": (
            "Q_fit-only clamped-LSQ beta/mass diagnostics. Results are not "
            "converged NNLS/QP optima and do not use Q_test or validate Value "
            "fitting, QA, perplexity, or compressed decode."
        ),
        "arguments": vars(args),
        "beta_drift_config": config.__dict__,
        "beta_sharing_verdict": sharing_verdict,
        "solver_definition": (
            "torch.linalg.lstsq(design, target, driver='gels') followed once by "
            "lower-bound and optional upper-bound clamping; no projected-gradient "
            "refinement or convergence filtering."
        ),
        "index_conventions": (
            "key_position/key_start/key_end are one-based OMP positions; "
            "source_token_index and block_id are zero-based."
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
