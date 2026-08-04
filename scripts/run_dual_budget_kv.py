#!/usr/bin/env python
"""Run selectable 5%/10% prefix-truncatable KV experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DEFAULT_METHOD_IDS,
    METHOD_NAMES,
    DualBudgetConfig,
    DualBudgetProblem,
    TestQueryGroup,
    run_dual_budget_experiment,
)
from compaction.query_generation import QueryGenerator
from evaluation.configs.utils import load_query_config
from evaluation.datasets import load_dataset
from evaluation.utils import (
    extract_full_kv_cache,
    extract_query_vectors_from_generation,
    format_question,
    load_model_and_tokenizer,
)
from models.generate import get_sliding_layer_info


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def _comma_methods(value: str) -> Tuple[str, ...]:
    result = tuple(part.strip().upper() for part in value.split(",") if part.strip())
    if not result:
        raise argparse.ArgumentTypeError("at least one method is required")
    invalid = sorted(set(result) - set(METHOD_NAMES))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unknown methods {invalid}; available methods are {sorted(METHOD_NAMES)}"
        )
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("methods must not contain duplicates")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate selected dual-budget AM-OMP variants on held-out question queries. "
            "This reconstructs attention outputs; it does not run QA accuracy."
        )
    )
    parser.add_argument(
        "--methods",
        type=_comma_methods,
        default=DEFAULT_METHOD_IDS,
        help=(
            "Comma-separated method IDs to run. Available: "
            f"{','.join(METHOD_NAMES)}. Default: {','.join(DEFAULT_METHOD_IDS)}"
        ),
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=10)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--seeds", type=_comma_ints, default=(0, 1, 2))
    parser.add_argument("--low-budget-ratio", type=float, default=0.05)
    parser.add_argument("--high-budget-ratio", type=float, default=0.10)
    parser.add_argument("--layers", default="representative4")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--lambda-low", type=float, default=1.0)
    parser.add_argument("--lambda-high", type=float, default=1.0)
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--joint-nnls-iters", type=int, default=100)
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


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _select_layers(selector: str, global_layers: Sequence[int]) -> List[int]:
    if not global_layers:
        raise ValueError("model exposes no global-attention layers")
    if selector == "representative4":
        if len(global_layers) < 4:
            return list(global_layers)
        positions = (0, (len(global_layers) - 1) / 3, 2 * (len(global_layers) - 1) / 3, len(global_layers) - 1)
        selected = []
        for position in positions:
            layer = global_layers[int(round(position))]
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


def _select_heads(selector: str, num_kv_heads: int) -> List[int]:
    if selector == "all":
        return list(range(num_kv_heads))
    heads = list(_comma_ints(selector))
    invalid = [head for head in heads if head < 0 or head >= num_kv_heads]
    if invalid:
        raise ValueError(f"invalid KV heads {invalid}; expected [0, {num_kv_heads})")
    return heads


@contextmanager
def _fork_seed(seed: int, device: str):
    devices = []
    if str(device).startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        devices = [torch.cuda.current_device() if index is None else index]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        yield


def _layer_components(cache, layer_idx: int):
    layer = cache[layer_idx]
    if len(layer) == 2:
        return layer[0], None, layer[1]
    if len(layer) == 3:
        return layer[0], layer[1], layer[2]
    raise ValueError(f"unexpected cache tuple length {len(layer)} at layer {layer_idx}")


def _head_tensor(tensor: torch.Tensor, head: int, name: str) -> torch.Tensor:
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(f"{name} requires batch size 1")
        return tensor[0, head]
    if tensor.ndim == 3:
        return tensor[head]
    raise ValueError(f"{name} has unsupported shape {tuple(tensor.shape)}")


def _head_bias(
    bias: Optional[torch.Tensor],
    head: int,
    num_kv_heads: int,
) -> Optional[torch.Tensor]:
    if bias is None:
        return None
    if bias.ndim >= 3 and bias.shape[0] == 1:
        bias = bias[0]
    if bias.ndim >= 2 and bias.shape[0] == num_kv_heads:
        return bias[head]
    return bias


def _full_cache_as_compacted(full_cache) -> Tuple:
    layers = []
    for layer_idx in range(len(full_cache)):
        keys, _, values = _layer_components(full_cache, layer_idx)
        beta = torch.zeros(keys.shape[:-1], device=keys.device, dtype=keys.dtype)
        layers.append((keys, beta, values))
    return tuple(layers)


def _stable_question_sample(
    questions: Sequence[Mapping],
    count: int,
    article_id: str,
    seed: int,
) -> List[Mapping]:
    if count <= 0:
        raise ValueError("questions_per_article must be positive")
    digest = hashlib.sha256(f"{seed}:{article_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    indices = list(range(len(questions)))
    rng.shuffle(indices)
    return [questions[index] for index in indices[: min(count, len(indices))]]


def _capture_question_queries(
    model,
    tokenizer,
    full_cache,
    seq_len: int,
    question: Mapping,
    model_name: str,
    device: str,
) -> Tuple[torch.Tensor, int, List[int]]:
    prompt = format_question(
        tokenizer,
        str(question["question"]),
        options=question.get("options"),
        model_name=model_name,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    token_ids = tokenized["input_ids"][0].tolist()
    if not token_ids:
        raise ValueError("formatted question produced no tokens")
    try:
        special_mask = tokenizer.get_special_tokens_mask(
            token_ids, already_has_special_tokens=True
        )
        content_positions = [
            index for index, is_special in enumerate(special_mask) if not is_special
        ]
        last_question_token_index = (
            content_positions[-1] if content_positions else len(token_ids) - 1
        )
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        last_question_token_index = len(token_ids) - 1
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    eval_queries_per_kv_head = len(token_ids) * (
        num_attention_heads // num_kv_heads
    )
    queries, total_tokens = extract_query_vectors_from_generation(
        model=model,
        compacted_cache=_full_cache_as_compacted(full_cache),
        generated_token_ids=token_ids,
        eval_queries_per_kv_head=eval_queries_per_kv_head,
        device=device,
        original_seq_len=seq_len,
    )
    if total_tokens != len(token_ids) or queries.shape[2] != len(token_ids):
        raise RuntimeError(
            f"Q_test token mismatch: input={len(token_ids)}, "
            f"captured={queries.shape[2]}, seen={total_tokens}"
        )
    return queries, last_question_token_index, token_ids


def _write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    _json_safe(row),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return value


def _distribution(values: Sequence[float]) -> Dict:
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "count": len(values),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "median": float(tensor.median().item()),
        "p90": float(torch.quantile(tensor, 0.9).item()),
    }


def _build_summaries(test_records: Sequence[Mapping]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    metric = "global_relative_frobenius_squared"
    article_groups: Dict[Tuple, List[float]] = {}
    for row in test_records:
        key = (
            row["sample_id"],
            int(row["fit_seed"]),
            row["method_id"],
            row["budget"],
        )
        article_groups.setdefault(key, []).append(float(row[metric]))
    article_rows = [
        {
            "sample_id": key[0],
            "fit_seed": key[1],
            "method_id": key[2],
            "budget": key[3],
            metric: sum(values) / len(values),
            "question_head_layer_records": len(values),
        }
        for key, values in sorted(article_groups.items())
    ]

    seed_groups: Dict[Tuple, List[float]] = {}
    for row in article_rows:
        key = (row["fit_seed"], row["method_id"], row["budget"])
        seed_groups.setdefault(key, []).append(float(row[metric]))
    seed_rows = [
        {
            "fit_seed": key[0],
            "method_id": key[1],
            "budget": key[2],
            "metric": metric,
            **_distribution(values),
        }
        for key, values in sorted(seed_groups.items())
    ]

    article_seed_averaged: Dict[Tuple, List[float]] = {}
    for row in article_rows:
        key = (row["sample_id"], row["method_id"], row["budget"])
        article_seed_averaged.setdefault(key, []).append(float(row[metric]))
    combined_groups: Dict[Tuple, List[float]] = {}
    for (_, method_id, budget), values in article_seed_averaged.items():
        combined_groups.setdefault((method_id, budget), []).append(
            sum(values) / len(values)
        )
    combined_rows = [
        {
            "method_id": key[0],
            "budget": key[1],
            "metric": metric,
            **_distribution(values),
        }
        for key, values in sorted(combined_groups.items())
    ]
    return article_rows, seed_rows, combined_rows


def _build_gap_rows(article_rows: Sequence[Mapping]) -> Tuple[List[Dict], List[Dict]]:
    metric = "global_relative_frobenius_squared"
    indexed = {
        (row["sample_id"], row["fit_seed"], row["method_id"], row["budget"]): float(
            row[metric]
        )
        for row in article_rows
    }
    specifications = {
        "ordinary_truncation_gap_low": (("M4", "low"), ("M1", "low")),
        "nested_key_gap_low": (("M3", "low"), ("M1", "low")),
        "nested_key_gap_high": (("M3", "high"), ("M2", "high")),
        "shared_beta_cost_low": (("M5", "low"), ("M3", "low")),
        "shared_beta_cost_high": (("M5", "high"), ("M3", "high")),
        "shared_value_cost_low": (("M6", "low"), ("M5", "low")),
        "shared_value_cost_high": (("M6", "high"), ("M5", "high")),
        "shared_value_cost_independent_beta_low": (("M7", "low"), ("M3", "low")),
        "shared_value_cost_independent_beta_high": (("M7", "high"), ("M3", "high")),
        "high_beta_prefix_cost_under_joint_value_low": (
            ("M8", "low"),
            ("M7", "low"),
        ),
        "high_beta_prefix_cost_under_joint_value_high": (
            ("M8", "high"),
            ("M7", "high"),
        ),
        "high_beta_anchor_delta_vs_joint_beta_low": (
            ("M8", "low"),
            ("M6", "low"),
        ),
        "high_beta_anchor_delta_vs_joint_beta_high": (
            ("M8", "high"),
            ("M6", "high"),
        ),
        "m8_total_gap_low": (("M8", "low"), ("M1", "low")),
        "m8_total_gap_high": (("M8", "high"), ("M2", "high")),
        "mvp_total_gap_low": (("M6", "low"), ("M1", "low")),
        "mvp_total_gap_high": (("M6", "high"), ("M2", "high")),
    }
    pairs = sorted({(key[0], key[1]) for key in indexed})
    gap_rows = []
    for sample_id, seed in pairs:
        for name, (left, right) in specifications.items():
            left_key = (sample_id, seed, left[0], left[1])
            right_key = (sample_id, seed, right[0], right[1])
            if left_key in indexed and right_key in indexed:
                gap_rows.append(
                    {
                        "sample_id": sample_id,
                        "fit_seed": seed,
                        "gap": name,
                        "value": indexed[left_key] - indexed[right_key],
                    }
                )
    per_article: Dict[Tuple[str, str], List[float]] = {}
    for row in gap_rows:
        per_article.setdefault((row["sample_id"], row["gap"]), []).append(
            float(row["value"])
        )
    summary_groups: Dict[str, List[float]] = {}
    for (_, gap), values in per_article.items():
        summary_groups.setdefault(gap, []).append(sum(values) / len(values))
    gap_summary = [
        {"gap": gap, **_distribution(values)}
        for gap, values in sorted(summary_groups.items())
    ]
    return gap_rows, gap_summary


def _artifact_payload(result) -> Dict:
    return {
        "caches": {
            f"{method}_{budget}": {
                "indices": cache.indices,
                "keys": cache.keys.detach().cpu(),
                "beta": cache.beta.detach().cpu(),
                "values": cache.values.detach().cpu(),
                "beta_source": cache.beta_source,
                "value_source": cache.value_source,
            }
            for (method, budget), cache in result.caches.items()
        },
        "omp_checkpoints": {
            name: {
                "indices": checkpoint["indices"],
                "beta": checkpoint["beta"].detach().cpu(),
            }
            for name, checkpoint in result.omp_checkpoints.items()
        },
        "diagnostics": result.diagnostics,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if not 0 < args.low_budget_ratio < args.high_budget_ratio <= 1:
        raise ValueError("budget ratios must satisfy 0 < low < high <= 1")
    uses_joint_beta = bool(set(args.methods).intersection(("M5", "M6")))
    if not uses_joint_beta:
        print(
            "Note: --joint-nnls-iters is unused because the selected methods "
            "do not fit joint beta."
        )
    if args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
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
        c2_ridge_lambda=args.ridge,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    fit_records: List[Dict] = []
    test_records: List[Dict] = []
    diagnostics: List[Dict] = []
    checkpoint_metadata: List[Dict] = []
    sample_metadata: List[Dict] = []
    artifact_manifest: List[Dict] = []
    failures: List[Dict] = []

    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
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
                        "token_ids": token_ids,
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
                continue

            for layer_id in selected_layers:
                keys_layer, bias_layer, values_layer = _layer_components(
                    full_cache, layer_id
                )
                for kv_head_id in selected_heads:
                    try:
                        full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                        full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                        token_count = int(full_k.shape[0])
                        low_budget = max(1, int(round(token_count * args.low_budget_ratio)))
                        high_budget = max(
                            low_budget + 1,
                            int(round(token_count * args.high_budget_ratio)),
                        )
                        high_budget = min(high_budget, token_count)
                        q_fit = q_fit_all[layer_id, kv_head_id]
                        if q_fit.shape[0] < high_budget:
                            raise ValueError(
                                f"q_fit has {q_fit.shape[0]} queries but high budget is {high_budget}"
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
                        config = DualBudgetConfig(
                            low_budget=low_budget,
                            high_budget=high_budget,
                            ridge=args.ridge,
                            lambda_low=args.lambda_low,
                            lambda_high=args.lambda_high,
                            joint_nnls_iters=args.joint_nnls_iters,
                        )
                        result = run_dual_budget_experiment(
                            problem, omp, config, args.methods
                        )
                        for row in result.fit_records:
                            fit_records.append({**row, "fit_seed": fit_seed})
                        for row in result.test_records:
                            test_records.append({**row, "fit_seed": fit_seed})
                        diagnostics.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "low_budget": low_budget,
                                "high_budget": high_budget,
                                **result.diagnostics,
                            }
                        )
                        low_checkpoint = result.omp_checkpoints.get(
                            "trajectory_low",
                            result.omp_checkpoints.get("independent_low"),
                        )
                        high_checkpoint = result.omp_checkpoints.get(
                            "trajectory_high",
                            result.omp_checkpoints.get("independent_high"),
                        )
                        joint_checkpoint = result.omp_checkpoints.get("joint_beta")
                        checkpoint_metadata.append(
                            {
                                "sample_id": article_id,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "low_indices": (
                                    low_checkpoint["indices"]
                                    if low_checkpoint is not None
                                    else None
                                ),
                                "high_indices": (
                                    high_checkpoint["indices"]
                                    if high_checkpoint is not None
                                    else None
                                ),
                                "low_beta": (
                                    low_checkpoint["beta"].tolist()
                                    if low_checkpoint is not None
                                    else None
                                ),
                                "high_beta": (
                                    high_checkpoint["beta"].tolist()
                                    if high_checkpoint is not None
                                    else None
                                ),
                                "joint_beta": (
                                    joint_checkpoint["beta"].tolist()
                                    if joint_checkpoint is not None
                                    else None
                                ),
                            }
                        )
                        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", article_id)
                        artifact_path = artifact_dir / (
                            f"{safe_id}_seed{fit_seed}_L{layer_id}_H{kv_head_id}.pt"
                        )
                        torch.save(_artifact_payload(result), artifact_path)
                        artifact_manifest.append(
                            {
                                "sample_id": article_id,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "path": str(artifact_path),
                            }
                        )
                        sample_metadata.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "context_tokens": token_count,
                                "original_token_length": original_length,
                                "n_fit_queries": int(q_fit.shape[0]),
                                "question_ids": [
                                    group.question_id for group in test_groups
                                ],
                                "query_stats": query_stats,
                            }
                        )
                    except Exception as exc:
                        failures.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "phase": "dual_budget_fit",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )

    article_rows, seed_rows, combined_rows = _build_summaries(test_records)
    gap_rows, gap_summary = _build_gap_rows(article_rows)
    _write_jsonl(output_dir / "fit_records.jsonl", fit_records)
    _write_jsonl(output_dir / "test_records.jsonl", test_records)
    _write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "omp_checkpoints.jsonl", checkpoint_metadata)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "artifact_manifest.jsonl", artifact_manifest)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    _write_csv(output_dir / "fit_records.csv", fit_records)
    _write_csv(output_dir / "test_records.csv", test_records)
    _write_csv(output_dir / "article_summary.csv", article_rows)
    _write_csv(output_dir / "seed_summary.csv", seed_rows)
    _write_csv(output_dir / "comparison_table.csv", combined_rows)
    _write_csv(output_dir / "gap_records.csv", gap_rows)
    _write_csv(output_dir / "gap_summary.csv", gap_summary)

    run_config = {
        "experiment": "dual_budget_kv",
        "claim_boundary": (
            "Held-out attention-output reconstruction only; no QA accuracy, "
            "perplexity, or compressed-decode validation."
        ),
        "arguments": vars(args),
        "selected_methods": list(args.methods),
        "unused_arguments": (
            [] if uses_joint_beta else ["joint_nnls_iters"]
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
