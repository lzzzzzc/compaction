#!/usr/bin/env python
"""Run scalar-only multi-budget attention-output experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.multi_budget_kv import (
    DEFAULT_METHOD_IDS,
    M9Config,
    METHOD_NAMES,
    MultiBudgetConfig,
    MultiBudgetProblem,
    TestQueryGroup,
    ValueMinimaxConfig,
    compute_budgets,
    run_multi_budget_experiment,
)

DEFAULT_MODEL_NAME = "/share/home/22551317/Models/Qwen3-4B"
FORBIDDEN_TENSOR_SUFFIXES = {".pt", ".pth", ".npy", ".npz"}


def _progress(message: str) -> None:
    print(message, flush=True)


def _validate_scalar_output_dir(output_dir: Path) -> None:
    """Reject reused output directories that still contain tensor artifacts."""

    forbidden_named_files = {"artifact_manifest.jsonl", "omp_checkpoints.jsonl"}
    violations = []
    for path in output_dir.rglob("*"):
        if path.is_dir() and path.name == "artifacts":
            violations.append(path)
        elif path.is_file() and (
            path.suffix.lower() in FORBIDDEN_TENSOR_SUFFIXES
            or path.name in forbidden_named_files
        ):
            violations.append(path)
    if violations:
        preview = ", ".join(str(path) for path in violations[:3])
        raise ValueError(
            "scalar-only output directory contains legacy tensor/checkpoint "
            f"artifacts; use a clean output directory: {preview}"
        )


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _comma_floats(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(
            float(part.strip()) for part in value.split(",") if part.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated floats") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one float is required")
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
            "Evaluate fixed-prefix multi-budget AM-OMP variants on held-out "
            "question queries. This reconstructs attention outputs; it does not "
            "run QA accuracy, perplexity, or compressed decode."
        )
    )
    parser.add_argument(
        "--methods",
        type=_comma_methods,
        default=DEFAULT_METHOD_IDS,
        help=(
            "Comma-separated method IDs. Available: "
            f"{','.join(METHOD_NAMES)}. Default: {','.join(DEFAULT_METHOD_IDS)}"
        ),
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
    parser.add_argument(
        "--budget-ratios",
        type=_comma_floats,
        default=(0.05, 0.0625, 0.075, 0.0875, 0.10),
        help="Strictly increasing cache ratios in (0,1].",
    )
    parser.add_argument(
        "--budget-weights",
        type=_comma_floats,
        default=None,
        help="Optional positive weights, one per budget; normalized to sum to one.",
    )
    parser.add_argument("--layers", default="representative4")
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument(
        "--ridge",
        type=float,
        default=0.0,
        help="Must be 0: the formal multi-budget Value fit is ordinary LSQ.",
    )
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--m9-outer-iters", type=int, default=5)
    parser.add_argument("--m9-beta-max-iter", type=int, default=5)
    parser.add_argument("--m9-lbfgs-lr", type=float, default=0.5)
    parser.add_argument("--m9-lse-weight", type=float, default=1.0)
    parser.add_argument("--m9-relative-tol", type=float, default=1e-5)
    parser.add_argument("--value-minimax-max-iters", type=int, default=100)
    parser.add_argument("--value-minimax-relative-gap-tol", type=float, default=1e-5)
    parser.add_argument("--value-minimax-initial-step", type=float, default=1.0)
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


def _select_layers(selector: str, global_layers: Sequence[int]) -> List[int]:
    if not global_layers:
        raise ValueError("model exposes no global-attention layers")
    if selector == "all":
        return list(global_layers)
    if selector == "representative1":
        return [global_layers[len(global_layers) // 2]]
    if selector == "representative4":
        if len(global_layers) < 4:
            return list(global_layers)
        positions = (
            0,
            (len(global_layers) - 1) / 3,
            2 * (len(global_layers) - 1) / 3,
            len(global_layers) - 1,
        )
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
            f"requested invalid/sliding layers {invalid}; "
            f"global layers={list(global_layers)}"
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
    from evaluation.utils import (
        extract_query_vectors_from_generation,
        format_question,
    )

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
        if value.numel() != 1:
            raise TypeError(
                "refusing to serialize a non-scalar Tensor in scalar-only output"
            )
        return value.item()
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


def _scalar_stats(value):
    """Drop tensor-like detail arrays while retaining scalar query provenance."""

    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else None
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            normalized_key = str(key).lower()
            if "indices" in normalized_key:
                continue
            scalar_item = _scalar_stats(item)
            if isinstance(scalar_item, (list, dict)) and any(
                token in normalized_key
                for token in ("queries", "keys", "values", "beta", "tensor")
            ):
                continue
            if scalar_item is not None:
                result[str(key)] = scalar_item
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 16:
            return None
        items = [_scalar_stats(item) for item in value]
        if any(item is None for item in items):
            return None
        return items
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return _scalar_stats(value.item())
        except (TypeError, ValueError):
            return None
    return None


def _distribution(values: Sequence[float]) -> Dict:
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "count": len(values),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "median": float(tensor.median().item()),
        "p90": float(torch.quantile(tensor, 0.9).item()),
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    ratios = tuple(float(value) for value in args.budget_ratios)
    if len(ratios) < 2:
        raise ValueError("at least two budget ratios are required")
    if any(value <= 0 or value > 1 for value in ratios):
        raise ValueError("budget ratios must lie in (0,1]")
    if any(left >= right for left, right in zip(ratios, ratios[1:])):
        raise ValueError("budget ratios must be strictly increasing")
    if args.budget_weights is not None:
        if len(args.budget_weights) != len(ratios):
            raise ValueError("budget_weights must contain one value per budget")
        if any(value <= 0 or not math.isfinite(value) for value in args.budget_weights):
            raise ValueError("budget_weights must be finite and positive")
    if args.ridge != 0:
        raise ValueError("multi-budget oracle Value fitting requires --ridge 0")
    if args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")
    if args.nnls_iters < 0:
        raise ValueError("nnls_iters must be non-negative")
    if (
        args.nnls_lower_bound is not None
        and args.nnls_upper_bound is not None
        and args.nnls_upper_bound <= args.nnls_lower_bound
    ):
        raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
    M9Config(
        outer_iters=args.m9_outer_iters,
        beta_max_iter=args.m9_beta_max_iter,
        lbfgs_lr=args.m9_lbfgs_lr,
        lse_weight=args.m9_lse_weight,
        relative_tolerance=args.m9_relative_tol,
    )
    ValueMinimaxConfig(
        max_iters=args.value_minimax_max_iters,
        relative_gap_tolerance=args.value_minimax_relative_gap_tol,
        initial_step=args.value_minimax_initial_step,
    )


def _build_summaries(
    test_records: Sequence[Mapping],
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    metric = "global_relative_frobenius_squared"
    article_groups: Dict[Tuple, List[float]] = {}
    token_lookup: Dict[Tuple, int] = {}
    for row in test_records:
        if row["method_id"] == "M7K-MM" and not bool(
            row.get("minimax_certified", False)
        ):
            continue
        key = (
            row["sample_id"],
            int(row["fit_seed"]),
            row["method_id"],
            int(row["budget_index"]),
            float(row["budget_ratio"]),
        )
        article_groups.setdefault(key, []).append(float(row[metric]))
        token_lookup[key] = int(row["budget_tokens"])
    article_rows = [
        {
            "sample_id": key[0],
            "fit_seed": key[1],
            "method_id": key[2],
            "budget_index": key[3],
            "budget_ratio": key[4],
            "budget_tokens": token_lookup[key],
            metric: sum(values) / len(values),
            "question_head_layer_records": len(values),
        }
        for key, values in sorted(article_groups.items())
    ]

    seed_groups: Dict[Tuple, List[float]] = {}
    seed_token_groups: Dict[Tuple, List[int]] = {}
    for row in article_rows:
        key = (
            row["fit_seed"],
            row["method_id"],
            row["budget_index"],
            row["budget_ratio"],
        )
        seed_groups.setdefault(key, []).append(float(row[metric]))
        seed_token_groups.setdefault(key, []).append(int(row["budget_tokens"]))
    seed_rows = [
        {
            "fit_seed": key[0],
            "method_id": key[1],
            "budget_index": key[2],
            "budget_ratio": key[3],
            "budget_tokens_mean": sum(seed_token_groups[key])
            / len(seed_token_groups[key]),
            "budget_tokens_min": min(seed_token_groups[key]),
            "budget_tokens_max": max(seed_token_groups[key]),
            "metric": metric,
            **_distribution(values),
        }
        for key, values in sorted(seed_groups.items())
    ]

    article_seed_averaged: Dict[Tuple, List[float]] = {}
    article_token_lookup: Dict[Tuple, int] = {}
    for row in article_rows:
        key = (
            row["sample_id"],
            row["method_id"],
            row["budget_index"],
            row["budget_ratio"],
        )
        article_seed_averaged.setdefault(key, []).append(float(row[metric]))
        article_token_lookup[key] = int(row["budget_tokens"])
    combined_groups: Dict[Tuple, List[float]] = {}
    combined_token_groups: Dict[Tuple, List[int]] = {}
    for source_key, values in article_seed_averaged.items():
        _, method_id, budget_index, budget_ratio = source_key
        summary_key = (method_id, budget_index, budget_ratio)
        combined_groups.setdefault(summary_key, []).append(sum(values) / len(values))
        combined_token_groups.setdefault(summary_key, []).append(
            article_token_lookup[source_key]
        )
    combined_rows = [
        {
            "method_id": key[0],
            "budget_index": key[1],
            "budget_ratio": key[2],
            "budget_tokens_mean": sum(combined_token_groups[key])
            / len(combined_token_groups[key]),
            "budget_tokens_min": min(combined_token_groups[key]),
            "budget_tokens_max": max(combined_token_groups[key]),
            "metric": metric,
            **_distribution(values),
        }
        for key, values in sorted(combined_groups.items())
    ]
    return article_rows, seed_rows, combined_rows


def _build_gap_rows(
    article_rows: Sequence[Mapping],
) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    metric = "global_relative_frobenius_squared"
    indexed = {
        (
            row["sample_id"],
            int(row["fit_seed"]),
            row["method_id"],
            int(row["budget_index"]),
        ): row
        for row in article_rows
    }
    specifications = {
        "shared_value_cost_per_budget_beta": ("M7K", "M3K"),
        "normalized_sum_shared_value_cost": ("M7K-NS", "M3K"),
        "minimax_shared_value_cost": ("M7K-MM", "M3K"),
        "normalized_sum_gain_vs_equal": ("M7K", "M7K-NS"),
        "minimax_gain_vs_equal": ("M7K", "M7K-MM"),
        "shared_beta_value_total_cost": ("M6K", "M3K"),
        "budget_conditioned_beta_gain": ("M6K", "M7K"),
        "m9_residual_hierarchy_cost": ("M9", "M3K"),
        "joint_beta_value_gain": ("M7K", "M9"),
    }
    sample_budgets = sorted(
        {
            (row["sample_id"], int(row["fit_seed"]), int(row["budget_index"]))
            for row in article_rows
        }
    )
    gap_rows: List[Dict] = []
    for sample_id, fit_seed, budget_index in sample_budgets:
        for gap, (left_method, right_method) in specifications.items():
            left = indexed.get((sample_id, fit_seed, left_method, budget_index))
            right = indexed.get((sample_id, fit_seed, right_method, budget_index))
            if left is None or right is None:
                continue
            left_value = float(left[metric])
            right_value = float(right[metric])
            value = left_value - right_value
            gap_rows.append(
                {
                    "sample_id": sample_id,
                    "fit_seed": fit_seed,
                    "budget_index": budget_index,
                    "budget_ratio": float(left["budget_ratio"]),
                    "budget_tokens": int(left["budget_tokens"]),
                    "gap": gap,
                    "left_method": left_method,
                    "right_method": right_method,
                    "value": value,
                    "relative_value": (
                        value / right_value if right_value != 0 else None
                    ),
                }
            )

    per_article_budget: Dict[Tuple, List[Mapping]] = {}
    for row in gap_rows:
        key = (row["sample_id"], row["gap"], row["budget_index"])
        per_article_budget.setdefault(key, []).append(row)
    summary_groups: Dict[Tuple, List[float]] = {}
    relative_groups: Dict[Tuple, List[float]] = {}
    for (_, gap, budget_index), rows in per_article_budget.items():
        key = (gap, budget_index, float(rows[0]["budget_ratio"]))
        summary_groups.setdefault(key, []).append(
            sum(float(row["value"]) for row in rows) / len(rows)
        )
        relative_values = [
            float(row["relative_value"])
            for row in rows
            if row["relative_value"] is not None
        ]
        if relative_values:
            relative_groups.setdefault(key, []).append(
                sum(relative_values) / len(relative_values)
            )
    gap_token_groups: Dict[Tuple, List[int]] = {}
    for row in gap_rows:
        key = (row["gap"], row["budget_index"], row["budget_ratio"])
        gap_token_groups.setdefault(key, []).append(int(row["budget_tokens"]))
    gap_summary = [
        {
            "gap": key[0],
            "budget_index": key[1],
            "budget_ratio": key[2],
            "budget_tokens_mean": sum(gap_token_groups[key])
            / len(gap_token_groups[key]),
            "budget_tokens_min": min(gap_token_groups[key]),
            "budget_tokens_max": max(gap_token_groups[key]),
            **_distribution(values),
            "relative_mean": (
                sum(relative_groups.get(key, ())) / len(relative_groups[key])
                if key in relative_groups
                else None
            ),
        }
        for key, values in sorted(summary_groups.items())
    ]

    by_sample_seed_gap: Dict[Tuple, List[Mapping]] = {}
    for row in gap_rows:
        key = (row["sample_id"], row["fit_seed"], row["gap"])
        by_sample_seed_gap.setdefault(key, []).append(row)
    worst_rows = []
    for (sample_id, fit_seed, gap), rows in sorted(by_sample_seed_gap.items()):
        worst = max(rows, key=lambda row: float(row["value"]))
        worst_rows.append(
            {
                "sample_id": sample_id,
                "fit_seed": fit_seed,
                "gap": gap,
                "worst_budget_index": int(worst["budget_index"]),
                "worst_budget_ratio": float(worst["budget_ratio"]),
                "worst_budget_tokens": int(worst["budget_tokens"]),
                "worst_value": float(worst["value"]),
            }
        )
    per_article_worst: Dict[Tuple[str, str], List[float]] = {}
    for row in worst_rows:
        per_article_worst.setdefault((row["sample_id"], row["gap"]), []).append(
            float(row["worst_value"])
        )
    worst_groups: Dict[str, List[float]] = {}
    for (_, gap), values in per_article_worst.items():
        worst_groups.setdefault(gap, []).append(sum(values) / len(values))
    worst_summary = [
        {"gap": gap, **_distribution(values)}
        for gap, values in sorted(worst_groups.items())
    ]
    return gap_rows, gap_summary, worst_rows, worst_summary


def _build_value_regret_summaries(
    fit_records: Sequence[Mapping],
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Aggregate fit-domain normalized regret without fitting on held-out queries."""

    eligible = []
    for row in fit_records:
        if row.get("normalized_excess_regret") is None:
            continue
        if row["method_id"] == "M7K-MM" and not bool(
            row.get("minimax_certified", False)
        ):
            continue
        eligible.append(row)

    budget_groups: Dict[Tuple, List[Mapping]] = {}
    for row in eligible:
        key = (
            row["method_id"],
            int(row["budget_index"]),
            float(row["budget_ratio"]),
        )
        budget_groups.setdefault(key, []).append(row)
    budget_summary = []
    for key, rows in sorted(budget_groups.items()):
        regrets = [float(row["normalized_excess_regret"]) for row in rows]
        excesses = [float(row["fit_excess_frobenius_squared"]) for row in rows]
        tokens = [int(row["budget_tokens"]) for row in rows]
        budget_summary.append(
            {
                "method_id": key[0],
                "budget_index": key[1],
                "budget_ratio": key[2],
                "budget_tokens_mean": sum(tokens) / len(tokens),
                "budget_tokens_min": min(tokens),
                "budget_tokens_max": max(tokens),
                "normalized_regret_count": len(regrets),
                "normalized_regret_mean": float(torch.tensor(regrets).mean().item()),
                "normalized_regret_median": float(
                    torch.tensor(regrets).median().item()
                ),
                "normalized_regret_p90": float(
                    torch.quantile(torch.tensor(regrets), 0.9).item()
                ),
                "fit_excess_mean": float(torch.tensor(excesses).mean().item()),
            }
        )

    unit_groups: Dict[Tuple, List[Mapping]] = {}
    for row in eligible:
        key = (
            row["sample_id"],
            int(row["fit_seed"]),
            int(row["layer_id"]),
            int(row["kv_head_id"]),
            row["method_id"],
        )
        unit_groups.setdefault(key, []).append(row)
    worst_records = []
    for key, rows in sorted(unit_groups.items()):
        worst = max(rows, key=lambda row: float(row["normalized_excess_regret"]))
        worst_records.append(
            {
                "sample_id": key[0],
                "fit_seed": key[1],
                "layer_id": key[2],
                "kv_head_id": key[3],
                "method_id": key[4],
                "worst_budget_index": int(worst["budget_index"]),
                "worst_budget_ratio": float(worst["budget_ratio"]),
                "worst_budget_tokens": int(worst["budget_tokens"]),
                "worst_normalized_excess_regret": float(
                    worst["normalized_excess_regret"]
                ),
            }
        )
    worst_groups: Dict[str, List[float]] = {}
    for row in worst_records:
        worst_groups.setdefault(row["method_id"], []).append(
            float(row["worst_normalized_excess_regret"])
        )
    worst_summary = [
        {
            "method_id": method_id,
            **_distribution(values),
        }
        for method_id, values in sorted(worst_groups.items())
    ]
    return budget_summary, worst_records, worst_summary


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
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )
    m9_config = M9Config(
        outer_iters=args.m9_outer_iters,
        beta_max_iter=args.m9_beta_max_iter,
        lbfgs_lr=args.m9_lbfgs_lr,
        lse_weight=args.m9_lse_weight,
        relative_tolerance=args.m9_relative_tol,
    )
    value_minimax_config = ValueMinimaxConfig(
        max_iters=args.value_minimax_max_iters,
        relative_gap_tolerance=args.value_minimax_relative_gap_tol,
        initial_step=args.value_minimax_initial_step,
    )

    fit_records: List[Dict] = []
    test_records: List[Dict] = []
    m9_optimization_records: List[Dict] = []
    diagnostics: List[Dict] = []
    sample_metadata: List[Dict] = []
    failures: List[Dict] = []

    _progress(
        f"[setup] ready: articles={len(articles)}, seeds={list(args.seeds)}, "
        f"layers={selected_layers}, kv_heads={selected_heads}, "
        f"budget_ratios={list(args.budget_ratios)}, methods={list(args.methods)}"
    )

    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        article_position = dataset_index - args.start_article + 1
        article_prefix = (
            f"[article {article_position}/{len(articles)} id={article_id}]"
        )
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
                        budgets = compute_budgets(token_count, args.budget_ratios)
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
                            attention_bias_fit=_head_bias(
                                bias_layer, kv_head_id, num_kv_heads
                            ),
                        )
                        config = MultiBudgetConfig(
                            budgets=budgets,
                            budget_ratios=args.budget_ratios,
                            budget_weights=args.budget_weights,
                            ridge=args.ridge,
                        )
                        _progress(
                            f"{fit_prefix} starting multi-budget fit: "
                            f"budgets={list(budgets)}"
                        )
                        result = run_multi_budget_experiment(
                            problem,
                            omp,
                            config,
                            args.methods,
                            m9_config=m9_config,
                            value_minimax_config=value_minimax_config,
                            progress=lambda message, prefix=fit_prefix: _progress(
                                f"{prefix} {message}"
                            ),
                        )
                        for row in result.fit_records:
                            fit_records.append({**row, "fit_seed": fit_seed})
                        for row in result.test_records:
                            test_records.append({**row, "fit_seed": fit_seed})
                        for row in result.m9_optimization_records:
                            m9_optimization_records.append(
                                {
                                    "sample_id": article_id,
                                    "dataset_index": dataset_index,
                                    "fit_seed": fit_seed,
                                    "layer_id": layer_id,
                                    "kv_head_id": kv_head_id,
                                    **row,
                                }
                            )
                        diagnostics.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                **result.diagnostics,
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
                                "budget_ratios": list(args.budget_ratios),
                                "budget_tokens": list(budgets),
                                "n_fit_queries": int(q_fit.shape[0]),
                                "question_ids": [
                                    group.question_id for group in test_groups
                                ],
                                "query_stats": _scalar_stats(query_stats),
                            }
                        )
                        _progress(
                            f"{fit_prefix} complete: "
                            f"caches={len(result.caches)}, scalar_metrics_only=True"
                        )
                        del result, problem, full_k, full_v, q_fit, test_groups
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        _progress(f"{fit_prefix} FAILED multi_budget_fit: {error}")
                        failures.append(
                            {
                                "sample_id": article_id,
                                "dataset_index": dataset_index,
                                "fit_seed": fit_seed,
                                "layer_id": layer_id,
                                "kv_head_id": kv_head_id,
                                "phase": "multi_budget_fit",
                                "error": error,
                            }
                        )

    article_rows, seed_rows, combined_rows = _build_summaries(test_records)
    gap_rows, gap_summary, worst_rows, worst_summary = _build_gap_rows(article_rows)
    (
        value_regret_summary,
        value_worst_regret_records,
        value_worst_regret_summary,
    ) = _build_value_regret_summaries(fit_records)
    _write_jsonl(output_dir / "fit_records.jsonl", fit_records)
    _write_jsonl(output_dir / "test_records.jsonl", test_records)
    _write_jsonl(
        output_dir / "m9_optimization_records.jsonl", m9_optimization_records
    )
    _write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    _write_jsonl(output_dir / "sample_metadata.jsonl", sample_metadata)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    _write_jsonl(output_dir / "worst_budget_gap_records.jsonl", worst_rows)
    _write_jsonl(
        output_dir / "value_worst_regret_records.jsonl",
        value_worst_regret_records,
    )
    _write_jsonl(output_dir / "value_regret_summary.jsonl", value_regret_summary)
    _write_jsonl(
        output_dir / "value_worst_regret_summary.jsonl",
        value_worst_regret_summary,
    )
    _write_csv(output_dir / "fit_records.csv", fit_records)
    _write_csv(output_dir / "test_records.csv", test_records)
    _write_csv(
        output_dir / "m9_optimization_records.csv", m9_optimization_records
    )
    _write_csv(output_dir / "article_summary.csv", article_rows)
    _write_csv(output_dir / "seed_summary.csv", seed_rows)
    _write_csv(output_dir / "comparison_table.csv", combined_rows)
    _write_csv(output_dir / "gap_records.csv", gap_rows)
    _write_csv(output_dir / "gap_summary.csv", gap_summary)
    _write_csv(output_dir / "worst_budget_gap_records.csv", worst_rows)
    _write_csv(output_dir / "worst_budget_gap_summary.csv", worst_summary)
    _write_csv(output_dir / "value_regret_summary.csv", value_regret_summary)
    _write_csv(
        output_dir / "value_worst_regret_records.csv",
        value_worst_regret_records,
    )
    _write_csv(
        output_dir / "value_worst_regret_summary.csv",
        value_worst_regret_summary,
    )

    raw_budget_weights = (
        tuple(float(value) for value in args.budget_weights)
        if args.budget_weights is not None
        else tuple(1.0 for _ in args.budget_ratios)
    )
    weight_total = sum(raw_budget_weights)
    normalized_budget_weights = [
        value / weight_total for value in raw_budget_weights
    ]
    run_config = {
        "experiment": "multi_budget_kv",
        "claim_boundary": (
            "Held-out attention-output reconstruction only; no QA accuracy, "
            "perplexity, or compressed-decode validation."
        ),
        "arguments": vars(args),
        "selected_methods": list(args.methods),
        "normalized_budget_weights": normalized_budget_weights,
        "device": device,
        "selected_layers": selected_layers,
        "selected_kv_heads": selected_heads,
        "global_layers": global_layers,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "successful_layer_heads": len(sample_metadata),
        "failure_count": len(failures),
        "m9_optimization_record_count": len(m9_optimization_records),
        "tensor_artifacts_saved": False,
        "value_minimax_uncertified_units": sum(
            1
            for row in diagnostics
            if row.get("value_minimax_certified") is False
        ),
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
