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
from statistics import median
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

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
    parser.add_argument(
        "--value-factor-audit",
        action="store_true",
        help=(
            "Emit scalar-only M3K--M7K Value-disagreement and functional-"
            "sensitivity decompositions on Q_fit and Q_test."
        ),
    )
    parser.add_argument(
        "--pairwise-value-tax-audit",
        action="store_true",
        help=(
            "Emit Q-fit-only fixed-routing taxes for every pair of budgets "
            "using the production FP32 full-design direct LSTSQ solver."
        ),
    )
    parser.add_argument(
        "--pairwise-normalized-value-tax-audit",
        action="store_true",
        help=(
            "Emit Q-fit-only normalized M3K--M7K-NS taxes for every pair "
            "using production FP32 M3K losses and direct LSTSQ fits."
        ),
    )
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


VALUE_FACTOR_SUMMARY_METRICS = (
    "tax_output_sse",
    "tax_relative_target",
    "value_disagreement_frobenius_squared",
    "value_disagreement_per_token",
    "value_disagreement_relative_independent_value",
    "functional_sensitivity",
    "functional_sensitivity_per_query",
    "quadratic_output_sse",
    "cross_output_sse",
    "decomposition_closure_error_relative",
    "cross_to_quadratic_ratio",
)


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    if len(ordered) == 1:
        return ordered[0]
    position = float(probability) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_median_ci(
    values: Sequence[float],
    *,
    bootstrap_seed: int = 0,
    bootstrap_replicates: int = 10_000,
) -> Tuple[float, float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        raise ValueError("bootstrap requires at least one finite value")
    if len(finite) == 1:
        return finite[0], finite[0]
    generator = random.Random(int(bootstrap_seed))
    bootstrapped = [
        float(median(generator.choices(finite, k=len(finite))))
        for _ in range(int(bootstrap_replicates))
    ]
    return (
        _linear_quantile(bootstrapped, 0.025),
        _linear_quantile(bootstrapped, 0.975),
    )


def _aggregate_value_factor_test_heads(
    rows: Sequence[Mapping], epsilon: float = 1e-12
) -> List[Dict]:
    grouped: Dict[Tuple, List[Mapping]] = {}
    keys = (
        "sample_id",
        "fit_seed",
        "layer_id",
        "kv_head_id",
        "budget_index",
        "budget_ratio",
        "budget_tokens",
    )
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)

    result: List[Dict] = []
    additive = (
        "quadratic_output_sse",
        "cross_output_sse",
        "tax_output_sse",
        "independent_output_sse",
        "shared_output_sse",
        "target_output_sse",
        "num_queries",
    )
    repeated = (
        "value_disagreement_frobenius_squared",
        "value_disagreement_per_token",
        "value_disagreement_relative_independent_value",
        "independent_value_frobenius_squared",
    )
    for key, group in sorted(grouped.items()):
        row = {name: value for name, value in zip(keys, key)}
        row["split"] = "q_test"
        for name in additive:
            row[name] = sum(float(item[name]) for item in group)
        for name in repeated:
            values = [float(item[name]) for item in group]
            row[name] = float(median(values))
            if max(values) - min(values) > 1e-9 * max(1.0, abs(row[name])):
                raise RuntimeError(
                    f"Q-test Value-factor field {name} changed within one cache"
                )
        disagreement = float(row["value_disagreement_frobenius_squared"])
        quadratic = float(row["quadratic_output_sse"])
        cross = float(row["cross_output_sse"])
        tax = float(row["tax_output_sse"])
        target_sse = float(row["target_output_sse"])
        num_queries = int(row["num_queries"])
        sensitivity = 0.0 if disagreement == 0.0 else quadratic / disagreement
        closure = tax - quadratic - cross
        closure_scale = max(
            target_sse, abs(tax), quadratic, abs(cross), float(epsilon)
        )
        row.update(
            {
                "functional_sensitivity": sensitivity,
                "functional_sensitivity_per_query": sensitivity
                / max(num_queries, 1),
                "tax_relative_target": tax / (target_sse + epsilon),
                "quadratic_relative_target": quadratic / (target_sse + epsilon),
                "cross_relative_target": cross / (target_sse + epsilon),
                "decomposition_closure_error_sse": closure,
                "decomposition_closure_error_relative": abs(closure)
                / closure_scale,
                "cross_to_quadratic_ratio": abs(cross)
                / (quadratic + epsilon),
                "question_query_head_records": len(group),
            }
        )
        result.append(row)
    return result


def _build_value_factor_summary(
    fit_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
) -> Tuple[List[Dict], List[Dict]]:
    """Aggregate head medians to article/layer rows, then article bootstrap CIs."""

    head_rows = [dict(row) for row in fit_records]
    head_rows.extend(_aggregate_value_factor_test_heads(test_records))
    group_keys = (
        "sample_id",
        "fit_seed",
        "split",
        "layer_id",
        "budget_index",
        "budget_ratio",
        "budget_tokens",
    )
    grouped: Dict[Tuple, List[Mapping]] = {}
    for row in head_rows:
        grouped.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    article_seed_rows: List[Dict] = []
    for key, rows in sorted(grouped.items()):
        result = {name: value for name, value in zip(group_keys, key)}
        result["record_level"] = "article_layer_seed"
        result["kv_head_count"] = len(rows)
        for metric in VALUE_FACTOR_SUMMARY_METRICS:
            result[metric] = float(median(float(row[metric]) for row in rows))
        article_seed_rows.append(result)

    seed_group_keys = (
        "sample_id",
        "split",
        "layer_id",
        "budget_index",
        "budget_ratio",
        "budget_tokens",
    )
    seed_groups: Dict[Tuple, List[Mapping]] = {}
    for row in article_seed_rows:
        seed_groups.setdefault(
            tuple(row[key] for key in seed_group_keys), []
        ).append(row)
    article_rows: List[Dict] = []
    for key, rows in sorted(seed_groups.items()):
        result = {name: value for name, value in zip(seed_group_keys, key)}
        result["record_level"] = "article_layer"
        result["fit_seed_count"] = len(rows)
        result["kv_head_aggregation"] = "median"
        result["seed_aggregation"] = "median"
        for metric in VALUE_FACTOR_SUMMARY_METRICS:
            result[metric] = float(median(float(row[metric]) for row in rows))
        article_rows.append(result)

    summary_groups: Dict[Tuple, List[Mapping]] = {}
    for row in article_rows:
        key = (
            row["split"],
            int(row["layer_id"]),
            int(row["budget_index"]),
            float(row["budget_ratio"]),
        )
        summary_groups.setdefault(key, []).append(row)
    summary_rows: List[Dict] = []
    for key, rows in sorted(summary_groups.items()):
        for metric_index, metric in enumerate(VALUE_FACTOR_SUMMARY_METRICS):
            values = [float(row[metric]) for row in rows]
            ci_low, ci_high = _bootstrap_median_ci(
                values,
                bootstrap_seed=metric_index,
            )
            summary_rows.append(
                {
                    "record_level": "layer_budget",
                    "split": key[0],
                    "layer_id": key[1],
                    "budget_index": key[2],
                    "budget_ratio": key[3],
                    "metric": metric,
                    "article_count": len(values),
                    "median": float(median(values)),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "bootstrap_unit": "article",
                    "bootstrap_replicates": 10_000,
                }
            )
    return summary_rows, article_rows


def _value_factor_qtest_reproduction_error(
    factor_rows: Sequence[Mapping],
    method_rows: Sequence[Mapping],
) -> Tuple[bool, Optional[float]]:
    keys = (
        "sample_id",
        "fit_seed",
        "question_id",
        "layer_id",
        "kv_head_id",
        "query_head_id",
        "budget_index",
    )
    indexed = {
        (*tuple(row[key] for key in keys), row["method_id"]): row
        for row in method_rows
        if row["method_id"] in {"M3K", "M7K"}
    }
    errors: List[float] = []
    for row in factor_rows:
        base_key = tuple(row[key] for key in keys)
        independent = indexed.get((*base_key, "M3K"))
        shared = indexed.get((*base_key, "M7K"))
        if independent is None or shared is None:
            return False, None
        expected = float(shared["global_relative_frobenius_squared"]) - float(
            independent["global_relative_frobenius_squared"]
        )
        errors.append(abs(float(row["tax_relative_target"]) - expected))
    return bool(factor_rows), max(errors, default=None)


def _build_value_factor_decision(
    fit_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    method_test_records: Sequence[Mapping],
    article_rows: Sequence[Mapping],
) -> Dict:
    closure_threshold = 1e-5
    orthogonality_ratio_threshold = 1e-3
    orthogonality_bad_fraction_threshold = 0.05
    qtest_reproduction_threshold = 1e-6
    all_records = [*fit_records, *test_records]
    max_closure = max(
        (
            float(row["decomposition_closure_error_relative"])
            for row in all_records
        ),
        default=0.0,
    )
    bad_fit = [
        row
        for row in fit_records
        if float(row["cross_to_quadratic_ratio"])
        > orthogonality_ratio_threshold
    ]
    bad_fraction = len(bad_fit) / max(len(fit_records), 1)
    qtest_complete, qtest_max_error = _value_factor_qtest_reproduction_error(
        test_records, method_test_records
    )
    fit_unit_keys = {
        (
            row["sample_id"],
            row["fit_seed"],
            row["layer_id"],
            row["kv_head_id"],
        )
        for row in fit_records
    }
    fit_budget_indices = {int(row["budget_index"]) for row in fit_records}
    expected_fit_records = len(fit_unit_keys) * len(fit_budget_indices)
    expected_test_records = sum(
        1 for row in method_test_records if row["method_id"] == "M3K"
    )
    gates = {
        "records_present": bool(fit_records) and bool(test_records),
        "fit_record_count_complete": len(fit_records) == expected_fit_records,
        "test_record_count_complete": len(test_records) == expected_test_records,
        "all_metrics_finite": all(
            bool(row.get("all_metrics_finite", True)) for row in all_records
        ),
        "closure_valid": max_closure <= closure_threshold,
        "qfit_orthogonality_valid": bad_fraction
        < orthogonality_bad_fraction_threshold,
        "qtest_pairs_complete": qtest_complete,
        "qtest_gap_reproduced": qtest_max_error is not None
        and qtest_max_error <= qtest_reproduction_threshold,
    }

    qfit_rows = [row for row in article_rows if row["split"] == "q_fit"]
    layers = sorted({int(row["layer_id"]) for row in qfit_rows})
    layer_decisions: List[Dict] = []
    for layer_offset, layer_id in enumerate(layers):
        layer_rows = [row for row in qfit_rows if int(row["layer_id"]) == layer_id]
        budget_indices = sorted({int(row["budget_index"]) for row in layer_rows})
        first_budget = budget_indices[0]
        last_budget = budget_indices[-1]
        by_sample_budget = {
            (row["sample_id"], int(row["budget_index"])): row
            for row in layer_rows
        }
        samples = sorted({row["sample_id"] for row in layer_rows})
        d_differences: List[float] = []
        g_differences: List[float] = []
        for sample_id in samples:
            first = by_sample_budget.get((sample_id, first_budget))
            last = by_sample_budget.get((sample_id, last_budget))
            if first is None or last is None:
                continue
            d_differences.append(
                float(last["value_disagreement_relative_independent_value"])
                - float(first["value_disagreement_relative_independent_value"])
            )
            g_differences.append(
                float(last["functional_sensitivity"])
                - float(first["functional_sensitivity"])
            )
        d_ci = _bootstrap_median_ci(
            d_differences,
            bootstrap_seed=10_000 + layer_offset * 2,
        )
        g_ci = _bootstrap_median_ci(
            g_differences,
            bootstrap_seed=10_001 + layer_offset * 2,
        )
        d_growth = d_ci[0] > 0.0
        g_growth = g_ci[0] > 0.0
        if d_growth and g_growth:
            classification = "joint_growth"
        elif d_growth and g_ci[0] <= 0.0 <= g_ci[1]:
            classification = "value_disagreement_growth"
        elif g_growth and d_ci[0] <= 0.0 <= d_ci[1]:
            classification = "functional_sensitivity_growth"
        else:
            classification = "mixed_or_inconclusive"
        layer_decisions.append(
            {
                "layer_id": layer_id,
                "article_count": len(d_differences),
                "from_budget_index": first_budget,
                "to_budget_index": last_budget,
                "value_disagreement_change_median": float(median(d_differences)),
                "value_disagreement_change_ci_low": d_ci[0],
                "value_disagreement_change_ci_high": d_ci[1],
                "functional_sensitivity_change_median": float(
                    median(g_differences)
                ),
                "functional_sensitivity_change_ci_low": g_ci[0],
                "functional_sensitivity_change_ci_high": g_ci[1],
                "classification": classification,
            }
        )
    classifications = {row["classification"] for row in layer_decisions}
    overall_classification = (
        next(iter(classifications))
        if len(classifications) == 1
        and "mixed_or_inconclusive" not in classifications
        else "mixed_or_inconclusive"
    )
    scientific_pass = all(gates.values())
    return {
        "status": "passed" if scientific_pass else "failed",
        "scientific_pass": scientific_pass,
        "classification": (
            overall_classification if scientific_pass else "audit_invalid"
        ),
        "claim_boundary": (
            "Descriptive fixed-OMP, per-budget-beta shared-Value mechanism audit; "
            "not a causal, strict-Elastic, QA, perplexity, or decode claim."
        ),
        "gates": gates,
        "thresholds": {
            "closure_error_relative_max": closure_threshold,
            "qfit_cross_to_quadratic_ratio": orthogonality_ratio_threshold,
            "qfit_bad_unit_fraction_max_exclusive": (
                orthogonality_bad_fraction_threshold
            ),
            "qtest_gap_reproduction_absolute_error_max": (
                qtest_reproduction_threshold
            ),
        },
        "observed": {
            "fit_record_count": len(fit_records),
            "expected_fit_record_count": expected_fit_records,
            "test_record_count": len(test_records),
            "expected_test_record_count": expected_test_records,
            "maximum_closure_error_relative": max_closure,
            "qfit_bad_orthogonality_count": len(bad_fit),
            "qfit_bad_orthogonality_fraction": bad_fraction,
            "qtest_gap_reproduction_max_absolute_error": qtest_max_error,
        },
        "layer_decisions": layer_decisions,
        "bootstrap_unit": "article",
        "bootstrap_replicates": 10_000,
        "bootstrap_seeded_deterministically": True,
    }


PAIRWISE_VALUE_TAX_SUMMARY_METRICS = (
    "t_norm",
    "t_rel",
    "from_directional_tax_relative_target",
    "to_directional_tax_relative_target",
    "pair_to_all_tax_ratio",
    "all_budget_tax_relative_target",
    "directional_closure_error_relative_target",
    "all_budget_tax_bound_error_relative_target",
    "pair_directional_negative_violation",
    "full_directional_negative_violation",
    "from_independent_stationarity_relative",
    "to_independent_stationarity_relative",
    "pair_joint_stationarity_relative",
    "all_budget_joint_stationarity_relative",
)


def _build_pairwise_tax_summary(
    records: Sequence[Mapping],
    metrics: Sequence[str],
    record_level: str,
    bootstrap_seed_base: int,
) -> List[Dict]:
    """Aggregate pair metrics as head, seed, then article medians."""

    if not records:
        return []
    pair_fields = (
        "from_budget_index",
        "to_budget_index",
        "from_budget_ratio",
        "to_budget_ratio",
        "is_adjacent",
        "is_min_anchor",
        "is_max_anchor",
        "is_endpoint",
    )
    head_group_fields = (
        "sample_id",
        "dataset_index",
        "fit_seed",
        "layer_id",
        *pair_fields,
    )
    head_groups: Dict[Tuple, List[Mapping]] = {}
    for row in records:
        key = tuple(row[field] for field in head_group_fields)
        head_groups.setdefault(key, []).append(row)
    head_rows: List[Dict] = []
    for key, rows in sorted(head_groups.items()):
        result = {field: value for field, value in zip(head_group_fields, key)}
        result["head_count"] = len(rows)
        result["from_budget_tokens"] = int(rows[0]["from_budget_tokens"])
        result["to_budget_tokens"] = int(rows[0]["to_budget_tokens"])
        for metric in metrics:
            values = [
                float(row[metric])
                for row in rows
                if row.get(metric) is not None
            ]
            result[f"head_median_{metric}"] = median(values) if values else None
        head_rows.append(result)

    seed_group_fields = ("sample_id", "dataset_index", "layer_id", *pair_fields)
    seed_groups: Dict[Tuple, List[Mapping]] = {}
    for row in head_rows:
        key = tuple(row[field] for field in seed_group_fields)
        seed_groups.setdefault(key, []).append(row)
    article_rows: List[Dict] = []
    for key, rows in sorted(seed_groups.items()):
        result = {field: value for field, value in zip(seed_group_fields, key)}
        result["seed_count"] = len(rows)
        result["head_count_min"] = min(int(row["head_count"]) for row in rows)
        result["head_count_max"] = max(int(row["head_count"]) for row in rows)
        result["from_budget_tokens"] = int(rows[0]["from_budget_tokens"])
        result["to_budget_tokens"] = int(rows[0]["to_budget_tokens"])
        for metric in metrics:
            field = f"head_median_{metric}"
            values = [
                float(row[field]) for row in rows if row.get(field) is not None
            ]
            result[f"seed_median_head_median_{metric}"] = (
                median(values) if values else None
            )
        article_rows.append(result)

    summary_fields = ("layer_id", *pair_fields)
    summary_groups: Dict[Tuple, List[Mapping]] = {}
    for row in article_rows:
        key = tuple(row[field] for field in summary_fields)
        summary_groups.setdefault(key, []).append(row)
    summaries: List[Dict] = []
    for key, rows in sorted(summary_groups.items()):
        result = {field: value for field, value in zip(summary_fields, key)}
        from_tokens = [int(row["from_budget_tokens"]) for row in rows]
        to_tokens = [int(row["to_budget_tokens"]) for row in rows]
        result.update(
            {
                "record_level": record_level,
                "article_count": len(rows),
                "seed_count_min": min(int(row["seed_count"]) for row in rows),
                "seed_count_max": max(int(row["seed_count"]) for row in rows),
                "head_count_min": min(int(row["head_count_min"]) for row in rows),
                "head_count_max": max(int(row["head_count_max"]) for row in rows),
                "from_budget_tokens_mean": sum(from_tokens) / len(from_tokens),
                "from_budget_tokens_min": min(from_tokens),
                "from_budget_tokens_max": max(from_tokens),
                "to_budget_tokens_mean": sum(to_tokens) / len(to_tokens),
                "to_budget_tokens_min": min(to_tokens),
                "to_budget_tokens_max": max(to_tokens),
                "aggregation_order": (
                    "kv_head_median_then_seed_median_then_article_median"
                ),
                "bootstrap_unit": "article",
                "bootstrap_replicates": 10_000,
            }
        )
        for metric_index, metric in enumerate(metrics):
            field = f"seed_median_head_median_{metric}"
            values = [
                float(row[field]) for row in rows if row.get(field) is not None
            ]
            result[f"article_count_{metric}"] = len(values)
            if not values:
                result[f"article_median_{metric}"] = None
                result[f"bootstrap_ci_low_{metric}"] = None
                result[f"bootstrap_ci_high_{metric}"] = None
                continue
            low, high = _bootstrap_median_ci(
                values,
                bootstrap_seed=(
                    int(bootstrap_seed_base)
                    + int(result["layer_id"]) * 1_000
                    + int(result["from_budget_index"]) * 100
                    + int(result["to_budget_index"]) * 10
                    + metric_index
                ),
            )
            result[f"article_median_{metric}"] = float(median(values))
            result[f"bootstrap_ci_low_{metric}"] = low
            result[f"bootstrap_ci_high_{metric}"] = high
        summaries.append(result)
    return summaries


def _build_pairwise_value_tax_summary(
    records: Sequence[Mapping],
) -> List[Dict]:
    return _build_pairwise_tax_summary(
        records,
        PAIRWISE_VALUE_TAX_SUMMARY_METRICS,
        "layer_pair_article_summary",
        30_000,
    )


PAIRWISE_NORMALIZED_VALUE_TAX_SUMMARY_METRICS = (
    "pair_normalized_tax",
    "from_directional_normalized_regret",
    "to_directional_normalized_regret",
    "pair_to_all_normalized_tax_ratio",
    "all_budget_normalized_tax",
    "pair_raw_tax_relative_target",
    "normalized_directional_closure_error_relative_scale",
    "all_budget_normalized_tax_bound_error_relative_scale",
    "pair_directional_negative_violation",
    "full_directional_negative_violation",
    "from_independent_stationarity_relative",
    "to_independent_stationarity_relative",
    "pair_joint_stationarity_relative",
    "all_budget_joint_stationarity_relative",
)


def _build_pairwise_normalized_value_tax_summary(
    records: Sequence[Mapping],
) -> List[Dict]:
    return _build_pairwise_tax_summary(
        records,
        PAIRWISE_NORMALIZED_VALUE_TAX_SUMMARY_METRICS,
        "layer_pair_normalized_article_summary",
        50_000,
    )


def _build_pairwise_value_tax_decision(
    records: Sequence[Mapping],
    diagnostics: Sequence[Mapping],
    failure_count: int,
    budget_count: int,
    expected_unit_count: int,
    expected_joint_objective: str = "equal_raw_sse_sum",
    bootstrap_seed_base: int = 40_000,
) -> Dict:
    """Validate pairwise artifacts and classify layer-level concentration."""

    closure_threshold = 1e-6
    bound_threshold = 1e-6
    stationarity_threshold = 1e-5
    dominance_threshold = 1e-6
    expected_pairs = int(budget_count) * (int(budget_count) - 1) // 2
    unit_fields = ("sample_id", "fit_seed", "layer_id", "kv_head_id")
    unit_rows: Dict[Tuple, Mapping] = {}
    for row in records:
        unit_rows.setdefault(tuple(row[field] for field in unit_fields), row)
    expected_records = int(expected_unit_count) * expected_pairs
    maximum_closure = max(
        (
            float(row["directional_closure_error_relative_target"])
            for row in records
        ),
        default=0.0,
    )
    maximum_bound_error = max(
        (
            float(row["all_budget_tax_bound_error_relative_target"])
            for row in records
        ),
        default=0.0,
    )
    maximum_stationarity = max(
        (
            max(
                float(row["from_independent_stationarity_relative"]),
                float(row["to_independent_stationarity_relative"]),
                float(row["pair_joint_stationarity_relative"]),
                float(row["all_budget_joint_stationarity_relative"]),
            )
            for row in records
        ),
        default=0.0,
    )
    maximum_negative_violation = max(
        (
            max(
                float(row["pair_directional_negative_violation"]),
                float(row["full_directional_negative_violation"]),
            )
            for row in records
        ),
        default=0.0,
    )
    maximum_baseline_identity_error = max(
        (
            max(
                float(
                    row[
                        "from_baseline_loss_identity_error_relative_target"
                    ]
                ),
                float(
                    row[
                        "to_baseline_loss_identity_error_relative_target"
                    ]
                ),
            )
            for row in records
        ),
        default=0.0,
    )
    solver_conventions = {
        (
            str(row["value_solver"]),
            str(row["solver_version"]),
            str(row["solver_dtype"]),
            str(row["solver_driver"]),
            bool(row["uses_full_routing_design"]),
        )
        for row in records
    }
    routing_conventions = {
        (str(row.get("routing_source")), str(row.get("joint_objective")))
        for row in records
    }
    pair_counts: Dict[Tuple, int] = {}
    unit_pair_indices: Dict[Tuple, Set[Tuple[int, int]]] = {}
    for row in records:
        unit = tuple(row[field] for field in unit_fields)
        pair_counts[unit] = pair_counts.get(unit, 0) + 1
        unit_pair_indices.setdefault(unit, set()).add(
            (
                int(row["from_budget_index"]),
                int(row["to_budget_index"]),
            )
        )
    expected_pair_indices = {
        (from_index, to_index)
        for from_index in range(int(budget_count) - 1)
        for to_index in range(from_index + 1, int(budget_count))
    }
    gates = {
        "records_present": bool(records),
        "failure_free": int(failure_count) == 0,
        "successful_unit_count_complete": (
            len(unit_rows) == int(expected_unit_count)
        ),
        "record_count_complete": len(records) == expected_records,
        "pair_count_complete_per_unit": bool(pair_counts)
        and all(count == expected_pairs for count in pair_counts.values())
        and all(
            indices == expected_pair_indices
            for indices in unit_pair_indices.values()
        ),
        "all_metrics_finite": all(
            bool(row.get("all_metrics_finite", False)) for row in records
        ),
        "m3k_dominance_valid": (
            maximum_negative_violation <= dominance_threshold
        ),
        "m3k_baseline_identity_valid": (
            maximum_baseline_identity_error <= closure_threshold
        ),
        "directional_closure_valid": maximum_closure <= closure_threshold,
        "normal_equation_stationarity_valid": (
            maximum_stationarity <= stationarity_threshold
        ),
        "all_budget_bound_valid": maximum_bound_error <= bound_threshold,
        "qfit_only": all(bool(row.get("qfit_only", False)) for row in records),
        "direct_solver_convention_unique": solver_conventions
        == {
            (
                "fp32_torch_linalg_lstsq_full_design",
                "direct_lstsq_v1",
                "float32",
                "torch_linalg_lstsq_default",
                True,
            )
        },
        "routing_convention_unique": routing_conventions
        == {("per_budget_omp_beta_fixed", expected_joint_objective)}
        and all(
            len(
                {
                    int(row["q_fit_row_count"])
                    for row in records
                    if tuple(row[field] for field in unit_fields) == unit
                }
            )
            == 1
            for unit in pair_counts
        ),
        "nested_support_verified": bool(diagnostics)
        and all(bool(row.get("trajectory_prefix_is_exact_all", False)) for row in diagnostics),
        "scalar_records_only": all(
            not isinstance(value, torch.Tensor)
            for row in records
            for value in row.values()
        ),
    }

    article_head_groups: Dict[Tuple, List[float]] = {}
    worst_pair_counts: Dict[Tuple[int, int, int], int] = {}
    for unit, row in unit_rows.items():
        sample_id, fit_seed, layer_id, _ = unit
        article_head_groups.setdefault(
            (sample_id, int(fit_seed), int(layer_id)), []
        ).append(float(row["rho_max"]))
        pair_key = (
            int(layer_id),
            int(row["worst_from_budget_index"]),
            int(row["worst_to_budget_index"]),
        )
        worst_pair_counts[pair_key] = worst_pair_counts.get(pair_key, 0) + 1
    article_seed_groups: Dict[Tuple, List[float]] = {}
    for (sample_id, fit_seed, layer_id), values in article_head_groups.items():
        article_seed_groups.setdefault((sample_id, layer_id), []).append(
            float(median(values))
        )
    layer_values: Dict[int, List[float]] = {}
    for (_, layer_id), values in article_seed_groups.items():
        layer_values.setdefault(int(layer_id), []).append(float(median(values)))
    layer_decisions = []
    for layer_id, values in sorted(layer_values.items()):
        center = float(median(values))
        low, high = _bootstrap_median_ci(
            values,
            bootstrap_seed=int(bootstrap_seed_base) + int(layer_id),
        )
        classification = (
            "single_pair_concentrated"
            if center >= 0.75
            else "diffuse_multi_budget"
            if center <= 0.50
            else "mixed"
        )
        next_step = (
            "run_frozen_prefix_suffix_only_appendability_on_modal_worst_pair"
            if classification == "single_pair_concentrated"
            else "compute_all_ten_triple_taxes"
            if classification == "diffuse_multi_budget"
            else "retain_mixed_and_do_not_claim_single_transition"
        )
        candidates = [
            (count, from_index, to_index)
            for (candidate_layer, from_index, to_index), count in worst_pair_counts.items()
            if candidate_layer == layer_id
        ]
        count, from_index, to_index = max(candidates)
        layer_decisions.append(
            {
                "layer_id": layer_id,
                "article_count": len(values),
                "rho_max_median": center,
                "rho_max_bootstrap_ci_low": low,
                "rho_max_bootstrap_ci_high": high,
                "classification": classification,
                "next_step": next_step,
                "modal_worst_from_budget_index": from_index,
                "modal_worst_to_budget_index": to_index,
                "modal_worst_pair_unit_count": count,
            }
        )

    scientific_pass = all(gates.values())
    return {
        "status": "passed" if scientific_pass else "failed",
        "scientific_pass": scientific_pass,
        "classification": "layer_stratified" if scientific_pass else "audit_invalid",
        "claim_boundary": (
            "Q-fit-only fixed-OMP, per-budget-beta shared-Value pairwise "
            "compatibility; not regularization, held-out, QA, perplexity, or decode."
        ),
        "interpretation_note": (
            "Pairwise taxes overlap and must not be summed to explain the "
            "all-budget tax. Directional taxes identify which budget is "
            "sacrificed by each shared fit."
        ),
        "gates": gates,
        "thresholds": {
            "directional_closure_relative_target_max": closure_threshold,
            "directional_negative_violation_max": dominance_threshold,
            "normal_equation_stationarity_relative_max": (
                stationarity_threshold
            ),
            "all_budget_bound_relative_target_max": bound_threshold,
            "single_pair_concentrated_rho_min": 0.75,
            "diffuse_multi_budget_rho_max": 0.50,
        },
        "observed": {
            "record_count": len(records),
            "expected_record_count": expected_records,
            "unit_count": len(unit_rows),
            "expected_unit_count": int(expected_unit_count),
            "expected_pairs_per_unit": expected_pairs,
            "maximum_directional_closure_error_relative_target": maximum_closure,
            "maximum_directional_negative_violation": (
                maximum_negative_violation
            ),
            "maximum_m3k_baseline_loss_identity_error_relative_target": (
                maximum_baseline_identity_error
            ),
            "maximum_normal_equation_stationarity_relative": (
                maximum_stationarity
            ),
            "maximum_all_budget_bound_error_relative_target": maximum_bound_error,
            "solver_conventions": [
                {
                    "value_solver": solver,
                    "solver_version": version,
                    "solver_dtype": dtype,
                    "solver_driver": driver,
                    "uses_full_routing_design": full_design,
                }
                for solver, version, dtype, driver, full_design in sorted(
                    solver_conventions
                )
            ],
        },
        "layer_decisions": layer_decisions,
        "aggregation_order": "kv_head_median_then_seed_median_then_article_median",
        "bootstrap_unit": "article",
        "bootstrap_replicates": 10_000,
        "bootstrap_seeded_deterministically": True,
    }


def _build_pairwise_normalized_value_tax_decision(
    records: Sequence[Mapping],
    diagnostics: Sequence[Mapping],
    failure_count: int,
    budget_count: int,
    expected_unit_count: int,
) -> Dict:
    """Validate production FP32 direct-LSTSQ normalized artifacts."""

    aliases = [
        {
            **row,
            "from_directional_tax_sse": row[
                "from_directional_normalized_regret"
            ],
            "to_directional_tax_sse": row[
                "to_directional_normalized_regret"
            ],
            "t_obs_sse": row["pair_normalized_tax"],
            "directional_closure_error_relative_target": row[
                "normalized_directional_closure_error_relative_scale"
            ],
            "all_budget_tax_bound_error_relative_target": row[
                "all_budget_normalized_tax_bound_error_relative_scale"
            ],
        }
        for row in records
    ]
    decision = _build_pairwise_value_tax_decision(
        aliases,
        diagnostics,
        failure_count,
        budget_count,
        expected_unit_count,
        expected_joint_objective="normalized_production_m3k_loss",
        bootstrap_seed_base=60_000,
    )
    normalization_sources = {
        str(row.get("normalization_source")) for row in records
    }
    unit_fields = ("sample_id", "fit_seed", "layer_id", "kv_head_id")
    normalization_by_unit_budget: Dict[Tuple, Set[Tuple[float, float, float]]] = {}
    full_weights_by_unit_budget: Dict[Tuple, Set[float]] = {}
    pair_weights_match_scales = True
    for row in records:
        unit = tuple(row[field] for field in unit_fields)
        from_budget = int(row["from_budget_index"])
        to_budget = int(row["to_budget_index"])
        from_scale = float(row["from_normalization_scale_sse"])
        to_scale = float(row["to_normalization_scale_sse"])
        floor = float(row["normalization_scale_floor_sse"])
        normalization_by_unit_budget.setdefault(
            (*unit, from_budget), set()
        ).add((float(row["l_from_star_sse"]), from_scale, floor))
        normalization_by_unit_budget.setdefault(
            (*unit, to_budget), set()
        ).add((float(row["l_to_star_sse"]), to_scale, floor))
        full_weights_by_unit_budget.setdefault(
            (*unit, from_budget), set()
        ).add(float(row["full_from_normalized_weight"]))
        full_weights_by_unit_budget.setdefault(
            (*unit, to_budget), set()
        ).add(float(row["full_to_normalized_weight"]))
        inverse_total = 1.0 / from_scale + 1.0 / to_scale
        expected_from_weight = (1.0 / from_scale) / inverse_total
        expected_to_weight = (1.0 / to_scale) / inverse_total
        pair_weights_match_scales = pair_weights_match_scales and math.isclose(
            float(row["pair_from_normalized_weight"]),
            expected_from_weight,
            rel_tol=1e-12,
            abs_tol=1e-15,
        ) and math.isclose(
            float(row["pair_to_normalized_weight"]),
            expected_to_weight,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    decision["gates"]["normalization_convention_unique"] = (
        normalization_sources == {"production_fp32_m3k_direct_lstsq"}
        and all(float(row["from_normalization_scale_sse"]) > 0.0 for row in records)
        and all(float(row["to_normalization_scale_sse"]) > 0.0 for row in records)
    )
    decision["gates"]["normalization_scale_consistent_per_budget"] = (
        bool(normalization_by_unit_budget)
        and all(
            len(values) == 1
            for values in normalization_by_unit_budget.values()
        )
        and all(len(values) == 1 for values in full_weights_by_unit_budget.values())
        and pair_weights_match_scales
    )
    scientific_pass = all(decision["gates"].values())
    decision["status"] = "passed" if scientific_pass else "failed"
    decision["scientific_pass"] = scientific_pass
    decision["classification"] = (
        "layer_stratified" if scientific_pass else "audit_invalid"
    )
    decision["claim_boundary"] = (
        "Q-fit-only fixed-OMP, per-budget-beta normalized shared-Value "
        "compatibility using production FP32 M3K loss scales and full-design "
        "direct LSTSQ; not "
        "regularization, held-out, QA, perplexity, or decode."
    )
    decision["interpretation_note"] = (
        "Normalized pair taxes overlap and must not be summed to explain the "
        "normalized all-budget tax. This audit measures the production FP32 "
        "direct-LSTSQ solver contract, not an exact pseudoinverse oracle."
    )
    decision["thresholds"] = {
        "normalized_directional_closure_relative_scale_max": 1e-6,
        "directional_negative_violation_max": 1e-6,
        "normal_equation_stationarity_relative_max": 1e-5,
        "normalized_all_budget_bound_relative_scale_max": 1e-6,
        "single_pair_concentrated_rho_min": 0.75,
        "diffuse_multi_budget_rho_max": 0.50,
    }
    observed = decision["observed"]
    observed[
        "maximum_normalized_directional_closure_error_relative_scale"
    ] = observed.pop("maximum_directional_closure_error_relative_target")
    observed[
        "maximum_normalized_all_budget_bound_error_relative_scale"
    ] = observed.pop("maximum_all_budget_bound_error_relative_target")
    observed["normalization_sources"] = sorted(normalization_sources)
    return decision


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
    if args.value_factor_audit and not {"M3K", "M7K"}.issubset(
        set(args.methods)
    ):
        raise ValueError("--value-factor-audit requires --methods M3K,M7K")
    if args.value_factor_audit and args.budget_weights is not None and len(
        {round(float(weight), 15) for weight in args.budget_weights}
    ) != 1:
        raise ValueError("--value-factor-audit requires equal budget weights")
    if args.pairwise_value_tax_audit and not {"M3K", "M7K"}.issubset(
        set(args.methods)
    ):
        raise ValueError(
            "--pairwise-value-tax-audit requires --methods M3K,M7K"
        )
    if (
        args.pairwise_value_tax_audit
        and args.budget_weights is not None
        and len({round(float(weight), 15) for weight in args.budget_weights}) != 1
    ):
        raise ValueError(
            "--pairwise-value-tax-audit requires equal budget weights"
        )
    if args.pairwise_normalized_value_tax_audit and not {
        "M3K",
        "M7K-NS",
    }.issubset(set(args.methods)):
        raise ValueError(
            "--pairwise-normalized-value-tax-audit requires "
            "--methods M3K,M7K-NS"
        )
    if (
        args.pairwise_normalized_value_tax_audit
        and args.budget_weights is not None
        and len({round(float(weight), 15) for weight in args.budget_weights}) != 1
    ):
        raise ValueError(
            "--pairwise-normalized-value-tax-audit requires equal "
            "budget weights"
        )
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
    value_factor_fit_records: List[Dict] = []
    value_factor_test_records: List[Dict] = []
    pairwise_value_tax_records: List[Dict] = []
    pairwise_normalized_value_tax_records: List[Dict] = []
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
                            value_factor_audit=args.value_factor_audit,
                            pairwise_value_tax_audit=(
                                args.pairwise_value_tax_audit
                            ),
                            pairwise_normalized_value_tax_audit=(
                                args.pairwise_normalized_value_tax_audit
                            ),
                            progress=lambda message, prefix=fit_prefix: _progress(
                                f"{prefix} {message}"
                            ),
                        )
                        for row in result.fit_records:
                            fit_records.append({**row, "fit_seed": fit_seed})
                        for row in result.test_records:
                            test_records.append({**row, "fit_seed": fit_seed})
                        for row in result.value_factor_fit_records:
                            value_factor_fit_records.append(
                                {**row, "fit_seed": fit_seed}
                            )
                        for row in result.value_factor_test_records:
                            value_factor_test_records.append(
                                {**row, "fit_seed": fit_seed}
                            )
                        for row in result.pairwise_value_tax_records:
                            pairwise_value_tax_records.append(
                                {
                                    **row,
                                    "dataset_index": dataset_index,
                                    "fit_seed": fit_seed,
                                }
                            )
                        for row in result.pairwise_normalized_value_tax_records:
                            pairwise_normalized_value_tax_records.append(
                                {
                                    **row,
                                    "dataset_index": dataset_index,
                                    "fit_seed": fit_seed,
                                }
                            )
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
    value_factor_summary: List[Dict] = []
    value_factor_article_rows: List[Dict] = []
    value_factor_decision: Dict = {
        "status": "not_requested",
        "scientific_pass": False,
        "classification": "not_requested",
    }
    if args.value_factor_audit:
        value_factor_summary, value_factor_article_rows = (
            _build_value_factor_summary(
                value_factor_fit_records,
                value_factor_test_records,
            )
        )
        value_factor_decision = _build_value_factor_decision(
            value_factor_fit_records,
            value_factor_test_records,
            test_records,
            value_factor_article_rows,
        )
    pairwise_value_tax_summary: List[Dict] = []
    pairwise_value_tax_decision: Dict = {
        "status": "not_requested",
        "scientific_pass": False,
        "classification": "not_requested",
    }
    pairwise_value_tax_expected_unit_count = (
        len(articles)
        * len(args.seeds)
        * len(selected_layers)
        * len(selected_heads)
    )
    if args.pairwise_value_tax_audit:
        pairwise_value_tax_summary = _build_pairwise_value_tax_summary(
            pairwise_value_tax_records
        )
        pairwise_value_tax_decision = _build_pairwise_value_tax_decision(
            pairwise_value_tax_records,
            diagnostics,
            len(failures),
            len(args.budget_ratios),
            pairwise_value_tax_expected_unit_count,
        )
    pairwise_normalized_value_tax_summary: List[Dict] = []
    pairwise_normalized_value_tax_decision: Dict = {
        "status": "not_requested",
        "scientific_pass": False,
        "classification": "not_requested",
    }
    if args.pairwise_normalized_value_tax_audit:
        pairwise_normalized_value_tax_summary = (
            _build_pairwise_normalized_value_tax_summary(
                pairwise_normalized_value_tax_records
            )
        )
        pairwise_normalized_value_tax_decision = (
            _build_pairwise_normalized_value_tax_decision(
                pairwise_normalized_value_tax_records,
                diagnostics,
                len(failures),
                len(args.budget_ratios),
                pairwise_value_tax_expected_unit_count,
            )
        )
    (
        value_regret_summary,
        value_worst_regret_records,
        value_worst_regret_summary,
    ) = _build_value_regret_summaries(fit_records)
    _write_jsonl(output_dir / "fit_records.jsonl", fit_records)
    _write_jsonl(output_dir / "test_records.jsonl", test_records)
    if args.value_factor_audit:
        _write_jsonl(
            output_dir / "value_factor_fit_records.jsonl",
            value_factor_fit_records,
        )
        _write_jsonl(
            output_dir / "value_factor_test_records.jsonl",
            value_factor_test_records,
        )
    if args.pairwise_value_tax_audit:
        _write_jsonl(
            output_dir / "pairwise_value_tax_records.jsonl",
            pairwise_value_tax_records,
        )
        _write_jsonl(
            output_dir / "pairwise_value_tax_summary.jsonl",
            pairwise_value_tax_summary,
        )
    if args.pairwise_normalized_value_tax_audit:
        _write_jsonl(
            output_dir / "pairwise_normalized_value_tax_records.jsonl",
            pairwise_normalized_value_tax_records,
        )
        _write_jsonl(
            output_dir / "pairwise_normalized_value_tax_summary.jsonl",
            pairwise_normalized_value_tax_summary,
        )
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
    if args.value_factor_audit:
        _write_csv(
            output_dir / "value_factor_fit_records.csv",
            value_factor_fit_records,
        )
        _write_csv(
            output_dir / "value_factor_test_records.csv",
            value_factor_test_records,
        )
        _write_csv(output_dir / "value_factor_summary.csv", value_factor_summary)
    if args.pairwise_value_tax_audit:
        _write_csv(
            output_dir / "pairwise_value_tax_records.csv",
            pairwise_value_tax_records,
        )
        _write_csv(
            output_dir / "pairwise_value_tax_summary.csv",
            pairwise_value_tax_summary,
        )
    if args.pairwise_normalized_value_tax_audit:
        _write_csv(
            output_dir / "pairwise_normalized_value_tax_records.csv",
            pairwise_normalized_value_tax_records,
        )
        _write_csv(
            output_dir / "pairwise_normalized_value_tax_summary.csv",
            pairwise_normalized_value_tax_summary,
        )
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
        "value_factor_audit": bool(args.value_factor_audit),
        "value_factor_fit_record_count": len(value_factor_fit_records),
        "value_factor_test_record_count": len(value_factor_test_records),
        "value_factor_summary_record_count": len(value_factor_summary),
        "value_factor_scientific_pass": bool(
            value_factor_decision.get("scientific_pass", False)
        ),
        "pairwise_value_tax_audit": bool(args.pairwise_value_tax_audit),
        "pairwise_value_tax_qfit_only": True,
        "pairwise_value_tax_record_count": len(pairwise_value_tax_records),
        "pairwise_value_tax_expected_unit_count": (
            pairwise_value_tax_expected_unit_count
        ),
        "pairwise_value_tax_expected_record_count": (
            pairwise_value_tax_expected_unit_count
            * len(args.budget_ratios)
            * (len(args.budget_ratios) - 1)
            // 2
        ),
        "pairwise_value_tax_expected_summary_record_count": (
            len(selected_layers)
            * len(args.budget_ratios)
            * (len(args.budget_ratios) - 1)
            // 2
        ),
        "pairwise_value_tax_summary_record_count": len(
            pairwise_value_tax_summary
        ),
        "pairwise_value_tax_value_solver": (
            "fp32_torch_linalg_lstsq_full_design"
        ),
        "pairwise_value_tax_solver_version": "direct_lstsq_v1",
        "pairwise_value_tax_scientific_pass": bool(
            pairwise_value_tax_decision.get("scientific_pass", False)
        ),
        "pairwise_normalized_value_tax_audit": bool(
            args.pairwise_normalized_value_tax_audit
        ),
        "pairwise_normalized_value_tax_qfit_only": True,
        "pairwise_normalized_value_tax_record_count": len(
            pairwise_normalized_value_tax_records
        ),
        "pairwise_normalized_value_tax_expected_unit_count": (
            pairwise_value_tax_expected_unit_count
        ),
        "pairwise_normalized_value_tax_expected_record_count": (
            pairwise_value_tax_expected_unit_count
            * len(args.budget_ratios)
            * (len(args.budget_ratios) - 1)
            // 2
        ),
        "pairwise_normalized_value_tax_expected_summary_record_count": (
            len(selected_layers)
            * len(args.budget_ratios)
            * (len(args.budget_ratios) - 1)
            // 2
        ),
        "pairwise_normalized_value_tax_summary_record_count": len(
            pairwise_normalized_value_tax_summary
        ),
        "pairwise_normalized_value_tax_value_solver": (
            "fp32_torch_linalg_lstsq_full_design"
        ),
        "pairwise_normalized_value_tax_solver_version": "direct_lstsq_v1",
        "pairwise_normalized_value_tax_normalization_source": (
            "production_fp32_m3k_direct_lstsq"
        ),
        "pairwise_normalized_value_tax_scientific_pass": bool(
            pairwise_normalized_value_tax_decision.get(
                "scientific_pass", False
            )
        ),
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
    if args.value_factor_audit:
        (output_dir / "value_factor_decision.json").write_text(
            json.dumps(
                _json_safe(value_factor_decision),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
    if args.pairwise_value_tax_audit:
        (output_dir / "pairwise_value_tax_decision.json").write_text(
            json.dumps(
                _json_safe(pairwise_value_tax_decision),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
    if args.pairwise_normalized_value_tax_audit:
        (
            output_dir / "pairwise_normalized_value_tax_decision.json"
        ).write_text(
            json.dumps(
                _json_safe(pairwise_normalized_value_tax_decision),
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
