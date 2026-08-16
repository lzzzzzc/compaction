#!/usr/bin/env python
"""Run lightweight Thinking-On QA for strict multi-budget Prefix-KV caches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.multi_budget_kv import (
    MultiBudgetConfig,
    MultiBudgetProblem,
    compute_budgets,
    run_multi_budget_experiment,
)


DEFAULT_MODEL_NAME = "/share/home/22551317/Models/Qwen3-4B"
DEFAULT_METHODS = ("M3K", "M7K")
FIT_BUDGET_RATIOS = (0.05, 0.0625, 0.075, 0.0875, 0.10)
EVAL_BUDGET_RATIOS = (0.05, 0.10)
FORBIDDEN_TENSOR_SUFFIXES = {".pt", ".pth", ".npy", ".npz"}


def _progress(message: str) -> None:
    print(message, flush=True)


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
    invalid = sorted(set(result) - set(DEFAULT_METHODS))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unsupported downstream methods {invalid}; available={list(DEFAULT_METHODS)}"
        )
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("methods must not contain duplicates")
    return result


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate FullKV, M3K, and M7K with Thinking-On greedy QuALITY "
            "generation. Runtime tensors are never serialized."
        )
    )
    parser.add_argument("--methods", type=_comma_methods, default=DEFAULT_METHODS)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=3)
    parser.add_argument(
        "--questions-per-article",
        type=int,
        default=-1,
        help="-1 uses every question; a positive value selects a stable subset.",
    )
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument(
        "--fit-budget-ratios",
        type=_comma_floats,
        default=FIT_BUDGET_RATIOS,
    )
    parser.add_argument(
        "--eval-budget-ratios",
        type=_comma_floats,
        default=EVAL_BUDGET_RATIOS,
    )
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=50000)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--verbose-queries", action="store_true")
    parser.add_argument("--output-dir", required=True)
    return parser


def _ratio_index(ratios: Sequence[float], target: float) -> int:
    matches = [
        index
        for index, ratio in enumerate(ratios)
        if math.isclose(float(ratio), float(target), rel_tol=0.0, abs_tol=1e-12)
    ]
    if len(matches) != 1:
        raise ValueError(f"evaluation ratio {target} must occur once in fit ratios")
    return matches[0]


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0:
        raise ValueError("start_article must be non-negative and n_articles positive")
    if args.questions_per_article != -1 and args.questions_per_article <= 0:
        raise ValueError("questions_per_article must be -1 or positive")
    if args.queries_per_kv_head <= 0:
        raise ValueError("queries_per_kv_head must be positive")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    fit_ratios = tuple(float(value) for value in args.fit_budget_ratios)
    if len(fit_ratios) < 2:
        raise ValueError("at least two fit budget ratios are required")
    if any(value <= 0 or value > 1 for value in fit_ratios):
        raise ValueError("fit budget ratios must lie in (0,1]")
    if any(left >= right for left, right in zip(fit_ratios, fit_ratios[1:])):
        raise ValueError("fit budget ratios must be strictly increasing")
    eval_ratios = tuple(float(value) for value in args.eval_budget_ratios)
    if len(eval_ratios) != 2:
        raise ValueError("lightweight downstream evaluation requires two endpoint ratios")
    if any(left >= right for left, right in zip(eval_ratios, eval_ratios[1:])):
        raise ValueError("eval budget ratios must be strictly increasing")
    for ratio in eval_ratios:
        _ratio_index(fit_ratios, ratio)


def _validate_scalar_output_dir(output_dir: Path) -> None:
    forbidden_names = {"artifact_manifest.jsonl", "omp_checkpoints.jsonl"}
    violations = []
    for path in output_dir.rglob("*"):
        if path.is_dir() and path.name == "artifacts":
            violations.append(path)
        elif path.is_file() and (
            path.suffix.lower() in FORBIDDEN_TENSOR_SUFFIXES
            or path.name in forbidden_names
        ):
            violations.append(path)
    if violations:
        preview = ", ".join(str(path) for path in violations[:3])
        raise ValueError(
            "scalar/text-only output directory contains legacy tensor artifacts; "
            f"use a clean directory: {preview}"
        )


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        raise TypeError("refusing to serialize Tensor in downstream output")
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


def _stable_questions(
    questions: Sequence[Mapping],
    count: int,
    article_id: str,
    seed: int,
) -> List[Mapping]:
    if count == -1 or count >= len(questions):
        return list(questions)
    digest = hashlib.sha256(f"{article_id}:{seed}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    selected = list(questions)
    rng.shuffle(selected)
    return selected[:count]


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
    compacted_layers = []
    for layer_idx in range(len(full_cache)):
        keys, attention_bias, values = _layer_components(full_cache, layer_idx)
        beta = (
            attention_bias
            if attention_bias is not None
            else torch.zeros(keys.shape[:-1], device=keys.device, dtype=keys.dtype)
        )
        compacted_layers.append((keys, beta, values))
    return tuple(compacted_layers)


def _assemble_layer_heads(
    head_caches: Sequence,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not head_caches:
        raise ValueError("cannot assemble a layer without KV heads")
    token_lengths = {int(cache.keys.shape[0]) for cache in head_caches}
    if len(token_lengths) != 1:
        raise ValueError(f"KV heads have inconsistent token lengths: {token_lengths}")
    keys = torch.stack(
        [cache.keys.detach().to(dtype=dtype) for cache in head_caches], dim=0
    ).unsqueeze(0)
    beta = torch.stack(
        [cache.beta.detach().to(dtype=dtype) for cache in head_caches], dim=0
    ).unsqueeze(0)
    values = torch.stack(
        [cache.values.detach().to(dtype=dtype) for cache in head_caches], dim=0
    ).unsqueeze(0)
    return keys, beta, values


def _build_method_budget_cache(
    *,
    full_cache,
    q_fit_all: torch.Tensor,
    model,
    method_id: str,
    target_ratio: float,
    fit_budget_ratios: Sequence[float],
    sample_id: str,
    omp: OMPCompaction,
    sliding_layers: Sequence[int],
) -> Tuple[Tuple, List[Dict]]:
    num_layers = int(model.config.num_hidden_layers)
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    if num_attention_heads % num_kv_heads != 0:
        raise ValueError("attention heads must be divisible by KV heads")
    target_index = _ratio_index(fit_budget_ratios, target_ratio)
    sliding_set = set(sliding_layers)
    compacted_layers = []
    unit_metadata = []

    for layer_id in range(num_layers):
        keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
        layer_dtype = keys_layer.dtype
        if layer_id in sliding_set:
            beta = torch.zeros(
                keys_layer.shape[:-1],
                device=keys_layer.device,
                dtype=keys_layer.dtype,
            )
            compacted_layers.append((keys_layer, beta, values_layer))
            continue

        head_caches = []
        for kv_head_id in range(num_kv_heads):
            full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
            full_v = _head_tensor(values_layer, kv_head_id, "full_v")
            budgets = compute_budgets(int(full_k.shape[0]), fit_budget_ratios)
            q_fit = q_fit_all[layer_id, kv_head_id]
            if int(q_fit.shape[0]) < budgets[-1]:
                raise ValueError(
                    f"layer={layer_id} head={kv_head_id}: q_fit has "
                    f"{q_fit.shape[0]} rows but maximum budget is {budgets[-1]}"
                )
            config = MultiBudgetConfig(
                budgets=budgets,
                budget_ratios=tuple(float(value) for value in fit_budget_ratios),
                ridge=0.0,
            )
            problem = MultiBudgetProblem(
                sample_id=sample_id,
                layer_id=layer_id,
                kv_head_id=kv_head_id,
                full_k=full_k,
                full_v=full_v,
                q_fit=q_fit,
                test_query_groups=(),
                attention_bias_fit=_head_bias(
                    bias_layer, kv_head_id, num_kv_heads
                ),
            )
            result = run_multi_budget_experiment(
                problem,
                omp,
                config,
                (method_id,),
            )
            target_budget = budgets[target_index]
            target_cache = result.caches[(method_id, target_budget)]
            head_caches.append(target_cache)
            unit_metadata.append(
                {
                    "layer_id": layer_id,
                    "kv_head_id": kv_head_id,
                    "target_budget_tokens": int(target_budget),
                    "maximum_budget_tokens": int(budgets[-1]),
                    "n_fit_queries": int(q_fit.shape[0]),
                }
            )
            del result, problem, full_k, full_v, q_fit

        compacted_layers.append(_assemble_layer_heads(head_caches, layer_dtype))
        del head_caches
        _progress(
            f"[{sample_id}][{method_id} ratio={target_ratio:.4f}] "
            f"assembled layer {layer_id + 1}/{num_layers}"
        )

    return tuple(compacted_layers), unit_metadata


def _thinking_fields(
    response_text: str,
    tokenizer,
    generated_tokens: int,
) -> Dict:
    think_closed = "</think>" in response_text
    if think_closed:
        reasoning_text, final_text = response_text.split("</think>", 1)
        reasoning_text = reasoning_text.replace("<think>", "", 1).strip()
        final_text = final_text.strip()
        reasoning_tokens = len(
            tokenizer.encode(reasoning_text, add_special_tokens=False)
        )
        final_answer_tokens = len(tokenizer.encode(final_text, add_special_tokens=False))
    else:
        final_text = response_text.strip()
        reasoning_tokens = int(generated_tokens)
        final_answer_tokens = 0
    return {
        "think_closed": think_closed,
        "reasoning_tokens": int(reasoning_tokens),
        "final_answer_tokens": int(final_answer_tokens),
        "final_answer_text": final_text,
    }


def _generate_condition(
    *,
    model,
    tokenizer,
    model_name: str,
    compacted_cache: Tuple,
    questions: Sequence[Mapping],
    sample_id: str,
    dataset_index: int,
    method_id: str,
    budget_index: Optional[int],
    budget_ratio: Optional[float],
    budget_tokens: Optional[int],
    original_seq_len: int,
    fit_seed: int,
    max_new_tokens: int,
) -> List[Dict]:
    from evaluation.utils import format_question, parse_model_choice
    from models.generate import generate_with_compacted_cache

    records = []
    for question_index, question in enumerate(questions):
        question_id = str(
            question.get("question_unique_id", f"{sample_id}_q{question_index}")
        )
        options = question.get("options")
        prompt = format_question(
            tokenizer,
            str(question["question"]),
            options=options,
            model_name=model_name,
            enable_thinking=True,
        )
        start = time.perf_counter()
        response_text, generated_tokens, stopped_early = (
            generate_with_compacted_cache(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                compacted_cache=compacted_cache,
                max_new_tokens=max_new_tokens,
                original_seq_len=original_seq_len,
                return_cache=False,
                do_sample=False,
            )
        )
        generation_seconds = time.perf_counter() - start
        parsed_answer = parse_model_choice(
            response_text,
            max_options=len(options) if options else 5,
        )
        gold_answer = question.get("gold_label")
        parse_success = parsed_answer is not None
        correct = bool(
            parse_success
            and gold_answer is not None
            and int(parsed_answer) == int(gold_answer)
        )
        records.append(
            {
                "sample_id": sample_id,
                "dataset_index": dataset_index,
                "question_id": question_id,
                "question_index": question_index,
                "fit_seed": fit_seed,
                "method_id": method_id,
                "budget_index": budget_index,
                "budget_ratio": budget_ratio,
                "budget_tokens": budget_tokens,
                "original_context_tokens": int(original_seq_len),
                "gold_answer": gold_answer,
                "parsed_answer": parsed_answer,
                "parse_success": parse_success,
                "correct": correct,
                "generated_tokens": int(generated_tokens),
                "stopped_early": bool(stopped_early),
                "hit_max_new_tokens": int(generated_tokens) >= max_new_tokens,
                "generation_seconds": generation_seconds,
                **_thinking_fields(response_text, tokenizer, generated_tokens),
                "response_text": response_text,
            }
        )
        _progress(
            f"[{sample_id}][{method_id} ratio={budget_ratio}] "
            f"question {question_index + 1}/{len(questions)} "
            f"correct={correct} tokens={generated_tokens}"
        )
    return records


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _build_qa_summary(records: Sequence[Mapping]) -> List[Dict]:
    groups: Dict[Tuple, List[Mapping]] = {}
    for row in records:
        key = (
            row["method_id"],
            row.get("budget_index"),
            row.get("budget_ratio"),
        )
        groups.setdefault(key, []).append(row)
    summary = []
    for key, rows in groups.items():
        generated = [int(row["generated_tokens"]) for row in rows]
        reasoning = [int(row["reasoning_tokens"]) for row in rows]
        budget_tokens = [
            int(row["budget_tokens"])
            for row in rows
            if row.get("budget_tokens") is not None
        ]
        summary.append(
            {
                "method_id": key[0],
                "budget_index": key[1],
                "budget_ratio": key[2],
                "count": len(rows),
                "budget_tokens_mean": (
                    sum(budget_tokens) / len(budget_tokens) if budget_tokens else None
                ),
                "budget_tokens_min": min(budget_tokens) if budget_tokens else None,
                "budget_tokens_max": max(budget_tokens) if budget_tokens else None,
                "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
                "parse_rate": sum(bool(row["parse_success"]) for row in rows)
                / len(rows),
                "think_closed_rate": sum(bool(row["think_closed"]) for row in rows)
                / len(rows),
                "hit_max_new_tokens_rate": sum(
                    bool(row["hit_max_new_tokens"]) for row in rows
                )
                / len(rows),
                "generated_tokens_mean": sum(generated) / len(generated),
                "generated_tokens_median": _quantile(generated, 0.5),
                "generated_tokens_p90": _quantile(generated, 0.9),
                "reasoning_tokens_mean": sum(reasoning) / len(reasoning),
                "reasoning_tokens_median": _quantile(reasoning, 0.5),
                "reasoning_tokens_p90": _quantile(reasoning, 0.9),
            }
        )
    return sorted(
        summary,
        key=lambda row: (
            str(row["method_id"]),
            -1 if row["budget_index"] is None else int(row["budget_index"]),
        ),
    )


def _transition(left_correct: bool, right_correct: bool) -> str:
    if left_correct and not right_correct:
        return "correct_to_wrong"
    if not left_correct and right_correct:
        return "wrong_to_correct"
    if left_correct and right_correct:
        return "same_correct"
    return "same_wrong"


def _build_paired_transitions(records: Sequence[Mapping]) -> List[Dict]:
    lookup = {
        (
            row["sample_id"],
            int(row["fit_seed"]),
            row["question_id"],
            row.get("budget_index"),
            row["method_id"],
        ): row
        for row in records
        if row["method_id"] in DEFAULT_METHODS
    }
    transitions = []
    units = sorted(
        {
            (key[0], key[1], key[2], key[3])
            for key in lookup
            if key[4] == "M3K"
        },
        key=lambda item: (item[0], item[1], str(item[2]), int(item[3])),
    )
    for sample_id, fit_seed, question_id, budget_index in units:
        m3 = lookup.get((sample_id, fit_seed, question_id, budget_index, "M3K"))
        m7 = lookup.get((sample_id, fit_seed, question_id, budget_index, "M7K"))
        if m3 is None or m7 is None:
            continue
        transitions.append(
            {
                "sample_id": sample_id,
                "fit_seed": fit_seed,
                "question_id": question_id,
                "budget_index": budget_index,
                "budget_ratio": m3["budget_ratio"],
                "m3k_correct": bool(m3["correct"]),
                "m7k_correct": bool(m7["correct"]),
                "m3k_parsed_answer": m3["parsed_answer"],
                "m7k_parsed_answer": m7["parsed_answer"],
                "transition": _transition(bool(m3["correct"]), bool(m7["correct"])),
            }
        )
    return transitions


def _build_elasticity_summary(
    records: Sequence[Mapping],
    eval_budget_ratios: Sequence[float],
) -> List[Dict]:
    low_ratio, high_ratio = (float(value) for value in eval_budget_ratios)
    lookup = {
        (row["sample_id"], int(row["fit_seed"]), row["question_id"], row["budget_ratio"]): row
        for row in records
        if row["method_id"] == "M7K"
    }
    pairs = []
    unit_keys = sorted(
        {(key[0], key[1], key[2]) for key in lookup},
        key=lambda item: (item[0], item[1], str(item[2])),
    )
    for sample_id, fit_seed, question_id in unit_keys:
        low = lookup.get((sample_id, fit_seed, question_id, low_ratio))
        high = lookup.get((sample_id, fit_seed, question_id, high_ratio))
        if low is not None and high is not None:
            pairs.append((low, high))
    if not pairs:
        return []
    counts = {
        name: sum(
            _transition(bool(low["correct"]), bool(high["correct"])) == name
            for low, high in pairs
        )
        for name in ("correct_to_wrong", "wrong_to_correct", "same_correct", "same_wrong")
    }
    return [
        {
            "method_id": "M7K",
            "low_budget_ratio": low_ratio,
            "high_budget_ratio": high_ratio,
            "count": len(pairs),
            "low_accuracy": sum(bool(low["correct"]) for low, _ in pairs)
            / len(pairs),
            "high_accuracy": sum(bool(high["correct"]) for _, high in pairs)
            / len(pairs),
            "accuracy_gain": (
                sum(bool(high["correct"]) for _, high in pairs)
                - sum(bool(low["correct"]) for low, _ in pairs)
            )
            / len(pairs),
            **counts,
        }
    ]


def _qa_csv_rows(records: Sequence[Mapping]) -> List[Dict]:
    rows = []
    for row in records:
        csv_row = {key: value for key, value in row.items() if key != "response_text"}
        final_answer = str(csv_row.get("final_answer_text", ""))
        csv_row["final_answer_text"] = final_answer[:256]
        rows.append(csv_row)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)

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
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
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
    omp = OMPCompaction(
        nnls_iters=0,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )

    qa_records: List[Dict] = []
    failures: List[Dict] = []
    fit_units = 0
    _progress(
        f"[setup] articles={len(articles)} methods={list(args.methods)} "
        f"fit_ratios={list(args.fit_budget_ratios)} "
        f"eval_ratios={list(args.eval_budget_ratios)} max_new_tokens={args.max_new_tokens}"
    )

    for dataset_index, article in enumerate(articles, start=args.start_article):
        sample_id = str(article.get("article_id", f"{args.dataset}_{dataset_index}"))
        questions = _stable_questions(
            article.get("questions", []),
            args.questions_per_article,
            sample_id,
            args.question_seed,
        )
        if not questions:
            failures.append(
                {
                    "sample_id": sample_id,
                    "dataset_index": dataset_index,
                    "phase": "questions",
                    "error": "article contains no selected questions",
                }
            )
            continue
        try:
            seq_len, full_cache, article_indices, formatted_context, _ = (
                extract_full_kv_cache(
                    model=model,
                    tokenizer=tokenizer,
                    article_text=str(article["article"]),
                    device=device,
                    system_prompt=args.system_prompt,
                    model_name=args.model_name,
                )
            )
            with _fork_seed(args.fit_seed, device):
                q_fit_all, _, _ = generator.generate_queries(
                    formatted_context=formatted_context,
                    past_key_values=full_cache,
                    indices=article_indices,
                )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_id,
                    "dataset_index": dataset_index,
                    "phase": "context_or_qfit",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        _progress(
            f"[{sample_id}] context/Q_fit ready: context_tokens={seq_len} "
            f"questions={len(questions)}"
        )
        try:
            full_compacted = _full_cache_as_compacted(full_cache)
            qa_records.extend(
                _generate_condition(
                    model=model,
                    tokenizer=tokenizer,
                    model_name=args.model_name,
                    compacted_cache=full_compacted,
                    questions=questions,
                    sample_id=sample_id,
                    dataset_index=dataset_index,
                    method_id="FullKV",
                    budget_index=None,
                    budget_ratio=None,
                    budget_tokens=seq_len,
                    original_seq_len=seq_len,
                    fit_seed=args.fit_seed,
                    max_new_tokens=args.max_new_tokens,
                )
            )
            del full_compacted
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_id,
                    "dataset_index": dataset_index,
                    "phase": "generation",
                    "method_id": "FullKV",
                    "budget_ratio": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

        for method_id in args.methods:
            for target_ratio in args.eval_budget_ratios:
                budget_index = _ratio_index(args.fit_budget_ratios, target_ratio)
                compacted_cache = None
                try:
                    compacted_cache, unit_metadata = _build_method_budget_cache(
                        full_cache=full_cache,
                        q_fit_all=q_fit_all,
                        model=model,
                        method_id=method_id,
                        target_ratio=target_ratio,
                        fit_budget_ratios=args.fit_budget_ratios,
                        sample_id=sample_id,
                        omp=omp,
                        sliding_layers=sliding_layers,
                    )
                    fit_units += len(unit_metadata)
                    budget_tokens = [
                        int(row["target_budget_tokens"]) for row in unit_metadata
                    ]
                    qa_records.extend(
                        _generate_condition(
                            model=model,
                            tokenizer=tokenizer,
                            model_name=args.model_name,
                            compacted_cache=compacted_cache,
                            questions=questions,
                            sample_id=sample_id,
                            dataset_index=dataset_index,
                            method_id=method_id,
                            budget_index=budget_index,
                            budget_ratio=float(target_ratio),
                            budget_tokens=(
                                int(round(sum(budget_tokens) / len(budget_tokens)))
                                if budget_tokens
                                else None
                            ),
                            original_seq_len=seq_len,
                            fit_seed=args.fit_seed,
                            max_new_tokens=args.max_new_tokens,
                        )
                    )
                    del unit_metadata
                except Exception as exc:
                    failures.append(
                        {
                            "sample_id": sample_id,
                            "dataset_index": dataset_index,
                            "phase": "fit_or_generation",
                            "method_id": method_id,
                            "budget_index": budget_index,
                            "budget_ratio": float(target_ratio),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                finally:
                    if compacted_cache is not None:
                        del compacted_cache

        del q_fit_all, full_cache

    qa_summary = _build_qa_summary(qa_records)
    paired_transitions = _build_paired_transitions(qa_records)
    elasticity_summary = _build_elasticity_summary(
        qa_records, args.eval_budget_ratios
    )

    _write_jsonl(output_dir / "qa_records.jsonl", qa_records)
    _write_csv(output_dir / "qa_records.csv", _qa_csv_rows(qa_records))
    _write_jsonl(output_dir / "qa_summary.jsonl", qa_summary)
    _write_csv(output_dir / "qa_summary.csv", qa_summary)
    _write_jsonl(output_dir / "paired_transitions.jsonl", paired_transitions)
    _write_csv(output_dir / "paired_transitions.csv", paired_transitions)
    _write_jsonl(output_dir / "elasticity_summary.jsonl", elasticity_summary)
    _write_csv(output_dir / "elasticity_summary.csv", elasticity_summary)
    _write_jsonl(output_dir / "failures.jsonl", failures)

    run_config = {
        "experiment": "multi_budget_downstream",
        "arguments": vars(args),
        "automatic_baseline": "FullKV",
        "thinking_enabled": True,
        "do_sample": False,
        "batch_size": 1,
        "selected_layers": "all_global_layers",
        "selected_kv_heads": "all",
        "num_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_kv_heads": num_kv_heads,
        "sliding_layers": sorted(sliding_layers),
        "sliding_window": sliding_window,
        "runtime_cache_policy": "one_complete_method_budget_cache_at_a_time",
        "tensor_artifacts_saved": False,
        "qa_record_count": len(qa_records),
        "fit_layer_head_count": fit_units,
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
    _progress(
        f"Completed downstream run: qa_records={len(qa_records)} "
        f"failures={len(failures)} outputs={output_dir}"
    )
    return 0 if qa_records else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
