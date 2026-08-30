#!/usr/bin/env python
"""Run the equal-size Prefill-vs-Repeat AM query-source experiment."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.analysis.query_source_control import (
    EXPERIMENT_VERSION,
    IndependentFitConfig,
    attach_source_gaps,
    build_paired_summary,
    evaluate_frozen_cache,
    fit_independent_budget,
    teacher_output,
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


DEFAULT_SPLIT_SEED = 20260830
EXPECTED_QUALITY_IDS = {
    0: "52845",
    1: "30029",
    2: "62139",
}


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit AM-OMP independently with equal-size Prefill and Repeat queries, "
            "then evaluate frozen caches on Prefill, Repeat, and QuALITY QuestionQ."
        )
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--article-indices", type=_comma_ints, default=(0, 1, 2))
    parser.add_argument("--layers", type=_comma_ints, default=(12, 23, 35))
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--fit-seeds", type=_comma_ints, default=(0, 1))
    parser.add_argument(
        "--fit-query-counts", type=_comma_ints, default=(1024, 2048)
    )
    parser.add_argument("--budgets", type=_comma_ints, default=(64, 128, 256, 512))
    parser.add_argument("--master-query-count", type=int, default=4608)
    parser.add_argument("--test-query-count", type=int, default=512)
    parser.add_argument("--fit-candidate-count", type=int, default=4096)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--output-dir", default="outputs/query_source_control")
    parser.add_argument("--verbose-queries", action="store_true")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing CSV records and restart the experiment.",
    )
    return parser


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        raise TypeError("Tensor persistence is forbidden for this experiment")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _canonical_hash(payload: Mapping) -> str:
    encoded = json.dumps(
        _json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_seed(base: int, *parts: object) -> int:
    text = ":".join([str(base), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % (
        2**31
    )


def _scalar_stats(value, prefix: str = "") -> Dict[str, object]:
    """Flatten diagnostics to scalar-only fields; never serialize tensor contents."""
    result: Dict[str, object] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            result.update(_scalar_stats(item, child))
    elif isinstance(value, torch.Tensor):
        result[f"{prefix}.numel"] = int(value.numel())
        result[f"{prefix}.shape"] = "x".join(str(dim) for dim in value.shape)
    elif isinstance(value, (list, tuple)):
        result[f"{prefix}.count"] = len(value)
    elif isinstance(value, (bool, int, float)) or value is None:
        result[prefix] = value
    elif isinstance(value, str):
        result[f"{prefix}.length"] = len(value)
    return result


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


def _write_json(path: Path, value: Mapping) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def _read_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            parsed = {}
            for field, value in row.items():
                if value == "":
                    parsed[field] = None
                    continue
                if value in ("True", "False"):
                    parsed[field] = value == "True"
                    continue
                if value[0] in "[{":
                    try:
                        parsed[field] = json.loads(value)
                        continue
                    except json.JSONDecodeError:
                        pass
                try:
                    parsed[field] = int(value)
                    continue
                except ValueError:
                    pass
                try:
                    parsed[field] = float(value)
                    continue
                except ValueError:
                    parsed[field] = value
            rows.append(parsed)
        return rows


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    fields: List[str] = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                flattened = {}
                for field in fields:
                    value = _json_safe(row.get(field))
                    if isinstance(value, (dict, list)):
                        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                    flattened[field] = value
                writer.writerow(flattened)
    temporary.replace(path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _implementation_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        PROJECT_ROOT / "compaction" / "analysis" / "query_source_control.py",
        Path(__file__).resolve(),
    ):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _select_heads(selector: str, num_kv_heads: int) -> List[int]:
    if selector == "all":
        return list(range(num_kv_heads))
    heads = list(_comma_ints(selector))
    invalid = [head for head in heads if head < 0 or head >= num_kv_heads]
    if invalid:
        raise ValueError(f"invalid KV heads {invalid}; expected [0, {num_kv_heads})")
    return heads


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


def _article_head_bias(
    bias: Optional[torch.Tensor],
    *,
    head: int,
    num_kv_heads: int,
    article_indices: range,
) -> Optional[torch.Tensor]:
    if bias is None:
        return None
    if bias.ndim >= 3 and bias.shape[0] == 1:
        bias = bias[0]
    if bias.ndim >= 2 and bias.shape[0] == num_kv_heads:
        bias = bias[head]
    positions = torch.tensor(
        list(article_indices), device=bias.device, dtype=torch.long
    )
    return bias.index_select(-1, positions)


def _full_cache_as_compacted(full_cache) -> Tuple:
    layers = []
    for layer_idx in range(len(full_cache)):
        keys, _, values = _layer_components(full_cache, layer_idx)
        beta = torch.zeros(keys.shape[:-1], device=keys.device, dtype=keys.dtype)
        layers.append((keys, beta, values))
    return tuple(layers)


def _attention_to_kv_queries(
    queries: torch.Tensor,
    *,
    num_kv_heads: int,
) -> torch.Tensor:
    if queries.ndim != 4:
        raise ValueError("attention queries must have shape [layers, heads, queries, dim]")
    num_layers, num_attention_heads, num_queries, head_dim = queries.shape
    if num_attention_heads % num_kv_heads:
        raise ValueError("attention-head count must be divisible by KV-head count")
    heads_per_kv = num_attention_heads // num_kv_heads
    return queries.reshape(
        num_layers, num_kv_heads, heads_per_kv, num_queries, head_dim
    ).reshape(num_layers, num_kv_heads, heads_per_kv * num_queries, head_dim)


def _source_query_pool(
    *,
    source: str,
    article_index: int,
    article_id: str,
    article_text: str,
    selected_layers: Sequence[int],
    model,
    tokenizer,
    full_cache,
    article_indices: range,
    formatted_context: str,
    master_query_count: int,
    split_seed: int,
    run_config_hash: str,
    device: str,
    verbose: bool,
) -> Tuple[torch.Tensor, Dict]:
    query_config_name = "context-prefill" if source == "prefill" else "repeat"
    pool_spec = {
        "version": EXPERIMENT_VERSION,
        "kind": "source_master_pool",
        "source": source,
        "article_index": article_index,
        "article_id": article_id,
        "article_sha256": hashlib.sha256(article_text.encode("utf-8")).hexdigest(),
        "model_name": str(getattr(model.config, "_name_or_path", "unknown")),
        "layers": list(selected_layers),
        "master_query_count": master_query_count,
        "query_config": query_config_name,
        "split_seed": split_seed,
        "run_config_hash": run_config_hash,
    }
    pool_spec_hash = _canonical_hash(pool_spec)
    generation_seed = _stable_seed(split_seed, article_id, source, "master")

    query_config = copy.deepcopy(load_query_config(query_config_name))
    query_config.max_query_vectors_per_kv_head = master_query_count
    query_config.verbose = bool(verbose)
    generator = QueryGenerator(
        model=model,
        tokenizer=tokenizer,
        config=query_config,
        device=device,
        dtype=next(model.parameters()).dtype,
        vllm_model=None,
    )
    with _fork_seed(generation_seed, device):
        queries, stats, _ = generator.generate_queries(
            formatted_context=formatted_context,
            past_key_values=full_cache,
            indices=article_indices,
        )
    actual = int(queries.shape[2])
    if actual != master_query_count:
        raise RuntimeError(
            f"{source} generated {actual} queries/KV head; expected {master_query_count}"
        )
    selected = queries[list(selected_layers)].detach().cpu().contiguous()
    return selected, {
        "source": source,
        "pool_spec_hash": pool_spec_hash,
        "tensor_persisted": False,
        "actual_queries_per_kv_head": actual,
        "generation_seed": generation_seed,
        **{f"query_stat.{key}": value for key, value in _scalar_stats(stats).items()},
    }


def _capture_question_queries(
    *,
    model,
    tokenizer,
    full_cache,
    seq_len: int,
    question: Mapping,
    model_name: str,
    device: str,
) -> Tuple[torch.Tensor, List[int]]:
    prompt = format_question(
        tokenizer,
        str(question["question"]),
        options=question.get("options"),
        model_name=model_name,
        enable_thinking=False,
    )
    token_ids = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0].tolist()
    if not token_ids:
        raise ValueError("formatted QuestionQ prompt produced no tokens")
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    queries, total_seen = extract_query_vectors_from_generation(
        model=model,
        compacted_cache=_full_cache_as_compacted(full_cache),
        generated_token_ids=token_ids,
        eval_queries_per_kv_head=len(token_ids)
        * (num_attention_heads // num_kv_heads),
        device=device,
        original_seq_len=seq_len,
    )
    if total_seen != len(token_ids) or queries.shape[2] != len(token_ids):
        raise RuntimeError(
            f"QuestionQ token mismatch: input={len(token_ids)}, "
            f"captured={queries.shape[2]}, seen={total_seen}"
        )
    return queries, token_ids


def _question_query_pool(
    *,
    article_index: int,
    article_id: str,
    article_text: str,
    questions: Sequence[Mapping],
    selected_layers: Sequence[int],
    model,
    tokenizer,
    full_cache,
    seq_len: int,
    test_query_count: int,
    split_seed: int,
    run_config_hash: str,
    device: str,
) -> Tuple[torch.Tensor, Dict]:
    question_signature = [
        {
            "id": question.get("question_unique_id", index),
            "question": question.get("question"),
            "options": question.get("options"),
        }
        for index, question in enumerate(questions)
    ]
    pool_spec = {
        "version": EXPERIMENT_VERSION,
        "kind": "questionq_test_pool",
        "article_index": article_index,
        "article_id": article_id,
        "article_sha256": hashlib.sha256(article_text.encode("utf-8")).hexdigest(),
        "model_name": str(getattr(model.config, "_name_or_path", "unknown")),
        "layers": list(selected_layers),
        "test_query_count": test_query_count,
        "split_seed": split_seed,
        "questions_sha256": _canonical_hash({"questions": question_signature}),
        "generated_answer_tokens_used": False,
        "run_config_hash": run_config_hash,
    }
    pool_spec_hash = _canonical_hash(pool_spec)
    questionq_seed = _stable_seed(split_seed, article_id, "questionq")

    if not questions:
        raise ValueError("article has no QuALITY questions")
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    heads_per_kv = num_attention_heads // num_kv_heads
    captures = []
    question_ids = []
    token_counts = []
    for question_index, question in enumerate(questions):
        captured, token_ids = _capture_question_queries(
            model=model,
            tokenizer=tokenizer,
            full_cache=full_cache,
            seq_len=seq_len,
            question=question,
            model_name=str(getattr(model.config, "_name_or_path", "Qwen/Qwen3-4B")),
            device=device,
        )
        captures.append(captured[list(selected_layers)])
        question_ids.append(
            str(question.get("question_unique_id", f"{article_id}_q{question_index}"))
        )
        token_counts.append(len(token_ids))
        if sum(token_counts) * heads_per_kv >= test_query_count:
            break
    attention_queries = torch.cat(captures, dim=2)
    kv_queries = _attention_to_kv_queries(
        attention_queries, num_kv_heads=num_kv_heads
    )
    if kv_queries.shape[2] < test_query_count:
        raise RuntimeError(
            f"QuestionQ produced {kv_queries.shape[2]} queries/KV head; "
            f"expected at least {test_query_count}"
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(questionq_seed)
    permutation = torch.randperm(kv_queries.shape[2], generator=generator)
    selected = kv_queries[:, :, permutation[:test_query_count], :].detach().cpu().contiguous()
    return selected, {
        "source": "questionq",
        "pool_spec_hash": pool_spec_hash,
        "tensor_persisted": False,
        "actual_queries_per_kv_head": int(selected.shape[2]),
        "num_questions_used": len(question_ids),
        "question_ids_sha256": _canonical_hash({"question_ids": question_ids}),
        "total_question_prompt_tokens": sum(token_counts),
        "min_question_prompt_tokens": min(token_counts),
        "max_question_prompt_tokens": max(token_counts),
        "subsample_seed": questionq_seed,
    }


def _split_indices(
    *,
    article_id: str,
    master_count: int,
    test_count: int,
    fit_candidate_count: int,
    fit_seeds: Sequence[int],
    max_fit_count: int,
    split_seed: int,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict]:
    if test_count + fit_candidate_count > master_count:
        raise ValueError("test_count + fit_candidate_count exceeds master_count")
    if max_fit_count > fit_candidate_count:
        raise ValueError("largest fit query count exceeds fit_candidate_count")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed(split_seed, article_id, "source_split"))
    permutation = torch.randperm(master_count, generator=generator)
    test_indices = permutation[:test_count]
    candidates = permutation[test_count : test_count + fit_candidate_count]
    fits = {}
    fit_hashes = {}
    for fit_seed in fit_seeds:
        fit_generator = torch.Generator(device="cpu")
        fit_generator.manual_seed(
            _stable_seed(split_seed, article_id, "fit", fit_seed)
        )
        fit_permutation = torch.randperm(fit_candidate_count, generator=fit_generator)
        fits[int(fit_seed)] = candidates[fit_permutation[:max_fit_count]]
        fit_hashes[str(fit_seed)] = hashlib.sha256(
            fits[int(fit_seed)].numpy().tobytes()
        ).hexdigest()
    metadata = {
        "master_query_count": master_count,
        "test_query_count": test_count,
        "fit_candidate_count": fit_candidate_count,
        "max_fit_query_count": max_fit_count,
        "test_indices_sha256": hashlib.sha256(test_indices.numpy().tobytes()).hexdigest(),
        "fit_indices_sha256": fit_hashes,
        "nested_fit_counts": True,
        "fit_test_disjoint": True,
    }
    return test_indices, fits, metadata


FIT_KEY_FIELDS = (
    "article_index",
    "article_id",
    "layer_id",
    "kv_head_id",
    "fit_seed",
    "fit_source",
    "query_count",
    "budget",
)


def _fit_key(row: Mapping) -> Tuple:
    return tuple(row[field] for field in FIT_KEY_FIELDS)


def _completed_keys(fit_records: Sequence[Mapping], eval_records: Sequence[Mapping]) -> set:
    fit_keys = {_fit_key(row) for row in fit_records if row.get("status") == "success"}
    eval_counts: Dict[Tuple, set] = {}
    for row in eval_records:
        if row.get("status") == "success":
            eval_counts.setdefault(_fit_key(row), set()).add(row["test_source"])
    return {
        key
        for key in fit_keys
        if eval_counts.get(key)
        == {"prefill_test", "repeat_test", "questionq_test"}
    }


def _flush_outputs(
    *,
    output_dir: Path,
    fit_records: Sequence[Mapping],
    eval_records: Sequence[Mapping],
    failures: Sequence[Mapping],
    manifest: Dict,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> Tuple[List[Dict], Dict]:
    enriched_eval, pair_rows = attach_source_gaps(eval_records)
    summary_rows, gate = build_paired_summary(
        pair_rows,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    _write_csv(output_dir / "fit_records.csv", fit_records)
    _write_csv(output_dir / "eval_records.csv", enriched_eval)
    _write_csv(output_dir / "failures.csv", failures)
    _write_csv(output_dir / "query_stats.csv", manifest.get("query_pools", []))
    _write_csv(output_dir / "paired_summary.csv", summary_rows)
    manifest.update(
        {
            "actual_fit_records": len(fit_records),
            "actual_eval_records": len(enriched_eval),
            "failures": len(failures),
            "screening_gate": gate,
        }
    )
    _write_json(output_dir / "run_manifest.json", manifest)
    return enriched_eval, gate


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    article_indices_requested = list(dict.fromkeys(args.article_indices))
    selected_layers = list(dict.fromkeys(args.layers))
    fit_seeds = list(dict.fromkeys(args.fit_seeds))
    fit_query_counts = sorted(set(args.fit_query_counts))
    budgets = sorted(set(args.budgets))
    if any(value < 0 for value in article_indices_requested):
        raise ValueError("article indices must be non-negative")
    if any(value < 0 for value in selected_layers):
        raise ValueError("layers must be non-negative")
    if any(value <= 0 for value in fit_query_counts + budgets):
        raise ValueError("fit query counts and budgets must be positive")
    if args.master_query_count <= 0 or args.test_query_count <= 0:
        raise ValueError("master/test query counts must be positive")
    if args.fit_candidate_count <= 0:
        raise ValueError("fit_candidate_count must be positive")
    if args.test_query_count + args.fit_candidate_count > args.master_query_count:
        raise ValueError("test_query_count + fit_candidate_count exceeds master pool")
    if max(fit_query_counts) > args.fit_candidate_count:
        raise ValueError("largest fit query count exceeds fit candidate pool")
    if max(budgets) > min(fit_query_counts):
        raise ValueError("largest budget must not exceed the smallest fit query count")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset)
    invalid_articles = [index for index in article_indices_requested if index >= len(dataset)]
    if invalid_articles:
        raise ValueError(f"article indices outside dataset: {invalid_articles}")

    config_payload = {
        "experiment": "prefill_repeat_equal_size_full_fit",
        "experiment_version": EXPERIMENT_VERSION,
        "git_commit": _git_commit(),
        "implementation_hash": _implementation_hash(),
        "model_name": args.model_name,
        "dataset": args.dataset,
        "article_indices": article_indices_requested,
        "layers": selected_layers,
        "kv_heads": args.kv_heads,
        "fit_seeds": fit_seeds,
        "fit_query_counts": fit_query_counts,
        "budgets": budgets,
        "master_query_count": args.master_query_count,
        "test_query_count": args.test_query_count,
        "fit_candidate_count": args.fit_candidate_count,
        "split_seed": args.split_seed,
        "bootstrap_samples": args.bootstrap_samples,
        "system_prompt": args.system_prompt,
        "max_model_len": args.max_model_len,
        "dtype": args.dtype,
        "device": device,
        "algorithm": {
            "k_choice": 1,
            "nnls_interval": 1,
            "nnls_iters": 0,
            "nnls_lower_bound": 1e-12,
            "nnls_upper_bound": math.exp(7),
            "drop_key_beta_cutoff": -7,
            "c2_method": "lsq",
            "c2_solver": "lstsq",
            "c2_ridge_lambda": 0,
            "progressive_schedule": None,
            "on_policy": False,
            "nnls_solver_semantics": "torch_lstsq_then_clamp_not_strict_nnls",
        },
        "loss": "fp32_relative_frobenius_squared",
        "epsilon": 1e-12,
        "tensor_persistence": False,
        "record_format": "csv",
    }
    config_hash = _canonical_hash(config_payload)
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists() and not args.no_resume:
        with manifest_path.open("r", encoding="utf-8") as handle:
            previous_manifest = json.load(handle)
        if previous_manifest.get("config_hash") != config_hash:
            raise RuntimeError(
                "existing run_manifest.json has a different config_hash; "
                "choose another output directory or pass --no-resume"
            )

    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        device=device,
        dtype=_dtype(args.dtype),
        max_model_len=args.max_model_len,
    )
    sliding_layers, _ = get_sliding_layer_info(model)
    invalid_layers = [
        layer
        for layer in selected_layers
        if layer >= int(model.config.num_hidden_layers) or layer in sliding_layers
    ]
    if invalid_layers:
        raise ValueError(f"requested invalid or sliding layers: {invalid_layers}")
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(
        getattr(model.config, "num_key_value_heads", num_attention_heads)
    )
    selected_heads = _select_heads(args.kv_heads, num_kv_heads)

    expected_fit_records = (
        len(article_indices_requested)
        * len(selected_layers)
        * len(selected_heads)
        * len(fit_seeds)
        * 2
        * len(fit_query_counts)
        * len(budgets)
    )
    expected_eval_records = expected_fit_records * 3
    manifest = {
        "config_hash": config_hash,
        "config": config_payload,
        "status": "running",
        "expected_fit_records": expected_fit_records,
        "expected_eval_records": expected_eval_records,
        "query_pools": [],
        "split_metadata": [],
    }
    _write_json(manifest_path, manifest)

    if args.no_resume:
        fit_records: List[Dict] = []
        eval_records: List[Dict] = []
    else:
        fit_records = _read_csv(output_dir / "fit_records.csv")
        eval_records = _read_csv(output_dir / "eval_records.csv")
    failures: List[Dict] = []
    completed = _completed_keys(fit_records, eval_records)

    for article_index in article_indices_requested:
        article = dataset[article_index]
        article_id = str(article.get("article_id", f"quality_{article_index}"))
        expected_id = EXPECTED_QUALITY_IDS.get(article_index)
        if expected_id is not None and article_id.removeprefix("quality_") != expected_id:
            raise RuntimeError(
                f"QuALITY article index {article_index} resolved to {article_id}, "
                f"expected quality_{expected_id}"
            )
        article_text = str(article["article"])
        try:
            seq_len, full_cache, article_range, formatted_context, original_length = (
                extract_full_kv_cache(
                    model=model,
                    tokenizer=tokenizer,
                    article_text=article_text,
                    device=device,
                    system_prompt=args.system_prompt,
                    model_name=args.model_name,
                )
            )
            prefill_pool, prefill_stats = _source_query_pool(
                source="prefill",
                article_index=article_index,
                article_id=article_id,
                article_text=article_text,
                selected_layers=selected_layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                article_indices=article_range,
                formatted_context=formatted_context,
                master_query_count=args.master_query_count,
                split_seed=args.split_seed,
                run_config_hash=config_hash,
                device=device,
                verbose=args.verbose_queries,
            )
            repeat_pool, repeat_stats = _source_query_pool(
                source="repeat",
                article_index=article_index,
                article_id=article_id,
                article_text=article_text,
                selected_layers=selected_layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                article_indices=article_range,
                formatted_context=formatted_context,
                master_query_count=args.master_query_count,
                split_seed=args.split_seed,
                run_config_hash=config_hash,
                device=device,
                verbose=args.verbose_queries,
            )
            question_pool, question_stats = _question_query_pool(
                article_index=article_index,
                article_id=article_id,
                article_text=article_text,
                questions=article.get("questions", []),
                selected_layers=selected_layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                seq_len=seq_len,
                test_query_count=args.test_query_count,
                split_seed=args.split_seed,
                run_config_hash=config_hash,
                device=device,
            )
            test_indices, fit_indices, split_metadata = _split_indices(
                article_id=article_id,
                master_count=args.master_query_count,
                test_count=args.test_query_count,
                fit_candidate_count=args.fit_candidate_count,
                fit_seeds=fit_seeds,
                max_fit_count=max(fit_query_counts),
                split_seed=args.split_seed,
            )
            manifest["query_pools"] = [
                row
                for row in manifest["query_pools"]
                if int(row.get("article_index", -1)) != article_index
            ]
            manifest["query_pools"].extend(
                [
                    {"article_index": article_index, **prefill_stats},
                    {"article_index": article_index, **repeat_stats},
                    {"article_index": article_index, **question_stats},
                ]
            )
            manifest["split_metadata"] = [
                row
                for row in manifest["split_metadata"]
                if int(row.get("article_index", -1)) != article_index
            ]
            manifest["split_metadata"].append(
                {"article_index": article_index, "article_id": article_id, **split_metadata}
            )
        except Exception as exc:
            failures.append(
                {
                    "article_index": article_index,
                    "article_id": article_id,
                    "phase": "article_query_preparation",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            _flush_outputs(
                output_dir=output_dir,
                fit_records=fit_records,
                eval_records=eval_records,
                failures=failures,
                manifest=manifest,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.split_seed,
            )
            continue

        source_pools = {"prefill": prefill_pool, "repeat": repeat_pool}
        test_pools = {
            "prefill_test": prefill_pool[:, :, test_indices, :],
            "repeat_test": repeat_pool[:, :, test_indices, :],
            "questionq_test": question_pool,
        }

        for layer_position, layer_id in enumerate(selected_layers):
            keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
            for kv_head_id in selected_heads:
                full_k_all = _head_tensor(keys_layer, kv_head_id, "full_k")
                full_v_all = _head_tensor(values_layer, kv_head_id, "full_v")
                positions = torch.tensor(
                    list(article_range), device=full_k_all.device, dtype=torch.long
                )
                full_k = full_k_all.index_select(0, positions)
                full_v = full_v_all.index_select(0, positions)
                attention_bias = _article_head_bias(
                    bias_layer,
                    head=kv_head_id,
                    num_kv_heads=num_kv_heads,
                    article_indices=article_range,
                )
                qtests = {
                    name: pool[layer_position, kv_head_id]
                    .to(device=device, dtype=full_k.dtype)
                    .contiguous()
                    for name, pool in test_pools.items()
                }
                test_targets = {
                    name: teacher_output(qtest, full_k, full_v, attention_bias)
                    for name, qtest in qtests.items()
                }

                for fit_seed in fit_seeds:
                    for query_count in fit_query_counts:
                        selected_fit_indices = fit_indices[fit_seed][:query_count]
                        for fit_source, source_pool in source_pools.items():
                            q_fit = source_pool[
                                layer_position, kv_head_id, selected_fit_indices
                            ].to(device=device, dtype=full_k.dtype).contiguous()
                            for budget in budgets:
                                metadata = {
                                    "article_index": article_index,
                                    "article_id": article_id,
                                    "article_title": str(article.get("title", "")),
                                    "layer_id": layer_id,
                                    "kv_head_id": kv_head_id,
                                    "fit_seed": fit_seed,
                                    "fit_source": fit_source,
                                    "query_count": query_count,
                                    "budget": budget,
                                    "article_key_count": int(full_k.shape[0]),
                                    "original_context_tokens": int(original_length),
                                }
                                unit_key = _fit_key(metadata)
                                if unit_key in completed:
                                    continue
                                try:
                                    fitted = fit_independent_budget(
                                        full_k=full_k,
                                        full_v=full_v,
                                        q_fit=q_fit,
                                        config=IndependentFitConfig(budget=budget),
                                        metadata=metadata,
                                        attention_bias=attention_bias,
                                    )
                                    local_evals = []
                                    for test_source, qtest in qtests.items():
                                        local_evals.append(
                                            evaluate_frozen_cache(
                                                fitted=fitted,
                                                full_k=full_k,
                                                full_v=full_v,
                                                q_test=qtest,
                                                test_source=test_source,
                                                epsilon=1e-12,
                                                metadata=metadata,
                                                attention_bias=attention_bias,
                                                target=test_targets[test_source],
                                            )
                                        )
                                    fit_records[:] = [
                                        row for row in fit_records if _fit_key(row) != unit_key
                                    ]
                                    fit_records.append(fitted.fit_record)
                                    eval_records.extend(local_evals)
                                    completed.add(unit_key)
                                except Exception as exc:
                                    failed_record = {
                                        **metadata,
                                        "status": "failed",
                                        "selected_indices": None,
                                        "beta": None,
                                        "fit_relative_frobenius_squared": None,
                                        "design_rank": None,
                                        "design_condition_number": None,
                                        "parameter_hash": None,
                                        "error": f"{type(exc).__name__}: {exc}",
                                    }
                                    fit_records[:] = [
                                        row for row in fit_records if _fit_key(row) != unit_key
                                    ]
                                    fit_records.append(failed_record)
                                    failures.append(
                                        {
                                            **metadata,
                                            "phase": "independent_fit_or_frozen_eval",
                                            "error": f"{type(exc).__name__}: {exc}",
                                        }
                                    )

        eval_records, _ = _flush_outputs(
            output_dir=output_dir,
            fit_records=fit_records,
            eval_records=eval_records,
            failures=failures,
            manifest=manifest,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.split_seed,
        )
        del full_cache, prefill_pool, repeat_pool, question_pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eval_records, gate = _flush_outputs(
        output_dir=output_dir,
        fit_records=fit_records,
        eval_records=eval_records,
        failures=failures,
        manifest=manifest,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.split_seed,
    )
    successful_fit_keys = {
        _fit_key(row) for row in fit_records if row.get("status") == "success"
    }
    successful_eval_keys = {
        (*_fit_key(row), row["test_source"])
        for row in eval_records
        if row.get("status") == "success"
    }
    manifest["status"] = (
        "complete"
        if (
            not failures
            and len(fit_records) == expected_fit_records
            and len(successful_fit_keys) == expected_fit_records
            and len(eval_records) == expected_eval_records
            and len(successful_eval_keys) == expected_eval_records
        )
        else "incomplete"
    )
    manifest["scientific_pass"] = gate.get("verdict")
    _write_json(manifest_path, manifest)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
