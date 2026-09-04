#!/usr/bin/env python
"""Run the Q x Value-regularization robustness feasibility experiment."""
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
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.analysis.query_value_regularization import (
    DEFAULT_RELATIVE_SCALES,
    EXPERIMENT_VERSION,
    SOURCES,
    build_interaction_summary,
    build_outlier_flags,
    build_paired_tradeoffs,
    evaluate_future,
    fit_support_beta,
    fit_value_grid,
    metadata_hash,
    teacher_output64,
    tensor_hash,
)
TABLES = (
    "solver_records",
    "spectrum",
    "paired_tradeoffs",
    "interaction_summary",
    "outlier_flags",
    "failures",
    "query_stats",
)
EXPECTED_QUALITY_IDS = {0: "52845", 1: "30029", 2: "62139"}


def load_dataset(*args, **kwargs):
    from evaluation.datasets import load_dataset as implementation

    return implementation(*args, **kwargs)


def load_model_and_tokenizer(*args, **kwargs):
    from evaluation.utils import load_model_and_tokenizer as implementation

    return implementation(*args, **kwargs)


def extract_full_kv_cache(*args, **kwargs):
    from evaluation.utils import extract_full_kv_cache as implementation

    return implementation(*args, **kwargs)


def extract_query_vectors_from_generation(*args, **kwargs):
    from evaluation.utils import extract_query_vectors_from_generation as implementation

    return implementation(*args, **kwargs)


def format_question(*args, **kwargs):
    from evaluation.utils import format_question as implementation

    return implementation(*args, **kwargs)


def get_sliding_layer_info(*args, **kwargs):
    from models.generate import get_sliding_layer_info as implementation

    return implementation(*args, **kwargs)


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


def _canonical_hash(value):
    payload = json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_seed(base, *parts):
    text = ":".join([str(base), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") % (
        2**31
    )


def _scalar_stats(value, prefix=""):
    result = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            result.update(_scalar_stats(item, child))
    elif isinstance(value, torch.Tensor):
        result[f"{prefix}.numel"] = int(value.numel())
        result[f"{prefix}.shape"] = "x".join(map(str, value.shape))
    elif isinstance(value, (list, tuple)):
        result[f"{prefix}.count"] = len(value)
    elif isinstance(value, (bool, int, float)) or value is None:
        result[prefix] = value
    elif isinstance(value, str):
        result[f"{prefix}.length"] = len(value)
    return result


@contextmanager
def _fork_seed(seed, device):
    devices = []
    if str(device).startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        devices = [torch.cuda.current_device() if index is None else index]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        yield


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def _write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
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


def _select_heads(selector, count):
    if selector == "all":
        return list(range(count))
    heads = list(_comma_ints(selector))
    if any(head < 0 or head >= count for head in heads):
        raise ValueError(f"invalid KV heads {heads}; expected [0,{count})")
    return heads


def _layer_components(cache, layer):
    value = cache[layer]
    if len(value) == 2:
        return value[0], None, value[1]
    if len(value) == 3:
        return value
    raise ValueError(f"unexpected cache tuple length at layer {layer}")


def _head_tensor(value, head, name):
    if value.ndim == 4 and value.shape[0] == 1:
        return value[0, head]
    if value.ndim == 3:
        return value[head]
    raise ValueError(f"unexpected {name} shape {tuple(value.shape)}")


def _article_head_bias(bias, *, head, num_kv_heads, article_indices):
    if bias is None:
        return None
    if bias.ndim >= 3 and bias.shape[0] == 1:
        bias = bias[0]
    if bias.ndim >= 2 and bias.shape[0] == num_kv_heads:
        bias = bias[head]
    positions = torch.tensor(list(article_indices), device=bias.device, dtype=torch.long)
    return bias.index_select(-1, positions)


def _full_cache_as_compacted(full_cache):
    result = []
    for layer in range(len(full_cache)):
        keys, _, values = _layer_components(full_cache, layer)
        beta = torch.zeros(keys.shape[:-1], device=keys.device, dtype=keys.dtype)
        result.append((keys, beta, values))
    return tuple(result)


def _attention_to_kv_queries(queries, *, num_kv_heads):
    if queries.ndim != 4:
        raise ValueError("attention queries must have shape [layers,heads,queries,dim]")
    layers, attention_heads, count, width = queries.shape
    if attention_heads % num_kv_heads:
        raise ValueError("attention heads must be divisible by KV heads")
    group = attention_heads // num_kv_heads
    return queries.reshape(layers, num_kv_heads, group, count, width).reshape(
        layers, num_kv_heads, group * count, width
    )


def _source_query_pool(
    *, source, article_index, article_id, article_text, selected_layers, model,
    tokenizer, full_cache, article_indices, formatted_context, master_query_count,
    split_seed, run_config_hash, device, verbose,
):
    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config

    query_config_name = "context-prefill" if source == "prefill" else "repeat"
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
        raise RuntimeError(f"{source} generated {actual} queries/KV head; expected {master_query_count}")
    selected = queries[list(selected_layers)].detach().cpu().contiguous()
    return selected, {
        "source": source,
        "pool_spec_hash": _canonical_hash(
            {
                "experiment_version": EXPERIMENT_VERSION,
                "source": source,
                "article_index": article_index,
                "article_id": article_id,
                "article_sha256": hashlib.sha256(article_text.encode("utf-8")).hexdigest(),
                "layers": list(selected_layers),
                "master_query_count": master_query_count,
                "query_config": query_config_name,
                "split_seed": split_seed,
                "run_config_hash": run_config_hash,
            }
        ),
        "actual_queries_per_kv_head": actual,
        "generation_seed": generation_seed,
        "tensor_persisted": False,
        **{f"query_stat.{key}": item for key, item in _scalar_stats(stats).items()},
    }


def _comma_ints(value: str):
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected unique comma-separated integers")
    return values


def _comma_floats(value: str):
    try:
        values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated floats") from exc
    if (
        not values
        or len(set(values)) != len(values)
        or any(not math.isfinite(item) or item <= 0 or item >= 1 for item in values)
    ):
        raise argparse.ArgumentTypeError("relative scales must be unique values in (0,1)")
    return tuple(sorted(values))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name", default="/share/home/22551317/Models/Qwen3-4B"
    )
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--article-indices", type=_comma_ints, default=(0, 1, 2))
    parser.add_argument("--layers", type=_comma_ints, default=(12, 23))
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--fit-query-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--relative-scales", type=_comma_floats, default=DEFAULT_RELATIVE_SCALES
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--teacher-chunk-size", type=int, default=256)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--verbose-queries", action="store_true")
    parser.add_argument(
        "--output-dir", default="outputs/query_value_regularization_qwen3_4b"
    )
    return parser


def _git_value(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _implementation_hash():
    digest = hashlib.sha256()
    for relative in (
        "compaction/analysis/query_value_regularization.py",
        "compaction/analysis/value_lsq_solvers.py",
        "scripts/run_query_value_regularization.py",
        "scripts/run_query_source_control.py",
        "compaction/algorithms/omp.py",
    ):
        path = PROJECT_ROOT / relative
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_outputs(output_dir, tables, manifest):
    for name in TABLES:
        _write_csv(output_dir / f"{name}.csv", tables[name])
    _write_json(output_dir / "run_manifest.json", manifest)


@torch.no_grad()
def _all_question_query_pool(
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
    query_count: int,
    seed: int,
    run_config_hash: str,
    device: str,
):
    """Capture every real question/options prompt, then sample without replacement."""
    if not questions:
        raise ValueError("article has no QuALITY questions")
    attention_captures = []
    question_ids = []
    token_counts = []
    prompt_hashes = []
    model_name = str(getattr(model.config, "_name_or_path", "Qwen3-4B"))
    for question_index, question in enumerate(questions):
        prompt = format_question(
            tokenizer,
            str(question["question"]),
            options=question.get("options"),
            model_name=model_name,
            enable_thinking=False,
            add_generation_prompt=False,
        )
        token_ids = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].tolist()
        if not token_ids:
            raise ValueError(f"empty QuestionQ prompt at question {question_index}")
        queries, total_seen = extract_query_vectors_from_generation(
            model=model,
            compacted_cache=_full_cache_as_compacted(full_cache),
            generated_token_ids=token_ids,
            eval_queries_per_kv_head=len(token_ids)
            * (int(model.config.num_attention_heads) // int(model.config.num_key_value_heads)),
            device=device,
            original_seq_len=seq_len,
        )
        if total_seen != len(token_ids) or queries.shape[2] != len(token_ids):
            raise RuntimeError("QuestionQ capture did not cover every prompt token")
        attention_captures.append(queries[list(selected_layers)])
        question_ids.append(
            str(question.get("question_unique_id", f"{article_id}_q{question_index}"))
        )
        token_counts.append(len(token_ids))
        prompt_hashes.append(metadata_hash(token_ids))
    attention_queries = torch.cat(attention_captures, dim=2)
    kv_queries = _attention_to_kv_queries(
        attention_queries, num_kv_heads=int(model.config.num_key_value_heads)
    )
    available = int(kv_queries.shape[2])
    if available < query_count:
        raise RuntimeError(
            f"QuestionQ produced {available} queries/KV head; required {query_count}; no padding"
        )
    sampling_seed = _stable_seed(seed, article_id, "regularization_questionq")
    permutation = torch.randperm(
        available, generator=torch.Generator(device="cpu").manual_seed(sampling_seed)
    )
    selected = kv_queries[:, :, permutation[:query_count], :].detach().cpu().contiguous()
    stats = {
        "article_index": article_index,
        "article_id": article_id,
        "source": "questionq",
        "pool_spec_hash": _canonical_hash(
            {
                "experiment_version": EXPERIMENT_VERSION,
                "article_index": article_index,
                "article_id": article_id,
                "article_sha256": hashlib.sha256(article_text.encode("utf-8")).hexdigest(),
                "layers": list(selected_layers),
                "query_count": query_count,
                "seed": seed,
                "run_config_hash": run_config_hash,
                "all_questions_used": True,
                "answer_tokens_used": False,
                "assistant_generation_prefix_used": False,
            }
        ),
        "actual_queries_per_kv_head": int(selected.shape[2]),
        "available_queries_per_kv_head": available,
        "num_questions_used": len(question_ids),
        "question_ids_hash": metadata_hash(question_ids),
        "prompt_hashes_hash": metadata_hash(prompt_hashes),
        "total_question_prompt_tokens": sum(token_counts),
        "sampling_seed": sampling_seed,
        "sampling_without_replacement": True,
        "all_questions_used": True,
        "answer_tokens_used": False,
        "assistant_generation_prefix_used": False,
        "tensor_persisted": False,
        "pool_tensor_hash": tensor_hash(selected),
    }
    return selected, stats


def _refresh_summaries(tables, manifest):
    pairs = build_paired_tradeoffs(tables["solver_records"])
    summary, verdict = build_interaction_summary(
        pairs,
        tables["solver_records"],
        tables["failures"],
        expected_records=manifest["expected_solver_records"],
        expected_pairs=manifest["expected_paired_tradeoffs"],
        expected_heads=manifest["expected_heads_per_cell"],
        expected_cells=manifest["expected_cells_per_source"],
        expected_regularization_configs=manifest["expected_regularization_configs"],
    )
    tables["paired_tradeoffs"] = pairs
    tables["interaction_summary"] = summary
    tables["outlier_flags"] = build_outlier_flags(tables["solver_records"])
    successful = sum(row.get("status") == "success" for row in tables["solver_records"])
    manifest.update(
        actual_solver_records=len(tables["solver_records"]),
        successful_solver_records=successful,
        actual_paired_tradeoffs=len(pairs),
        spectrum_rows=len(tables["spectrum"]),
        outlier_flag_count=len(tables["outlier_flags"]),
        failure_count=len(tables["failures"]),
        scientific_verdict=verdict,
    )
    return verdict


def execute(args, tables, manifest, output_dir):
    device = args.device
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda"):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("the formal run requires CUDA with BF16 support")
        torch.cuda.manual_seed_all(args.seed)
    dataset = load_dataset(args.dataset)
    if any(index < 0 or index >= len(dataset) for index in args.article_indices):
        raise ValueError("article index outside QuALITY")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        device=device,
        dtype=torch.bfloat16,
        max_model_len=args.max_model_len,
    )
    if model.config.model_type != "qwen3":
        raise ValueError("the formal experiment requires a Qwen3 model")
    num_kv_heads = int(model.config.num_key_value_heads)
    if args.kv_heads == "all" and num_kv_heads != 8:
        raise ValueError(f"the formal experiment requires 8 KV heads, got {num_kv_heads}")
    selected_heads = _select_heads(args.kv_heads, num_kv_heads)
    sliding_layers, _ = get_sliding_layer_info(model)
    invalid_layers = [
        layer
        for layer in args.layers
        if layer < 0
        or layer >= int(model.config.num_hidden_layers)
        or layer in sliding_layers
    ]
    if invalid_layers:
        raise ValueError(f"invalid or sliding layers: {invalid_layers}")
    manifest.update(
        selected_heads=selected_heads,
        model_config=model.config.to_dict(),
        device_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
        capture_dtype="torch.bfloat16",
        support_beta_dtype="torch.float32",
        value_problem_dtype="torch.float64",
        value_problem_device="cpu",
        tf32=False,
    )

    for article_index in args.article_indices:
        article = dataset[article_index]
        article_id = str(article.get("article_id", f"quality_{article_index}"))
        expected_id = EXPECTED_QUALITY_IDS.get(article_index)
        if expected_id and article_id.removeprefix("quality_") != expected_id:
            raise RuntimeError(
                f"article {article_index} resolved to {article_id}, expected quality_{expected_id}"
            )
        article_text = str(article["article"])
        full_cache = None
        try:
            print(f"[capture] article={article_index} id={article_id}", flush=True)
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
                selected_layers=args.layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                article_indices=article_range,
                formatted_context=formatted_context,
                master_query_count=args.fit_query_count,
                split_seed=args.seed,
                run_config_hash=manifest["config_hash"],
                device=device,
                verbose=args.verbose_queries,
            )
            repeat_pool, repeat_stats = _source_query_pool(
                source="repeat",
                article_index=article_index,
                article_id=article_id,
                article_text=article_text,
                selected_layers=args.layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                article_indices=article_range,
                formatted_context=formatted_context,
                master_query_count=args.fit_query_count,
                split_seed=args.seed,
                run_config_hash=manifest["config_hash"],
                device=device,
                verbose=args.verbose_queries,
            )
            question_pool, question_stats = _all_question_query_pool(
                article_index=article_index,
                article_id=article_id,
                article_text=article_text,
                questions=article.get("questions", []),
                selected_layers=args.layers,
                model=model,
                tokenizer=tokenizer,
                full_cache=full_cache,
                seq_len=seq_len,
                query_count=args.fit_query_count,
                seed=args.seed,
                run_config_hash=manifest["config_hash"],
                device=device,
            )
            for stats in (prefill_stats, repeat_stats):
                stats.update(
                    article_index=article_index,
                    article_id=article_id,
                    pool_tensor_hash=tensor_hash(
                        prefill_pool if stats["source"] == "prefill" else repeat_pool
                    ),
                )
            tables["query_stats"].extend(
                [prefill_stats, repeat_stats, question_stats]
            )
            pools = {
                "prefill": prefill_pool,
                "repeat": repeat_pool,
                "questionq": question_pool,
            }

            for layer_position, layer_id in enumerate(args.layers):
                keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
                for kv_head_id in selected_heads:
                    full_k_all = _head_tensor(keys_layer, kv_head_id, "full K")
                    full_v_all = _head_tensor(values_layer, kv_head_id, "full V")
                    positions = torch.tensor(
                        list(article_range), device=full_k_all.device, dtype=torch.long
                    )
                    full_k = full_k_all.index_select(0, positions).float().contiguous()
                    full_v = full_v_all.index_select(0, positions).float().contiguous()
                    attention_bias = _article_head_bias(
                        bias_layer,
                        head=kv_head_id,
                        num_kv_heads=num_kv_heads,
                        article_indices=article_range,
                    )
                    full_k64 = full_k.detach().to(device="cpu", dtype=torch.float64)
                    full_v64 = full_v.detach().to(device="cpu", dtype=torch.float64)
                    bias64 = (
                        attention_bias.detach().to(device="cpu", dtype=torch.float64)
                        if attention_bias is not None
                        else None
                    )
                    source_queries = {
                        source: pools[source][layer_position, kv_head_id].float().contiguous()
                        for source in SOURCES
                    }
                    teacher_targets = {
                        source: teacher_output64(
                            source_queries[source],
                            full_k64,
                            full_v64,
                            bias64,
                            chunk_size=args.teacher_chunk_size,
                        )
                        for source in SOURCES
                    }
                    q_future = source_queries["questionq"]
                    future_target = teacher_targets["questionq"]
                    for source in SOURCES:
                        metadata = {
                            "article_index": article_index,
                            "article_id": article_id,
                            "article_title": str(article.get("title", "")),
                            "layer_id": layer_id,
                            "kv_head_id": kv_head_id,
                            "seed": args.seed,
                            "source": source,
                            "budget": args.budget,
                            "query_count": args.fit_query_count,
                            "article_key_count": int(full_k.shape[0]),
                            "original_context_tokens": int(original_length),
                        }
                        states = []
                        spectrum = []
                        try:
                            print(
                                f"[fit] article={article_index} layer={layer_id} "
                                f"head={kv_head_id} source={source}",
                                flush=True,
                            )
                            q_fit_cpu = source_queries[source]
                            if len(q_fit_cpu) != args.fit_query_count:
                                raise RuntimeError("source query count changed before fitting")
                            q_fit_device = q_fit_cpu.to(device=device, dtype=torch.float32)
                            support = fit_support_beta(
                                full_k=full_k,
                                full_v=full_v,
                                q_fit=q_fit_device,
                                budget=args.budget,
                                attention_bias=attention_bias,
                            )
                            states, spectrum = fit_value_grid(
                                support=support,
                                q_fit=q_fit_cpu,
                                full_k=full_k64,
                                full_v=full_v64,
                                relative_scales=args.relative_scales,
                                metadata=metadata,
                                attention_bias=bias64,
                                proxy_target=teacher_targets[source],
                                teacher_chunk_size=args.teacher_chunk_size,
                            )
                            completed = evaluate_future(
                                states=states,
                                support=support,
                                q_future=q_future,
                                future_target=future_target,
                            )
                            hashes = {
                                (row["support_hash"], row["keys_hash"], row["beta_hash"])
                                for row in completed
                            }
                            if len(hashes) != 1 or len(completed) != manifest["solutions_per_design"]:
                                raise RuntimeError("solver variants did not share one frozen Support/beta")
                            tables["solver_records"].extend(completed)
                            tables["spectrum"].extend(spectrum)
                        except Exception as exc:
                            if states:
                                for state in states:
                                    partial = dict(state["record"])
                                    partial.update(
                                        status="future_failed",
                                        error=f"{type(exc).__name__}: {exc}",
                                    )
                                    tables["solver_records"].append(partial)
                                tables["spectrum"].extend(spectrum)
                            tables["failures"].append(
                                {
                                    **metadata,
                                    "phase": "support_beta_value_or_future",
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    _refresh_summaries(tables, manifest)
                    _write_outputs(output_dir, tables, manifest)
                    del full_k, full_v, full_k64, full_v64, future_target, teacher_targets
            del prefill_pool, repeat_pool, question_pool
        except Exception as exc:
            tables["failures"].append(
                {
                    "article_index": article_index,
                    "article_id": article_id,
                    "phase": "article_query_preparation_or_execution",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            if full_cache is not None:
                del full_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _refresh_summaries(tables, manifest)
            _write_outputs(output_dir, tables, manifest)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if (
        args.budget <= 0
        or args.fit_query_count <= 0
        or args.seed < 0
        or args.teacher_chunk_size <= 0
    ):
        raise ValueError("budget/query counts/chunks must be positive and seed nonnegative")
    if args.budget > args.fit_query_count:
        raise ValueError("budget must not exceed the query count")
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "query_value_regularization",
        "experiment_version": EXPERIMENT_VERSION,
        "model_name": args.model_name,
        "dataset": args.dataset,
        "article_indices": list(args.article_indices),
        "layers": list(args.layers),
        "kv_heads": args.kv_heads,
        "budget": args.budget,
        "fit_query_count": args.fit_query_count,
        "seed": args.seed,
        "relative_scales": list(args.relative_scales),
        "device": args.device,
        "teacher_chunk_size": args.teacher_chunk_size,
        "system_prompt": args.system_prompt,
        "max_model_len": args.max_model_len,
        "support_beta": "independent_per_source_fp32_am_omp",
        "value_solvers": {
            "full_ls": "fp64_pseudoinverse_rtol_max_shape_eps64",
            "tsvd": "retain_sigma_gt_rho_sigma_max",
            "ridge": "lambda_equals_rho_sigma_max_squared_svd_filter",
        },
        "loss": "fp64_relative_output_sse",
        "future_source": "same_2048_questionq_pool_for_all_sources",
        "tensor_artifacts": False,
        "success_gate": {
            "proxy_ratio_limit": 1.01,
            "future_gain_min": 0.05,
            "required_passing_article_layer_cells": 4,
            "total_article_layer_cells_per_source": 6,
            "qq_gain_less_than_half_min_pf_rp": True,
        },
    }
    config_hash = _canonical_hash(config)
    expected_head_count = 8 if args.kv_heads == "all" else len(_comma_ints(args.kv_heads))
    physical_units = len(args.article_indices) * len(args.layers) * expected_head_count
    design_count = physical_units * len(SOURCES)
    solutions_per_design = 1 + 2 * len(args.relative_scales)
    expected_records = design_count * solutions_per_design
    expected_pairs = design_count * (solutions_per_design - 1)
    tables = {name: [] for name in TABLES}
    manifest = {
        "experiment": "query_value_regularization",
        "experiment_version": EXPERIMENT_VERSION,
        "status": "running",
        "scientific_verdict": "incomplete",
        "config": config,
        "config_hash": config_hash,
        "branch": _git_value("branch", "--show-current"),
        "commit": _git_value("rev-parse", "HEAD"),
        "working_tree_changes": bool(_git_value("status", "--porcelain")),
        "implementation_hash": _implementation_hash(),
        "physical_units": physical_units,
        "design_count": design_count,
        "conceptual_solver_family_cells": design_count * 3,
        "solutions_per_design": solutions_per_design,
        "expected_solver_records": expected_records,
        "expected_paired_tradeoffs": expected_pairs,
        "expected_heads_per_cell": expected_head_count,
        "expected_cells_per_source": len(args.article_indices) * len(args.layers),
        "expected_regularization_configs": 2 * len(args.relative_scales),
        "tensor_artifacts": False,
    }
    _write_outputs(output_dir, tables, manifest)
    try:
        execute(args, tables, manifest, output_dir)
    except Exception as exc:
        tables["failures"].append(
            {"phase": "run", "error": f"{type(exc).__name__}: {exc}"}
        )
    verdict = _refresh_summaries(tables, manifest)
    complete = (
        not tables["failures"]
        and manifest["successful_solver_records"] == expected_records
        and manifest["actual_paired_tradeoffs"] == expected_pairs
    )
    manifest["status"] = "complete" if complete else "incomplete"
    if not complete:
        manifest["scientific_verdict"] = "incomplete"
    else:
        manifest["scientific_verdict"] = verdict
    _write_outputs(output_dir, tables, manifest)
    print(
        f"[{manifest['status']}] records={manifest['successful_solver_records']}/{expected_records} "
        f"pairs={manifest['actual_paired_tradeoffs']}/{expected_pairs} "
        f"failures={manifest['failure_count']} verdict={manifest['scientific_verdict']}",
        flush=True,
    )
    print(f"[output] {output_dir}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
