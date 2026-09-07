#!/usr/bin/env python
"""Run the minimal three-source AM cross-generalization experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.analysis.query_source_cross_generalization import (
    EXPERIMENT_VERSION,
    FIT_SOURCES,
    TEST_SOURCES,
    UNIT_FIELDS,
    build_cell_summary,
    build_regret_matrix,
    evaluate_frozen_solution,
)
from compaction.analysis.query_value_regularization import (
    fit_support_beta,
    fit_value_grid,
    teacher_output64,
    tensor_hash,
)
from scripts import run_query_source_control as source_runner
from scripts import run_query_value_regularization as regularization_runner


EXPECTED_QUALITY_IDS = {0: "52845", 1: "30029", 2: "62139"}
FIT_CANDIDATE_COUNT = 4096
TABLES = (
    "fit_records",
    "cross_eval_records",
    "regret_matrix",
    "cell_summary",
    "failures",
    "query_stats",
)

# Local aliases keep the runner easy to mock without changing the established helpers.
load_dataset = regularization_runner.load_dataset
load_model_and_tokenizer = regularization_runner.load_model_and_tokenizer
extract_full_kv_cache = regularization_runner.extract_full_kv_cache
get_sliding_layer_info = regularization_runner.get_sliding_layer_info
_source_query_pool = regularization_runner._source_query_pool
_all_question_query_pool = regularization_runner._all_question_query_pool
_split_indices = source_runner._split_indices
_layer_components = regularization_runner._layer_components
_head_tensor = regularization_runner._head_tensor
_article_head_bias = regularization_runner._article_head_bias
_select_heads = regularization_runner._select_heads
_write_csv = regularization_runner._write_csv
_write_json = regularization_runner._write_json


def _comma_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected unique comma-separated integers")
    return values


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--test-query-count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--teacher-chunk-size", type=int, default=256)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--verbose-queries", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--output-dir", default="outputs/query_source_cross_generalization_qwen3_4b"
    )
    return parser


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _implementation_hash() -> str:
    digest = hashlib.sha256()
    for relative in (
        "compaction/analysis/query_source_cross_generalization.py",
        "compaction/analysis/query_value_regularization.py",
        "compaction/analysis/value_lsq_solvers.py",
        "scripts/run_query_source_cross_generalization.py",
        "scripts/run_query_source_control.py",
        "scripts/run_query_value_regularization.py",
        "compaction/algorithms/omp.py",
    ):
        path = PROJECT_ROOT / relative
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_hash(value: Mapping) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _record_key(row: Mapping, *, include_test: bool = False) -> tuple[str, ...]:
    fields = (*UNIT_FIELDS, "fit_source")
    if include_test:
        fields = (*fields, "test_source")
    return tuple(str(row.get(field)) for field in fields)


def _refresh(tables: dict[str, list[dict]], manifest: dict) -> str:
    regret, invalid_groups = build_regret_matrix(tables["cross_eval_records"])
    successful_fits = [row for row in tables["fit_records"] if row.get("status") == "success"]
    summary, verdict = build_cell_summary(
        regret,
        failure_count=len(tables["failures"]),
        expected_fit_records=manifest["expected_fit_records"],
        actual_fit_records=len(successful_fits),
        expected_eval_records=manifest["expected_eval_records"],
        expected_heads=manifest["expected_heads_per_cell"],
        expected_cells_per_target=manifest["expected_cells_per_target"],
        dominance_margin=manifest["dominance_margin"],
    )
    tables["regret_matrix"] = regret
    tables["cell_summary"] = summary
    manifest.update(
        actual_fit_records=len(tables["fit_records"]),
        successful_fit_records=len(successful_fits),
        actual_eval_records=len(tables["cross_eval_records"]),
        successful_eval_records=sum(
            row.get("status") == "success" for row in tables["cross_eval_records"]
        ),
        invalid_test_groups=invalid_groups,
        failure_count=len(tables["failures"]),
        scientific_verdict=verdict,
    )
    manifest["status"] = "complete" if verdict != "incomplete" else "incomplete"
    return verdict


def _write_outputs(output_dir: Path, tables: Mapping[str, Sequence[Mapping]], manifest: Mapping) -> None:
    for name in TABLES:
        _write_csv(output_dir / f"{name}.csv", tables[name])
    _write_json(output_dir / "run_manifest.json", manifest)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.budget <= 0 or args.fit_query_count <= 0 or args.test_query_count <= 0:
        raise ValueError("budget and query counts must be positive")
    if args.fit_query_count > FIT_CANDIDATE_COUNT:
        raise ValueError("fit query count exceeds the fixed 4096-row candidate pool")
    if args.budget > args.fit_query_count:
        raise ValueError("budget must not exceed fit query count")
    if any(index < 0 for index in args.article_indices) or any(layer < 0 for layer in args.layers):
        raise ValueError("article indices and layers must be non-negative")

    master_query_count = FIT_CANDIDATE_COUNT + args.test_query_count
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "query_source_cross_generalization",
        "experiment_version": EXPERIMENT_VERSION,
        "model_name": args.model_name,
        "dataset": args.dataset,
        "article_indices": list(args.article_indices),
        "layers": list(args.layers),
        "kv_heads": args.kv_heads,
        "budget": args.budget,
        "fit_query_count": args.fit_query_count,
        "test_query_count": args.test_query_count,
        "master_query_count": master_query_count,
        "fit_candidate_count": FIT_CANDIDATE_COUNT,
        "seed": args.seed,
        "device": args.device,
        "teacher_chunk_size": args.teacher_chunk_size,
        "system_prompt": args.system_prompt,
        "max_model_len": args.max_model_len,
        "fit_sources": list(FIT_SOURCES),
        "test_sources": list(TEST_SOURCES),
        "capture_dtype": "bfloat16",
        "support_beta_dtype": "float32",
        "value_solver": "fp64_full_svd_ls",
        "loss": "fp64_relative_output_sse",
        "dominance_margin": 0.05,
        "tensor_artifacts": False,
    }
    config_hash = _canonical_hash(config)
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists() and not args.no_resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != config_hash:
            raise RuntimeError("output directory contains a different experiment config")

    if args.no_resume:
        tables = {name: [] for name in TABLES}
    else:
        tables = {name: _read_csv(output_dir / f"{name}.csv") for name in TABLES}
    device = str(args.device)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith("cuda"):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("the formal run requires CUDA with BF16 support")
        torch.cuda.manual_seed_all(args.seed)

    dataset = load_dataset(args.dataset)
    if any(index >= len(dataset) for index in args.article_indices):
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
        if layer >= int(model.config.num_hidden_layers) or layer in sliding_layers
    ]
    if invalid_layers:
        raise ValueError(f"invalid or sliding layers: {invalid_layers}")

    physical_units = len(args.article_indices) * len(args.layers) * len(selected_heads)
    expected_fit_records = physical_units * len(FIT_SOURCES)
    expected_eval_records = expected_fit_records * len(TEST_SOURCES)
    manifest = {
        "experiment": "query_source_cross_generalization",
        "experiment_version": EXPERIMENT_VERSION,
        "config": config,
        "config_hash": config_hash,
        "branch": _git_value("branch", "--show-current"),
        "commit": _git_value("rev-parse", "HEAD"),
        "working_tree_changes": bool(_git_value("status", "--porcelain")),
        "implementation_hash": _implementation_hash(),
        "status": "running",
        "scientific_verdict": "incomplete",
        "physical_units": physical_units,
        "expected_fit_records": expected_fit_records,
        "expected_eval_records": expected_eval_records,
        "expected_heads_per_cell": len(selected_heads),
        "expected_cells_per_target": len(args.article_indices) * len(args.layers),
        "dominance_margin": 0.05,
        "selected_heads": selected_heads,
        "model_config": model.config.to_dict(),
        "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
        "capture_dtype": "torch.bfloat16",
        "support_beta_dtype": "torch.float32",
        "value_problem_dtype": "torch.float64",
        "value_problem_device": "cpu",
        "tf32": False,
        "tensor_artifacts": False,
    }

    completed = {
        _record_key(row)
        for row in tables["fit_records"]
        if row.get("status") == "success"
        and {
            candidate.get("test_source")
            for candidate in tables["cross_eval_records"]
            if _record_key(candidate) == _record_key(row)
            and candidate.get("status") == "success"
        }
        == set(TEST_SOURCES)
    }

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
                master_query_count=master_query_count,
                split_seed=args.seed,
                run_config_hash=config_hash,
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
                master_query_count=master_query_count,
                split_seed=args.seed,
                run_config_hash=config_hash,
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
                query_count=args.fit_query_count + args.test_query_count,
                seed=args.seed,
                run_config_hash=config_hash,
                device=device,
            )
            test_indices, fit_indices, split_stats = _split_indices(
                article_id=article_id,
                master_count=master_query_count,
                test_count=args.test_query_count,
                fit_candidate_count=FIT_CANDIDATE_COUNT,
                fit_seeds=(args.seed,),
                max_fit_count=args.fit_query_count,
                split_seed=args.seed,
            )
            selected_fit = fit_indices[args.seed]
            if set(test_indices.tolist()) & set(selected_fit.tolist()):
                raise RuntimeError("PF/RP fit and test query indices overlap")
            if not bool(split_stats.get("fit_test_disjoint")):
                raise RuntimeError("PF/RP split did not certify fit/test disjointness")
            if (
                int(question_pool.shape[2]) != args.fit_query_count + args.test_query_count
                or not bool(question_stats.get("sampling_without_replacement"))
                or not bool(question_stats.get("all_questions_used"))
                or bool(question_stats.get("answer_tokens_used"))
                or bool(question_stats.get("assistant_generation_prefix_used"))
            ):
                raise RuntimeError("QuestionQ pool violates the registered fit/test protocol")
            fit_pools = {
                "prefill": prefill_pool[:, :, selected_fit, :],
                "repeat": repeat_pool[:, :, selected_fit, :],
                "questionq": question_pool[:, :, : args.fit_query_count, :],
            }
            test_pools = {
                "prefill_test": prefill_pool[:, :, test_indices, :],
                "repeat_test": repeat_pool[:, :, test_indices, :],
                "questionq_test": question_pool[:, :, args.fit_query_count :, :],
            }
            if any(int(pool.shape[2]) != args.fit_query_count for pool in fit_pools.values()):
                raise RuntimeError("a source fit pool has the wrong query count")
            if any(int(pool.shape[2]) != args.test_query_count for pool in test_pools.values()):
                raise RuntimeError("a source test pool has the wrong query count")
            stats_rows = []
            for source, stats in (
                ("prefill", prefill_stats),
                ("repeat", repeat_stats),
                ("questionq", question_stats),
            ):
                stats_rows.append(
                    {
                        **stats,
                        "article_index": article_index,
                        "article_id": article_id,
                        "fit_query_count": args.fit_query_count,
                        "test_query_count": args.test_query_count,
                        "fit_test_disjoint": True,
                        "fit_q_hash": tensor_hash(fit_pools[source]),
                        "test_q_hash": tensor_hash(test_pools[f"{source}_test"]),
                        "split_metadata_hash": _canonical_hash(split_stats),
                    }
                )
            tables["query_stats"] = [
                row
                for row in tables["query_stats"]
                if str(row.get("article_index")) != str(article_index)
            ] + stats_rows
            tables["failures"] = [
                row
                for row in tables["failures"]
                if not (
                    str(row.get("article_index")) == str(article_index)
                    and row.get("phase") == "article_query_preparation"
                )
            ]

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
                    qfits = {
                        source: fit_pools[source][layer_position, kv_head_id]
                        .float()
                        .contiguous()
                        for source in FIT_SOURCES
                    }
                    qtests = {
                        source: test_pools[source][layer_position, kv_head_id]
                        .float()
                        .contiguous()
                        for source in TEST_SOURCES
                    }
                    test_targets = {
                        source: teacher_output64(
                            qtests[source],
                            full_k64,
                            full_v64,
                            bias64,
                            chunk_size=args.teacher_chunk_size,
                        )
                        for source in TEST_SOURCES
                    }
                    for fit_source in FIT_SOURCES:
                        metadata = {
                            "article_index": article_index,
                            "article_id": article_id,
                            "article_title": str(article.get("title", "")),
                            "layer_id": layer_id,
                            "kv_head_id": kv_head_id,
                            "seed": args.seed,
                            "fit_source": fit_source,
                            "budget": args.budget,
                            "fit_query_count": args.fit_query_count,
                            "article_key_count": int(full_k.shape[0]),
                            "original_context_tokens": int(original_length),
                        }
                        key = _record_key(metadata)
                        if key in completed:
                            continue
                        try:
                            print(
                                f"[fit] article={article_index} layer={layer_id} "
                                f"head={kv_head_id} source={fit_source}",
                                flush=True,
                            )
                            qfit = qfits[fit_source]
                            support = fit_support_beta(
                                full_k=full_k,
                                full_v=full_v,
                                q_fit=qfit.to(device=device, dtype=torch.float32),
                                budget=args.budget,
                                attention_bias=attention_bias,
                            )
                            states, _ = fit_value_grid(
                                support=support,
                                q_fit=qfit,
                                full_k=full_k64,
                                full_v=full_v64,
                                relative_scales=(),
                                metadata=metadata,
                                attention_bias=bias64,
                                teacher_chunk_size=args.teacher_chunk_size,
                            )
                            if len(states) != 1 or states[0]["record"]["solver_family"] != "full_ls":
                                raise RuntimeError("Full-LS-only fitting produced unexpected variants")
                            states[0]["record"]["status"] = "success"
                            local_evals = [
                                evaluate_frozen_solution(
                                    state=states[0],
                                    support=support,
                                    q_test=qtests[test_source],
                                    test_target=test_targets[test_source],
                                    test_source=test_source,
                                    test_query_count=args.test_query_count,
                                )
                                for test_source in TEST_SOURCES
                            ]
                            tables["fit_records"] = [
                                row for row in tables["fit_records"] if _record_key(row) != key
                            ] + [dict(states[0]["record"])]
                            tables["cross_eval_records"] = [
                                row
                                for row in tables["cross_eval_records"]
                                if _record_key(row) != key
                            ] + local_evals
                            tables["failures"] = [
                                row for row in tables["failures"] if _record_key(row) != key
                            ]
                            completed.add(key)
                        except Exception as exc:
                            tables["fit_records"] = [
                                row for row in tables["fit_records"] if _record_key(row) != key
                            ] + [{**metadata, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}]
                            tables["cross_eval_records"] = [
                                row
                                for row in tables["cross_eval_records"]
                                if _record_key(row) != key
                            ]
                            tables["failures"] = [
                                row for row in tables["failures"] if _record_key(row) != key
                            ] + [
                                {
                                    **metadata,
                                    "phase": "support_beta_value_or_cross_eval",
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            ]
                    _refresh(tables, manifest)
                    _write_outputs(output_dir, tables, manifest)
                    del full_k, full_v, full_k64, full_v64, test_targets
            del full_cache, prefill_pool, repeat_pool, question_pool, fit_pools, test_pools
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            tables["failures"] = [
                row
                for row in tables["failures"]
                if not (
                    str(row.get("article_index")) == str(article_index)
                    and row.get("phase") == "article_query_preparation"
                )
            ] + [
                {
                    "article_index": article_index,
                    "article_id": article_id,
                    "phase": "article_query_preparation",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            ]
            _refresh(tables, manifest)
            _write_outputs(output_dir, tables, manifest)
            if full_cache is not None:
                del full_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    verdict = _refresh(tables, manifest)
    _write_outputs(output_dir, tables, manifest)
    print(
        f"[done] status={manifest['status']} "
        f"fits={manifest['successful_fit_records']}/{expected_fit_records} "
        f"evaluations={manifest['successful_eval_records']}/{expected_eval_records} "
        f"failures={manifest['failure_count']} verdict={verdict}",
        flush=True,
    )
    print(f"[saved] output_dir={output_dir}", flush=True)
    return 0 if verdict != "incomplete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
