#!/usr/bin/env python
"""Independently rerun the Value solver audit, or compare two scalar-only runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_query_content_position_control import (
    EXPECTED_QUALITY_IDS, cache_digest, git_value, implementation_hash,
    prepare_article, scalar_payload,
)

DEFAULT_UNITS_TEXT = "0/23/2/RF,0/23/2/RP,2/23/2/PF,0/23/2/PP,2/23/2/PP,2/23/2/RF"
TABLES = ("solver_records", "spectrum", "question_records", "query_stats", "numerical_checks",
          "cross_run_checks", "comparison_summary", "failures")


def parse_units(value):
    result = []
    try:
        for item in value.split(","):
            article, layer, head, group = item.strip().split("/")
            unit = (int(article), int(layer), int(head), group.upper())
            if min(unit[:3]) < 0 or unit[3] not in ("PP", "PF", "RP", "RF") or unit in result:
                raise ValueError("invalid or duplicate unit")
            result.append(unit)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected unique article/layer/head/group units, comma separated") from exc
    return tuple(result)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--value-solver", choices=("gels_fp32", "svd_fp64"))
    mode.add_argument("--compare-runs", nargs=2, metavar=("GELS_DIR", "SVD_DIR"))
    parser.add_argument("--units", type=parse_units, default=DEFAULT_UNITS_TEXT)
    parser.add_argument("--model", dest="model_name", default="/share/home/22551317/Models/Qwen3-4B")
    parser.add_argument("--reference-dir", help="optional original content/position result directory")
    parser.add_argument("--output-dir", required=True, help="new empty directory")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--fit-query-count", type=int, default=2048)
    parser.add_argument("--selection-query-count-per-source", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--system-prompt", default=None)
    return parser


def write_outputs(directory, tables, manifest):
    for name, rows in tables.items():
        rows = scalar_payload(rows)
        if any(isinstance(value, (list, dict)) for row in rows for value in row.values()):
            raise TypeError("CSV cells must be scalar; tensor/array artifacts are prohibited")
        target = directory / f"{name}.csv"
        temp = target.with_suffix(".csv.tmp")
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
        with temp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(target)
    target = directory / "run_manifest.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(json.dumps(scalar_payload(manifest), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    temp.replace(target)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_reference(directory, manifest):
    from compaction.analysis.query_value_solver_audit import unit_key
    if not directory:
        return {}, {}
    path = Path(directory).resolve()
    result = []
    hashes = {}
    for name in ("fit_records.csv", "eval_records.csv"):
        source = path / name
        rows = read_csv(source)
        indexed = {unit_key(row): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"duplicate unit in reference {source}")
        result.append(indexed)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["historical_reference"] = {"directory": str(path), "file_hashes": hashes,
                                         "loss_rtol": 1e-2, "loss_atol": 1e-6}
    return tuple(result)


def attach_reference(record, reference):
    from compaction.analysis.query_value_solver_audit import GELS, unit_key
    key = unit_key(record)
    fit, evaluation = (index.get(key) for index in reference)
    if fit:
        record.update(historical_L_fit=float(fit["fit_relative_frobenius_squared"]),
                      historical_support_match=fit["support_hash"] == record["support_hash"],
                      historical_keys_match=fit["keys_hash"] == record["keys_hash"])
        if record["method"] == GELS:
            record["historical_parameter_match"] = fit["parameter_hash"] == record["parameter_hash"]
    if evaluation:
        record["historical_L_Question"] = float(evaluation["loss"])
        if record["method"] == GELS and record["status"] == "success":
            record["historical_loss_reproduced"] = math.isclose(
                record["L_Question_legacy_fp32"], float(evaluation["loss"]), rel_tol=1e-2, abs_tol=1e-6)


def audit_implementation_hash():
    digest = hashlib.sha256(implementation_hash().encode())
    for name in ("scripts/run_query_value_solver_audit.py", "compaction/analysis/query_value_solver_audit.py"):
        digest.update((PROJECT_ROOT / name).read_bytes())
    return digest.hexdigest()


def failure(tables, metadata, stage, exc):
    message = f"{type(exc).__name__}: {exc}"
    tables["failures"].append({**metadata, "stage": stage, "error": message})
    print(f"[failure] {metadata} stage={stage}: {message}", flush=True)


def execute(args, tables, manifest, directory):
    import torch
    import transformers
    from compaction.analysis.query_content_position_capture import capture_queries
    from compaction.analysis.query_content_position_control import (
        ControlConfig, GROUPS, construct_groups, kv_head_rows, metadata_hash, select_shared_support, tensor_hash,
    )
    from compaction.analysis.query_source_control import teacher_output
    from compaction.analysis.query_value_solver_audit import (
        aggregate_questions, evaluate_question, fit_unit, methods_for, unit_key,
    )
    from evaluation.datasets import load_dataset
    from evaluation.utils import format_question, load_model_and_tokenizer

    config = ControlConfig(args.budget, args.fit_query_count, args.selection_query_count_per_source)
    if args.seed < 0 or args.chunk_size <= 0:
        raise ValueError("seed must be nonnegative and chunk size positive")
    manifest.update(fitting=asdict(config), expected_units=len(args.units),
                    expected_solver_records=len(args.units) * len(methods_for(args.value_solver)))
    reference = read_reference(args.reference_dir, manifest)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required")
        torch.cuda.manual_seed_all(args.seed)
    model_path = Path(args.model_name)
    if (args.model_name.startswith("/") or model_path.is_absolute()) and not model_path.exists():
        raise FileNotFoundError(f"model directory is unavailable: {args.model_name}")
    dataset = load_dataset("quality")
    article_indices = sorted({u[0] for u in args.units})
    if max(article_indices) >= len(dataset):
        raise ValueError("article index outside QuALITY")
    print(f"[load] model={args.model_name} device={args.device} solver={args.value_solver}", flush=True)
    model, tokenizer = load_model_and_tokenizer(args.model_name, device=args.device, dtype=torch.bfloat16)
    model = model.to(args.device).eval()
    if model.config.model_type != "qwen3" or not tokenizer.is_fast:
        raise ValueError("Qwen3 and a fast tokenizer are required")
    nkv = model.config.num_key_value_heads
    if model.config.num_attention_heads % nkv:
        raise ValueError("invalid GQA configuration")
    if any(u[1] >= model.config.num_hidden_layers or u[2] >= nkv for u in args.units):
        raise ValueError("requested layer/head outside model")
    protocol = {"model": args.model_name, "fitting": asdict(config), "seed": args.seed,
                "chunk_size": args.chunk_size, "system_prompt": args.system_prompt,
                "capture_dtype": "bfloat16", "routing_dtype": "float32", "tf32": False,
                "key_scope": "full_formatted_context", "question_sampling": "all_questions_all_prompt_tokens",
                "beta_solver": "original_fp32_lstsq_clamp_log_bias", "protocol_version": 1}
    common_hashes = {"protocol_hash": metadata_hash(protocol), "model_config_hash": metadata_hash(model.config.to_dict())}
    manifest.update(protocol=protocol, **common_hashes, model_config=model.config.to_dict(),
                    torch_version=torch.__version__, transformers_version=transformers.__version__,
                    cuda_version=torch.version.cuda, cpu_threads=torch.get_num_threads(),
                    device_name=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu",
                    beta_lstsq_driver="gels" if args.device.startswith("cuda") else "gelsy",
                    formal_cuda_run=args.device.startswith("cuda"))
    for article_index in article_indices:
        article = dataset[article_index]
        article_id = str(article["article_id"])
        requested = [u for u in args.units if u[0] == article_index]
        args.layers = tuple(sorted({u[1] for u in requested}))
        meta = {"article_index": article_index, "article_id": article_id, "seed": args.seed,
                "budget": config.budget, "query_count": config.fit_queries}
        expected_questions = len(article["questions"])
        manifest.setdefault("articles", []).append({**meta, "num_questions": expected_questions})
        states, question_rows = {}, []
        full_cache = None
        try:
            expected_id = EXPECTED_QUALITY_IDS.get(article_index)
            if expected_id and article_id.removeprefix("quality_") != expected_id:
                raise ValueError(f"expected article ID {expected_id}, got {article_id}")
            if not expected_questions:
                raise ValueError("article has no real questions")
            print(f"[capture] article={article_index} paired body queries", flush=True)
            full_cache, pc, rc, fit_rows, select_rows, stats = prepare_article(model, tokenizer, article, args, config)
            for layer in args.layers:
                p, r = pc[layer], rc[layer]
                groups = construct_groups(p.pre_rope, r.pre_rope, p.cos, p.sin, r.cos, r.sin)
                for group, native in (("PP", p.native_post_rope), ("RF", r.native_post_rope)):
                    exact = torch.equal(groups[group], native)
                    tables["numerical_checks"].append({**meta, "layer_id": layer, "group": group,
                        "check": "native_post_rope_reconstruction", "passed": exact})
                    if not exact:
                        raise RuntimeError(f"{group} native Q reconstruction differs")
                layer_stats = {**stats, "prefill_positions_hash": tensor_hash(p.position_ids),
                    "repeat_positions_hash": tensor_hash(r.position_ids),
                    "prefill_phases_hash": metadata_hash([tensor_hash(p.cos), tensor_hash(p.sin)]),
                    "repeat_phases_hash": metadata_hash([tensor_hash(r.cos), tensor_hash(r.sin)]),
                    "prefill_position_min": int(p.position_ids.min()), "prefill_position_max": int(p.position_ids.max()),
                    "repeat_position_min": int(r.position_ids.min()), "repeat_position_max": int(r.position_ids.max())}
                tables["query_stats"].append({**meta, "layer_id": layer, "source": "paired_body", **layer_stats})
                heads = sorted({u[2] for u in requested if u[1] == layer})
                for head in heads:
                    head_meta = {**meta, "layer_id": layer, "kv_head_id": head}
                    k, v = (t[0, head].float() for t in (full_cache.layers[layer].keys, full_cache.layers[layer].values))
                    try:
                        print(f"[support] article={article_index} layer={layer} head={head}", flush=True)
                        selection = [kv_head_rows(groups[g], head, nkv, select_rows).to(args.device).float() for g in ("PP", "RF")]
                        indices = select_shared_support(k, *selection, config)
                        selection_hashes = dict(zip(("selection_pp_hash", "selection_rf_hash"), map(tensor_hash, selection)))
                        del selection
                        print(f"[support-done] hash={metadata_hash(indices)}", flush=True)
                    except Exception as exc:
                        failure(tables, head_meta, "support", exc)
                        continue
                    for group in GROUPS:
                        if (article_index, layer, head, group) not in requested:
                            continue
                        unit_meta = {**head_meta, "group": group}
                        try:
                            print(f"[solve] article={article_index} layer={layer} head={head} group={group} solver={args.value_solver}", flush=True)
                            q = kv_head_rows(groups[group], head, nkv, fit_rows).to(args.device).float()
                            state, spectrum = fit_unit(full_k=k, full_v=v, q_fit=q, indices=indices,
                                config=config, solver=args.value_solver,
                                metadata={**unit_meta, **common_hashes, **selection_hashes, **layer_stats})
                            states[layer, head, group] = state
                            for record in state.records.values():
                                attach_reference(record, reference)
                                tables["solver_records"].append(record)
                            tables["spectrum"].extend(spectrum)
                            print(f"[solve-done] group={group} values={len(state.values)}", flush=True)
                        except Exception as exc:
                            failure(tables, unit_meta, "fit", exc)
                    write_outputs(directory, tables, manifest)
                del groups
            del pc, rc
            # QuestionQ is first collected AFTER all selected units have finished fitting.
            for question_index, question in enumerate(article["questions"]):
                qid = str(question.get("question_unique_id", f"{article_id}_q{question_index}"))
                qmeta = {**meta, "question_id": qid, "question_index": question_index}
                started = time.perf_counter()
                print(f"[test] article={article_index} question={question_index + 1}/{expected_questions}", flush=True)
                try:
                    prompt = format_question(tokenizer, str(question["question"]), options=question.get("options"),
                        model_name=args.model_name, enable_thinking=False, add_generation_prompt=False)
                    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                    if not ids or full_cache.get_seq_length() + len(ids) > model.config.max_position_embeddings:
                        raise ValueError("empty or overlength QuestionQ; no truncation")
                    captures, question_cache = capture_queries(model, torch.tensor([ids], device=args.device),
                        args.layers, list(range(len(ids))), full_cache=full_cache, chunk_size=args.chunk_size)
                    del question_cache
                    qmeta["question_prompt_hash"] = metadata_hash(ids)
                    tables["query_stats"].append({**qmeta, "source": "questionq", "prompt_token_count": len(ids),
                        "all_prompt_tokens_used": True, "answer_tokens_used": False, "assistant_generation_prefix_used": False})
                    for layer, head in sorted({(l, h) for l, h, _ in states}):
                        try:
                            q = kv_head_rows(captures[layer].native_post_rope, head, nkv, torch.arange(len(ids))).to(args.device).float()
                            target = teacher_output(q, full_cache.layers[layer].keys[0, head].float(),
                                                    full_cache.layers[layer].values[0, head].float())
                        except Exception as exc:
                            failure(tables, {**qmeta, "layer_id": layer, "kv_head_id": head}, "question_teacher", exc)
                            continue
                        for (l, h, group), state in states.items():
                            if (l, h) != (layer, head):
                                continue
                            unit_meta = {**qmeta, "layer_id": layer, "kv_head_id": head, "group": group}
                            try:
                                question_rows.extend(evaluate_question(state=state, q_test=q, target=target,
                                                                       metadata=unit_meta, epsilon=config.epsilon))
                            except Exception as exc:
                                failure(tables, unit_meta, "evaluate", exc)
                    del captures
                except Exception as exc:
                    failure(tables, qmeta, "question_capture", exc)
                print(f"[test-done] article={article_index} question={question_index + 1}/{expected_questions} elapsed={time.perf_counter() - started:.1f}s", flush=True)
            print(f"[verify-cache] article={article_index}", flush=True)
            unchanged = cache_digest(full_cache, args.layers) == stats["context_cache_hash"]
            tables["numerical_checks"].append({**meta, "check": "full_context_cache_unchanged", "passed": unchanged})
            if not unchanged:
                raise RuntimeError("QuestionQ mutated full context cache")
            print(f"[aggregate] article={article_index}", flush=True)
            for state in states.values():
                for method, record in state.records.items():
                    rows = [r for r in question_rows if unit_key(r) == unit_key(record) and r["method"] == method]
                    combined = aggregate_questions(record, rows, expected_questions, config.epsilon)
                    attach_reference(combined, reference)
                    record.update(combined)
                    if record["status"] != "success":
                        failure(tables, {k: record[k] for k in ("article_index", "layer_id", "kv_head_id", "group", "method")},
                                "coverage", ValueError(f"only {len(rows)}/{expected_questions} questions completed"))
        except Exception as exc:
            failure(tables, meta, "article", exc)
        finally:
            tables["question_records"].extend(question_rows)
            states.clear()
            del full_cache
        update_counts(tables, manifest)
        write_outputs(directory, tables, manifest)
        print(f"[article-done] article={article_index} completed={manifest['actual_eval_records']} failures={len(tables['failures'])}", flush=True)
    update_counts(tables, manifest)
    complete = not tables["failures"] and manifest["actual_eval_records"] == manifest["expected_solver_records"]
    manifest.update(status="complete" if complete else "incomplete", execution_complete=complete)
    return 0 if complete else 1


def update_counts(tables, manifest):
    manifest.update(actual_fit_records=len(tables["solver_records"]),
                    actual_eval_records=sum(r["status"] == "success" for r in tables["solver_records"]),
                    failure_count=len(tables["failures"]))


def compare(args, tables, manifest):
    from compaction.analysis.query_value_solver_audit import compare_runs
    runs, expected, manifests = [], set(), []
    for directory, solver in zip(args.compare_runs, ("gels_fp32", "svd_fp64")):
        path = Path(directory).resolve()
        source = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
        if source.get("experiment") != "query_value_solver_audit" or source.get("value_solver") != solver:
            raise ValueError(f"wrong run type/order: expected {solver} at {path}")
        runs.append(read_csv(path / "solver_records.csv"))
        manifests.append({"directory": str(path), "status": source["status"],
                          "manifest_hash": hashlib.sha256((path / "run_manifest.json").read_bytes()).hexdigest(),
                          "records_hash": hashlib.sha256((path / "solver_records.csv").read_bytes()).hexdigest()})
        cfg = source["config"]
        for a, l, h, g in cfg["units"]:
            expected.add((a, l, h, g, cfg["seed"], cfg["budget"], cfg["fit_query_count"]))
    checks, summaries = compare_runs(*runs, expected_keys=expected)
    tables["cross_run_checks"], tables["comparison_summary"] = checks, summaries
    for row in summaries:
        if row["status"] != "success":
            failure(tables, row, "comparison_coverage", ValueError("missing successful method(s)"))
    complete = not tables["failures"]
    manifest.update(source_runs=manifests, expected_units=len(expected), comparison_rows=len(summaries),
                    matching_comparison_rows=sum(r.get("inputs_match", False) for r in summaries),
                    status="complete" if complete else "incomplete", execution_complete=complete,
                    interpretation="Descriptive only; upstream mismatches and historical reproduction must be checked before solver attribution.")
    return 0 if complete else 1


def main(argv=None):
    args = build_parser().parse_args(argv)
    directory = Path(args.output_dir).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("output directory must be empty; use a fresh directory")
    directory.mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in TABLES}
    manifest = {"experiment": "query_value_solver_audit", "version": 1,
                "mode": "compare" if args.compare_runs else "run", "value_solver": args.value_solver,
                "status": "running", "config": vars(args).copy(), "output_dir": str(directory),
                "branch": git_value("branch", "--show-current"), "commit": git_value("rev-parse", "HEAD"),
                "working_tree_changes": bool(git_value("status", "--porcelain")),
                "implementation_hash": audit_implementation_hash(), "tensor_artifacts": False,
                "independent_regeneration": True, "routing_teacher_dtype": "float32",
                "evaluation_dtype": "float64", "svd_dtype": "float64", "svd_device": "cpu",
                "svd_thresholds": "sigma_max * max(m,n) * eps(float64 or float32); retain sigma > tau",
                "ridge": 0, "solver_fallback": False, "scientific_verdict": "no_automatic_classification"}
    started = time.perf_counter()
    try:
        write_outputs(directory, tables, manifest)
        code = compare(args, tables, manifest) if args.compare_runs else execute(args, tables, manifest, directory)
    except Exception as exc:
        failure(tables, {}, "run", exc)
        manifest.update(status="failed", execution_complete=False)
        code = 1
    update_counts(tables, manifest)
    manifest["elapsed_seconds"] = time.perf_counter() - started
    write_outputs(directory, tables, manifest)
    print(f"[{manifest['status']}] fits={manifest['actual_fit_records']} evals={manifest['actual_eval_records']} "
          f"comparison_rows={manifest.get('comparison_rows', 0)} failures={len(tables['failures'])} exit_code={code}", flush=True)
    print(f"[output] results_dir={directory}", flush=True)
    print(f"[output] manifest={directory / 'run_manifest.json'}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
