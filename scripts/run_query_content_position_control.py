#!/usr/bin/env python
"""Layer-local RepeatQ content x RoPE-position pilot, scalar artifacts only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_QUALITY_IDS = {0: "52845", 1: "30029", 2: "62139"}
CSV_FILES = ("fit_records", "eval_records", "paired_effects", "article_layer_summary",
             "query_stats", "numerical_checks", "failures")
SVD_CSV_FILES = ("spectrum", "question_records")


def comma_ints(value):
    try:
        numbers = tuple(int(x.strip()) for x in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not numbers or min(numbers) < 0 or len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("expected unique nonnegative integers")
    return numbers


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="/share/home/22551317/Models/Qwen3-4B")
    parser.add_argument("--article-indices", type=comma_ints, default=(0, 1, 2))
    parser.add_argument("--layers", type=comma_ints, default=(12, 23))
    parser.add_argument("--kv-heads", default="all")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--fit-query-count", type=int, default=2048)
    parser.add_argument("--selection-query-count-per-source", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--value-solver", choices=("lstsq", "svd_fp64"), default="lstsq")
    parser.add_argument("--output-dir", default="outputs/query_content_position_control")
    return parser


def scalar_payload(value):
    """Reject every Tensor, including scalar tensors, rather than converting them."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite scalar output")
        return value
    if isinstance(value, dict):
        return {str(k): scalar_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar_payload(v) for v in value]
    raise TypeError(f"refusing non-scalar artifact payload: {type(value).__name__}")


def write_outputs(output_dir, tables, manifest):
    for name in tables:
        rows = scalar_payload(tables[name])
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
        for row in rows:
            if any(isinstance(v, (list, dict)) for v in row.values()):
                raise TypeError("CSV cells must be scalars, not arrays or nested objects")
        target = output_dir / f"{name}.csv"
        temp = target.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(target)
    target = output_dir / "run_manifest.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(json.dumps(scalar_payload(manifest), ensure_ascii=False,
                               indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(target)


def git_value(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def implementation_hash():
    digest = hashlib.sha256()
    for name in ("scripts/run_query_content_position_control.py",
                 "compaction/analysis/query_content_position_control.py",
                 "compaction/analysis/query_content_position_capture.py",
                 "compaction/analysis/query_source_control.py",
                 "compaction/analysis/value_lsq_solvers.py",
                 "compaction/algorithms/omp.py", "compaction/algorithms/base.py",
                 "models/qwen3/modeling_qwen3.py", "models/cache.py",
                 "models/generate.py", "evaluation/utils.py"):
        digest.update(name.encode())
        digest.update((PROJECT_ROOT / name).read_bytes())
    return digest.hexdigest()


def cache_digest(cache, layers):
    from compaction.analysis.query_content_position_control import tensor_hash
    digest = hashlib.sha256()
    for layer in layers:
        for tensor in (cache.layers[layer].keys, cache.layers[layer].values):
            digest.update(tensor_hash(tensor).encode())
    return digest.hexdigest()


def prepare_article(model, tokenizer, article, args, config):
    import torch
    from compaction.analysis.query_content_position_capture import capture_queries
    from compaction.analysis.query_content_position_control import (
        align_body_tokens, metadata_hash, split_pair_indices)
    from compaction.query_generation.conversation_specs import get_spec
    from evaluation.utils import format_context

    body = str(article["article"])
    if not body:
        raise ValueError("empty article")
    context = format_context(tokenizer, body, system_prompt=args.system_prompt,
                             model_name=args.model_name)
    if context.count(body) != 1:
        raise ValueError("article body is not uniquely located in formatted context")
    p_start = context.index(body)
    repeat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": get_spec("repeat").conversation_starter}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    repeat_text = context + repeat_prompt + body
    r_start = len(context) + len(repeat_prompt)
    p_tokens = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
    r_tokens = tokenizer(repeat_text, add_special_tokens=False, return_offsets_mapping=True)
    p_ids, r_ids = p_tokens["input_ids"], r_tokens["input_ids"]
    n_context = len(p_ids)
    if r_ids[:n_context] != p_ids:
        raise ValueError("Repeat tokenization changes the context-cache prefix")
    max_positions = int(model.config.max_position_embeddings)
    if len(r_ids) > max_positions:
        raise ValueError("Repeat exceeds configured model length; no truncation or RoPE rescaling")
    pairs = align_body_tokens(p_ids, p_tokens["offset_mapping"], (p_start, p_start + len(body)),
                              r_ids, r_tokens["offset_mapping"], (r_start, len(repeat_text)))
    group_size = model.config.num_attention_heads // model.config.num_key_value_heads
    split_seed = int(metadata_hash([args.seed, article["article_id"], "body-token-split"])[:15], 16)
    fit, select = split_pair_indices(len(pairs), config.fit_queries,
                                     config.selection_queries_per_source, group_size, split_seed)
    union = sorted(fit.tolist() + select.tolist())
    row_map = {old: new for new, old in enumerate(union)}
    fit_rows = torch.tensor([row_map[i] for i in fit.tolist()])
    selection_rows = torch.tensor([row_map[i] for i in select.tolist()])
    chosen = [pairs[i] for i in union]
    p_capture, full_cache = capture_queries(
        model, torch.tensor([p_ids], device=args.device), args.layers,
        [pair.prefill_index for pair in chosen], chunk_size=args.chunk_size)
    original_hash = cache_digest(full_cache, args.layers)
    r_capture, repeated_cache = capture_queries(
        model, torch.tensor([r_ids[n_context:]], device=args.device), args.layers,
        [pair.repeat_index - n_context for pair in chosen], full_cache=full_cache,
        chunk_size=args.chunk_size)
    del repeated_cache
    if cache_digest(full_cache, args.layers) != original_hash:
        raise RuntimeError("Repeat capture mutated the original context cache")
    stats = {"aligned_body_tokens": len(pairs), "fit_body_tokens": len(fit),
             "selection_body_tokens": len(select), "heads_per_kv": group_size,
             "fit_queries_per_kv_head": config.fit_queries,
             "selection_queries_per_source_per_kv_head": config.selection_queries_per_source,
             "fit_selection_tokens_disjoint": not bool(set(fit.tolist()) & set(select.tolist())),
             "selected_pairs_hash": metadata_hash([list(pair) for pair in chosen]),
             "fit_token_rows_hash": metadata_hash(fit_rows.tolist()),
             "selection_token_rows_hash": metadata_hash(selection_rows.tolist()),
             "split_seed": split_seed, "context_tokens": n_context,
             "repeat_suffix_tokens": len(r_ids) - n_context, "context_cache_hash": original_hash,
             "article_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
             "capture_dtype": "bfloat16", "fit_dtype": "float32"}
    return full_cache, p_capture, r_capture, fit_rows, selection_rows, stats


def execute(args, config, tables, manifest, output_dir):
    import torch
    import transformers
    from compaction.analysis.query_content_position_capture import capture_queries
    from compaction.analysis.query_content_position_control import (
        GROUPS, aggregate_question_records, build_effect_summaries, construct_groups,
        evaluate_question, evaluate_question_svd, fit_fixed_support, fit_fixed_support_svd, kv_head_rows, metadata_hash,
        select_shared_support, tensor_hash)
    from compaction.analysis.value_lsq_solvers import SVD_METHODS
    from evaluation.datasets import load_dataset
    from evaluation.utils import format_question, load_model_and_tokenizer

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required for the selected device")
        torch.cuda.manual_seed_all(args.seed)
    if (args.model_name.startswith("/") or Path(args.model_name).is_absolute()) and not Path(args.model_name).exists():
        raise FileNotFoundError(f"model directory is unavailable: {args.model_name}")
    dataset = load_dataset("quality")
    if max(args.article_indices) >= len(dataset):
        raise ValueError("article index outside QuALITY dataset")
    model, tokenizer = load_model_and_tokenizer(args.model_name, device=args.device, dtype=torch.bfloat16)
    model = model.to(args.device).eval()
    if getattr(model.config, "model_type", None) != "qwen3" or not tokenizer.is_fast:
        raise ValueError("this pilot requires Qwen3 and a fast tokenizer with offsets")
    if max(args.layers) >= model.config.num_hidden_layers:
        raise ValueError("requested layer outside model")
    nkv = model.config.num_key_value_heads
    if model.config.num_attention_heads % nkv:
        raise ValueError("invalid GQA configuration")
    heads = list(range(nkv)) if args.kv_heads == "all" else list(comma_ints(args.kv_heads))
    if max(heads) >= nkv:
        raise ValueError("requested KV head outside model")
    expected_units = len(args.article_indices) * len(args.layers) * len(heads)
    svd_mode = args.value_solver == "svd_fp64"
    methods = SVD_METHODS if svd_mode else ("lstsq",)
    manifest.update(expected_units=expected_units, methods=list(methods),
                    expected_fit_records=4 * expected_units * len(methods),
                    expected_eval_records=4 * expected_units * len(methods),
                    expected_paired_records=expected_units * len(methods),
                    expected_beta_fits=4 * expected_units,
                    expected_svd_decompositions=4 * expected_units if svd_mode else 0, selected_heads=heads,
                    torch_version=torch.__version__, transformers_version=transformers.__version__,
                    device_name=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu",
                    model_config=model.config.to_dict(),
                    lstsq_driver="gels" if args.device.startswith("cuda") else "gelsy")
    update_counts(tables, manifest)
    for article_index in args.article_indices:
        article = dataset[article_index]
        article_id = str(article["article_id"])
        manifest.setdefault("articles", []).append({"article_index": article_index,
            "article_id": article_id, "num_questions": len(article["questions"]),
            "article_sha256": hashlib.sha256(str(article["article"]).encode("utf-8")).hexdigest()})
        meta = {"article_index": article_index, "article_id": article_id, "seed": args.seed,
                "budget": config.budget, "query_count": config.fit_queries}
        unit_states = {}
        question_rows = []
        full_cache = None
        try:
            expected_id = EXPECTED_QUALITY_IDS.get(article_index)
            if expected_id and article_id.removeprefix("quality_") != expected_id:
                raise ValueError(f"article {article_index}: expected {expected_id}, got {article_id}")
            if not article["questions"]:
                raise ValueError("article has no real questions")
            print(f"[article {article_index}] {article_id}: capturing paired body Q", flush=True)
            full_cache, pc, rc, fit_rows, selection_rows, stats = prepare_article(
                model, tokenizer, article, args, config)
            if svd_mode:
                stats.update(fit_dtype="mixed", beta_fit_dtype="float32", value_fit_dtype="float64")
            for layer in args.layers:
                p, r = pc[layer], rc[layer]
                groups = construct_groups(p.pre_rope, r.pre_rope, p.cos, p.sin, r.cos, r.sin)
                for group, native in (("PP", p.native_post_rope), ("RF", r.native_post_rope)):
                    exact = torch.equal(groups[group], native)
                    tables["numerical_checks"].append({**meta, "layer_id": layer,
                        "check": "native_post_rope_reconstruction", "group": group, "passed": exact,
                        "max_abs_error": float((groups[group].float() - native.float()).abs().max())})
                    if not exact:
                        raise RuntimeError(f"{group} does not reconstruct native post-RoPE Q")
                tables["query_stats"].append({**meta, "layer_id": layer, **stats,
                    "prefill_position_min": int(p.position_ids.min()), "prefill_position_max": int(p.position_ids.max()),
                    "repeat_position_min": int(r.position_ids.min()), "repeat_position_max": int(r.position_ids.max()),
                    "prefill_positions_hash": tensor_hash(p.position_ids),
                    "repeat_positions_hash": tensor_hash(r.position_ids),
                    "prefill_phases_hash": metadata_hash([tensor_hash(p.cos), tensor_hash(p.sin)]),
                    "repeat_phases_hash": metadata_hash([tensor_hash(r.cos), tensor_hash(r.sin)])})
                for head in heads:
                    unit_meta = {**meta, "layer_id": layer, "kv_head_id": head}
                    k = full_cache.layers[layer].keys[0, head].float()
                    v = full_cache.layers[layer].values[0, head].float()
                    print(f"[fit] article={article_index} layer={layer} head={head}", flush=True)
                    states = {}
                    try:
                        selection = [kv_head_rows(groups[g], head, nkv, selection_rows).to(args.device).float()
                                     for g in ("PP", "RF")]
                        indices = select_shared_support(k, *selection, config)
                        selection_hashes = ({"selection_pp_hash": tensor_hash(selection[0]),
                                             "selection_rf_hash": tensor_hash(selection[1])} if svd_mode else {})
                        del selection
                        for group in GROUPS:
                            try:
                                q = kv_head_rows(groups[group], head, nkv, fit_rows).to(args.device).float()
                                if svd_mode:
                                    print(f"[solve] article={article_index} layer={layer} head={head} group={group} "
                                          f"methods={','.join(methods)}", flush=True)
                                    variants, spectrum, failures = fit_fixed_support_svd(
                                        full_k=k, full_v=v, q_fit=q, indices=indices, config=config,
                                        metadata={**unit_meta, "group": group, **selection_hashes})
                                    tables["spectrum"].extend(spectrum)
                                    tables["failures"].extend(failures)
                                    states.update({(method, group): state for method, state in variants.items()})
                                else:
                                    state = fit_fixed_support(full_k=k, full_v=v, q_fit=q, indices=indices,
                                                              config=config, metadata={**unit_meta, "group": group})
                                    states[group] = state
                                    variants = {"lstsq": state}
                                for method, state in variants.items():
                                    tables["fit_records"].append(state.fit_record)
                                    tables["numerical_checks"].append({**unit_meta, "group": group,
                                        **({"method": method} if svd_mode else {}),
                                        "check": "routing_rank", "passed": not state.fit_record["routing_rank_deficient"],
                                        "routing_rank": state.fit_record["routing_rank"], "routing_width": config.budget,
                                        "diagnostic_only": True})
                                    if svd_mode:
                                        print(f"[fit-done] article={article_index} layer={layer} head={head} group={group} "
                                              f"method={method} rank={state.fit_record['routing_rank']} "
                                              f"fit_loss={state.fit_record['fit_relative_frobenius_squared']:.6g}", flush=True)
                            except Exception as exc:
                                tables["failures"].append({**unit_meta, "group": group, "stage": "fit",
                                                          **({"method": "all_svd_methods"} if svd_mode else {}),
                                                          "error": f"{type(exc).__name__}: {exc}"})
                        if len({s.fit_record["keys_hash"] for s in states.values()}) > 1:
                            raise RuntimeError("four-arm compact Keys differ")
                    except Exception as exc:
                        tables["failures"].append({**unit_meta, "stage": "support",
                                                  "error": f"{type(exc).__name__}: {exc}"})
                        states = {}
                    if states:
                        unit_states[(layer, head)] = states
                del groups
                update_counts(tables, manifest)
                write_outputs(output_dir, tables, manifest)
            del pc, rc
            # All fitting for this article finishes before the first QuestionQ capture.
            for question_index, question in enumerate(article["questions"]):
                qid = str(question.get("question_unique_id", f"{article_id}_q{question_index}"))
                prompt = format_question(tokenizer, str(question["question"]), options=question.get("options"),
                                         model_name=args.model_name, enable_thinking=False, add_generation_prompt=False)
                ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                if not ids or full_cache.get_seq_length() + len(ids) > model.config.max_position_embeddings:
                    raise ValueError("empty or overlength QuestionQ prompt; no truncation")
                print(f"[test] article={article_index} question={question_index + 1}/{len(article['questions'])}", flush=True)
                question_started = time.perf_counter()
                failures_before_question = len(tables["failures"])
                try:
                    captures, question_cache = capture_queries(
                        model, torch.tensor([ids], device=args.device), args.layers, list(range(len(ids))),
                        full_cache=full_cache, chunk_size=args.chunk_size)
                    del question_cache
                    tables["query_stats"].append({**meta, "source": "questionq", "question_id": qid,
                        "prompt_token_count": len(ids), "prompt_token_ids_hash": metadata_hash(ids),
                        "position_min": full_cache.get_seq_length(),
                        "position_max": full_cache.get_seq_length() + len(ids) - 1,
                        "all_prompt_tokens_used": True, "answer_tokens_used": False,
                        "assistant_generation_prefix_used": False})
                    for (layer, head), states in unit_states.items():
                        unit_meta = {**meta, "layer_id": layer, "kv_head_id": head, "question_id": qid}
                        try:
                            q = kv_head_rows(captures[layer].native_post_rope, head, nkv,
                                             torch.arange(len(ids))).to(args.device).float()
                            evaluation = evaluate_question_svd if svd_mode else evaluate_question
                            result = evaluation(states=states, full_k=full_cache.layers[layer].keys[0, head].float(),
                                full_v=full_cache.layers[layer].values[0, head].float(), q_test=q,
                                metadata={**unit_meta, **({"prompt_token_ids_hash": metadata_hash(ids)} if svd_mode else {})},
                                epsilon=config.epsilon)
                            if svd_mode:
                                rows, failures = result
                                question_rows.extend(rows)
                                tables["failures"].extend(failures)
                            else:
                                question_rows.extend(result)
                        except Exception as exc:
                            tables["failures"].append({**unit_meta, "stage": "evaluate",
                                                      "error": f"{type(exc).__name__}: {exc}"})
                    del captures
                except Exception as exc:
                    tables["failures"].append({**meta, "question_id": qid, "stage": "question_capture",
                                              "error": f"{type(exc).__name__}: {exc}"})
                print(f"[test-done] article={article_index} question={question_index + 1}/{len(article['questions'])} "
                      f"elapsed={time.perf_counter() - question_started:.1f}s "
                      f"new_failures={len(tables['failures']) - failures_before_question}", flush=True)
            print(f"[verify-cache] article={article_index}: checking original context cache", flush=True)
            unchanged = cache_digest(full_cache, args.layers) == stats["context_cache_hash"]
            tables["numerical_checks"].append({**meta, "check": "full_context_cache_unchanged", "passed": unchanged})
            if not unchanged:
                raise RuntimeError("QuestionQ capture changed the original context cache")
            print(f"[aggregate] article={article_index}: combining all QuestionQ evaluations", flush=True)
            tables["eval_records"].extend(aggregate_question_records(
                question_rows, expected_questions=len(article["questions"]), epsilon=config.epsilon))
        except Exception as exc:
            tables["failures"].append({**meta, "stage": "article", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[failure] {article_id}: {exc}", flush=True)
        finally:
            if svd_mode:
                tables["question_records"].extend(question_rows)
            unit_states.clear()
            del full_cache
        print(f"[summarize] article={article_index}: computing paired effects", flush=True)
        paired, summaries = build_effect_summaries(tables["eval_records"])
        tables["paired_effects"], tables["article_layer_summary"] = paired, summaries
        update_counts(tables, manifest)
        print(f"[write] article={article_index}: saving CSV records and manifest", flush=True)
        write_outputs(output_dir, tables, manifest)
        print(f"[article-done] article={article_index} cumulative_fits={len(tables['fit_records'])} "
              f"cumulative_evals={len(tables['eval_records'])} paired_units={len(paired)} "
              f"failures={len(tables['failures'])}", flush=True)
    update_counts(tables, manifest)
    complete = (not tables["failures"] and len(tables["fit_records"]) == manifest["expected_fit_records"]
                and len(tables["eval_records"]) == manifest["expected_eval_records"]
                and len(tables["paired_effects"]) == manifest["expected_paired_records"])
    manifest.update(status="complete" if complete else "incomplete", execution_complete=complete,
                    rank_deficient_fit_count=sum(bool(row["routing_rank_deficient"]) for row in tables["fit_records"]),
                    scientific_verdict="descriptive_effects_only_no_automatic_classification",
                    interpretation="Layer-local explicit RoPE versus pre-RoPE representation; upstream position effects remain in content.",
                    if_repeat_advantage_not_stable="当前固定-support、正文配对设置未复现待解释现象；不据此排除 content 或 position。")
    return 0 if complete else 1


def update_counts(tables, manifest):
    """Track physical units separately from method-specific four-arm pairs."""
    methods = manifest.get("methods", ["lstsq"])
    expected = manifest.get("expected_units")
    counts, unit_methods = {}, {}
    for method in methods:
        fits = [r for r in tables["fit_records"] if r.get("method", "lstsq") == method]
        evaluations = [r for r in tables["eval_records"] if r.get("method", "lstsq") == method]
        pairs = [r for r in tables["paired_effects"] if r.get("method", "lstsq") == method]
        counts[method] = {"expected_fit_records": 4 * expected if expected is not None else None,
                          "expected_eval_records": 4 * expected if expected is not None else None,
                          "expected_paired_units": expected, "actual_fit_records": len(fits),
                          "actual_eval_records": len(evaluations), "complete_paired_units": len(pairs),
                          "missing_paired_units": expected - len(pairs) if expected is not None else None,
                          "paired_unit_coverage": len(pairs) / expected if expected else None,
                          "rank_deficient_fit_count": sum(bool(r["routing_rank_deficient"]) for r in fits)}
        for row in pairs:
            key = tuple(row[k] for k in ("article_index", "article_id", "layer_id", "kv_head_id", "seed", "budget", "query_count"))
            unit_methods.setdefault(key, set()).add(method)
    all_methods_complete = sum(set(methods) == seen for seen in unit_methods.values())
    manifest.update(actual_fit_records=len(tables["fit_records"]), actual_eval_records=len(tables["eval_records"]),
                    complete_paired_records=len(tables["paired_effects"]), complete_paired_units=all_methods_complete,
                    method_counts=counts, failure_count=len(tables["failures"]),
                    missing_paired_units=expected - all_methods_complete if expected is not None else None,
                    paired_unit_coverage=all_methods_complete / expected if expected else None)


def main(argv=None):
    args = build_parser().parse_args(argv)
    from compaction.analysis.query_content_position_control import ControlConfig
    config = ControlConfig(args.budget, args.fit_query_count, args.selection_query_count_per_source)
    if args.seed < 0 or args.chunk_size <= 0:
        raise ValueError("seed must be nonnegative; chunk size must be positive")
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output directory must be empty; use a new directory for each run")
    output_dir.mkdir(parents=True, exist_ok=True)
    svd_mode = args.value_solver == "svd_fp64"
    tables = {name: [] for name in CSV_FILES + (SVD_CSV_FILES if svd_mode else ())}
    manifest = {"experiment": "query_content_position_control", "version": 1, "status": "running",
                "branch": git_value("branch", "--show-current"), "commit": git_value("rev-parse", "HEAD"),
                "tracked_changes": bool(git_value("diff", "--name-only")),
                "working_tree_changes": bool(git_value("status", "--porcelain")),
                "implementation_hash": implementation_hash(), "config": vars(args), "fitting": asdict(config),
                "capture_dtype": "bfloat16", "fit_dtype": "float32", "tensor_artifacts": False,
                "key_scope": "full_formatted_context", "causal_mask_in_fitting": False,
                "beta_solver": "torch.linalg.lstsq_then_clamp_min_1e-12", "value_solver": "torch.linalg.lstsq",
                "ridge": 0, "solver_fallback": False, "question_sampling": "all_questions_all_prompt_tokens"}
    if svd_mode:
        from compaction.analysis.value_lsq_solvers import SVD_METHODS, SVD32
        manifest.update(version=2, methods=list(SVD_METHODS), primary_method=SVD32,
                        fit_dtype="mixed", beta_fit_dtype="float32", value_fit_dtype="float64",
                        routing_dtype="float32", teacher_dtype="float32", evaluation_dtype="float64",
                        evaluation_device="cpu", value_solver="svd_fp64", svd_device="cpu",
                        svd_thresholds="tau=sigma_max*max(n,m)*eps(float32 or float64); retain sigma>tau")
    try:
        write_outputs(output_dir, tables, manifest)
        code = execute(args, config, tables, manifest, output_dir)
    except Exception as exc:
        tables["failures"].append({"stage": "run", "error": f"{type(exc).__name__}: {exc}"})
        manifest.update(status="failed", execution_complete=False, failure_count=len(tables["failures"]))
        print(f"[failed] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        code = 1
    print("[finalize] saving final run status", flush=True)
    update_counts(tables, manifest)
    write_outputs(output_dir, tables, manifest)
    print(f"[{manifest['status']}] fits={len(tables['fit_records'])}/{manifest.get('expected_fit_records', '?')} "
          f"evals={len(tables['eval_records'])}/{manifest.get('expected_eval_records', '?')} "
          f"paired_units={manifest['complete_paired_units']}/{manifest.get('expected_units', '?')} "
          f"failures={len(tables['failures'])} exit_code={code}", flush=True)
    if svd_mode:
        for method, counts in manifest["method_counts"].items():
            print(f"[method] {method} fits={counts['actual_fit_records']}/{counts['expected_fit_records']} "
                  f"evals={counts['actual_eval_records']}/{counts['expected_eval_records']} "
                  f"paired_units={counts['complete_paired_units']}/{counts['expected_paired_units']}", flush=True)
    print(f"[output] results_dir={output_dir}", flush=True)
    print(f"[output] manifest={output_dir / 'run_manifest.json'}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
