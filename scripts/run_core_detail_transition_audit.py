"""Run the scalar-only Core-to-Detail pre-refit candidate audit."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.core_detail_transition import (
    CoreDetailConfig,
    CoreDetailProblem,
    run_core_detail_transition_audit,
    stable_seed,
)
from compaction.analysis.dual_budget_kv import TestQueryGroup
from compaction.analysis.multi_budget_kv import compute_budgets
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _capture_question_queries,
    _dtype,
    _fork_seed,
    _head_bias,
    _head_tensor,
    _json_safe,
    _layer_components,
    _scalar_stats,
    _stable_question_sample,
    _validate_scalar_output_dir,
)


OUTPUT_FILES = {
    "progress.jsonl",
    "candidate_records.jsonl",
    "candidate_records.csv",
    "state_records.jsonl",
    "state_records.csv",
    "diagnostics.json",
    "sample_metadata.jsonl",
    "failures.jsonl",
    "run_config.json",
}


def _comma_floats(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated floats") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one float is required")
    return result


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
            "Audit pre-refit C/N/D candidate geometry against fully-refitted "
            "held-out attention-output gain on fixed OMP prefixes."
        )
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--budget-ratios", type=_comma_floats, default=(0.025, 0.05, 0.075, 0.10))
    parser.add_argument("--layers", default="representative1")
    parser.add_argument("--heads-per-layer", type=int, default=1)
    parser.add_argument("--kv-heads", type=_comma_ints, default=None)
    parser.add_argument("--head-seed", type=int, default=17)
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--candidate-seed", type=int, default=41)
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--uniform-candidates", type=int, default=20)
    parser.add_argument("--contrast-candidates", type=int, default=5)
    parser.add_argument("--beta-max-iter", type=int, default=20)
    parser.add_argument("--beta-tolerance", type=float, default=1e-7)
    parser.add_argument("--nnls-iters", type=int, default=0)
    parser.add_argument("--nnls-lower-bound", type=float, default=None)
    parser.add_argument("--nnls-upper-bound", type=float, default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0 or args.questions_per_article <= 0:
        raise ValueError("article/question counts must be positive")
    if tuple(args.budget_ratios) != (0.025, 0.05, 0.075, 0.10):
        raise ValueError("the locked audit requires budget-ratios=0.025,0.05,0.075,0.10")
    if args.queries_per_kv_head != 2048:
        raise ValueError("the locked audit requires exactly 2048 Q-fit queries")
    if args.heads_per_layer <= 0 or args.uniform_candidates <= 0 or args.contrast_candidates <= 0:
        raise ValueError("head/candidate counts must be positive")
    if args.beta_max_iter <= 0 or args.beta_tolerance < 0:
        raise ValueError("invalid beta optimizer controls")


def _select_layers(selector: str, global_layers: Sequence[int]) -> List[int]:
    if not global_layers:
        raise ValueError("model exposes no global-attention layers")
    if selector == "representative1":
        return [int(global_layers[len(global_layers) // 2])]
    if selector == "representative3":
        return list(
            dict.fromkeys(
                (
                    int(global_layers[0]),
                    int(global_layers[len(global_layers) // 2]),
                    int(global_layers[-1]),
                )
            )
        )
    explicit = list(_comma_ints(selector))
    invalid = sorted(set(explicit) - set(global_layers))
    if invalid:
        raise ValueError(f"requested invalid/sliding layers {invalid}")
    return explicit


def _select_head_map(layers: Sequence[int], count: int, per_layer: int, seed: int, explicit: Optional[Sequence[int]]) -> Dict[int, List[int]]:
    if explicit is not None:
        heads = [int(value) for value in explicit]
        if len(set(heads)) != len(heads) or any(value < 0 or value >= count for value in heads):
            raise ValueError("invalid explicit KV heads")
        return {int(layer): heads for layer in layers}
    if per_layer > count:
        raise ValueError("heads-per-layer exceeds number of KV heads")
    import random
    return {
        int(layer): sorted(random.Random(stable_seed(seed, "head", layer)).sample(range(count), per_layer))
        for layer in layers
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(dict(row)), ensure_ascii=False, allow_nan=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: _json_safe(row.get(field)) for field in fields} for row in rows)


def _git_state() -> Dict[str, object]:
    try:
        return {
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout.strip(),
            "branch": subprocess.run(["git", "branch", "--show-current"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout.strip(),
            "dirty_paths": subprocess.run(["git", "status", "--short"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout.splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _validate_scalar_output_dir(output_dir)
    existing = sorted(path.name for path in output_dir.iterdir() if path.name in OUTPUT_FILES)
    if existing:
        raise ValueError(f"output directory already contains audit results: {existing[:3]}")

    from compaction.query_generation import QueryGenerator
    from evaluation.configs.utils import load_query_config
    from evaluation.datasets import load_dataset
    from evaluation.utils import extract_full_kv_cache, load_model_and_tokenizer
    from models.generate import get_sliding_layer_info

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset)
    articles = dataset[args.start_article:args.start_article + args.n_articles]
    model, tokenizer = load_model_and_tokenizer(args.model_name, device=device, dtype=_dtype(args.dtype), max_model_len=args.max_model_len)
    sliding_layers, _ = get_sliding_layer_info(model)
    global_layers = [index for index in range(int(model.config.num_hidden_layers)) if index not in sliding_layers]
    layers = _select_layers(args.layers, global_layers)
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_attention_heads))
    heads_per_kv_head = num_attention_heads // num_kv_heads
    head_map = _select_head_map(layers, num_kv_heads, args.heads_per_layer, args.head_seed, args.kv_heads)
    query_config = load_query_config(args.query_config)
    query_config.max_query_vectors_per_kv_head = args.queries_per_kv_head
    query_config.verbose = bool(args.verbose_queries)
    generator = QueryGenerator(model=model, tokenizer=tokenizer, config=query_config, device=device, dtype=next(model.parameters()).dtype, vllm_model=None)
    omp = OMPCompaction(nnls_iters=args.nnls_iters, nnls_lower_bound=args.nnls_lower_bound, nnls_upper_bound=args.nnls_upper_bound, c2_method="lsq", c2_ridge_lambda=0.0, c2_ridge_scale="fixed", k_choice=1, nnls_interval=1, drop_key_beta_cutoff=None, progressive_schedule=None)

    candidates: List[Dict] = []
    states: List[Dict] = []
    metadata: List[Dict] = []
    failures: List[Dict] = []
    progress_rows: List[Dict] = []
    for dataset_index, article in enumerate(articles, start=args.start_article):
        article_id = str(article.get("article_id", f"quality_{dataset_index}"))
        try:
            seq_len, full_cache, article_indices, formatted_context, _ = extract_full_kv_cache(model=model, tokenizer=tokenizer, article_text=str(article["article"]), device=device, system_prompt=args.system_prompt, model_name=args.model_name)
            selected_questions = _stable_question_sample(article.get("questions", []), args.questions_per_article, article_id, args.question_seed)
            captured = []
            for question in selected_questions:
                queries, last_index, _ = _capture_question_queries(model, tokenizer, full_cache, seq_len, question, args.model_name, device)
                captured.append((question, queries, last_index))
            with _fork_seed(args.fit_seed, device):
                q_fit_all, query_stats, _ = generator.generate_queries(formatted_context=formatted_context, past_key_values=full_cache, indices=article_indices)
        except Exception as exc:
            failures.append({"sample_id": article_id, "phase": "context_or_qfit", "error": f"{type(exc).__name__}: {exc}"})
            continue

        for layer_id in layers:
            keys_layer, bias_layer, values_layer = _layer_components(full_cache, layer_id)
            for kv_head_id in head_map[layer_id]:
                context = {"sample_id": article_id, "dataset_index": dataset_index, "fit_seed": args.fit_seed, "layer_id": layer_id, "kv_head_id": kv_head_id}
                try:
                    full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                    full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                    budgets = compute_budgets(int(full_k.shape[0]), args.budget_ratios)
                    q_fit = q_fit_all[layer_id, kv_head_id]
                    if q_fit.shape[0] != args.queries_per_kv_head:
                        raise ValueError("qfit_row_count_mismatch")
                    q_start = kv_head_id * heads_per_kv_head
                    test_groups = [TestQueryGroup(question_id=str(question.get("question_unique_id", f"{article_id}_{index}")), queries=queries[layer_id, q_start:q_start + heads_per_kv_head], query_head_indices=range(q_start, q_start + heads_per_kv_head), last_question_token_index=last_index) for index, (question, queries, last_index) in enumerate(captured)]
                    problem = CoreDetailProblem(sample_id=article_id, layer_id=layer_id, kv_head_id=kv_head_id, full_k=full_k, full_v=full_v, q_fit=q_fit, test_query_groups=test_groups, attention_bias_fit=_head_bias(bias_layer, kv_head_id, num_kv_heads))
                    config = CoreDetailConfig(budgets=tuple(budgets), budget_ratios=tuple(args.budget_ratios), uniform_candidates=args.uniform_candidates, contrast_candidates=args.contrast_candidates, candidate_seed=args.candidate_seed, beta_max_iter=args.beta_max_iter, beta_tolerance=args.beta_tolerance)
                    result = run_core_detail_transition_audit(problem, omp, config, lambda event: progress_rows.append({**context, **dict(event)}))
                    candidates.extend([{**context, **row} for row in result.candidate_records])
                    states.extend([{**context, **row} for row in result.state_records])
                    metadata.append({**context, "budget_tokens": list(budgets), "qfit_rows": int(q_fit.shape[0]), "query_stats": _scalar_stats(query_stats), "diagnostics": result.diagnostics})
                except Exception as exc:
                    failures.append({**context, "phase": "core_detail_audit", "error": f"{type(exc).__name__}: {exc}"})
        del full_cache, q_fit_all, captured
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_jsonl(output_dir / "progress.jsonl", progress_rows)
    _write_jsonl(output_dir / "candidate_records.jsonl", candidates)
    _write_csv(output_dir / "candidate_records.csv", candidates)
    _write_jsonl(output_dir / "state_records.jsonl", states)
    _write_csv(output_dir / "state_records.csv", states)
    _write_jsonl(output_dir / "sample_metadata.jsonl", metadata)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    diagnostics = {"experiment": "core_detail_transition_pre_refit_geometry", "candidate_record_count": len(candidates), "state_record_count": len(states), "failure_count": len(failures), "tensor_artifacts_saved": False}
    (output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "run_config.json").write_text(json.dumps(_json_safe({"arguments": vars(args), "device": device, "layers": layers, "head_map": head_map, "git": _git_state()}), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] states={len(states)} candidates={len(candidates)} failures={len(failures)} output={output_dir}", flush=True)
    return 0 if states and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
