"""Run the scalar-only paper-response OMP spectrum audit on QuALITY."""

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
from compaction.analysis.dual_budget_kv import TestQueryGroup
from compaction.analysis.omp_response_spectrum import (
    ResponseSpectrumConfig,
    ResponseSpectrumProblem,
    run_omp_response_spectrum_audit,
)
from compaction.analysis.routing_diagnostics import build_routing_paired_summary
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


DEFAULT_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 164, 328, 492, 656)
OUTPUT_FILES = {
    "progress.jsonl",
    "state_records.jsonl",
    "state_records.csv",
    "comparison_records.jsonl",
    "comparison_records.csv",
    "routing_diagnostics.jsonl",
    "routing_diagnostics.csv",
    "routing_paired_summary.jsonl",
    "routing_paired_summary.csv",
    "routing_transition_records.jsonl",
    "routing_transition_records.csv",
    "sample_metadata.jsonl",
    "failures.jsonl",
    "diagnostics.json",
    "run_config.json",
}


def _comma_ints(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def _transition_pairs(value: str) -> Tuple[Tuple[int, int], ...]:
    pairs: List[Tuple[int, int]] = []
    try:
        for item in value.split(","):
            left, right = item.strip().split(":", 1)
            pairs.append((int(left.strip()), int(right.strip())))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated budget transitions like 32:64,256:512"
        ) from exc
    if not pairs:
        raise argparse.ArgumentTypeError("at least one routing transition is required")
    return tuple(pairs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit OMP prefixes using The Risk of KV Cache Compression response covariance."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset", default="quality", choices=("quality",))
    parser.add_argument("--start-article", type=int, default=0)
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--questions-per-article", type=int, default=3)
    parser.add_argument("--question-seed", type=int, default=0)
    parser.add_argument("--layers", default="18")
    parser.add_argument("--kv-heads", type=_comma_ints, default=(0,))
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--query-config", default="repeat")
    parser.add_argument("--queries-per-kv-head", type=int, default=2048)
    parser.add_argument("--budgets", type=_comma_ints, default=DEFAULT_BUDGETS)
    parser.add_argument("--response-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--response-query-chunk", type=int, choices=(16, 32), default=32)
    parser.add_argument("--spec-max-queries", type=int, default=None)
    parser.add_argument("--spec-seed", type=int, default=0)
    parser.add_argument("--response-eigen-rtol", type=float, default=1e-7)
    parser.add_argument("--projection-rtol", type=float, default=1e-8)
    parser.add_argument("--projection-check-tolerance", type=float, default=1e-7)
    parser.add_argument("--response-greedy-candidate-chunk", type=int, default=256)
    parser.add_argument("--skip-response-greedy", action="store_true")
    parser.add_argument("--refit-response-greedy", action="store_true")
    parser.add_argument("--fit-shared-value", action="store_true")
    parser.add_argument("--fit-high-budget-beta-shared-value", action="store_true")
    parser.add_argument("--routing-transition-pairs", type=_transition_pairs, default=())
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
    parser.add_argument(
        "--mechanism-gate", action="store_true",
        help=(
            "Run the deterministic one-article OMP vs Response-Greedy gate: "
            "middle global layer, all KV heads, RepeatQ seed 0, budgets 4,8,16,32, "
            "and per-budget Response-Greedy refits."
        ),
    )
    parser.add_argument("--verbose-queries", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.start_article < 0 or args.n_articles <= 0 or args.questions_per_article <= 0:
        raise ValueError("article/question counts must be positive")
    if args.queries_per_kv_head != 2048:
        raise ValueError("the full audit requires exactly 2048 Q-fit queries")
    budgets = tuple(args.budgets)
    if any(value <= 0 for value in budgets) or any(left >= right for left, right in zip(budgets, budgets[1:])):
        raise ValueError("budgets must be positive and strictly increasing")
    if args.spec_max_queries is not None and args.spec_max_queries <= 0:
        raise ValueError("spec-max-queries must be positive")
    if args.beta_max_iter <= 0 or args.beta_tolerance < 0:
        raise ValueError("invalid beta optimizer controls")
    if args.response_eigen_rtol <= 0 or args.projection_rtol <= 0:
        raise ValueError("response/projection rank tolerances must be positive")
    if args.projection_check_tolerance <= 0 or args.response_greedy_candidate_chunk <= 0:
        raise ValueError("invalid response projection controls")
    if args.refit_response_greedy and args.skip_response_greedy:
        raise ValueError("--refit-response-greedy requires Response-Greedy; remove --skip-response-greedy")
    if args.fit_shared_value and len(budgets) < 2:
        raise ValueError("--fit-shared-value requires at least two budgets")
    if args.fit_high_budget_beta_shared_value and len(budgets) < 2:
        raise ValueError("--fit-high-budget-beta-shared-value requires at least two budgets")
    if args.fit_high_budget_beta_shared_value and not args.refit_response_greedy:
        raise ValueError("--fit-high-budget-beta-shared-value requires --refit-response-greedy")
    transition_pairs = tuple(args.routing_transition_pairs)
    if len(set(transition_pairs)) != len(transition_pairs):
        raise ValueError("routing transition pairs must be unique")
    if any(start <= 0 or stop <= start for start, stop in transition_pairs):
        raise ValueError("routing transition pairs must satisfy 0 < from < to")
    if any(start not in budgets or stop not in budgets for start, stop in transition_pairs):
        raise ValueError("routing transition endpoints must be requested budgets")
    if transition_pairs and not args.refit_response_greedy:
        raise ValueError("--routing-transition-pairs requires --refit-response-greedy")


def _apply_mechanism_gate(args: argparse.Namespace) -> None:
    if not args.mechanism_gate:
        return
    args.n_articles = 1
    args.fit_seed = 0
    args.query_config = "repeat"
    args.queries_per_kv_head = 2048
    args.budgets = (4, 8, 16, 32)
    args.refit_response_greedy = True
    args.fit_shared_value = False
    args.fit_high_budget_beta_shared_value = False
    args.routing_transition_pairs = ()


def _select_layers(selector: str, global_layers: Sequence[int]) -> List[int]:
    requested = list(_comma_ints(selector))
    invalid = sorted(set(requested) - set(global_layers))
    if invalid:
        raise ValueError(f"requested invalid/sliding layers {invalid}")
    return requested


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
    _apply_mechanism_gate(args)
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
    layers = (
        [global_layers[len(global_layers) // 2]]
        if args.mechanism_gate
        else _select_layers(args.layers, global_layers)
    )
    num_attention_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_attention_heads))
    heads_per_kv_head = num_attention_heads // num_kv_heads
    selected_kv_heads = (
        tuple(range(num_kv_heads)) if args.mechanism_gate else tuple(args.kv_heads)
    )
    invalid_heads = [head for head in selected_kv_heads if head < 0 or head >= num_kv_heads]
    if invalid_heads or len(set(selected_kv_heads)) != len(selected_kv_heads):
        raise ValueError("invalid or duplicate KV heads")
    query_config = load_query_config(args.query_config)
    query_config.max_query_vectors_per_kv_head = args.queries_per_kv_head
    query_config.verbose = bool(args.verbose_queries)
    generator = QueryGenerator(model=model, tokenizer=tokenizer, config=query_config, device=device, dtype=next(model.parameters()).dtype, vllm_model=None)
    omp = OMPCompaction(nnls_iters=args.nnls_iters, nnls_lower_bound=args.nnls_lower_bound, nnls_upper_bound=args.nnls_upper_bound, c2_method="lsq", c2_ridge_lambda=0.0, c2_ridge_scale="fixed", k_choice=1, nnls_interval=1, drop_key_beta_cutoff=None, progressive_schedule=None)

    states: List[Dict] = []
    comparison_records: List[Dict] = []
    routing_diagnostics: List[Dict] = []
    routing_paired_summary: List[Dict] = []
    transitions: List[Dict] = []
    metadata: List[Dict] = []
    audit_diagnostics: List[Dict] = []
    failures: List[Dict] = []
    progress: List[Dict] = []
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
            for kv_head_id in selected_kv_heads:
                context = {"sample_id": article_id, "dataset_index": dataset_index, "fit_seed": args.fit_seed, "layer_id": layer_id, "kv_head_id": kv_head_id}
                try:
                    full_k = _head_tensor(keys_layer, kv_head_id, "full_k")
                    full_v = _head_tensor(values_layer, kv_head_id, "full_v")
                    if args.budgets[-1] > full_k.shape[0]:
                        raise ValueError("maximum budget exceeds FullKV token count")
                    q_fit = q_fit_all[layer_id, kv_head_id]
                    if q_fit.shape[0] != args.queries_per_kv_head:
                        raise ValueError("qfit_row_count_mismatch")
                    q_start = kv_head_id * heads_per_kv_head
                    test_groups = [TestQueryGroup(question_id=str(question.get("question_unique_id", f"{article_id}_{index}")), queries=queries[layer_id, q_start:q_start + heads_per_kv_head], query_head_indices=range(q_start, q_start + heads_per_kv_head), last_question_token_index=last_index) for index, (question, queries, last_index) in enumerate(captured)]
                    problem = ResponseSpectrumProblem(sample_id=article_id, layer_id=layer_id, kv_head_id=kv_head_id, full_k=full_k, full_v=full_v, q_fit=q_fit, test_query_groups=test_groups, attention_bias_fit=_head_bias(bias_layer, kv_head_id, num_kv_heads))
                    config = ResponseSpectrumConfig(
                        budgets=tuple(args.budgets),
                        response_dtype=args.response_dtype,
                        response_query_chunk=args.response_query_chunk,
                        spec_max_queries=args.spec_max_queries,
                        spec_seed=args.spec_seed,
                        beta_max_iter=args.beta_max_iter,
                        beta_tolerance=args.beta_tolerance,
                        response_eigen_rtol=args.response_eigen_rtol,
                        projection_rtol=args.projection_rtol,
                        projection_check_tolerance=args.projection_check_tolerance,
                        response_greedy_candidate_chunk=args.response_greedy_candidate_chunk,
                        run_response_greedy=not args.skip_response_greedy,
                        refit_response_greedy=args.refit_response_greedy,
                        fit_shared_value=args.fit_shared_value,
                        fit_high_budget_beta_shared_value=args.fit_high_budget_beta_shared_value,
                        routing_transition_pairs=tuple(args.routing_transition_pairs),
                    )

                    def report(event: Mapping[str, object]) -> None:
                        row = {**context, **dict(event)}
                        progress.append(row)
                        stage = str(event["stage"])
                        prefix = f"[audit article={article_id} layer={layer_id} kv_head={kv_head_id}]"
                        if stage == "omp_selection_start":
                            message = f"OMP selection start: max_budget={event['maximum_budget']} budgets={event['budget_count']}"
                        elif stage == "omp_selection_complete":
                            message = f"OMP selection complete: keys={event['selected_key_count']} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_gram_start":
                            message = f"response Gram start: q={event['q_spec_rows']} tokens={event['token_count']} chunks={event['chunk_count']} x {event['chunk_size']} dtype={event['response_compute_dtype_effective']}"
                        elif stage == "response_gram_chunk":
                            message = f"response Gram chunk {event['chunk_index']}/{event['chunk_count']}: q[{event['query_start']}:{event['query_stop']}] elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_eigendecomposition_start":
                            message = f"response eigendecomposition start: elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_spectrum_complete":
                            message = f"response spectrum complete: trace={float(event['response_trace']):.6g} rank={event['response_effective_rank']} barycenter_rel={float(event['response_barycenter_relative_norm']):.3e} warning={event['response_barycenter_warning']} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_greedy_start":
                            message = f"response-greedy start: max_budget={event['maximum_budget']} candidate_chunk={event['candidate_chunk']}"
                        elif stage == "response_greedy_checkpoint":
                            message = f"response-greedy budget={event['budget_tokens']}: residual={float(event['selected_response_residual']):.6g} incremental_energy={float(event['incremental_explained_energy']):.6g} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_greedy_complete":
                            message = f"response-greedy complete: elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "budget_refit_start":
                            message = f"budget={event['budget_tokens']} refit start"
                        elif stage == "budget_refit_complete":
                            message = f"budget={event['budget_tokens']} refit complete: fit_rel={float(event['fit_relative_frobenius_squared']):.6g} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "budget_validation_start":
                            message = f"budget={event['budget_tokens']} held-out validation start"
                        elif stage == "budget_validation_complete":
                            message = f"budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['validation_relative_frobenius_squared']):.6g}"
                        elif stage == "response_greedy_budget_refit_start":
                            message = f"response-greedy budget={event['budget_tokens']} refit start"
                        elif stage == "response_greedy_budget_refit_complete":
                            message = f"response-greedy budget={event['budget_tokens']} refit complete: fit_rel={float(event['response_greedy_fit_relative_frobenius_squared']):.6g} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "response_greedy_budget_validation_start":
                            message = f"response-greedy budget={event['budget_tokens']} held-out validation start"
                        elif stage == "response_greedy_budget_validation_complete":
                            message = f"response-greedy budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['response_greedy_validation_relative_frobenius_squared']):.6g}"
                        elif stage == "shared_value_fit_start":
                            message = f"{event['selection_method']} shared-Value fit start: budgets={event['budget_count']} max_budget={event['maximum_budget']}"
                        elif stage == "shared_value_fit_complete":
                            message = f"{event['selection_method']} shared-Value fit complete: joint_fit_rel={float(event['joint_relative_frobenius_squared']):.6g} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "shared_value_budget_validation_start":
                            message = f"shared-Value budget={event['budget_tokens']} held-out validation start"
                        elif stage == "shared_value_budget_validation_complete":
                            message = f"shared-Value budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['shared_value_validation_relative_frobenius_squared']):.6g}"
                        elif stage == "response_greedy_shared_value_budget_validation_start":
                            message = f"response-greedy shared-Value budget={event['budget_tokens']} held-out validation start"
                        elif stage == "response_greedy_shared_value_budget_validation_complete":
                            message = f"response-greedy shared-Value budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['response_greedy_shared_value_validation_relative_frobenius_squared']):.6g}"
                        elif stage == "high_budget_beta_shared_value_fit_start":
                            message = f"{event['selection_method']} high-budget-beta shared-Value fit start: budgets={event['budget_count']} max_budget={event['maximum_budget']}"
                        elif stage == "high_budget_beta_shared_value_fit_complete":
                            message = f"{event['selection_method']} high-budget-beta shared-Value fit complete: joint_fit_rel={float(event['joint_relative_frobenius_squared']):.6g} elapsed={float(event['elapsed_seconds']):.2f}s"
                        elif stage == "high_budget_beta_shared_value_budget_validation_start":
                            message = f"high-budget-beta shared-Value budget={event['budget_tokens']} held-out validation start"
                        elif stage == "high_budget_beta_shared_value_budget_validation_complete":
                            message = f"high-budget-beta shared-Value budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['high_budget_beta_shared_value_validation_relative_frobenius_squared']):.6g}"
                        elif stage == "response_greedy_high_budget_beta_shared_value_budget_validation_start":
                            message = f"response-greedy high-budget-beta shared-Value budget={event['budget_tokens']} held-out validation start"
                        elif stage == "response_greedy_high_budget_beta_shared_value_budget_validation_complete":
                            message = f"response-greedy high-budget-beta shared-Value budget={event['budget_tokens']} held-out validation complete: val_rel={float(event['response_greedy_high_budget_beta_shared_value_validation_relative_frobenius_squared']):.6g}"
                        elif stage == "routing_transition_start":
                            message = f"{event['selection_method']} routing transition {event['from_budget']}->{event['to_budget']} start"
                        elif stage == "routing_transition_complete":
                            message = f"{event['selection_method']} routing transition {event['from_budget']}->{event['to_budget']} complete: gain={float(event['routing_append_gain_sse']):.6g} route_cost={float(event['routing_deformation_cost_sse']):.6g} beta_cost={float(event['beta_change_cost_sse']):.6g} solver_gap={float(event['full_routing_solver_gap_sse']):.3e}"
                        else:
                            message = json.dumps(_json_safe(dict(event)), ensure_ascii=False)
                        print(f"{prefix} {message}", flush=True)

                    result = run_omp_response_spectrum_audit(problem, omp, config, report)
                    states.extend([{**context, **record} for record in result.state_records])
                    comparison_records.extend([{**context, **record} for record in result.comparison_records])
                    routing_diagnostics.extend([{**context, **record} for record in result.routing_diagnostics])
                    transitions.extend([{**context, **record} for record in result.routing_transition_records])
                    metadata.append({**context, "budget_tokens": list(args.budgets), "qfit_rows": int(q_fit.shape[0]), "query_stats": _scalar_stats(query_stats), "diagnostics": result.diagnostics})
                    audit_diagnostics.append({**context, **result.diagnostics})
                    progress.append({**context, "stage": "complete", "state_record_count": len(result.state_records), **result.diagnostics})
                except Exception as exc:
                    failures.append({**context, "phase": "response_spectrum_audit", "error": f"{type(exc).__name__}: {exc}"})
        del full_cache, q_fit_all, captured
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_jsonl(output_dir / "progress.jsonl", progress)
    _write_jsonl(output_dir / "state_records.jsonl", states)
    _write_csv(output_dir / "state_records.csv", states)
    _write_jsonl(output_dir / "comparison_records.jsonl", comparison_records)
    _write_csv(output_dir / "comparison_records.csv", comparison_records)
    _write_jsonl(output_dir / "routing_diagnostics.jsonl", routing_diagnostics)
    _write_csv(output_dir / "routing_diagnostics.csv", routing_diagnostics)
    routing_paired_summary = build_routing_paired_summary(routing_diagnostics)
    _write_jsonl(output_dir / "routing_paired_summary.jsonl", routing_paired_summary)
    _write_csv(output_dir / "routing_paired_summary.csv", routing_paired_summary)
    if args.routing_transition_pairs:
        _write_jsonl(output_dir / "routing_transition_records.jsonl", transitions)
        _write_csv(output_dir / "routing_transition_records.csv", transitions)
    _write_jsonl(output_dir / "sample_metadata.jsonl", metadata)
    _write_jsonl(output_dir / "failures.jsonl", failures)
    diagnostics = {
        "experiment": "omp_paper_response_spectrum_audit",
        "state_record_count": len(states),
        "comparison_record_count": len(comparison_records),
        "routing_diagnostic_count": len(routing_diagnostics),
        "routing_paired_summary_count": len(routing_paired_summary),
        "routing_transition_record_count": len(transitions),
        "failure_count": len(failures),
        "tensor_artifacts_saved": False,
        "audit_diagnostics": audit_diagnostics,
    }
    (output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "run_config.json").write_text(json.dumps(_json_safe({"arguments": vars(args), "device": device, "layers": layers, "kv_heads": selected_kv_heads, "mechanism_gate": bool(args.mechanism_gate), "git": _git_state()}), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] states={len(states)} failures={len(failures)} output={output_dir}", flush=True)
    return 0 if states and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
