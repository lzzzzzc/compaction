"""Fixed-support, layer-local content x position control; no model loading or Q-test fitting.

All fitting inputs are FP32. The experimental OMP adapter deliberately disables
the production solver's ridge fallback. Tensor state is transient, never output.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Mapping, NamedTuple, Sequence

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.query_source_control import (
    FittedCache,
    compact_design,
    evaluate_frozen_cache,
    frobenius_components,
    parameter_digest,
    teacher_output,
)

GROUPS = ("PP", "PF", "RP", "RF")
UNIT_KEYS = ("article_index", "article_id", "layer_id", "kv_head_id", "seed", "budget", "query_count")
EFFECTS = ("position_at_prefill_content", "position_at_repeat_content",
           "content_at_prefill_position", "content_at_repeat_position", "interaction", "repeat_gain")


def metadata_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def tensor_hash(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(value.shape), value.dtype)).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def finite(value: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains NaN or Inf")
    return value


class TokenPair(NamedTuple):
    prefill_index: int
    repeat_index: int
    start: int
    end: int
    token_id: int


def align_body_tokens(prefill_ids, prefill_offsets, prefill_span,
                      repeat_ids, repeat_offsets, repeat_span) -> list[TokenPair]:
    """Match exact body-relative character spans AND token ids; never match by rank."""
    def table(ids, offsets, span):
        if len(ids) != len(offsets):
            raise ValueError("token/offset count mismatch")
        start, end = span
        result = {}
        for index, (token, (left, right)) in enumerate(zip(ids, offsets)):
            if start <= left < right <= end:
                key = (left - start, right - start, int(token))
                if key in result:
                    raise ValueError("ambiguous duplicate token span")
                result[key] = index
        return result
    if prefill_span[1] - prefill_span[0] != repeat_span[1] - repeat_span[0]:
        raise ValueError("body character lengths differ")
    p = table(prefill_ids, prefill_offsets, prefill_span)
    r = table(repeat_ids, repeat_offsets, repeat_span)
    pairs = [TokenPair(p[key], r[key], *key) for key in p.keys() & r.keys()]
    pairs.sort(key=lambda row: row.prefill_index)
    if not pairs or any(a.repeat_index >= b.repeat_index for a, b in zip(pairs, pairs[1:])):
        raise ValueError("no unambiguous, ordered body token alignment")
    return pairs


def split_pair_indices(count: int, fit_queries: int, selection_queries_per_source: int,
                       heads_per_kv: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split at the body-token level BEFORE expanding into GQA query rows."""
    if heads_per_kv <= 0 or min(fit_queries, selection_queries_per_source) <= 0:
        raise ValueError("query counts and GQA group size must be positive")
    if fit_queries % heads_per_kv or selection_queries_per_source % heads_per_kv:
        raise ValueError("query counts must be divisible by heads_per_kv")
    nf, ns = fit_queries // heads_per_kv, selection_queries_per_source // heads_per_kv
    if count < nf + ns:
        raise ValueError(f"insufficient aligned tokens: {count}, need {nf + ns}; no replacement")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return order[:nf].sort().values, order[nf:nf + ns].sort().values


def apply_query_rope(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """q=[attention_heads,tokens,dim], phases=[tokens,dim], preserve capture dtype."""
    if q.ndim != 3 or cos.shape != q.shape[1:] or sin.shape != cos.shape or q.shape[-1] % 2:
        raise ValueError("invalid Q/RoPE shapes")
    if q.dtype != cos.dtype or q.dtype != sin.dtype:
        raise ValueError("Q and phases must use the same capture dtype")
    left, right = q.chunk(2, dim=-1)
    return finite(q * cos + torch.cat((-right, left), dim=-1) * sin, "rotated Q")


def construct_groups(p, r, cos_p, sin_p, cos_r, sin_r) -> dict[str, torch.Tensor]:
    if p.shape != r.shape or p.dtype != r.dtype:
        raise ValueError("paired pre-RoPE Q shape/dtype mismatch")
    return {"PP": apply_query_rope(p, cos_p, sin_p),
            "PF": apply_query_rope(p, cos_r, sin_r),
            "RP": apply_query_rope(r, cos_p, sin_p),
            "RF": apply_query_rope(r, cos_r, sin_r)}


def kv_head_rows(q: torch.Tensor, kv_head: int, num_kv_heads: int,
                 token_indices: torch.Tensor) -> torch.Tensor:
    if q.ndim != 3 or q.shape[0] % num_kv_heads or not 0 <= kv_head < num_kv_heads:
        raise ValueError("invalid GQA head mapping")
    group = q.shape[0] // num_kv_heads
    return q[kv_head * group:(kv_head + 1) * group].index_select(
        1, token_indices.to(q.device)).reshape(-1, q.shape[-1]).contiguous()


@dataclass(frozen=True)
class ControlConfig:
    budget: int = 128
    fit_queries: int = 2048
    selection_queries_per_source: int = 1024
    epsilon: float = 1e-12

    def __post_init__(self):
        if min(self.budget, self.fit_queries, self.selection_queries_per_source) <= 0:
            raise ValueError("budget and query counts must be positive")
        if self.budget > min(self.fit_queries, 2 * self.selection_queries_per_source):
            raise ValueError("budget exceeds fitting/selection query rows")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")


class StrictControlOMP(OMPCompaction):
    """Only this experiment changes solver failure behavior; production is untouched."""
    def __init__(self):
        super().__init__(nnls_iters=0, nnls_lower_bound=1e-12, nnls_upper_bound=None,
                         k_choice=1, nnls_interval=1, drop_key_beta_cutoff=None,
                         progressive_schedule=None, c2_ridge_lambda=0, zerobeta=False)

    @staticmethod
    def _nnls_pg(M, y, iters=0, lower_bound=1e-12, upper_bound=None, debug=False):
        if iters != 0 or upper_bound is not None:
            raise ValueError("control requires lstsq+clamp with no upper bound")
        M, y = finite(M.float(), "beta design"), finite(y.float(), "beta target")
        weights = torch.linalg.lstsq(M, y.unsqueeze(1)).solution.squeeze(1)
        return finite(weights, "beta LS solution").clamp_min(
            1e-12 if lower_bound is None else lower_bound)

    def fit_beta_for_indices(self, full_k, q_fit, indices):
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("support must be nonempty and unique")
        if min(indices) < 0 or max(indices) >= len(full_k):
            raise ValueError("support indices outside full context")
        keys, beta, actual = self._select_keys_from_cached_order(
            full_k.float(), q_fit.float(), len(indices), list(indices), None)
        if list(actual) != list(indices):
            raise RuntimeError("beta refit changed support")
        return keys, finite(beta, "beta")


def select_shared_support(full_k, pp_selection, rf_selection, config: ControlConfig):
    if pp_selection.shape != rf_selection.shape or len(pp_selection) != config.selection_queries_per_source:
        raise ValueError("selection pool must contain the requested equal PP/RF row counts")
    if config.budget > len(full_k):
        raise ValueError("budget exceeds context Key count")
    q = finite(torch.cat((pp_selection, rf_selection)).float(), "selection Q")
    indices = StrictControlOMP().get_full_selection_order(
        finite(full_k.float(), "full K"), q, config.budget)
    if len(indices) != config.budget or len(set(indices)) != config.budget:
        raise RuntimeError("OMP did not produce the requested unique support")
    return [int(index) for index in indices]


def routing_diagnostics(design):
    # Direct singular values avoid squaring the condition number through a Gram matrix.
    s = finite(torch.linalg.svdvals(design.float()), "routing singular values")
    tolerance = max(design.shape) * torch.finfo(torch.float32).eps * s.max()
    rank = int((s > tolerance).sum())
    return {"routing_rank": rank, "routing_width": design.shape[1],
            "routing_rank_deficient": rank < design.shape[1],
            "routing_rank_tolerance": float(tolerance),
            "routing_sigma_min": float(s.min()), "routing_sigma_max": float(s.max())}


def fit_fixed_support(*, full_k, full_v, q_fit, indices, config: ControlConfig,
                      metadata: Mapping) -> FittedCache:
    """No Q-test argument: separately refit beta then Value for one of four arms."""
    if q_fit.ndim != 2 or len(q_fit) != config.fit_queries or len(indices) != config.budget:
        raise ValueError("fixed-support fitting row/width mismatch")
    full_k, full_v, q_fit = [finite(x.float(), name) for x, name in
                            ((full_k, "K"), (full_v, "V"), (q_fit, "Q_fit"))]
    keys, beta = StrictControlOMP().fit_beta_for_indices(full_k, q_fit, indices)
    target = teacher_output(q_fit, full_k, full_v)
    design = compact_design(q_fit, keys, beta)
    values = finite(torch.linalg.lstsq(design, target).solution, "Value LS solution")
    sse, energy = frobenius_components(design @ values, target)
    frozen_hash = parameter_digest(keys, beta, values)
    record = {**metadata, "status": "success", "num_fit_queries": len(q_fit),
              "support_hash": metadata_hash(indices), "keys_hash": tensor_hash(keys),
              "parameter_hash": frozen_hash, "fit_residual_frobenius_squared": sse,
              "fit_target_frobenius_squared": energy,
              "fit_relative_frobenius_squared": sse / (energy + config.epsilon),
              "value_refit_after_beta": True, "qtest_used_for_fitting": False,
              "solver_fallback_used": False, **routing_diagnostics(design)}
    return FittedCache(list(indices), keys, beta, values, record, frozen_hash)


def evaluate_question(*, states: Mapping[str, FittedCache], full_k, full_v,
                      q_test, metadata: Mapping, epsilon=1e-12) -> list[dict]:
    """Compute this question's context-only teacher ONCE for all available arms."""
    target = teacher_output(q_test, full_k, full_v)
    rows = []
    for group, fitted in states.items():
        rows.append(evaluate_frozen_cache(
            fitted=fitted, full_k=full_k, full_v=full_v, q_test=q_test,
            test_source="questionq_test", epsilon=epsilon, target=target,
            metadata={**metadata, "group": group,
                      "support_hash": fitted.fit_record["support_hash"]}))
    return rows


def aggregate_question_records(rows: Sequence[Mapping], expected_questions: int,
                               epsilon=1e-12) -> list[dict]:
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[tuple(row[k] for k in UNIT_KEYS) + (row["group"],)].append(row)
    result = []
    for key, arm in sorted(by_arm.items()):
        question_ids = [r["question_id"] for r in arm]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("duplicate QuestionQ evaluation")
        if len(arm) != expected_questions:
            continue
        for invariant in ("support_hash", "parameter_hash_before_test"):
            if len({r[invariant] for r in arm}) != 1:
                raise ValueError(f"parameters changed across questions: {invariant}")
        if any(r["parameter_hash_before_test"] != r["parameter_hash_after_test"] for r in arm):
            raise ValueError("evaluation mutated fitted parameters")
        sse = sum(r["test_residual_frobenius_squared"] for r in arm)
        energy = sum(r["test_target_frobenius_squared"] for r in arm)
        result.append({**dict(zip(UNIT_KEYS, key[:-1])), "group": key[-1],
                       "status": "success", "loss": sse / (energy + epsilon),
                       "test_residual_frobenius_squared": sse,
                       "test_target_frobenius_squared": energy,
                       "num_questions": len(arm),
                       "num_test_queries": sum(r["num_test_queries"] for r in arm),
                       "question_ids_hash": metadata_hash(sorted(question_ids)),
                       "support_hash": arm[0]["support_hash"],
                       "parameter_hash": arm[0]["parameter_hash_before_test"],
                       "qtest_refit": False,
                       "frozen_parameters_unchanged": all(
                           r["parameter_hash_before_test"] == r["parameter_hash_after_test"]
                           for r in arm)})
    return result


def build_effect_summaries(eval_records: Sequence[Mapping]):
    units = defaultdict(dict)
    for row in eval_records:
        key = tuple(row[k] for k in UNIT_KEYS)
        group = row["group"]
        if group not in GROUPS or group in units[key]:
            raise ValueError("unknown or duplicate arm in evaluation")
        units[key][group] = row
    paired = []
    for key, arms in sorted(units.items()):
        if set(arms) != set(GROUPS):
            continue
        for invariant in ("support_hash", "question_ids_hash", "num_test_queries",
                          "num_questions", "test_target_frobenius_squared"):
            if len({r[invariant] for r in arms.values()}) != 1:
                raise ValueError(f"four-arm pairing mismatch: {invariant}")
        if not all(r.get("frozen_parameters_unchanged", True) for r in arms.values()):
            raise ValueError("paired evaluation did not preserve frozen parameters")
        pp, pf, rp, rf = [float(arms[g]["loss"]) for g in GROUPS]
        if not all(math.isfinite(x) for x in (pp, pf, rp, rf)):
            raise ValueError("nonfinite paired loss")
        paired.append({**dict(zip(UNIT_KEYS, key)),
                       **{f"L_{g}": arms[g]["loss"] for g in GROUPS},
                       "position_at_prefill_content": pp - pf,
                       "position_at_repeat_content": rp - rf,
                       "content_at_prefill_position": pp - rp,
                       "content_at_repeat_position": pf - rf,
                       "interaction": pf + rp - pp - rf, "repeat_gain": pp - rf})
    article_keys = tuple(k for k in UNIT_KEYS if k != "kv_head_id")
    article_units = defaultdict(list)
    for row in paired:
        article_units[tuple(row[k] for k in article_keys)].append(row)
    summaries = []
    metrics = tuple(f"L_{g}" for g in GROUPS) + EFFECTS
    for key, heads in sorted(article_units.items()):
        summary = {**dict(zip(article_keys, key)), "summary_level": "article_layer",
                   "num_complete_heads": len(heads)}
        summary.update({metric: median(r[metric] for r in heads) for metric in metrics})
        summary.update({f"{metric}_positive_head_fraction": sum(r[metric] > 0 for r in heads) / len(heads)
                        for metric in EFFECTS})
        summaries.append(summary)
    # Heads are summarized within an article; layers remain separate.
    layers = defaultdict(list)
    layer_keys = ("layer_id", "seed", "budget", "query_count")
    for row in summaries:
        layers[tuple(row[k] for k in layer_keys)].append(row)
    for key, articles in sorted(layers.items()):
        summaries.append({**dict(zip(layer_keys, key)), "summary_level": "layer",
                          "num_articles": len(articles),
                          **{metric: median(r[metric] for r in articles) for metric in metrics},
                          **{f"{metric}_positive_article_fraction": sum(r[metric] > 0 for r in articles) / len(articles)
                             for metric in EFFECTS}})
    return paired, summaries
