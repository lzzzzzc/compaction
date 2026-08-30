"""Equal-size Prefill-vs-Repeat query-source control experiment.

The functions in this module are deliberately independent of model and dataset
loading.  One fitting call owns one source, query count, budget, layer, and KV
head.  Q-test tensors are accepted only after fitting so held-out queries cannot
influence Support, beta, or Value.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction


EXPERIMENT_VERSION = 2
FIT_SOURCES = ("prefill", "repeat")
TEST_SOURCES = ("prefill_test", "repeat_test", "questionq_test")


@dataclass(frozen=True)
class IndependentFitConfig:
    """Numerical settings for one independently fitted compact cache."""

    budget: int
    epsilon: float = 1e-12
    nnls_iters: int = 0
    nnls_lower_bound: float = 1e-12
    nnls_upper_bound: float = math.exp(7)
    drop_key_beta_cutoff: float = -7.0
    c2_ridge_lambda: float = 0.0

    def __post_init__(self) -> None:
        if self.budget <= 0:
            raise ValueError("budget must be positive")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.nnls_iters < 0:
            raise ValueError("nnls_iters must be non-negative")
        if self.nnls_lower_bound <= 0:
            raise ValueError("nnls_lower_bound must be positive")
        if self.nnls_upper_bound <= self.nnls_lower_bound:
            raise ValueError("nnls_upper_bound must exceed nnls_lower_bound")
        if self.c2_ridge_lambda < 0:
            raise ValueError("c2_ridge_lambda must be non-negative")


@dataclass
class FittedCache:
    """One source/M/B-specific fit and its immutable tensor artifacts."""

    indices: List[int]
    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    fit_record: Dict
    parameter_hash: str


def _require_rank2_finite(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be rank-2, got {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")
    return tensor.contiguous()


def teacher_output(
    queries: torch.Tensor,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the article-only FullKV attention response in FP32."""
    queries = _require_rank2_finite(queries, "queries")
    full_k = _require_rank2_finite(full_k, "full_k")
    full_v = _require_rank2_finite(full_v, "full_v")
    if full_k.shape != full_v.shape:
        raise ValueError("full_k and full_v must have identical shapes")
    if queries.shape[1] != full_k.shape[1]:
        raise ValueError("queries and full_k must share head_dim")
    logits = queries.float() @ full_k.float().T / math.sqrt(full_k.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    return torch.softmax(logits, dim=-1, dtype=torch.float32) @ full_v.float()


def compact_design(
    queries: torch.Tensor,
    keys: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Return the compact-cache softmax routing matrix in FP32."""
    queries = _require_rank2_finite(queries, "queries")
    keys = _require_rank2_finite(keys, "keys")
    if beta.ndim != 1 or beta.shape[0] != keys.shape[0]:
        raise ValueError("beta must be rank-1 and match the compact width")
    if not bool(torch.isfinite(beta).all().item()):
        raise ValueError("beta contains NaN or Inf")
    logits = queries.float() @ keys.float().T / math.sqrt(keys.shape[1])
    return torch.softmax(logits + beta.float(), dim=-1, dtype=torch.float32)


def relative_frobenius_squared(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-12,
) -> float:
    """Compute ||prediction-target||_F^2 / (||target||_F^2 + eps) in FP32."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    residual = prediction.float() - target.float()
    numerator = residual.square().sum(dtype=torch.float32)
    denominator = target.float().square().sum(dtype=torch.float32) + float(epsilon)
    value = numerator / denominator
    if not bool(torch.isfinite(value).item()):
        raise RuntimeError("relative Frobenius loss is not finite")
    return float(value.item())


def frobenius_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[float, float]:
    """Return FP32 residual and target squared Frobenius norms."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    residual = prediction.float() - target.float()
    numerator = residual.square().sum(dtype=torch.float32)
    denominator = target.float().square().sum(dtype=torch.float32)
    if not bool(torch.isfinite(numerator).item() and torch.isfinite(denominator).item()):
        raise RuntimeError("Frobenius components are not finite")
    return float(numerator.item()), float(denominator.item())


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    # NumPy cannot consistently interpret torch.bfloat16. Hash the raw storage
    # bytes so the frozen-parameter guard works for every model dtype.
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def parameter_digest(
    keys: torch.Tensor,
    beta: torch.Tensor,
    values: torch.Tensor,
) -> str:
    """Hash all fitted parameters to guard frozen Q-test evaluation."""
    digest = hashlib.sha256()
    for tensor in (keys, beta, values):
        digest.update(_tensor_digest(tensor).encode("ascii"))
    return digest.hexdigest()


def _design_diagnostics(design: torch.Tensor) -> Tuple[int, Optional[float]]:
    """Estimate numerical rank and condition number from the FP32 Gram matrix."""
    gram = design.float().T @ design.float()
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    largest = float(eigenvalues[-1].item()) if eigenvalues.numel() else 0.0
    if largest == 0.0:
        return 0, None
    singular_max = math.sqrt(largest)
    tolerance = max(design.shape) * torch.finfo(torch.float32).eps * singular_max
    singular_values = torch.sqrt(eigenvalues)
    retained = singular_values > tolerance
    rank = int(retained.sum().item())
    if rank < design.shape[1]:
        return rank, None
    smallest = float(singular_values[retained][0].item())
    condition = singular_max / smallest if smallest > 0 else None
    return rank, condition


def fit_independent_budget(
    *,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    q_fit: torch.Tensor,
    config: IndependentFitConfig,
    metadata: Mapping,
    attention_bias: Optional[torch.Tensor] = None,
) -> FittedCache:
    """Fit Support, beta, and Value from scratch for exactly one budget."""
    full_k = _require_rank2_finite(full_k, "full_k")
    full_v = _require_rank2_finite(full_v, "full_v")
    q_fit = _require_rank2_finite(q_fit, "q_fit")
    if full_k.shape != full_v.shape:
        raise ValueError("full_k and full_v must have identical shapes")
    if q_fit.shape[1] != full_k.shape[1]:
        raise ValueError("q_fit and full_k must share head_dim")
    if config.budget > full_k.shape[0]:
        raise ValueError(
            f"budget {config.budget} exceeds candidate Key count {full_k.shape[0]}"
        )
    if q_fit.shape[0] < config.budget:
        raise ValueError(
            f"q_fit count {q_fit.shape[0]} is smaller than budget {config.budget}"
        )

    omp = OMPCompaction(
        nnls_iters=config.nnls_iters,
        nnls_lower_bound=config.nnls_lower_bound,
        nnls_upper_bound=config.nnls_upper_bound,
        c2_method="lsq",
        c2_ridge_lambda=config.c2_ridge_lambda,
        c2_solver="lstsq",
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=config.drop_key_beta_cutoff,
        progressive_schedule=None,
    )
    started = time.perf_counter()
    keys, beta, values, indices = omp.compute_compacted_cache(
        full_k,
        full_v,
        q_fit,
        config.budget,
        attention_bias=attention_bias,
    )
    elapsed = time.perf_counter() - started

    if len(indices) != config.budget or keys.shape[0] != config.budget:
        raise RuntimeError(
            f"OMP returned {len(indices)} Keys for requested budget {config.budget}"
        )
    if len(set(int(index) for index in indices)) != config.budget:
        raise RuntimeError("OMP returned duplicate Key indices")
    for name, tensor in (("keys", keys), ("beta", beta), ("values", values)):
        if not bool(torch.isfinite(tensor).all().item()):
            raise RuntimeError(f"fitted {name} contains NaN or Inf")

    target = teacher_output(q_fit, full_k, full_v, attention_bias)
    design = compact_design(q_fit, keys, beta)
    prediction = design @ values.float()
    fit_loss = relative_frobenius_squared(prediction, target, config.epsilon)
    fit_residual_sq, fit_target_sq = frobenius_components(prediction, target)
    rank, condition = _design_diagnostics(design)
    frozen_hash = parameter_digest(keys, beta, values)
    fit_record = {
        **dict(metadata),
        "status": "success",
        "budget": config.budget,
        "num_fit_queries": int(q_fit.shape[0]),
        "num_keys": len(indices),
        "selected_indices": [int(index) for index in indices],
        "beta": [float(value) for value in beta.detach().float().cpu().tolist()],
        "fit_relative_frobenius_squared": fit_loss,
        "fit_residual_frobenius_squared": fit_residual_sq,
        "fit_target_frobenius_squared": fit_target_sq,
        "design_rank": rank,
        "design_width": int(design.shape[1]),
        "design_condition_number": condition,
        "fit_elapsed_seconds": elapsed,
        "parameter_hash": frozen_hash,
        "support_beta_value_independently_fitted": True,
        "value_refit_after_final_beta": True,
        "cached_selection_order_used": False,
        "nnls_solver_semantics": "torch_lstsq_then_clamp",
    }
    return FittedCache(
        indices=[int(index) for index in indices],
        keys=keys,
        beta=beta,
        values=values,
        fit_record=fit_record,
        parameter_hash=frozen_hash,
    )


def evaluate_frozen_cache(
    *,
    fitted: FittedCache,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    q_test: torch.Tensor,
    test_source: str,
    epsilon: float,
    metadata: Mapping,
    attention_bias: Optional[torch.Tensor] = None,
    target: Optional[torch.Tensor] = None,
) -> Dict:
    """Evaluate one cache without allowing Q-test to alter fitted tensors."""
    if test_source not in TEST_SOURCES:
        raise ValueError(f"unknown test source: {test_source}")
    before = parameter_digest(fitted.keys, fitted.beta, fitted.values)
    if before != fitted.parameter_hash:
        raise RuntimeError("fitted parameters changed before Q-test")
    q_test = _require_rank2_finite(q_test, "q_test")
    if target is None:
        target = teacher_output(q_test, full_k, full_v, attention_bias)
    prediction = compact_design(q_test, fitted.keys, fitted.beta) @ fitted.values.float()
    loss = relative_frobenius_squared(prediction, target, epsilon)
    residual_sq, target_sq = frobenius_components(prediction, target)
    after = parameter_digest(fitted.keys, fitted.beta, fitted.values)
    if after != before:
        raise RuntimeError("Q-test mutated Support, beta, or Value")
    return {
        **dict(metadata),
        "status": "success",
        "test_source": test_source,
        "num_test_queries": int(q_test.shape[0]),
        "test_relative_frobenius_squared": loss,
        "test_residual_frobenius_squared": residual_sq,
        "test_target_frobenius_squared": target_sq,
        "fit_relative_frobenius_squared": float(
            fitted.fit_record["fit_relative_frobenius_squared"]
        ),
        "generalization_gap": loss
        - float(fitted.fit_record["fit_relative_frobenius_squared"]),
        "source_gap": None,
        "parameter_hash_before_test": before,
        "parameter_hash_after_test": after,
        "qtest_refit": False,
    }


PAIR_KEYS = (
    "article_index",
    "article_id",
    "layer_id",
    "kv_head_id",
    "fit_seed",
    "query_count",
    "budget",
    "test_source",
)


def attach_source_gaps(eval_records: Sequence[Mapping]) -> Tuple[List[Dict], List[Dict]]:
    """Pair Prefill and Repeat fits on identical units and attach P-minus-R gaps."""
    grouped: Dict[Tuple, Dict[str, Mapping]] = {}
    for row in eval_records:
        if row.get("status") != "success":
            continue
        key = tuple(row[field] for field in PAIR_KEYS)
        source = str(row["fit_source"])
        if source not in FIT_SOURCES:
            raise ValueError(f"unknown fit source: {source}")
        if source in grouped.setdefault(key, {}):
            raise ValueError(f"duplicate eval record for {key} source={source}")
        grouped[key][source] = row

    gap_by_key: Dict[Tuple, float] = {}
    pair_rows: List[Dict] = []
    for key, by_source in grouped.items():
        if set(by_source) != set(FIT_SOURCES):
            continue
        prefill = float(by_source["prefill"]["test_relative_frobenius_squared"])
        repeat = float(by_source["repeat"]["test_relative_frobenius_squared"])
        gap = prefill - repeat
        gap_by_key[key] = gap
        pair_rows.append(
            {
                **dict(zip(PAIR_KEYS, key)),
                "prefill_test_loss": prefill,
                "repeat_test_loss": repeat,
                "source_gap": gap,
                "repeat_better": gap > 0,
            }
        )

    enriched = []
    for row in eval_records:
        updated = dict(row)
        if row.get("status") == "success":
            key = tuple(row[field] for field in PAIR_KEYS)
            updated["source_gap"] = gap_by_key.get(key)
        enriched.append(updated)
    return enriched, pair_rows


def _median(values: Iterable[float]) -> float:
    tensor = torch.tensor(list(values), dtype=torch.float64)
    if tensor.numel() == 0:
        raise ValueError("cannot take median of an empty sequence")
    return float(tensor.median().item())


def _cluster_bootstrap_ci(
    rows: Sequence[Mapping],
    *,
    samples: int,
    seed: int,
) -> Tuple[Optional[float], Optional[float]]:
    if samples <= 0:
        return None, None
    by_article: Dict[int, List[float]] = {}
    for row in rows:
        by_article.setdefault(int(row["article_index"]), []).append(
            float(row["source_gap"])
        )
    article_ids = sorted(by_article)
    if not article_ids:
        return None, None
    rng = random.Random(seed)
    statistics = []
    for _ in range(samples):
        sampled = [rng.choice(article_ids) for _ in article_ids]
        values = [value for article in sampled for value in by_article[article]]
        statistics.append(_median(values))
    ordered = sorted(statistics)
    low_index = max(0, int(math.floor(0.025 * (len(ordered) - 1))))
    high_index = min(len(ordered) - 1, int(math.ceil(0.975 * (len(ordered) - 1))))
    return ordered[low_index], ordered[high_index]


def build_paired_summary(
    pair_rows: Sequence[Mapping],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 20260830,
) -> Tuple[List[Dict], Dict]:
    """Aggregate head-paired gaps and apply the pre-registered screening gate."""
    head_groups: Dict[Tuple, List[Mapping]] = {}
    head_group_fields = (
        "article_index",
        "article_id",
        "layer_id",
        "fit_seed",
        "query_count",
        "budget",
        "test_source",
    )
    for row in pair_rows:
        key = tuple(row[field] for field in head_group_fields)
        head_groups.setdefault(key, []).append(row)

    head_median_rows: List[Dict] = []
    for key, rows in sorted(head_groups.items()):
        values = [float(row["source_gap"]) for row in rows]
        head_median_rows.append(
            {
                "row_type": "article_layer_seed_head_median",
                **dict(zip(head_group_fields, key)),
                "num_kv_heads": len(rows),
                "source_gap": _median(values),
                "positive_head_fraction": sum(value > 0 for value in values)
                / len(values),
            }
        )

    cell_fields = ("layer_id", "query_count", "budget", "test_source")
    cell_groups: Dict[Tuple, List[Mapping]] = {}
    for row in head_median_rows:
        key = tuple(row[field] for field in cell_fields)
        cell_groups.setdefault(key, []).append(row)

    cell_rows: List[Dict] = []
    for cell_index, (key, rows) in enumerate(sorted(cell_groups.items())):
        values = [float(row["source_gap"]) for row in rows]
        ci_low, ci_high = _cluster_bootstrap_ci(
            rows,
            samples=bootstrap_samples,
            seed=bootstrap_seed + cell_index,
        )
        cell_rows.append(
            {
                "row_type": "layer_query_budget_test_summary",
                **dict(zip(cell_fields, key)),
                "num_article_seed_units": len(rows),
                "median_source_gap": _median(values),
                "positive_unit_fraction": sum(value > 0 for value in values)
                / len(values),
                "article_cluster_bootstrap_ci_low": ci_low,
                "article_cluster_bootstrap_ci_high": ci_high,
            }
        )

    question_cells = [row for row in cell_rows if row["test_source"] == "questionq_test"]
    question_positive = sum(row["median_source_gap"] > 0 for row in question_cells)
    test_cell_counts = {
        source: sum(row["test_source"] == source for row in cell_rows)
        for source in TEST_SOURCES
    }
    complete_default_matrix = (
        len(cell_rows) == 72
        and all(count == 24 for count in test_cell_counts.values())
        and all(int(row["num_kv_heads"]) == 8 for row in head_median_rows)
        and all(int(row["num_article_seed_units"]) == 6 for row in cell_rows)
    )
    per_m = {}
    for query_count in sorted({int(row["query_count"]) for row in question_cells}):
        rows = [row for row in question_cells if int(row["query_count"]) == query_count]
        per_m[str(query_count)] = {
            "positive_cells": sum(row["median_source_gap"] > 0 for row in rows),
            "total_cells": len(rows),
        }
    cross_source = {}
    for test_source in ("prefill_test", "repeat_test"):
        rows = [row for row in cell_rows if row["test_source"] == test_source]
        cross_source[test_source] = {
            "positive_cells": sum(row["median_source_gap"] > 0 for row in rows),
            "total_cells": len(rows),
        }

    question_gate = (
        complete_default_matrix
        and len(question_cells) == 24
        and question_positive >= 18
        and all(item["total_cells"] == 12 and item["positive_cells"] >= 9 for item in per_m.values())
        and len(per_m) == 2
    )
    cross_distribution_gate = all(
        item["total_cells"] > 0 and item["positive_cells"] > item["total_cells"] / 2
        for item in cross_source.values()
    )
    repeat_only = (
        not question_gate
        and cross_source["repeat_test"]["total_cells"] > 0
        and cross_source["repeat_test"]["positive_cells"]
        > cross_source["repeat_test"]["total_cells"] / 2
    )
    if question_gate and cross_distribution_gate:
        verdict = "repeat_generalization_direction_supported"
    elif repeat_only:
        verdict = "source_match_only"
    else:
        verdict = "h1_not_supported_in_screen"
    gate = {
        "verdict": verdict,
        "questionq_positive_cells": question_positive,
        "questionq_total_cells": len(question_cells),
        "questionq_gate": question_gate,
        "per_query_count": per_m,
        "cross_source_tests": cross_source,
        "cross_distribution_gate": cross_distribution_gate,
        "complete_default_matrix": complete_default_matrix,
        "test_cell_counts": test_cell_counts,
        "bootstrap_is_descriptive_only": True,
    }
    gate_row = {"row_type": "screening_verdict", **gate}
    return [*head_median_rows, *cell_rows, gate_row], gate
