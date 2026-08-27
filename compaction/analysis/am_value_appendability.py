"""Strict-prefix Value appendability audit for Attention Matching.

One maximum-budget AM-OMP trajectory supplies a single ordered Key/beta
representation.  Every lower budget uses that representation's direct prefix;
only Value is independently refit for the fixed-routing oracle.  The audit
then freezes the lower-prefix Value and asks whether suffix Values alone can
recover the higher-budget oracle.

This is an attention-output mechanism diagnostic.  It does not select Keys,
refit beta by budget, optimize a joint cache, or make a downstream claim.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    compact_design,
    teacher_output,
)
from compaction.analysis.value_projection import (
    DEFAULT_RANK_RTOL,
    FrozenPrefixExtension,
    fit_frozen_prefix_extension,
    matrix_svd_stats,
    projection_oracle,
)


DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS: Tuple[int, ...] = (
    32,
    64,
    96,
    128,
    160,
    224,
    256,
)
# These are the checkpoint updates that reproduce the current maximum-budget
# AM-OMP trajectory.  The checkpoint beta influences later OMP selection, so
# the schedule is part of the frozen K/beta source rather than a reporting grid.
DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS: Tuple[int, ...] = (
    *tuple(range(2, 33)),
    *tuple(range(36, 257, 4)),
)


@dataclass(frozen=True)
class AMValueAppendabilityConfig:
    """Pre-registered controls for one fixed-K/beta appendability audit."""

    budgets: Tuple[int, ...] = DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS
    trajectory_checkpoint_budgets: Optional[Tuple[int, ...]] = None
    include_maximum_anchor_transitions: bool = True
    epsilon: float = 1e-12
    rank_rtol: float = DEFAULT_RANK_RTOL

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if len(budgets) < 2 or any(value <= 1 for value in budgets):
            raise ValueError("appendability budgets must contain two values larger than one")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("appendability budgets must be strictly increasing")
        if not math.isfinite(float(self.epsilon)) or float(self.epsilon) <= 0.0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(float(self.rank_rtol)) or float(self.rank_rtol) <= 0.0:
            raise ValueError("rank_rtol must be finite and positive")
        maximum_budget = budgets[-1]
        if self.trajectory_checkpoint_budgets is None:
            checkpoints = (
                DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS
                if (
                    maximum_budget == DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS[-1]
                    and set(budgets).issubset(DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS)
                )
                else tuple(sorted({*budgets, maximum_budget}))
            )
        else:
            checkpoints = tuple(int(value) for value in self.trajectory_checkpoint_budgets)
        if not checkpoints or any(value <= 1 for value in checkpoints):
            raise ValueError("trajectory checkpoint budgets must be positive")
        if any(left >= right for left, right in zip(checkpoints, checkpoints[1:])):
            raise ValueError("trajectory checkpoint budgets must be strictly increasing")
        if checkpoints[-1] != maximum_budget:
            raise ValueError("trajectory checkpoints must end at the maximum audit budget")
        if not set(budgets).issubset(checkpoints):
            raise ValueError("trajectory checkpoints must contain every audit budget")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "trajectory_checkpoint_budgets", checkpoints)


@dataclass
class AMValueAppendabilityResult:
    """Scalar records plus runtime-only ordered support provenance."""

    fit_records: List[Dict]
    test_records: List[Dict]
    failures: List[Dict]
    diagnostics: Dict
    ordered_indices: Tuple[int, ...] = field(repr=False)


@dataclass
class _TransitionState:
    """Frozen Q-fit state retained only until held-out evaluation completes."""

    fit_record: Dict
    from_budget: int
    to_budget: int
    transition_kind: str
    keys: torch.Tensor = field(repr=False)
    beta: torch.Tensor = field(repr=False)
    high_value: torch.Tensor = field(repr=False)
    frozen_value: torch.Tensor = field(repr=False)
    snapshots: Tuple[torch.Tensor, ...] = field(repr=False)


class AMValueAppendabilityError(RuntimeError):
    """A structured, unit-fatal appendability audit error."""

    def __init__(self, failure_code: str, message: str, details: Mapping[str, object]):
        super().__init__(message)
        self.failure_code = str(failure_code)
        self.details = {"failure_code": self.failure_code, **dict(details)}


def _transition_pairs(config: AMValueAppendabilityConfig) -> Tuple[Tuple[int, int, str], ...]:
    seen = set()
    result: List[Tuple[int, int, str]] = []

    def add(from_budget: int, to_budget: int, kind: str) -> None:
        key = (int(from_budget), int(to_budget))
        if key not in seen:
            seen.add(key)
            result.append((key[0], key[1], kind))

    for left, right in zip(config.budgets, config.budgets[1:]):
        add(left, right, "adjacent")
    if config.include_maximum_anchor_transitions:
        maximum_budget = config.budgets[-1]
        for budget in config.budgets[:-1]:
            add(budget, maximum_budget, "maximum_anchor")
    return tuple(result)


def _relative(value: float, scale: float, epsilon: float) -> float:
    return float(value) / max(float(scale), float(epsilon))


def _matrix_record_fields(prefix: str, matrix: torch.Tensor, config: AMValueAppendabilityConfig) -> Dict[str, object]:
    stats = matrix_svd_stats(matrix, config.epsilon, config.rank_rtol)
    return {
        f"{prefix}_rows": int(matrix.shape[0]),
        f"{prefix}_columns": int(matrix.shape[1]),
        f"{prefix}_numerical_rank": int(stats["numerical_rank"]),
        f"{prefix}_rank_cutoff": float(stats["rank_cutoff"]),
        f"{prefix}_sigma_max": float(stats["sigma_max"]),
        f"{prefix}_sigma_min_positive": float(stats["sigma_min_positive"]),
        f"{prefix}_full_column_rank": bool(stats["full_column_rank"]),
    }


def _frozen_unchanged(
    snapshots: Sequence[torch.Tensor], current: Sequence[torch.Tensor]
) -> bool:
    return len(snapshots) == len(current) and all(
        torch.equal(snapshot, value) for snapshot, value in zip(snapshots, current)
    )


def _target_cache(problem: DualBudgetProblem) -> Tuple[Tuple[torch.Tensor, ...], ...]:
    """Materialize FullKV Q-test targets only after all fit states freeze."""

    return tuple(
        tuple(
            teacher_output(
                group.queries[local_head],
                problem.full_k,
                problem.full_v,
                attention_bias=None,
            ).detach()
            for local_head in range(len(group.query_head_indices))
        )
        for group in problem.test_query_groups
    )


def _test_record(
    problem: DualBudgetProblem,
    state: _TransitionState,
    targets: Tuple[Tuple[torch.Tensor, ...], ...],
    epsilon: float,
) -> Dict:
    high_sse = 0.0
    frozen_sse = 0.0
    target_sse = 0.0
    query_count = 0
    question_ids = set()
    query_head_ids = set()
    for group_index, group in enumerate(problem.test_query_groups):
        question_ids.add(str(group.question_id))
        for local_head, query_head_id in enumerate(group.query_head_indices):
            query_head_ids.add(int(query_head_id))
            queries = group.queries[local_head]
            target = targets[group_index][local_head]
            design = compact_design(queries, state.keys, state.beta).double()
            high_prediction = design @ state.high_value
            frozen_prediction = design @ state.frozen_value
            high_sse += float((high_prediction - target.double()).square().sum().item())
            frozen_sse += float(
                (frozen_prediction - target.double()).square().sum().item()
            )
            target_sse += float(target.double().square().sum().item())
            query_count += int(queries.shape[0])
    raw_tax = frozen_sse - high_sse
    return {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "from_budget": state.from_budget,
        "to_budget": state.to_budget,
        "transition_kind": state.transition_kind,
        "full_free_value_oracle_test_sse": high_sse if query_count else None,
        "frozen_prefix_extension_test_sse": frozen_sse if query_count else None,
        # Unlike the Q-fit tax, this is intentionally signed: the two Values
        # were fitted on Q-fit, so held-out ordering need not be non-negative.
        "rewrite_tax_test_sse": raw_tax if query_count else None,
        "rewrite_tax_test_raw_sse": raw_tax if query_count else None,
        "rewrite_tax_test_relative_target": (
            _relative(raw_tax, target_sse, epsilon) if query_count else None
        ),
        "test_target_sse": target_sse if query_count else None,
        "num_test_queries": query_count,
        "num_test_questions": len(question_ids),
        "num_test_query_heads": len(query_head_ids),
        "qtest_status": "resolved" if query_count else "unavailable_empty_test_queries",
        "qtest_used_for_fitting": False,
    }


def _record_has_tensor(record: Mapping[str, object]) -> bool:
    return any(isinstance(value, torch.Tensor) for value in record.values())


def run_am_value_appendability_audit(
    problem: DualBudgetProblem,
    omp: OMPCompaction,
    config: AMValueAppendabilityConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> AMValueAppendabilityResult:
    """Measure suffix-only Value extension tax on one frozen AM-OMP trajectory."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    maximum_budget = config.budgets[-1]
    if maximum_budget > int(problem.full_k.shape[0]):
        raise AMValueAppendabilityError(
            "maximum_budget_exceeds_context",
            "maximum appendability budget exceeds FullKV token count",
            {"maximum_budget": maximum_budget, "context_tokens": int(problem.full_k.shape[0])},
        )
    if int(problem.q_fit.shape[0]) < maximum_budget:
        raise AMValueAppendabilityError(
            "qfit_rows_below_maximum_budget",
            "Q-fit query count is smaller than the maximum appendability budget",
            {"maximum_budget": maximum_budget, "q_fit_rows": int(problem.q_fit.shape[0])},
        )
    if omp.drop_key_beta_cutoff is not None:
        raise AMValueAppendabilityError(
            "omp_key_dropping_enabled",
            "appendability requires a non-dropping maximum OMP prefix trajectory",
            {"drop_key_beta_cutoff": omp.drop_key_beta_cutoff},
        )

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    target_sse = float(y_fit.double().square().sum().item())
    report(
        "selecting frozen maximum AM-OMP trajectory "
        f"through {len(config.trajectory_checkpoint_budgets)} checkpoints "
        f"({config.trajectory_checkpoint_budgets[0]}->{maximum_budget})"
    )
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(config.trajectory_checkpoint_budgets),
        problem.attention_bias_fit,
    )
    maximum_checkpoint = checkpoints[maximum_budget]
    ordered_indices = tuple(int(value) for value in maximum_checkpoint["indices"])
    ordered_keys = maximum_checkpoint["keys"].detach().float().clone()
    maximum_beta = maximum_checkpoint["beta"].detach().float().clone()
    if len(ordered_indices) != maximum_budget or ordered_keys.shape[0] != maximum_budget:
        raise AMValueAppendabilityError(
            "maximum_checkpoint_width_mismatch",
            "maximum OMP checkpoint does not have the requested width",
            {
                "maximum_budget": maximum_budget,
                "indices": len(ordered_indices),
                "key_rows": int(ordered_keys.shape[0]),
            },
        )
    if maximum_beta.ndim != 1 or maximum_beta.shape[0] != maximum_budget:
        raise AMValueAppendabilityError(
            "maximum_beta_width_mismatch",
            "maximum OMP beta must be a one-dimensional maximum prefix",
            {"maximum_budget": maximum_budget, "beta_shape": list(maximum_beta.shape)},
        )
    support_prefix_exact = True
    for budget in config.budgets:
        checkpoint = checkpoints[budget]
        checkpoint_keys = checkpoint["keys"].detach().float()
        support_prefix_exact = support_prefix_exact and (
            tuple(int(value) for value in checkpoint["indices"])
            == ordered_indices[:budget]
            and torch.equal(checkpoint_keys, ordered_keys[:budget])
        )
    if not support_prefix_exact:
        raise AMValueAppendabilityError(
            "omp_support_not_exact_prefix",
            "requested OMP checkpoints are not exact prefixes of the maximum order",
            {"budgets": list(config.budgets)},
        )

    states: List[_TransitionState] = []
    fit_records: List[Dict] = []
    for position, (from_budget, to_budget, transition_kind) in enumerate(
        _transition_pairs(config), start=1
    ):
        low_keys = ordered_keys[:from_budget]
        high_keys = ordered_keys[:to_budget]
        low_beta = maximum_beta[:from_budget]
        high_beta = maximum_beta[:to_budget]
        routing_low = compact_design(problem.q_fit, low_keys, low_beta).double()
        routing_high = compact_design(problem.q_fit, high_keys, high_beta).double()
        routing_old = routing_high[:, :from_budget]
        routing_new = routing_high[:, from_budget:to_budget]
        low_oracle = projection_oracle(
            routing_low, y_fit, config.epsilon, config.rank_rtol
        )
        extension: FrozenPrefixExtension = fit_frozen_prefix_extension(
            routing_old,
            routing_new,
            low_oracle.value,
            y_fit,
            config.epsilon,
            config.rank_rtol,
        )
        if not torch.equal(extension.combined_value[:from_budget], low_oracle.value):
            raise RuntimeError("frozen low Value changed while fitting suffix Values")
        suffix_mass = routing_new.sum(dim=1)
        routing_deformation = float((routing_old - routing_low).norm().item()) / max(
            float(routing_low.norm().item()), config.epsilon
        )
        routing_deformation_absolute = float((routing_old - routing_low).norm().item())
        rerouting_sse = float(
            ((routing_old - routing_low) @ low_oracle.value).square().sum().item()
        )
        record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "from_budget": from_budget,
            "to_budget": to_budget,
            "transition_kind": transition_kind,
            "maximum_budget": maximum_budget,
            "routing_beta_source": "maximum_budget_omp_checkpoint_prefix",
            "value_oracle_scope": "fixed_maximum_omp_key_beta_path",
            "projection_solver": "fp64_truncated_svd",
            "ridge": 0.0,
            "epsilon": float(config.epsilon),
            "rank_rtol": float(config.rank_rtol),
            "support_prefix_exact": True,
            "maximum_beta_prefix_used": True,
            "target_sse": target_sse,
            "l_low_value_oracle_sse": low_oracle.loss_sse,
            "l_high_value_oracle_sse": extension.full_oracle.loss_sse,
            "l_freeze_sse": extension.frozen_loss_sse,
            "frozen_residual_projection_sse": extension.residual_projection_loss_sse,
            "frozen_residual_projection_identity_error_sse": abs(
                extension.frozen_loss_sse - extension.residual_projection_loss_sse
            ),
            "rewrite_tax_raw_sse": extension.rewrite_tax_raw_sse,
            "rewrite_tax_sse": extension.rewrite_tax_sse,
            "rewrite_tax_relative_target": _relative(
                extension.rewrite_tax_sse, target_sse, config.epsilon
            ),
            "rewrite_tax_nonnegative_tolerance": extension.nonnegative_tolerance,
            "suffix_mass_mean": float(suffix_mass.mean().item()),
            "suffix_mass_std": float(suffix_mass.std(unbiased=False).item()),
            "suffix_mass_min": float(suffix_mass.min().item()),
            "suffix_mass_max": float(suffix_mass.max().item()),
            "old_routing_deformation_frobenius": routing_deformation_absolute,
            "old_routing_deformation_relative_frobenius": routing_deformation,
            "old_value_rerouting_sse": rerouting_sse,
            "old_value_rerouting_relative_target": _relative(
                rerouting_sse, target_sse, config.epsilon
            ),
            "frozen_prefix_value_exact": True,
            "qtest_used_for_fitting": False,
            **_matrix_record_fields("low_routing", routing_low, config),
            **_matrix_record_fields("high_old_routing", routing_old, config),
            **_matrix_record_fields("high_new_routing", routing_new, config),
            **_matrix_record_fields("high_routing", routing_high, config),
        }
        fit_records.append(record)
        states.append(
            _TransitionState(
                fit_record=record,
                from_budget=from_budget,
                to_budget=to_budget,
                transition_kind=transition_kind,
                keys=high_keys.detach().clone(),
                beta=high_beta.detach().clone(),
                high_value=extension.full_oracle.value.detach().clone(),
                frozen_value=extension.combined_value.detach().clone(),
                snapshots=(
                    high_keys.detach().clone(),
                    high_beta.detach().clone(),
                    extension.full_oracle.value.detach().clone(),
                    extension.combined_value.detach().clone(),
                ),
            )
        )
        report(
            f"fit transition {position}/{len(_transition_pairs(config))} "
            f"{from_budget}->{to_budget} ({transition_kind})"
        )

    # No test query is materialized until every Value solve above has frozen.
    targets = _target_cache(problem)
    test_records: List[Dict] = []
    frozen_tensors_unchanged = True
    for state in states:
        test = _test_record(problem, state, targets, config.epsilon)
        unchanged = _frozen_unchanged(
            state.snapshots,
            (state.keys, state.beta, state.high_value, state.frozen_value),
        )
        frozen_tensors_unchanged = frozen_tensors_unchanged and unchanged
        state.fit_record["frozen_tensors_unchanged"] = unchanged
        test_records.append(
            {
                **test,
                "rewrite_tax_relative_target": state.fit_record[
                    "rewrite_tax_relative_target"
                ],
                "rewrite_tax_fit_raw_sse": state.fit_record["rewrite_tax_raw_sse"],
                "rewrite_tax_sse": state.fit_record["rewrite_tax_sse"],
                "rewrite_tax_fit_relative_target": state.fit_record[
                    "rewrite_tax_relative_target"
                ],
                "l_high_value_oracle_sse": state.fit_record[
                    "l_high_value_oracle_sse"
                ],
                "l_freeze_sse": state.fit_record["l_freeze_sse"],
                "frozen_tensors_unchanged": unchanged,
            }
        )

    if any(_record_has_tensor(row) for row in fit_records + test_records):
        raise RuntimeError("appendability audit attempted to emit a Tensor record field")
    diagnostics = {
        "maximum_budget": maximum_budget,
        "budgets": list(config.budgets),
        "trajectory_checkpoint_budgets": list(config.trajectory_checkpoint_budgets),
        "transition_count": len(states),
        "support_prefix_exact": support_prefix_exact,
        "maximum_beta_prefix_contract": True,
        "qtest_used_for_fitting": False,
        "frozen_tensors_unchanged": frozen_tensors_unchanged,
        "fit_record_count": len(fit_records),
        "test_record_count": len(test_records),
        "scalar_records_only": True,
    }
    return AMValueAppendabilityResult(
        fit_records=fit_records,
        test_records=test_records,
        failures=[],
        diagnostics=diagnostics,
        ordered_indices=ordered_indices,
    )


def _as_int(value: object) -> int:
    return int(float(value))


def _as_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _bootstrap_seed(key: Tuple[object, ...]) -> int:
    encoded = "|".join(str(value) for value in key).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _bootstrap_median_interval(
    values: Sequence[float],
    replicates: int,
    seed: int,
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    samples = [
        median([values[rng.randrange(len(values))] for _ in range(len(values))])
        for _ in range(replicates)
    ]
    samples.sort()
    lower_index = int(math.floor(0.025 * (replicates - 1)))
    upper_index = int(math.ceil(0.975 * (replicates - 1)))
    return samples[lower_index], median(samples), samples[upper_index]


def build_appendability_article_summary(
    test_records: Iterable[Mapping[str, object]],
    *,
    bootstrap_replicates: int = 10_000,
    expected_seed_count: Optional[int] = None,
    expected_kv_head_count: Optional[int] = None,
) -> List[Dict]:
    """Aggregate head -> seed -> article and bootstrap article-level tax medians."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if expected_seed_count is not None and expected_seed_count <= 0:
        raise ValueError("expected_seed_count must be positive when provided")
    if expected_kv_head_count is not None and expected_kv_head_count <= 0:
        raise ValueError("expected_kv_head_count must be positive when provided")
    per_seed: Dict[Tuple[object, ...], List[Mapping[str, object]]] = {}
    for row in test_records:
        test_tax = _as_float(row.get("rewrite_tax_test_relative_target"))
        fit_tax = _as_float(row.get("rewrite_tax_relative_target"))
        if test_tax is None or fit_tax is None:
            continue
        try:
            key = (
                row.get("dataset_index", row.get("sample_id")),
                str(row.get("sample_id", "")),
                _as_int(row.get("layer_id")),
                _as_int(row.get("from_budget")),
                _as_int(row.get("to_budget")),
                str(row.get("transition_kind", "")),
                _as_int(row.get("fit_seed", 0)),
            )
        except (TypeError, ValueError):
            continue
        per_seed.setdefault(key, []).append(row)

    seed_rows_out: List[Dict] = []
    article_rows: List[Dict] = []
    by_article: Dict[Tuple[object, ...], List[Dict]] = {}
    for key, rows in sorted(per_seed.items()):
        fit_values = [_as_float(row.get("rewrite_tax_relative_target")) for row in rows]
        test_values = [
            _as_float(row.get("rewrite_tax_test_relative_target")) for row in rows
        ]
        fit_numbers = [value for value in fit_values if value is not None]
        test_numbers = [value for value in test_values if value is not None]
        if not fit_numbers or not test_numbers:
            continue
        article_key = key[:-1]
        row = {
            "summary_level": "seed_head_median",
            "dataset_index": key[0],
            "sample_id": key[1],
            "layer_id": key[2],
            "from_budget": key[3],
            "to_budget": key[4],
            "transition_kind": key[5],
            "fit_seed": key[6],
            "kv_head_count": len(rows),
            "kv_head_count_expected": expected_kv_head_count,
            "kv_head_count_complete": (
                expected_kv_head_count is None
                or len(rows) == expected_kv_head_count
            ),
            "head_median_rewrite_tax_fit_relative": median(fit_numbers),
            "head_median_rewrite_tax_test_relative": median(test_numbers),
        }
        seed_rows_out.append(row)
        by_article.setdefault(article_key, []).append(row)

    bootstrap_groups: Dict[Tuple[object, ...], List[Dict]] = {}
    for article_key, seed_rows in sorted(by_article.items()):
        article_row = {
            "summary_level": "article_seed_median",
            "dataset_index": article_key[0],
            "sample_id": article_key[1],
            "layer_id": article_key[2],
            "from_budget": article_key[3],
            "to_budget": article_key[4],
            "transition_kind": article_key[5],
            "seed_count": len(seed_rows),
            "seed_count_expected": expected_seed_count,
            "seed_count_complete": (
                expected_seed_count is None or len(seed_rows) == expected_seed_count
            ),
            "all_seed_head_groups_complete": all(
                bool(row["kv_head_count_complete"]) for row in seed_rows
            ),
            "article_median_rewrite_tax_fit_relative": median(
                [float(row["head_median_rewrite_tax_fit_relative"]) for row in seed_rows]
            ),
            "article_median_rewrite_tax_test_relative": median(
                [float(row["head_median_rewrite_tax_test_relative"]) for row in seed_rows]
            ),
        }
        article_rows.append(article_row)
        if bool(article_row["seed_count_complete"]) and bool(
            article_row["all_seed_head_groups_complete"]
        ):
            bootstrap_key = article_key[2:]
            bootstrap_groups.setdefault(bootstrap_key, []).append(article_row)

    bootstrap_rows: List[Dict] = []
    for key, rows in sorted(bootstrap_groups.items()):
        values = [float(row["article_median_rewrite_tax_test_relative"]) for row in rows]
        lower, center, upper = _bootstrap_median_interval(
            values, bootstrap_replicates, _bootstrap_seed(key)
        )
        bootstrap_rows.append(
            {
                "summary_level": "article_bootstrap",
                "bootstrap_unit": "paired_article_freeze_vs_value_oracle",
                "layer_id": key[0],
                "from_budget": key[1],
                "to_budget": key[2],
                "transition_kind": key[3],
                "article_count": len(rows),
                "bootstrap_replicates": bootstrap_replicates,
                "article_median_rewrite_tax_test_relative": median(values),
                "bootstrap_median_p025": lower,
                "bootstrap_median_p500": center,
                "bootstrap_median_p975": upper,
                "qtest_failure_ci_lower_positive": lower > 0.0,
                "article_count_meets_confirmation_protocol": len(rows) >= 5,
                "mechanism_failure_confirmed": len(rows) >= 5 and lower > 0.0,
            }
        )
    return seed_rows_out + article_rows + bootstrap_rows


__all__ = [
    "AMValueAppendabilityConfig",
    "AMValueAppendabilityError",
    "AMValueAppendabilityResult",
    "DEFAULT_AM_VALUE_APPENDABILITY_BUDGETS",
    "DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS",
    "build_appendability_article_summary",
    "run_am_value_appendability_audit",
]
