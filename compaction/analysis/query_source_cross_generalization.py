"""Three-source frozen cross-generalization analysis for compact KV caches."""
from __future__ import annotations

import statistics
from typing import Mapping, Sequence

import torch

from compaction.analysis.query_value_regularization import (
    compact_design64,
    parameter_hash,
    tensor_hash,
)
from compaction.analysis.value_lsq_solvers import finite


EXPERIMENT_VERSION = 1
FIT_SOURCES = ("prefill", "repeat", "questionq")
TEST_SOURCES = ("prefill_test", "repeat_test", "questionq_test")
TEST_TO_FIT = {
    "prefill_test": "prefill",
    "repeat_test": "repeat",
    "questionq_test": "questionq",
}
UNIT_FIELDS = (
    "article_index",
    "article_id",
    "layer_id",
    "kv_head_id",
    "seed",
    "budget",
    "fit_query_count",
)


@torch.no_grad()
def evaluate_frozen_solution(
    *,
    state: Mapping,
    support,
    q_test: torch.Tensor,
    test_target: torch.Tensor,
    test_source: str,
    test_query_count: int,
    epsilon: float = 1e-12,
) -> dict:
    """Evaluate one transient Full-LS solution without changing fitted parameters."""
    if test_source not in TEST_SOURCES:
        raise ValueError(f"unknown test source: {test_source}")
    value = state["value"]
    record = dict(state["record"])
    if record.get("solver_family") != "full_ls":
        raise ValueError("cross-generalization accepts only the Full-LS solution")
    before = parameter_hash(support.keys, support.beta, value)
    if before != record.get("parameter_hash"):
        raise RuntimeError("fitted Support/beta/Value changed before test evaluation")
    q64 = q_test.detach().to(device="cpu", dtype=torch.float64).contiguous()
    target = test_target.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if q64.ndim != 2 or target.ndim != 2 or len(q64) != len(target):
        raise ValueError("test Q and teacher must be compatible rank-2 tensors")
    if len(q64) != int(test_query_count):
        raise ValueError("test Q count does not match the registered test budget")
    design = compact_design64(q64, support.keys, support.beta)
    residual = finite(design @ value - target, "cross-generalization residual")
    sse = float(residual.square().sum().item())
    energy = float(target.square().sum().item())
    after = parameter_hash(support.keys, support.beta, value)
    if after != before:
        raise RuntimeError("test evaluation mutated fitted Support/beta/Value")
    return {
        **{field: record[field] for field in UNIT_FIELDS},
        "fit_source": record["fit_source"],
        "test_source": test_source,
        "status": "success",
        "test_query_count": int(test_query_count),
        "test_q_hash": tensor_hash(q64),
        "test_design_hash": tensor_hash(design),
        "test_target_hash": tensor_hash(target),
        "test_residual_norm_fro": float(torch.linalg.vector_norm(residual).item()),
        "test_sse": sse,
        "test_target_energy": energy,
        "L_test": sse / (energy + epsilon),
        "parameter_hash": record["parameter_hash"],
        "parameter_hash_before_test": before,
        "parameter_hash_after_test": after,
        "test_refit": False,
    }


def _unit_test_key(row: Mapping) -> tuple:
    return tuple(str(row[field]) for field in UNIT_FIELDS) + (str(row["test_source"]),)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def build_regret_matrix(eval_records: Sequence[Mapping]) -> tuple[list[dict], int]:
    """Attach matched-source absolute/relative regret and validate shared tests."""
    grouped: dict[tuple, dict[str, Mapping]] = {}
    invalid_groups = 0
    for row in eval_records:
        if row.get("status") != "success":
            continue
        fit_source = str(row["fit_source"])
        test_source = str(row["test_source"])
        if fit_source not in FIT_SOURCES or test_source not in TEST_SOURCES:
            raise ValueError("unknown fit/test source")
        key = _unit_test_key(row)
        if fit_source in grouped.setdefault(key, {}):
            raise ValueError(f"duplicate fit source for unit/test {key}: {fit_source}")
        grouped[key][fit_source] = row

    output: list[dict] = []
    for key, by_source in sorted(grouped.items()):
        complete = set(by_source) == set(FIT_SOURCES)
        shared_q = len({row["test_q_hash"] for row in by_source.values()}) == 1
        shared_target = len({row["test_target_hash"] for row in by_source.values()}) == 1
        frozen = all(
            not _as_bool(row.get("test_refit"))
            and row.get("parameter_hash") == row.get("parameter_hash_before_test")
            == row.get("parameter_hash_after_test")
            for row in by_source.values()
        )
        matched_source = TEST_TO_FIT[key[-1]]
        valid = complete and shared_q and shared_target and frozen and matched_source in by_source
        if not valid:
            invalid_groups += 1
        matched_loss = float(by_source[matched_source]["L_test"]) if valid else None
        for fit_source, row in sorted(by_source.items()):
            loss = float(row["L_test"])
            absolute = loss - matched_loss if matched_loss is not None else None
            relative = (
                loss / matched_loss - 1.0
                if matched_loss is not None and matched_loss > 0.0
                else None
            )
            output.append(
                {
                    **dict(row),
                    "matched_fit_source": matched_source,
                    "matched_L_test": matched_loss,
                    "absolute_regret": absolute,
                    "relative_regret": relative,
                    "matched_source": fit_source == matched_source,
                    "shared_test_q": shared_q,
                    "shared_test_target": shared_target,
                    "frozen_parameters": frozen,
                    "numerically_valid": valid,
                }
            )
    return output, invalid_groups


def build_cell_summary(
    regret_records: Sequence[Mapping],
    *,
    failure_count: int,
    expected_fit_records: int,
    actual_fit_records: int,
    expected_eval_records: int,
    expected_heads: int = 8,
    expected_cells_per_target: int = 6,
    dominance_margin: float = 0.05,
) -> tuple[list[dict], str]:
    """Aggregate heads, then classify specialization versus universal QQ dominance."""
    groups: dict[tuple, list[Mapping]] = {}
    fields = (
        "article_index",
        "article_id",
        "layer_id",
        "seed",
        "budget",
        "fit_query_count",
        "test_source",
        "fit_source",
    )
    for row in regret_records:
        key = tuple(str(row[field]) for field in fields)
        groups.setdefault(key, []).append(row)

    loss_rows: list[dict] = []
    for key, rows in sorted(groups.items()):
        losses = [float(row["L_test"]) for row in rows]
        loss_rows.append(
            {
                "row_type": "article_layer_fit_test",
                **dict(zip(fields, key)),
                "num_heads": len(rows),
                "median_L_test": statistics.median(losses),
                "all_heads_numerically_valid": all(
                    _as_bool(row.get("numerically_valid")) for row in rows
                ),
            }
        )

    cell_groups: dict[tuple, dict[str, Mapping]] = {}
    cell_fields = (
        "article_index",
        "article_id",
        "layer_id",
        "seed",
        "budget",
        "fit_query_count",
        "test_source",
    )
    for row in loss_rows:
        key = tuple(str(row[field]) for field in cell_fields)
        cell_groups.setdefault(key, {})[str(row["fit_source"])] = row

    gate_rows: list[dict] = []
    specialization_counts = {source: 0 for source in TEST_SOURCES}
    qq_counts = {source: 0 for source in TEST_SOURCES}
    for key, by_source in sorted(cell_groups.items()):
        complete = set(by_source) == set(FIT_SOURCES)
        test_source = str(key[-1])
        matched_source = TEST_TO_FIT[test_source]
        losses = {
            source: float(row["median_L_test"])
            for source, row in by_source.items()
        }
        valid = complete and all(
            int(row["num_heads"]) == expected_heads
            and _as_bool(row["all_heads_numerically_valid"])
            for row in by_source.values()
        )

        def beats(winner: str, loser: str) -> bool:
            return (
                valid
                and losses[loser] > 0.0
                and 1.0 - losses[winner] / losses[loser] >= dominance_margin
            )

        specialization = valid and all(
            beats(matched_source, other)
            for other in FIT_SOURCES
            if other != matched_source
        )
        qq_dominant = valid and all(
            beats("questionq", other) for other in FIT_SOURCES if other != "questionq"
        )
        specialization_counts[test_source] += int(specialization)
        qq_counts[test_source] += int(qq_dominant)
        gate_rows.append(
            {
                "row_type": "article_layer_target_gate",
                **dict(zip(cell_fields, key)),
                "matched_fit_source": matched_source,
                "prefill_median_L": losses.get("prefill"),
                "repeat_median_L": losses.get("repeat"),
                "questionq_median_L": losses.get("questionq"),
                "dominance_margin": dominance_margin,
                "specialization_cell_pass": specialization,
                "questionq_dominant_cell_pass": qq_dominant,
                "numerically_valid": valid,
            }
        )

    expected_loss_rows = expected_cells_per_target * len(TEST_SOURCES) * len(FIT_SOURCES)
    expected_gate_rows = expected_cells_per_target * len(TEST_SOURCES)
    complete = (
        failure_count == 0
        and actual_fit_records == expected_fit_records
        and len(regret_records) == expected_eval_records
        and len(loss_rows) == expected_loss_rows
        and len(gate_rows) == expected_gate_rows
        and all(row["numerically_valid"] for row in gate_rows)
        and all(
            sum(row["test_source"] == source for row in gate_rows)
            == expected_cells_per_target
            for source in TEST_SOURCES
        )
    )
    required = 4
    specialization = complete and all(
        specialization_counts[source] >= required for source in TEST_SOURCES
    )
    qq_universal = complete and all(
        qq_counts[source] >= required for source in TEST_SOURCES
    )
    if not complete:
        verdict = "incomplete"
    elif specialization:
        verdict = "source_specialization_supported"
    elif qq_universal:
        verdict = "questionq_universally_dominant"
    else:
        verdict = "mixed_cross_generalization_pattern"
    verdict_row = {
        "row_type": "verdict",
        "verdict": verdict,
        "complete": complete,
        "dominance_margin": dominance_margin,
        "required_cells_per_target": required,
        "expected_cells_per_target": expected_cells_per_target,
        "prefill_specialization_cells": specialization_counts["prefill_test"],
        "repeat_specialization_cells": specialization_counts["repeat_test"],
        "questionq_specialization_cells": specialization_counts["questionq_test"],
        "prefill_questionq_dominant_cells": qq_counts["prefill_test"],
        "repeat_questionq_dominant_cells": qq_counts["repeat_test"],
        "questionq_questionq_dominant_cells": qq_counts["questionq_test"],
        "expected_fit_records": expected_fit_records,
        "actual_fit_records": actual_fit_records,
        "expected_eval_records": expected_eval_records,
        "actual_eval_records": len(regret_records),
        "failure_count": failure_count,
    }
    return [*loss_rows, *gate_rows, verdict_row], verdict
