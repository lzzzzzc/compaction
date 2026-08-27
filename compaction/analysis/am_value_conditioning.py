"""Minimal controlled Value-conditioning audit for AM-OMP prefixes.

The audit keeps one AM-OMP support/beta/routing realization fixed and perturbs
only the Q-fit attention-output target.  It is deliberately separate from the
refit-stability audit: no prefix-compatibility loss is formed here, and no
regularizer or solver fallback is permitted for the perturbed Value solves.

All public results contain scalar or text values only.  Keys, beta, routing,
targets, perturbations, SVD factors, and Values stay local to the call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    compact_design,
    teacher_output,
)


DEFAULT_AM_VALUE_CONDITIONING_BUDGETS: Tuple[int, ...] = (
    32,
    64,
    96,
    128,
    160,
    224,
    256,
)
DEFAULT_NOISE_LEVELS: Tuple[float, ...] = (1e-6, 1e-4)
DEFAULT_NOISE_SEEDS: Tuple[int, ...] = (0, 1, 2)
# OMP checkpoints are not passive observations: an exact checkpoint beta is
# fed back into the next OMP step.  Reproducing a source trajectory therefore
# requires retaining its full checkpoint schedule, not just requested cells.
DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS: Tuple[int, ...] = (
    *tuple(range(2, 33)),
    *tuple(range(36, 257, 4)),
)

STORED_DESIGN_RANK_INTERPRETATION = (
    "FP64 SVD isolates the conditioning of the stored production FP32 design "
    "matrix from solver arithmetic. Its numerical rank is not interpreted as "
    "the physically identifiable rank of the original FP32 computation."
)


@dataclass(frozen=True)
class AMValueConditioningConfig:
    """Pre-registered controls for one frozen AM-OMP conditioning audit."""

    budgets: Tuple[int, ...] = DEFAULT_AM_VALUE_CONDITIONING_BUDGETS
    noise_levels: Tuple[float, ...] = DEFAULT_NOISE_LEVELS
    noise_seeds: Tuple[int, ...] = DEFAULT_NOISE_SEEDS
    # A selected cell can be evaluated at one budget while its OMP order is
    # still generated through this larger maximum prefix.
    trajectory_maximum_budget: Optional[int] = None
    trajectory_checkpoint_budgets: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        noise_levels = tuple(float(value) for value in self.noise_levels)
        noise_seeds = tuple(int(value) for value in self.noise_seeds)
        if not budgets or any(value <= 0 for value in budgets):
            raise ValueError("conditioning budgets must be non-empty and positive")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("conditioning budgets must be strictly increasing")
        if not noise_levels or any(
            not math.isfinite(value) or value <= 0 for value in noise_levels
        ):
            raise ValueError("noise_levels must be finite and positive")
        if not noise_seeds or len(set(noise_seeds)) != len(noise_seeds):
            raise ValueError("noise_seeds must be non-empty and unique")
        trajectory_maximum_budget = (
            budgets[-1]
            if self.trajectory_maximum_budget is None
            else int(self.trajectory_maximum_budget)
        )
        if trajectory_maximum_budget < budgets[-1]:
            raise ValueError("trajectory_maximum_budget must cover every audit budget")
        if self.trajectory_checkpoint_budgets is None:
            checkpoint_budgets = (
                DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS
                if (
                    trajectory_maximum_budget
                    == DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS[-1]
                    and set(budgets).issubset(DEFAULT_TRAJECTORY_CHECKPOINT_BUDGETS)
                )
                else tuple(sorted({*budgets, trajectory_maximum_budget}))
            )
        else:
            checkpoint_budgets = tuple(
                int(value) for value in self.trajectory_checkpoint_budgets
            )
        if not checkpoint_budgets or any(value <= 0 for value in checkpoint_budgets):
            raise ValueError("trajectory_checkpoint_budgets must be non-empty and positive")
        if any(left >= right for left, right in zip(checkpoint_budgets, checkpoint_budgets[1:])):
            raise ValueError("trajectory_checkpoint_budgets must be strictly increasing")
        if checkpoint_budgets[-1] != trajectory_maximum_budget:
            raise ValueError(
                "trajectory_checkpoint_budgets must end at trajectory_maximum_budget"
            )
        if not set(budgets).issubset(checkpoint_budgets):
            raise ValueError("trajectory_checkpoint_budgets must contain every audit budget")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "noise_levels", noise_levels)
        object.__setattr__(self, "noise_seeds", noise_seeds)
        object.__setattr__(self, "trajectory_maximum_budget", trajectory_maximum_budget)
        object.__setattr__(self, "trajectory_checkpoint_budgets", checkpoint_budgets)


@dataclass
class AMValueConditioningResult:
    """Scalar records and runtime-only information for one article/layer/head."""

    conditioning_records: List[Dict]
    target_perturbation_records: List[Dict]
    failures: List[Dict]
    diagnostics: Dict
    ordered_indices: Tuple[int, ...] = field(repr=False)


class AMValueConditioningError(RuntimeError):
    """Structured fatal input/trajectory error for a conditioning unit."""

    def __init__(self, failure_code: str, message: str, details: Mapping[str, object]):
        super().__init__(message)
        self.failure_code = str(failure_code)
        self.details = {"failure_code": self.failure_code, **dict(details)}


@dataclass(frozen=True)
class _StoredDesignFactor:
    """Runtime-only FP64 factorization of a stored FP32 routing design."""

    left: torch.Tensor = field(repr=False)
    singular_values: torch.Tensor = field(repr=False)
    right: torch.Tensor = field(repr=False)
    numerical_rank: int
    numerical_rank_cutoff: float
    sigma_max: float
    sigma_min_positive: float
    condition_number: Optional[float]
    rows: int
    columns: int

    def solve(self, target: torch.Tensor) -> torch.Tensor:
        target64 = target.detach().double()
        if target64.ndim != 2 or target64.shape[0] != self.rows:
            raise ValueError("FP64 SVD target has incompatible shape")
        if not bool(torch.isfinite(target64).all().item()):
            raise AMValueConditioningError(
                "solver_nonfinite_input",
                "FP64 SVD solver received a non-finite target",
                {"design_rows": self.rows, "design_columns": self.columns},
            )
        if self.numerical_rank == 0:
            return torch.zeros(
                (self.columns, target64.shape[1]),
                device=target64.device,
                dtype=torch.float64,
            )
        retained = self.singular_values[: self.numerical_rank]
        left = self.left[:, : self.numerical_rank]
        right = self.right[: self.numerical_rank, :]
        return right.T @ ((left.T @ target64) / retained.unsqueeze(1))


@dataclass(frozen=True)
class _HeldoutPair:
    question_id: str
    design: torch.Tensor = field(repr=False)
    target: torch.Tensor = field(repr=False)


def _optional_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: object) -> int:
    return int(float(value))


def select_conditioning_strata(
    budget_records: Iterable[Mapping[str, object]],
    *,
    budgets: Sequence[int] = DEFAULT_AM_VALUE_CONDITIONING_BUDGETS,
    layer_ids: Optional[Sequence[int]] = None,
    kv_head_ids: Optional[Sequence[int]] = None,
    source_fit_seed: int = 0,
    condition_field: str = "routing_design_condition_number",
) -> List[Dict[str, object]]:
    """Select one low- and high-condition article for each fixed stratum.

    Selection is strictly based on already written Q-fit scalar records.  It
    never examines Q-test metrics or reuses a Value result from the source run.
    Unavailable strata receive an explicit manifest row rather than silently
    disappearing, so the eventual sample size remains auditable.
    """

    wanted_budgets = {int(value) for value in budgets}
    wanted_layers = None if layer_ids is None else {int(value) for value in layer_ids}
    wanted_heads = None if kv_head_ids is None else {int(value) for value in kv_head_ids}
    grouped: Dict[Tuple[int, int, int], Dict[int, Dict[str, object]]] = {}
    for raw in budget_records:
        try:
            budget = _integer(raw.get("budget"))
            layer_id = _integer(raw.get("layer_id"))
            kv_head_id = _integer(raw.get("kv_head_id"))
            dataset_index = _integer(raw.get("dataset_index"))
            fit_seed = _integer(raw.get("fit_seed", 0))
        except (TypeError, ValueError):
            continue
        if (
            budget not in wanted_budgets
            or fit_seed != int(source_fit_seed)
            or (wanted_layers is not None and layer_id not in wanted_layers)
            or (wanted_heads is not None and kv_head_id not in wanted_heads)
        ):
            continue
        condition = _optional_float(raw.get(condition_field))
        if condition is None or condition <= 0:
            continue
        key = (budget, layer_id, kv_head_id)
        candidate = {
            "dataset_index": dataset_index,
            "source_sample_id": str(raw.get("sample_id", "")),
            "source_fit_seed": fit_seed,
            "source_condition_number": condition,
            "source_numerical_rank": _optional_float(
                raw.get("routing_design_numerical_rank")
            ),
            "source_rank_deficit": _optional_float(
                raw.get("routing_design_rank_deficit")
            ),
        }
        by_article = grouped.setdefault(key, {})
        # A malformed source file can contain duplicate rows.  Retain the
        # deterministic lower-condition record for that article; it cannot
        # manufacture a high/low contrast across two distinct articles.
        previous = by_article.get(dataset_index)
        if previous is None or (
            candidate["source_condition_number"], candidate["source_sample_id"]
        ) < (
            previous["source_condition_number"], previous["source_sample_id"]
        ):
            by_article[dataset_index] = candidate

    # When no layer/head constraint is passed, only strata actually present in
    # the source file are knowable and therefore expected.
    if wanted_layers is None or wanted_heads is None:
        expected = sorted(grouped)
    else:
        expected = [
            (budget, layer_id, kv_head_id)
            for budget in sorted(wanted_budgets)
            for layer_id in sorted(wanted_layers)
            for kv_head_id in sorted(wanted_heads)
        ]

    output: List[Dict[str, object]] = []
    for budget, layer_id, kv_head_id in expected:
        candidates = list(grouped.get((budget, layer_id, kv_head_id), {}).values())
        candidates.sort(
            key=lambda item: (
                float(item["source_condition_number"]),
                int(item["dataset_index"]),
                str(item["source_sample_id"]),
            )
        )
        shared = {
            "budget": budget,
            "layer_id": layer_id,
            "kv_head_id": kv_head_id,
            "condition_field": condition_field,
            "source_fit_seed": int(source_fit_seed),
            "candidate_article_count": len(candidates),
        }
        if len(candidates) < 2:
            output.append(
                {
                    **shared,
                    "selection_status": "unavailable_insufficient_valid_articles",
                    "selection_role": "unavailable",
                }
            )
            continue
        low, high = candidates[0], candidates[-1]
        if (
            int(low["dataset_index"]) == int(high["dataset_index"])
            or float(low["source_condition_number"])
            == float(high["source_condition_number"])
        ):
            output.append(
                {
                    **shared,
                    "selection_status": "unavailable_no_distinct_condition_values",
                    "selection_role": "unavailable",
                    "source_condition_min": low["source_condition_number"],
                    "source_condition_max": high["source_condition_number"],
                }
            )
            continue
        for role, item in (("low_condition", low), ("high_condition", high)):
            output.append(
                {
                    **shared,
                    **item,
                    "selection_status": "selected",
                    "selection_role": role,
                    "source_condition_min": low["source_condition_number"],
                    "source_condition_max": high["source_condition_number"],
                    "source_condition_ratio_high_over_low": (
                        float(high["source_condition_number"])
                        / float(low["source_condition_number"])
                    ),
                }
            )
    return output


def _factor_stored_fp32_design(design: torch.Tensor) -> _StoredDesignFactor:
    """Factor the stored FP32 routing matrix in FP64, without modelling rank."""

    if design.ndim != 2 or design.shape[0] <= 0 or design.shape[1] <= 0:
        raise AMValueConditioningError(
            "invalid_design",
            "stored production design must be a non-empty rank-2 matrix",
            {"design_shape": tuple(int(value) for value in design.shape)},
        )
    if design.dtype != torch.float32:
        raise AMValueConditioningError(
            "stored_design_not_fp32",
            "conditioning SVD requires the stored production FP32 design",
            {"design_dtype": str(design.dtype)},
        )
    matrix = design.detach().double()
    if not bool(torch.isfinite(matrix).all().item()):
        raise AMValueConditioningError(
            "svd_nonfinite_input",
            "stored production design contains NaN or Inf",
            {"design_rows": int(matrix.shape[0]), "design_columns": int(matrix.shape[1])},
        )
    try:
        left, singular_values, right = torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError as error:
        raise AMValueConditioningError(
            "svd_failed",
            "FP64 SVD failed on the stored production FP32 design",
            {
                "design_rows": int(matrix.shape[0]),
                "design_columns": int(matrix.shape[1]),
                "svd_error": str(error),
            },
        ) from error
    if not bool(torch.isfinite(singular_values).all().item()):
        raise AMValueConditioningError(
            "svd_nonfinite_output",
            "FP64 SVD returned non-finite singular values",
            {
                "design_rows": int(matrix.shape[0]),
                "design_columns": int(matrix.shape[1]),
            },
        )
    sigma_max = float(singular_values[0].item()) if singular_values.numel() else 0.0
    cutoff = (
        float(torch.finfo(torch.float64).eps)
        * float(max(int(matrix.shape[0]), int(matrix.shape[1])))
        * sigma_max
    )
    numerical_rank = int((singular_values > cutoff).sum().item())
    sigma_min = (
        float(singular_values[numerical_rank - 1].item())
        if numerical_rank > 0
        else 0.0
    )
    return _StoredDesignFactor(
        left=left.detach(),
        singular_values=singular_values.detach(),
        right=right.detach(),
        numerical_rank=numerical_rank,
        numerical_rank_cutoff=cutoff,
        sigma_max=sigma_max,
        sigma_min_positive=sigma_min,
        condition_number=None if numerical_rank == 0 else sigma_max / sigma_min,
        rows=int(matrix.shape[0]),
        columns=int(matrix.shape[1]),
    )


def _solve_fp32_gels_no_fallback(design: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Production-control solve: exactly one FP32 gels call, no recovery path."""

    solution = torch.linalg.lstsq(
        design.detach().float(), target.detach().float(), driver="gels"
    ).solution
    if not bool(torch.isfinite(solution).all().item()):
        raise AMValueConditioningError(
            "solver_nonfinite_output",
            "FP32 gels returned a non-finite Value",
            {"design_rows": int(design.shape[0]), "design_columns": int(design.shape[1])},
        )
    return solution.detach()


def _build_heldout_pairs(
    problem: DualBudgetProblem,
    keys: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[_HeldoutPair, ...]:
    pairs = []
    for group in problem.test_query_groups:
        target = teacher_output(group.queries, problem.full_k, problem.full_v)
        design = compact_design(group.queries, keys, beta)
        if not bool(torch.isfinite(target).all().item()) or not bool(
            torch.isfinite(design).all().item()
        ):
            raise AMValueConditioningError(
                "qtest_nonfinite",
                "Q-test target or routing contains NaN or Inf",
                {"question_id": group.question_id},
            )
        pairs.append(
            _HeldoutPair(
                question_id=str(group.question_id), design=design.detach(), target=target.detach()
            )
        )
    return tuple(pairs)


def _metric_values(
    *,
    baseline_value: torch.Tensor,
    perturbed_value: torch.Tensor,
    design_fit: torch.Tensor,
    y_fit: torch.Tensor,
    heldout_pairs: Sequence[_HeldoutPair],
    eta_realized: float,
    qtest_status: str,
) -> Dict[str, object]:
    """Compute registered amplification gains without denominator clamps."""

    output: Dict[str, object] = {
        "metric_status": "resolved",
        "g_v_status": "resolved",
        "g_fit_status": "resolved",
        "g_test_status": "resolved",
    }
    baseline_norm = float(baseline_value.detach().double().norm().item())
    y_fit_norm = float(y_fit.detach().double().norm().item())
    output["baseline_value_frobenius_norm"] = baseline_norm
    output["y_fit_frobenius_norm"] = y_fit_norm
    output["eta_realized"] = eta_realized
    if not math.isfinite(eta_realized) or eta_realized <= 0:
        output.update(
            {
                "metric_status": "undefined_eta_realized_zero_or_nonfinite",
                "g_v_status": "undefined_eta_realized_zero_or_nonfinite",
                "g_fit_status": "undefined_eta_realized_zero_or_nonfinite",
                "g_test_status": "undefined_eta_realized_zero_or_nonfinite",
            }
        )
        return output
    if baseline_norm == 0.0:
        output["g_v_status"] = "undefined_baseline_value_norm_zero"
    if y_fit_norm == 0.0:
        output["g_fit_status"] = "undefined_y_fit_norm_zero"
    delta = perturbed_value.detach().double() - baseline_value.detach().double()
    delta_norm = float(delta.norm().item())
    output["value_delta_frobenius_norm"] = delta_norm
    if output["g_v_status"] == "resolved":
        output["g_v"] = (delta_norm / baseline_norm) / eta_realized
    if output["g_fit_status"] == "resolved":
        fit_delta = design_fit.detach().double() @ delta
        output["fit_output_delta_frobenius_norm"] = float(fit_delta.norm().item())
        output["g_fit"] = (
            float(fit_delta.norm().item()) / y_fit_norm
        ) / eta_realized
    if qtest_status != "resolved":
        output["g_test_status"] = qtest_status
    elif not heldout_pairs:
        output["g_test_status"] = "undefined_empty_heldout_queries"
    else:
        numerator = math.fsum(
            float((pair.design.detach().double() @ delta).square().sum().item())
            for pair in heldout_pairs
        )
        denominator = math.fsum(
            float(pair.target.detach().double().square().sum().item())
            for pair in heldout_pairs
        )
        output["y_test_frobenius_norm"] = math.sqrt(denominator)
        output["test_output_delta_frobenius_norm"] = math.sqrt(numerator)
        if denominator == 0.0:
            output["g_test_status"] = "undefined_y_test_norm_zero"
        else:
            output["g_test"] = math.sqrt(numerator / denominator) / eta_realized
    statuses = [
        str(output["g_v_status"]),
        str(output["g_fit_status"]),
        str(output["g_test_status"]),
    ]
    if any(status != "resolved" for status in statuses):
        output["metric_status"] = "partially_undefined"
    return output


def _noise_target(
    y_fit: torch.Tensor,
    *,
    eta: float,
    noise_seed: int,
) -> torch.Tensor:
    """Create one FP64 target perturbation shared by both solver arms."""

    y64 = y_fit.detach().double()
    generator = torch.Generator(device=y64.device)
    generator.manual_seed(int(noise_seed))
    noise = torch.randn(
        y64.shape, device=y64.device, dtype=torch.float64, generator=generator
    )
    target_norm = y64.norm()
    noise_norm = noise.norm()
    if float(noise_norm.item()) == 0.0:
        raise AMValueConditioningError(
            "noise_norm_zero",
            "sampled perturbation has zero Frobenius norm",
            {"noise_seed": int(noise_seed)},
        )
    return y64 + float(eta) * target_norm / noise_norm * noise


def _solver_baseline(
    solver: str,
    factor: Optional[_StoredDesignFactor],
    design_fit: torch.Tensor,
    y_fit: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, object]]]:
    try:
        if solver == "fp64_numerical_rank_svd":
            if factor is None:
                return None, {
                    "failure_code": "svd_unavailable",
                    "error": "FP64 stored-design factorization was unavailable",
                }
            value = factor.solve(y_fit)
        elif solver == "fp32_gels_no_fallback":
            value = _solve_fp32_gels_no_fallback(design_fit, y_fit)
        else:
            raise ValueError(f"unsupported conditioning solver: {solver}")
    except Exception as error:  # status-only control record; no recovery solve.
        details = (
            dict(error.details)
            if isinstance(error, AMValueConditioningError)
            else {"failure_code": "solver_failed"}
        )
        return None, {**details, "error": f"{type(error).__name__}: {error}"}
    if not bool(torch.isfinite(value).all().item()):
        return None, {
            "failure_code": "solver_nonfinite_output",
            "error": "solver returned a non-finite Value",
        }
    return value, None


def _freezing_snapshot(
    *,
    keys: torch.Tensor,
    beta: torch.Tensor,
    design_fit: torch.Tensor,
    y_fit: torch.Tensor,
    heldout_pairs: Sequence[_HeldoutPair],
) -> Dict[str, torch.Tensor]:
    snapshot = {
        "keys": keys.detach().clone(),
        "beta": beta.detach().clone(),
        "a_fit": design_fit.detach().clone(),
        "y_fit": y_fit.detach().clone(),
    }
    for index, pair in enumerate(heldout_pairs):
        snapshot[f"a_test_{index}"] = pair.design.detach().clone()
        snapshot[f"y_test_{index}"] = pair.target.detach().clone()
    return snapshot


def _assert_frozen(snapshot: Mapping[str, torch.Tensor], current: Mapping[str, torch.Tensor]) -> bool:
    return all(torch.equal(before, current[name]) for name, before in snapshot.items())


def _record_common(
    problem: DualBudgetProblem,
    *,
    budget: int,
    config: AMValueConditioningConfig,
    support_prefix_exact: bool,
    factor: Optional[_StoredDesignFactor],
) -> Dict[str, object]:
    result: Dict[str, object] = {
        "sample_id": problem.sample_id,
        "layer_id": problem.layer_id,
        "kv_head_id": problem.kv_head_id,
        "budget": int(budget),
        "trajectory_maximum_budget": int(config.trajectory_maximum_budget),
        "support_prefix_exact": bool(support_prefix_exact),
        "stored_design_dtype": "float32",
        "stored_design_svd_input": "stored_fp32_cast_to_float64",
        "stored_design_fp64_rank_interpretation": STORED_DESIGN_RANK_INTERPRETATION,
        "qtest_used_for_fitting": False,
        "value_solver_fallback_permitted": False,
    }
    if factor is not None:
        result.update(
            {
                "stored_design_fp64_condition_number": factor.condition_number,
                "stored_design_fp64_numerical_rank": factor.numerical_rank,
                "stored_design_fp64_rank_deficit": factor.columns - factor.numerical_rank,
                "stored_design_fp64_numerical_rank_cutoff": factor.numerical_rank_cutoff,
                "stored_design_fp64_sigma_max": factor.sigma_max,
                "stored_design_fp64_sigma_min_positive": factor.sigma_min_positive,
                "stored_design_rows": factor.rows,
                "stored_design_columns": factor.columns,
            }
        )
    return result


def run_am_value_conditioning_audit(
    problem: DualBudgetProblem,
    omp,
    config: AMValueConditioningConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> AMValueConditioningResult:
    """Run controlled target perturbations for selected budgets on one OMP path."""

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    if int(getattr(omp, "nnls_iters", -1)) != 0:
        raise ValueError("conditioning audit requires nnls_iters=0 (lstsq + clamp)")
    if getattr(omp, "drop_key_beta_cutoff", None) is not None:
        raise ValueError("conditioning audit requires OMP key dropping disabled")
    maximum = int(config.trajectory_maximum_budget)
    if maximum > int(problem.full_k.shape[0]):
        raise ValueError("trajectory maximum budget exceeds FullKV token count")
    if int(problem.q_fit.shape[0]) < maximum:
        raise ValueError("Q_fit must contain at least the trajectory maximum rows")

    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    ).detach().float()
    if not bool(torch.isfinite(y_fit).all().item()):
        raise AMValueConditioningError(
            "y_fit_nonfinite",
            "Q-fit teacher target contains NaN or Inf",
            {"fit_rows": int(y_fit.shape[0])},
        )
    checkpoint_budgets = config.trajectory_checkpoint_budgets
    report(f"selecting one OMP trajectory through budget {maximum}")
    checkpoints = omp.compute_prefix_checkpoints(
        problem.full_k,
        problem.q_fit,
        list(checkpoint_budgets),
        problem.attention_bias_fit,
    )
    maximum_checkpoint = checkpoints[maximum]
    ordered_indices = tuple(int(index) for index in maximum_checkpoint["indices"])
    ordered_keys = maximum_checkpoint["keys"].detach().float()
    if len(ordered_indices) != maximum or ordered_keys.shape[0] != maximum:
        raise AMValueConditioningError(
            "invalid_maximum_checkpoint",
            "maximum OMP checkpoint has an unexpected width",
            {"trajectory_maximum_budget": maximum},
        )

    conditioning_records: List[Dict] = []
    perturbation_records: List[Dict] = []
    failures: List[Dict] = []
    support_prefix_exact = True
    all_frozen = True
    qtest_materialized_after_omp = True
    for position, budget in enumerate(config.budgets, start=1):
        checkpoint = checkpoints[int(budget)]
        indices = tuple(int(index) for index in checkpoint["indices"])
        if indices != ordered_indices[: int(budget)]:
            support_prefix_exact = False
            raise AMValueConditioningError(
                "non_prefix_support",
                "OMP checkpoint is not an exact maximum-trajectory prefix",
                {"budget": int(budget), "trajectory_maximum_budget": maximum},
            )
        beta = checkpoint["beta"].detach().float()
        if beta.shape != (int(budget),) or not bool(torch.isfinite(beta).all().item()):
            raise AMValueConditioningError(
                "invalid_beta",
                "OMP beta checkpoint is non-finite or has an unexpected width",
                {"budget": int(budget)},
            )
        keys = ordered_keys[: int(budget)]
        design_fit = compact_design(problem.q_fit, keys, beta).detach().float()
        if not bool(torch.isfinite(design_fit).all().item()):
            raise AMValueConditioningError(
                "a_fit_nonfinite",
                "frozen Q-fit routing design contains NaN or Inf",
                {"budget": int(budget)},
            )
        factor: Optional[_StoredDesignFactor] = None
        factor_error: Optional[Dict[str, object]] = None
        try:
            factor = _factor_stored_fp32_design(design_fit)
        except AMValueConditioningError as error:
            factor_error = {**error.details, "error": f"{type(error).__name__}: {error}"}
            failures.append({"budget": int(budget), "phase": "stored_design_svd", **factor_error})
        heldout_pairs: Tuple[_HeldoutPair, ...] = ()
        qtest_status = "resolved"
        qtest_error: Optional[Dict[str, object]] = None
        try:
            heldout_pairs = _build_heldout_pairs(problem, keys, beta)
        except AMValueConditioningError as error:
            qtest_status = "qtest_construction_failed"
            qtest_error = {**error.details, "error": f"{type(error).__name__}: {error}"}
            failures.append({"budget": int(budget), "phase": "qtest_construction", **qtest_error})
        snapshot = _freezing_snapshot(
            keys=keys,
            beta=beta,
            design_fit=design_fit,
            y_fit=y_fit,
            heldout_pairs=heldout_pairs,
        )
        common = _record_common(
            problem,
            budget=int(budget),
            config=config,
            support_prefix_exact=support_prefix_exact,
            factor=factor,
        )
        common.update(
            {
                "beta_solver": "omp_lstsq_clamp",
                "beta_nnls_iters": int(getattr(omp, "nnls_iters", 0)),
                "qtest_group_count": len(heldout_pairs),
                "qtest_construction_status": qtest_status,
            }
        )
        if factor_error is not None:
            common.update(
                {
                    "stored_design_factor_status": "svd_failed",
                    "stored_design_factor_failure_code": factor_error.get("failure_code"),
                }
            )
        else:
            common["stored_design_factor_status"] = "resolved"
        if qtest_error is not None:
            common["qtest_failure_code"] = qtest_error.get("failure_code")

        baselines: Dict[str, Optional[torch.Tensor]] = {}
        solver_errors: Dict[str, Optional[Dict[str, object]]] = {}
        for solver in ("fp64_numerical_rank_svd", "fp32_gels_no_fallback"):
            baseline, solver_error = _solver_baseline(
                solver, factor, design_fit, y_fit
            )
            baselines[solver] = baseline
            solver_errors[solver] = solver_error
            baseline_row = {
                **common,
                "solver": solver,
                "record_type": "baseline",
                "solver_status": "resolved" if solver_error is None else "solver_failed",
            }
            if baseline is not None:
                baseline_row["baseline_value_frobenius_norm"] = float(
                    baseline.detach().double().norm().item()
                )
                baseline_row["baseline_value_finite"] = True
            else:
                baseline_row.update(
                    {
                        "solver_failure_code": solver_error.get("failure_code")
                        if solver_error
                        else "solver_failed",
                        "solver_failure_message": solver_error.get("error")
                        if solver_error
                        else "unknown solver failure",
                    }
                )
                failures.append(
                    {
                        "budget": int(budget),
                        "solver": solver,
                        "phase": "baseline_value_solver",
                        **(solver_error or {"failure_code": "solver_failed"}),
                    }
                )
            conditioning_records.append(baseline_row)

        for eta in config.noise_levels:
            for noise_seed in config.noise_seeds:
                try:
                    target64 = _noise_target(y_fit, eta=eta, noise_seed=noise_seed)
                except AMValueConditioningError as error:
                    failures.append(
                        {
                            "budget": int(budget),
                            "phase": "target_perturbation",
                            **error.details,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    for solver in ("fp64_numerical_rank_svd", "fp32_gels_no_fallback"):
                        perturbation_records.append(
                            {
                                **common,
                                "solver": solver,
                                "eta_requested": float(eta),
                                "noise_seed": int(noise_seed),
                                "record_type": "target_perturbation",
                                "solver_status": "undefined",
                                "metric_status": "undefined_target_perturbation",
                                "failure_code": error.failure_code,
                            }
                        )
                    continue
                for solver in ("fp64_numerical_rank_svd", "fp32_gels_no_fallback"):
                    baseline = baselines[solver]
                    row = {
                        **common,
                        "solver": solver,
                        "eta_requested": float(eta),
                        "noise_seed": int(noise_seed),
                        "record_type": "target_perturbation",
                    }
                    if baseline is None:
                        row.update(
                            {
                                "solver_status": "solver_failed",
                                "metric_status": "solver_failed",
                                "failure_code": solver_errors[solver].get("failure_code")
                                if solver_errors[solver]
                                else "solver_failed",
                            }
                        )
                        perturbation_records.append(row)
                        continue
                    if solver == "fp64_numerical_rank_svd":
                        target = target64
                        target_baseline = y_fit.detach().double()
                    else:
                        target = target64.float()
                        target_baseline = y_fit.detach().float()
                    denominator = float(target_baseline.detach().double().norm().item())
                    eta_realized = (
                        float((target.detach().double() - target_baseline.detach().double()).norm().item())
                        / denominator
                        if denominator != 0.0
                        else float("nan")
                    )
                    try:
                        if solver == "fp64_numerical_rank_svd":
                            if factor is None:
                                raise AMValueConditioningError(
                                    "svd_unavailable",
                                    "FP64 stored-design factorization was unavailable",
                                    {"budget": int(budget)},
                                )
                            value = factor.solve(target)
                        else:
                            value = _solve_fp32_gels_no_fallback(design_fit, target)
                        if not bool(torch.isfinite(value).all().item()):
                            raise AMValueConditioningError(
                                "solver_nonfinite_output",
                                "perturbed Value is non-finite",
                                {"budget": int(budget)},
                            )
                    except Exception as error:  # Write a status row, never retry.
                        details = (
                            dict(error.details)
                            if isinstance(error, AMValueConditioningError)
                            else {"failure_code": "solver_failed"}
                        )
                        row.update(
                            {
                                "solver_status": "solver_failed",
                                "metric_status": "solver_failed",
                                "failure_code": details.get("failure_code", "solver_failed"),
                                "failure_message": f"{type(error).__name__}: {error}",
                                "eta_realized": eta_realized,
                            }
                        )
                        perturbation_records.append(row)
                        failures.append(
                            {
                                "budget": int(budget),
                                "solver": solver,
                                "eta_requested": float(eta),
                                "noise_seed": int(noise_seed),
                                "phase": "perturbed_value_solver",
                                **details,
                                "error": f"{type(error).__name__}: {error}",
                            }
                        )
                        continue
                    row.update(
                        {
                            "solver_status": "resolved",
                            **_metric_values(
                                baseline_value=baseline,
                                perturbed_value=value,
                                design_fit=design_fit,
                                y_fit=y_fit,
                                heldout_pairs=heldout_pairs,
                                eta_realized=eta_realized,
                                qtest_status=qtest_status,
                            ),
                        }
                    )
                    perturbation_records.append(row)
        current = {
            "keys": keys,
            "beta": beta,
            "a_fit": design_fit,
            "y_fit": y_fit,
        }
        current.update(
            {
                f"a_test_{index}": pair.design
                for index, pair in enumerate(heldout_pairs)
            }
        )
        current.update(
            {
                f"y_test_{index}": pair.target
                for index, pair in enumerate(heldout_pairs)
            }
        )
        frozen = _assert_frozen(snapshot, current)
        all_frozen = all_frozen and frozen
        for record in conditioning_records:
            if int(record.get("budget", -1)) == int(budget):
                record["frozen_tensors_unchanged"] = frozen
        for record in perturbation_records:
            if int(record.get("budget", -1)) == int(budget):
                record["frozen_tensors_unchanged"] = frozen
        report(f"completed frozen perturbation audit for budget {budget} ({position}/{len(config.budgets)})")

    diagnostics = {
        "budget_count": len(config.budgets),
        "trajectory_maximum_budget": maximum,
        "trajectory_checkpoint_budget_count": len(config.trajectory_checkpoint_budgets),
        "trajectory_checkpoint_budgets": list(config.trajectory_checkpoint_budgets),
        "support_prefix_exact": support_prefix_exact,
        "frozen_tensors_unchanged": all_frozen,
        "heldout_teacher_targets_materialized_after_omp": qtest_materialized_after_omp,
        "qtest_used_for_fitting": False,
        "value_solver_policy": "fp64_numerical_rank_svd_or_fp32_gels_no_fallback",
        "stored_design_fp64_rank_interpretation": STORED_DESIGN_RANK_INTERPRETATION,
        "expected_conditioning_record_count": len(config.budgets) * 2,
        "expected_target_perturbation_record_count": (
            len(config.budgets)
            * len(config.noise_levels)
            * len(config.noise_seeds)
            * 2
        ),
        "conditioning_record_count": len(conditioning_records),
        "target_perturbation_record_count": len(perturbation_records),
        "failure_count": len(failures),
        "tensor_artifacts_saved": False,
    }
    return AMValueConditioningResult(
        conditioning_records=conditioning_records,
        target_perturbation_records=perturbation_records,
        failures=failures,
        diagnostics=diagnostics,
        ordered_indices=ordered_indices,
    )
