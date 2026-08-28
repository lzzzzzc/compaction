"""Frozen-VP versus Mass-OMP under explicit multi-budget parameter sharing.

The requested Key orders are selected once on Q-fit and are not influenced by
the multi-budget objective.  Registered closed-form fitting modes isolate beta
sharing, Value sharing, their combination, and an optional maximum-budget
anchor.  No gradient optimizer is used and held-out queries are read only after
every order and registered cache parameter tensor has been frozen.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    compact_design,
    solve_value_lsq,
    teacher_output,
)
from compaction.analysis.multi_budget_kv import (
    MultiBudgetConfig,
    fit_joint_value,
    solve_shared_beta,
)
from compaction.analysis.output_greedy import (
    FROZEN_VP_SELECTOR_KIND,
    MASS_METHOD_ID,
    OutputGreedyConfig,
    OutputGreedyProblem,
    select_mass_and_frozen_vp_orders,
    support_digest,
    tensor_digest,
    tensor_row_multiset_digest,
)
from compaction.analysis.value_projection import (
    DEFAULT_RANK_RTOL,
    ProjectionOracle as _ProjectionOracle,
    fit_frozen_prefix_extension,
    matrix_svd_stats as _matrix_svd_stats,
    nonnegative_penalty as _shared_nonnegative_penalty,
    pairwise_shared_prefix_value_tax,
    projection_oracle as _projection_oracle,
)


JOINT_FIT_MODES = (
    "independent_refit",
    "shared_beta_only",
    "shared_value_only",
    "joint_shared_sum",
    "max_budget_anchor",
)
JOINT_SELECTOR_KINDS = (MASS_METHOD_ID, FROZEN_VP_SELECTOR_KIND)
SHARING_TAX_FIT_MODES = (
    "independent_refit",
    "shared_beta_only",
    "shared_value_only",
    "joint_shared_sum",
)
VALUE_TRANSITION_BETA_REGIMES = ("shared_beta", "zero_beta")
PREFIX_SCALING_TOLERANCE = 1e-6
SHAPLEY_CLOSURE_TOLERANCE = 1e-8
PAIRWISE_VALUE_TAX_LOW_CURVATURE_RELATIVE_CUTOFF = 1e-3

FIT_MODE_FLAGS = {
    "independent_refit": (False, True, True),
    "shared_beta_only": (False, False, True),
    "shared_value_only": (False, True, False),
    "joint_shared_sum": (True, False, False),
    "max_budget_anchor": (True, False, False),
}


@dataclass(frozen=True)
class VPJointBudgetConfig:
    """Configuration for one order-selection and joint-LS fitting unit."""

    budgets: Tuple[int, ...] = (2, 4, 6, 8, 12, 16)
    candidate_pool_size: int = 32
    fit_modes: Tuple[str, ...] = JOINT_FIT_MODES
    budget_weights: Optional[Tuple[float, ...]] = None
    epsilon: float = 1e-12
    selector_kinds: Tuple[str, ...] = JOINT_SELECTOR_KINDS
    value_transition_audit: bool = False
    evaluation_budgets: Tuple[int, ...] = ()
    value_transition_beta_regimes: Tuple[str, ...] = VALUE_TRANSITION_BETA_REGIMES
    pairwise_value_tax_audit: bool = False
    pairwise_value_tax_rank_rtol: float = DEFAULT_RANK_RTOL
    pairwise_value_tax_low_curvature_relative_cutoff: float = (
        PAIRWISE_VALUE_TAX_LOW_CURVATURE_RELATIVE_CUTOFF
    )

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if len(budgets) < 2 or budgets[0] <= 1:
            raise ValueError("joint-budget fitting requires at least two budgets > 1")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        modes = tuple(str(value) for value in self.fit_modes)
        if not modes or len(set(modes)) != len(modes):
            raise ValueError("fit_modes must be non-empty and unique")
        unknown = sorted(set(modes) - set(JOINT_FIT_MODES))
        if unknown:
            raise ValueError(f"unknown joint fit modes: {unknown}")
        selector_kinds = tuple(str(value) for value in self.selector_kinds)
        if not selector_kinds or len(set(selector_kinds)) != len(selector_kinds):
            raise ValueError("selector_kinds must be non-empty and unique")
        unknown_selectors = sorted(
            set(selector_kinds) - set(JOINT_SELECTOR_KINDS)
        )
        if unknown_selectors:
            raise ValueError(
                f"unknown joint-budget selector kinds: {unknown_selectors}"
            )
        evaluation_budgets = tuple(int(value) for value in self.evaluation_budgets)
        if self.value_transition_audit and not evaluation_budgets:
            evaluation_budgets = tuple(range(budgets[0], budgets[-1] + 1))
        if evaluation_budgets:
            if evaluation_budgets[0] <= 1 or any(
                left >= right
                for left, right in zip(evaluation_budgets, evaluation_budgets[1:])
            ):
                raise ValueError(
                    "evaluation_budgets must be strictly increasing and larger than one"
                )
            if evaluation_budgets[-1] > budgets[-1]:
                raise ValueError("evaluation_budgets cannot exceed the fit maximum")
            if not set(budgets).issubset(set(evaluation_budgets)):
                raise ValueError(
                    "evaluation_budgets must contain every joint fit budget"
                )
        if evaluation_budgets and not self.value_transition_audit:
            raise ValueError(
                "evaluation_budgets require value_transition_audit=True"
            )
        beta_regimes = tuple(str(value) for value in self.value_transition_beta_regimes)
        if not beta_regimes or len(set(beta_regimes)) != len(beta_regimes):
            raise ValueError(
                "value_transition_beta_regimes must be non-empty and unique"
            )
        unknown_beta_regimes = sorted(
            set(beta_regimes) - set(VALUE_TRANSITION_BETA_REGIMES)
        )
        if unknown_beta_regimes:
            raise ValueError(
                f"unknown Value-transition beta regimes: {unknown_beta_regimes}"
            )
        if self.value_transition_audit and not set(SHARING_TAX_FIT_MODES).issubset(
            set(modes)
        ):
            raise ValueError(
                "Value-transition audit requires independent_refit, "
                "shared_beta_only, shared_value_only, and joint_shared_sum"
            )
        if self.pairwise_value_tax_audit:
            if self.value_transition_audit:
                raise ValueError(
                    "pairwise Value-tax audit cannot be combined with the legacy "
                    "Value-transition audit"
                )
            if selector_kinds != (MASS_METHOD_ID,):
                raise ValueError(
                    "pairwise Value-tax audit requires selector_kinds=(mass_omp,)"
                )
            if modes != ("independent_refit",):
                raise ValueError(
                    "pairwise Value-tax audit requires fit_modes=(independent_refit,)"
                )
            if budgets != tuple(range(32, 513, 32)):
                raise ValueError(
                    "pairwise Value-tax audit locks budgets=32,64,...,512"
                )
            if not math.isfinite(float(self.pairwise_value_tax_rank_rtol)) or float(
                self.pairwise_value_tax_rank_rtol
            ) <= 0.0:
                raise ValueError("pairwise Value-tax rank_rtol must be positive")
            cutoff = float(
                self.pairwise_value_tax_low_curvature_relative_cutoff
            )
            if not math.isfinite(cutoff) or not 0.0 < cutoff < 1.0:
                raise ValueError(
                    "pairwise Value-tax low-curvature cutoff must lie in (0, 1)"
                )
        if self.candidate_pool_size <= 0:
            raise ValueError("candidate_pool_size must be positive")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.budget_weights is None:
            weights = tuple(1.0 / len(budgets) for _ in budgets)
        else:
            raw = tuple(float(value) for value in self.budget_weights)
            if len(raw) != len(budgets):
                raise ValueError("budget_weights must contain one value per budget")
            if any(value <= 0 or not math.isfinite(value) for value in raw):
                raise ValueError("budget_weights must be finite and positive")
            total = sum(raw)
            weights = tuple(value / total for value in raw)
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "selector_kinds", selector_kinds)
        object.__setattr__(self, "fit_modes", modes)
        object.__setattr__(self, "budget_weights", weights)
        object.__setattr__(self, "evaluation_budgets", evaluation_budgets)
        object.__setattr__(self, "value_transition_beta_regimes", beta_regimes)


@dataclass
class JointBudgetCache:
    """Runtime-only fitted prefix; tensor fields are never serialized."""

    selector_id: str
    fit_mode: str
    budget_tokens: int
    indices: Tuple[int, ...]
    keys: torch.Tensor = field(repr=False)
    beta: torch.Tensor = field(repr=False)
    value: torch.Tensor = field(repr=False)
    beta_source: str
    value_source: str
    strict_elastic: bool
    budget_specific_beta: bool
    budget_specific_value: bool


@dataclass
class VPJointBudgetResult:
    """Scalar experiment records plus runtime-only tensors for verification."""

    method_records: List[Dict]
    joint_objective_records: List[Dict]
    trajectory_records: List[Dict]
    dense_prefix_tax_records: List[Dict]
    value_transition_records: List[Dict]
    pairwise_value_tax_records: List[Dict]
    diagnostics: Dict
    orders: Dict[str, Tuple[int, ...]]
    caches: Dict[Tuple[str, str, int], JointBudgetCache] = field(repr=False)


_TestTargetCache = Tuple[Tuple[torch.Tensor, ...], ...]


def _multi_budget_config(
    problem: OutputGreedyProblem, config: VPJointBudgetConfig
) -> MultiBudgetConfig:
    token_count = int(problem.full_k.shape[0])
    return MultiBudgetConfig(
        budgets=config.budgets,
        budget_ratios=tuple(budget / token_count for budget in config.budgets),
        budget_weights=config.budget_weights,
        ridge=0.0,
        epsilon=config.epsilon,
    )


def _mass_metrics(
    problem: OutputGreedyProblem,
    queries: torch.Tensor,
    indices: Sequence[int],
    beta: torch.Tensor,
    epsilon: float,
    attention_bias: Optional[torch.Tensor] = None,
) -> Tuple[float, float, float]:
    logits = queries.float() @ problem.full_k.float().T / math.sqrt(
        problem.full_k.shape[1]
    )
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    logits = logits - logits.max(dim=1, keepdim=True).values
    dictionary = torch.exp(logits)
    target_mass = dictionary.sum(dim=1)
    index = torch.tensor(tuple(indices), dtype=torch.long, device=queries.device)
    compact_mass = dictionary.index_select(1, index) @ torch.exp(beta.float())
    residual_sse = float(
        (compact_mass.double() - target_mass.double()).square().sum().item()
    )
    target_sse = float(target_mass.double().square().sum().item())
    ratio_sse = float(
        (compact_mass.double() / target_mass.double() - 1.0)
        .square()
        .mean()
        .item()
    )
    return residual_sse, residual_sse / max(target_sse, epsilon), ratio_sse


def _test_metrics(
    problem: OutputGreedyProblem,
    cache: JointBudgetCache,
    epsilon: float,
    test_targets: Optional[_TestTargetCache] = None,
) -> Dict:
    output_sse = 0.0
    output_target_sse = 0.0
    mass_ratio_sse = 0.0
    query_count = 0
    question_ids = set()
    query_head_ids = set()
    for group_index, group in enumerate(problem.test_query_groups):
        question_ids.add(group.question_id)
        for local_head, query_head_id in enumerate(group.query_head_indices):
            query_head_ids.add(int(query_head_id))
            queries = group.queries[local_head]
            target = (
                teacher_output(
                    queries,
                    problem.full_k,
                    problem.full_v,
                    attention_bias=None,
                )
                if test_targets is None
                else test_targets[group_index][local_head]
            )
            design = compact_design(queries, cache.keys, cache.beta)
            prediction = design @ cache.value.float()
            residual = prediction.double() - target.double()
            output_sse += float(residual.square().sum().item())
            output_target_sse += float(target.double().square().sum().item())
            _, _, ratio_sse = _mass_metrics(
                problem,
                queries,
                cache.indices,
                cache.beta,
                epsilon,
                attention_bias=None,
            )
            mass_ratio_sse += ratio_sse * int(queries.shape[0])
            query_count += int(queries.shape[0])
    if query_count == 0:
        return {
            "l_output_test": None,
            "test_output_sse": None,
            "test_target_sse": None,
            "mass_sse_test": None,
            "num_test_queries": 0,
            "num_test_questions": 0,
            "num_test_query_heads": 0,
        }
    return {
        "l_output_test": output_sse / max(output_target_sse, epsilon),
        "test_output_sse": output_sse,
        "test_target_sse": output_target_sse,
        "mass_sse_test": mass_ratio_sse / query_count,
        "num_test_queries": query_count,
        "num_test_questions": len(question_ids),
        "num_test_query_heads": len(query_head_ids),
    }


def _empty_test_metrics() -> Dict[str, object]:
    return {
        "l_output_test": None,
        "test_output_sse": None,
        "test_target_sse": None,
        "mass_sse_test": None,
        "num_test_queries": 0,
        "num_test_questions": 0,
        "num_test_query_heads": 0,
    }


def _build_test_target_cache(problem: OutputGreedyProblem) -> _TestTargetCache:
    """Materialize held-out FullKV targets once after all Q-fit states freeze."""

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


def _nonnegative_penalty(
    frozen_loss: float,
    oracle_loss: float,
    epsilon: float,
) -> float:
    """Backward-compatible scalar wrapper around the shared projection helper."""

    _, penalty, _ = _shared_nonnegative_penalty(frozen_loss, oracle_loss, epsilon)
    return penalty


def _fp32_solver_gap(
    design: torch.Tensor,
    target: torch.Tensor,
    oracle: _ProjectionOracle,
    epsilon: float,
) -> Dict[str, object]:
    """Compare the existing FP32 least-squares path with the FP64 oracle."""

    try:
        value = solve_value_lsq(design.float(), target.float(), ridge=0.0)
        residual = design.double() @ value.double() - target.double()
        loss_sse = float(residual.square().sum().item())
        gap_sse = loss_sse - float(oracle.loss_sse)
        target_sse = float(target.double().square().sum().item())
        return {
            "fp32_solver_success": True,
            "fp32_solver_error": None,
            "fp32_solver_loss_sse": loss_sse,
            "fp32_minus_fp64_oracle_sse": gap_sse,
            "fp32_minus_fp64_oracle_relative_target": gap_sse
            / max(target_sse, epsilon),
        }
    except (RuntimeError, FloatingPointError) as exc:
        return {
            "fp32_solver_success": False,
            "fp32_solver_error": f"{type(exc).__name__}: {exc}",
            "fp32_solver_loss_sse": None,
            "fp32_minus_fp64_oracle_sse": None,
            "fp32_minus_fp64_oracle_relative_target": None,
        }


def _frozen_prefix_penalty(
    prefix_design: torch.Tensor,
    suffix_design: Optional[torch.Tensor],
    frozen_prefix_value: torch.Tensor,
    target: torch.Tensor,
    epsilon: float,
) -> Tuple[float, float, _ProjectionOracle, torch.Tensor, torch.Tensor]:
    """Fit only suffix Values and compare with a free-Value projection oracle."""

    extension = fit_frozen_prefix_extension(
        prefix_design,
        suffix_design,
        frozen_prefix_value,
        target,
        epsilon,
    )
    return (
        extension.rewrite_tax_sse,
        extension.frozen_loss_sse,
        extension.full_oracle,
        extension.suffix_value,
        extension.combined_value,
    )


def _test_output_loss(
    problem: OutputGreedyProblem,
    keys: torch.Tensor,
    beta: torch.Tensor,
    value: torch.Tensor,
    epsilon: float,
    test_targets: Optional[_TestTargetCache] = None,
) -> Dict[str, object]:
    output_sse = 0.0
    target_sse = 0.0
    query_count = 0
    for group_index, group in enumerate(problem.test_query_groups):
        for local_head in range(len(group.query_head_indices)):
            queries = group.queries[local_head]
            target = (
                teacher_output(
                    queries,
                    problem.full_k,
                    problem.full_v,
                    attention_bias=None,
                )
                if test_targets is None
                else test_targets[group_index][local_head]
            ).double()
            design = compact_design(queries, keys, beta).double()
            residual = design @ value.detach().double() - target
            output_sse += float(residual.square().sum().item())
            target_sse += float(target.square().sum().item())
            query_count += int(queries.shape[0])
    return {
        "l_output_test": (
            None if query_count == 0 else output_sse / max(target_sse, epsilon)
        ),
        "test_output_sse": None if query_count == 0 else output_sse,
        "test_target_sse": None if query_count == 0 else target_sse,
        "num_test_queries": query_count,
    }


def _relative_delta(
    candidate: Optional[float],
    reference: Optional[float],
    epsilon: float,
) -> Optional[float]:
    if candidate is None or reference is None:
        return None
    return (float(candidate) - float(reference)) / (abs(float(reference)) + epsilon)


def _dense_prefix_records_for_selector(
    *,
    problem: OutputGreedyProblem,
    selector_id: str,
    ordered_indices: Tuple[int, ...],
    ordered_keys: torch.Tensor,
    config: VPJointBudgetConfig,
    y_fit: torch.Tensor,
    per_budget_beta: Mapping[int, torch.Tensor],
    independent_value: Mapping[int, torch.Tensor],
    shared_beta: torch.Tensor,
    shared_beta_independent_value: Mapping[int, torch.Tensor],
    shared_value: torch.Tensor,
    joint_shared_value: torch.Tensor,
    test_targets: Optional[_TestTargetCache] = None,
) -> List[Dict]:
    rows: List[Dict] = []
    target_sse = float(y_fit.double().square().sum().item())
    for budget in config.evaluation_budgets:
        mode_parameters = {
            "independent_refit": (
                per_budget_beta[budget],
                independent_value[budget],
            ),
            "shared_beta_only": (
                shared_beta[:budget],
                shared_beta_independent_value[budget],
            ),
            "shared_value_only": (
                per_budget_beta[budget],
                shared_value[:budget],
            ),
            "joint_shared_sum": (
                shared_beta[:budget],
                joint_shared_value[:budget],
            ),
        }
        evaluated: Dict[str, Dict[str, object]] = {}
        for mode in SHARING_TAX_FIT_MODES:
            beta, value = mode_parameters[mode]
            keys = ordered_keys[:budget]
            design = compact_design(problem.q_fit, keys, beta)
            prediction = design @ value.float()
            fit_sse = float(
                (prediction.double() - y_fit.double()).square().sum().item()
            )
            test = _test_output_loss(
                problem,
                keys,
                beta,
                value,
                config.epsilon,
                test_targets,
            )
            evaluated[mode] = {
                "l_output_fit": fit_sse / max(target_sse, config.epsilon),
                "fit_output_sse": fit_sse,
                "fit_target_sse": target_sse,
                **test,
            }
        independent = evaluated["independent_refit"]
        shared_beta_only = evaluated["shared_beta_only"]
        joint = evaluated["joint_shared_sum"]
        beta_delta_fit = float(shared_beta_only["l_output_fit"]) - float(
            independent["l_output_fit"]
        )
        joint_delta_fit = float(joint["l_output_fit"]) - float(
            independent["l_output_fit"]
        )
        shared_value_increment_fit = float(joint["l_output_fit"]) - float(
            shared_beta_only["l_output_fit"]
        )
        beta_delta_test = (
            None
            if independent["l_output_test"] is None
            else float(shared_beta_only["l_output_test"])
            - float(independent["l_output_test"])
        )
        joint_delta_test = (
            None
            if independent["l_output_test"] is None
            else float(joint["l_output_test"]) - float(independent["l_output_test"])
        )
        shared_value_increment_test = (
            None
            if shared_beta_only["l_output_test"] is None
            else float(joint["l_output_test"])
            - float(shared_beta_only["l_output_test"])
        )
        for mode in SHARING_TAX_FIT_MODES:
            current = evaluated[mode]
            rows.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "selector_id": selector_id,
                    "fit_mode": mode,
                    "budget_tokens": budget,
                    "budget_in_fit_objective": budget in config.budgets,
                    "fit_budgets": ",".join(str(value) for value in config.budgets),
                    "evaluation_budgets": ",".join(
                        str(value) for value in config.evaluation_budgets
                    ),
                    "support_hash": support_digest(ordered_indices[:budget]),
                    "support_indices": ",".join(
                        str(index) for index in ordered_indices[:budget]
                    ),
                    **current,
                    "independent_loss_fit": independent["l_output_fit"],
                    "independent_loss_test": independent["l_output_test"],
                    "mode_delta_vs_independent_fit": float(current["l_output_fit"])
                    - float(independent["l_output_fit"]),
                    "mode_delta_vs_independent_test": (
                        None
                        if independent["l_output_test"] is None
                        else float(current["l_output_test"])
                        - float(independent["l_output_test"])
                    ),
                    "mode_relative_delta_vs_independent_fit": _relative_delta(
                        float(current["l_output_fit"]),
                        float(independent["l_output_fit"]),
                        config.epsilon,
                    ),
                    "mode_relative_delta_vs_independent_test": _relative_delta(
                        current["l_output_test"],
                        independent["l_output_test"],
                        config.epsilon,
                    ),
                    "joint_tax_absolute_fit": joint_delta_fit,
                    "joint_tax_relative_fit": _relative_delta(
                        float(joint["l_output_fit"]),
                        float(independent["l_output_fit"]),
                        config.epsilon,
                    ),
                    "joint_tax_absolute_test": joint_delta_test,
                    "joint_tax_relative_test": _relative_delta(
                        joint["l_output_test"],
                        independent["l_output_test"],
                        config.epsilon,
                    ),
                    "shared_beta_tax_absolute_fit": beta_delta_fit,
                    "shared_beta_tax_relative_fit": _relative_delta(
                        float(shared_beta_only["l_output_fit"]),
                        float(independent["l_output_fit"]),
                        config.epsilon,
                    ),
                    "shared_beta_tax_absolute_test": beta_delta_test,
                    "shared_beta_tax_relative_test": _relative_delta(
                        shared_beta_only["l_output_test"],
                        independent["l_output_test"],
                        config.epsilon,
                    ),
                    "shared_value_increment_absolute_fit": shared_value_increment_fit,
                    "shared_value_increment_relative_fit": shared_value_increment_fit
                    / (abs(float(shared_beta_only["l_output_fit"])) + config.epsilon),
                    "shared_value_increment_absolute_test": shared_value_increment_test,
                    "shared_value_increment_relative_test": (
                        None
                        if shared_value_increment_test is None
                        else shared_value_increment_test
                        / (
                            abs(float(shared_beta_only["l_output_test"]))
                            + config.epsilon
                        )
                    ),
                    "fit_split": "q_fit",
                    "evaluation_split": "q_test",
                    "dense_evaluation_only": True,
                    "joint_parameters_frozen_from_fit_budgets": True,
                }
            )
    return rows


def _value_transition_records_for_selector(
    *,
    problem: OutputGreedyProblem,
    selector_id: str,
    ordered_indices: Tuple[int, ...],
    ordered_keys: torch.Tensor,
    config: VPJointBudgetConfig,
    y_fit: torch.Tensor,
    shared_beta: torch.Tensor,
    dense_rows: Sequence[Mapping[str, object]],
    test_targets: Optional[_TestTargetCache] = None,
) -> List[Dict]:
    by_mode_budget = {
        (str(row["fit_mode"]), int(row["budget_tokens"])): row
        for row in dense_rows
    }
    target_sse = float(y_fit.double().square().sum().item())
    records: List[Dict] = []
    for beta_regime in config.value_transition_beta_regimes:
        maximum_beta = (
            shared_beta.detach().clone()
            if beta_regime == "shared_beta"
            else torch.zeros_like(shared_beta)
        )
        for low_budget, high_budget in zip(
            config.evaluation_budgets, config.evaluation_budgets[1:]
        ):
            low_keys = ordered_keys[:low_budget]
            high_keys = ordered_keys[:high_budget]
            routing_low = compact_design(
                problem.q_fit, low_keys, maximum_beta[:low_budget]
            ).double()
            routing_high = compact_design(
                problem.q_fit, high_keys, maximum_beta[:high_budget]
            ).double()
            routing_prefix = routing_high[:, :low_budget]
            routing_suffix = routing_high[:, low_budget:high_budget]
            alpha = routing_prefix.sum(dim=1)
            scaling_residual = routing_prefix - alpha.unsqueeze(1) * routing_low
            scaling_error = float(scaling_residual.norm().item()) / max(
                float(routing_prefix.norm().item()), config.epsilon
            )
            if scaling_error > PREFIX_SCALING_TOLERANCE:
                raise RuntimeError(
                    f"prefix scaling identity failed for {selector_id} "
                    f"{beta_regime} {low_budget}->{high_budget}: {scaling_error}"
                )

            low_oracle = _projection_oracle(
                routing_low, y_fit, config.epsilon
            )
            normalization_penalty, normalization_frozen_loss, normalization_oracle, _, _ = (
                _frozen_prefix_penalty(
                    routing_prefix,
                    None,
                    low_oracle.value,
                    y_fit,
                    config.epsilon,
                )
            )
            suffix_penalty, suffix_frozen_loss, suffix_oracle, _, _ = (
                _frozen_prefix_penalty(
                    routing_low,
                    routing_suffix,
                    low_oracle.value,
                    y_fit,
                    config.epsilon,
                )
            )
            full_penalty, full_frozen_loss, full_oracle, _, frozen_value = (
                _frozen_prefix_penalty(
                    routing_prefix,
                    routing_suffix,
                    low_oracle.value,
                    y_fit,
                    config.epsilon,
                )
            )
            suffix_counterfactual_design = torch.cat(
                (routing_low, routing_suffix), dim=1
            )
            full_design = torch.cat((routing_prefix, routing_suffix), dim=1)
            fp32_gaps = {
                "low": _fp32_solver_gap(
                    routing_low, y_fit, low_oracle, config.epsilon
                ),
                "normalization": _fp32_solver_gap(
                    routing_prefix,
                    y_fit,
                    normalization_oracle,
                    config.epsilon,
                ),
                "suffix_counterfactual": _fp32_solver_gap(
                    suffix_counterfactual_design,
                    y_fit,
                    suffix_oracle,
                    config.epsilon,
                ),
                "full": _fp32_solver_gap(
                    full_design, y_fit, full_oracle, config.epsilon
                ),
            }
            phi_normalization = 0.5 * (
                normalization_penalty + full_penalty - suffix_penalty
            )
            phi_suffix = 0.5 * (
                suffix_penalty + full_penalty - normalization_penalty
            )
            shapley_error = (phi_normalization + phi_suffix) - full_penalty
            shapley_relative_error = abs(shapley_error) / max(
                abs(normalization_penalty),
                abs(suffix_penalty),
                abs(full_penalty),
                config.epsilon,
            )
            if shapley_relative_error > SHAPLEY_CLOSURE_TOLERANCE:
                raise RuntimeError(
                    f"Shapley closure failed for {selector_id} {beta_regime} "
                    f"{low_budget}->{high_budget}: {shapley_relative_error}"
                )

            prefix_projection = _projection_oracle(
                routing_prefix, routing_suffix, config.epsilon
            )
            projected_suffix = routing_prefix @ prefix_projection.value
            suffix_overlap = float(projected_suffix.square().sum().item()) / max(
                float(routing_suffix.square().sum().item()), config.epsilon
            )
            suffix_projection = _projection_oracle(
                routing_suffix, routing_prefix, config.epsilon
            )
            conditional_prefix = (
                routing_prefix - routing_suffix @ suffix_projection.value
            )
            condition = _matrix_svd_stats(conditional_prefix, config.epsilon)
            full_test = _test_output_loss(
                problem,
                high_keys,
                maximum_beta[:high_budget],
                full_oracle.value,
                config.epsilon,
                test_targets,
            )
            frozen_test = _test_output_loss(
                problem,
                high_keys,
                maximum_beta[:high_budget],
                frozen_value,
                config.epsilon,
                test_targets,
            )
            frozen_test_penalty = (
                None
                if full_test["l_output_test"] is None
                else float(frozen_test["l_output_test"])
                - float(full_test["l_output_test"])
            )
            normalization_value_drift = float(
                (normalization_oracle.value - low_oracle.value).norm().item()
            ) / max(float(low_oracle.value.norm().item()), config.epsilon)
            competition_value_drift = float(
                (
                    full_oracle.value[:low_budget]
                    - normalization_oracle.value
                ).norm().item()
            ) / max(float(normalization_oracle.value.norm().item()), config.epsilon)
            full_value_drift = float(
                (full_oracle.value[:low_budget] - low_oracle.value).norm().item()
            ) / max(float(low_oracle.value.norm().item()), config.epsilon)

            dense_low = by_mode_budget.get(("joint_shared_sum", low_budget))
            dense_high = by_mode_budget.get(("joint_shared_sum", high_budget))
            actual_fields: Dict[str, object] = {}
            for field_name in (
                "joint_tax_absolute_fit",
                "joint_tax_relative_fit",
                "joint_tax_absolute_test",
                "joint_tax_relative_test",
                "shared_value_increment_absolute_fit",
                "shared_value_increment_relative_fit",
                "shared_value_increment_absolute_test",
                "shared_value_increment_relative_test",
            ):
                low_value = None if dense_low is None else dense_low.get(field_name)
                high_value = None if dense_high is None else dense_high.get(field_name)
                if beta_regime != "shared_beta":
                    low_value = high_value = None
                actual_fields[f"{field_name}_low"] = low_value
                actual_fields[f"{field_name}_high"] = high_value
                actual_fields[f"{field_name}_jump"] = (
                    None
                    if low_value is None or high_value is None
                    else float(high_value) - float(low_value)
                )

            suffix_mass = routing_suffix.sum(dim=1)
            condition_number = condition["condition_number"]
            records.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "selector_id": selector_id,
                    "beta_regime": beta_regime,
                    "from_budget": low_budget,
                    "to_budget": high_budget,
                    "step_tokens": high_budget - low_budget,
                    "from_budget_in_fit_objective": low_budget in config.budgets,
                    "to_budget_in_fit_objective": high_budget in config.budgets,
                    "fit_budgets": ",".join(
                        str(value) for value in config.budgets
                    ),
                    "evaluation_budgets": ",".join(
                        str(value) for value in config.evaluation_budgets
                    ),
                    "support_hash_from": support_digest(
                        ordered_indices[:low_budget]
                    ),
                    "support_hash_to": support_digest(
                        ordered_indices[:high_budget]
                    ),
                    "prefix_scaling_identity_relative_error": scaling_error,
                    "suffix_mass_mean": float(suffix_mass.mean().item()),
                    "suffix_mass_std": float(suffix_mass.std(unbiased=False).item()),
                    "suffix_mass_max": float(suffix_mass.max().item()),
                    "prefix_deformation_relative_frobenius": float(
                        (routing_prefix - routing_low).norm().item()
                    )
                    / max(float(routing_low.norm().item()), config.epsilon),
                    "suffix_projection_overlap_fraction": suffix_overlap,
                    "conditional_prefix_numerical_rank": condition["numerical_rank"],
                    "conditional_prefix_rank_cutoff": condition["rank_cutoff"],
                    "conditional_prefix_sigma_max": condition["sigma_max"],
                    "conditional_prefix_sigma_min_positive": condition[
                        "sigma_min_positive"
                    ],
                    "conditional_prefix_condition_number": condition_number,
                    "conditional_prefix_log10_condition_number": (
                        None
                        if condition_number is None or condition_number <= 0
                        else math.log10(float(condition_number))
                    ),
                    "conditional_prefix_full_column_rank": condition[
                        "full_column_rank"
                    ],
                    "p00_sse": 0.0,
                    "p_normalization_sse": normalization_penalty,
                    "p_suffix_competition_sse": suffix_penalty,
                    "p_full_sse": full_penalty,
                    "p_normalization_relative_target": normalization_penalty
                    / max(target_sse, config.epsilon),
                    "p_suffix_competition_relative_target": suffix_penalty
                    / max(target_sse, config.epsilon),
                    "p_full_relative_target": full_penalty
                    / max(target_sse, config.epsilon),
                    "shapley_normalization_sse": phi_normalization,
                    "shapley_suffix_competition_sse": phi_suffix,
                    "shapley_normalization_fraction": (
                        None
                        if full_penalty <= config.epsilon
                        else phi_normalization / full_penalty
                    ),
                    "shapley_suffix_competition_fraction": (
                        None
                        if full_penalty <= config.epsilon
                        else phi_suffix / full_penalty
                    ),
                    "shapley_interaction_sse": full_penalty
                    - normalization_penalty
                    - suffix_penalty,
                    "shapley_closure_error_sse": shapley_error,
                    "shapley_closure_relative_error": shapley_relative_error,
                    "normalization_counterfactual_frozen_loss_sse": normalization_frozen_loss,
                    "normalization_free_value_oracle_loss_sse": normalization_oracle.loss_sse,
                    "suffix_counterfactual_frozen_loss_sse": suffix_frozen_loss,
                    "suffix_counterfactual_free_value_oracle_loss_sse": suffix_oracle.loss_sse,
                    "full_frozen_prefix_loss_sse": full_frozen_loss,
                    "full_free_value_oracle_loss_sse": full_oracle.loss_sse,
                    "low_free_value_oracle_loss_sse": low_oracle.loss_sse,
                    **{
                        f"{label}_{field}": value
                        for label, values in fp32_gaps.items()
                        for field, value in values.items()
                    },
                    "normalization_value_drift_relative": normalization_value_drift,
                    "competition_value_drift_relative": competition_value_drift,
                    "full_value_drift_relative": full_value_drift,
                    "valid_frozen_prefix_residual_l_output_fit": full_frozen_loss
                    / max(target_sse, config.epsilon),
                    "valid_full_refit_l_output_fit": full_oracle.loss_sse
                    / max(target_sse, config.epsilon),
                    "valid_frozen_prefix_residual_penalty_fit": full_penalty
                    / max(target_sse, config.epsilon),
                    "valid_frozen_prefix_residual_l_output_test": frozen_test[
                        "l_output_test"
                    ],
                    "valid_full_refit_l_output_test": full_test["l_output_test"],
                    "valid_frozen_prefix_residual_penalty_test": frozen_test_penalty,
                    "causal_split": "q_fit",
                    "heldout_split": "q_test",
                    "normalization_counterfactual_is_valid_attention": False,
                    "suffix_counterfactual_is_valid_attention": False,
                    "full_frozen_prefix_cache_is_valid_attention": True,
                    "qtest_used_for_fitting": False,
                    "projection_solver": "fp64_truncated_svd",
                    "comparison_solver": "existing_fp32_torch_linalg_lstsq",
                    **actual_fields,
                }
            )
    return records


def pairwise_value_tax_budget_pairs(
    budgets: Sequence[int],
) -> Tuple[Dict[str, object], ...]:
    """Return the de-duplicated adjacent, doubling, and minimum-anchor pairs."""

    normalized = tuple(int(value) for value in budgets)
    if normalized != tuple(range(32, 513, 32)):
        raise ValueError(
            "pairwise Value-tax pair families require budgets=32,64,...,512"
        )
    if len(normalized) < 2 or any(
        left >= right for left, right in zip(normalized, normalized[1:])
    ):
        raise ValueError("pairwise Value-tax budgets must be strictly increasing")
    budget_set = set(normalized)
    pairs: Dict[Tuple[int, int], Dict[str, object]] = {}

    def register(low: int, high: int, family: str) -> None:
        key = (int(low), int(high))
        row = pairs.setdefault(
            key,
            {
                "from_budget": key[0],
                "to_budget": key[1],
                "is_adjacent": False,
                "is_doubling": False,
                "is_anchor32": False,
            },
        )
        row[family] = True

    for low, high in zip(normalized, normalized[1:]):
        register(low, high, "is_adjacent")
    for low in normalized:
        high = 2 * low
        if high in budget_set:
            register(low, high, "is_doubling")
    anchor = normalized[0]
    for high in normalized[1:]:
        register(anchor, high, "is_anchor32")
    return tuple(
        {
            **pairs[key],
            "pair_family_count": sum(
                bool(pairs[key][field])
                for field in ("is_adjacent", "is_doubling", "is_anchor32")
            ),
        }
        for key in sorted(pairs)
    )


def _pairwise_value_tax_records_for_selector(
    *,
    problem: OutputGreedyProblem,
    selector_id: str,
    ordered_indices: Tuple[int, ...],
    per_budget_beta: Mapping[int, torch.Tensor],
    per_budget_design: Mapping[int, torch.Tensor],
    y_fit: torch.Tensor,
    config: VPJointBudgetConfig,
) -> List[Dict]:
    records: List[Dict] = []
    for pair in pairwise_value_tax_budget_pairs(config.budgets):
        low_budget = int(pair["from_budget"])
        high_budget = int(pair["to_budget"])
        routing_low = per_budget_design[low_budget].detach().double()
        routing_high = per_budget_design[high_budget].detach().double()
        routing_prefix = routing_high[:, :low_budget]
        routing_suffix = routing_high[:, low_budget:high_budget]
        oracle = pairwise_shared_prefix_value_tax(
            routing_low,
            routing_prefix,
            routing_suffix,
            y_fit,
            config.epsilon,
            rank_rtol=config.pairwise_value_tax_rank_rtol,
            low_curvature_relative_cutoff=(
                config.pairwise_value_tax_low_curvature_relative_cutoff
            ),
        )
        record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "selector_id": selector_id,
            **pair,
            "step_tokens": high_budget - low_budget,
            "support_hash_from": support_digest(
                ordered_indices[:low_budget]
            ),
            "support_hash_to": support_digest(
                ordered_indices[:high_budget]
            ),
            "support_indices_from": ",".join(
                str(index) for index in ordered_indices[:low_budget]
            ),
            "support_indices_to": ",".join(
                str(index) for index in ordered_indices[:high_budget]
            ),
            "beta_hash_from": tensor_digest(per_budget_beta[low_budget]),
            "beta_hash_to": tensor_digest(per_budget_beta[high_budget]),
            "beta_source": "budget_specific_mass_lstsq_clamp",
            "routing_source": "budget_specific_beta_fixed_before_value_audit",
            "routing_precision": str(per_budget_design[low_budget].dtype),
            "value_audit_precision": "torch.float64",
            "fit_split": "q_fit",
            "qtest_evaluated": False,
            "strict_value_prefix_reuse": True,
            "complete_strict_k_beta_value_contract": False,
            "nested_support_verified": True,
            **oracle.metrics,
        }
        if any(isinstance(value, torch.Tensor) for value in record.values()):
            raise RuntimeError(
                "pairwise Value-tax audit attempted to emit a Tensor record field"
            )
        records.append(record)
    return records


def _mode_sources(mode: str, budget: int, maximum_budget: int) -> Tuple[str, str]:
    if mode == "independent_refit":
        return f"budget_{budget}_mass_lstsq_clamp", f"budget_{budget}_value_lstsq"
    if mode == "shared_beta_only":
        return "all_budget_weighted_mass_sum_lstsq_clamp", f"budget_{budget}_value_lstsq"
    if mode == "shared_value_only":
        return f"budget_{budget}_mass_lstsq_clamp", "all_budget_weighted_output_sum_lstsq"
    if mode == "joint_shared_sum":
        return (
            "all_budget_weighted_mass_sum_lstsq_clamp",
            "all_budget_weighted_output_sum_lstsq",
        )
    if mode == "max_budget_anchor":
        return (
            f"budget_{maximum_budget}_mass_lstsq_clamp_prefix",
            f"budget_{maximum_budget}_value_lstsq_prefix",
        )
    raise ValueError(f"unknown fit mode: {mode}")


def run_vp_joint_budget_experiment(
    problem: OutputGreedyProblem,
    omp: OMPCompaction,
    config: VPJointBudgetConfig,
    progress: Optional[Callable[[str], None]] = None,
) -> VPJointBudgetResult:
    """Freeze requested Key orders, fit requested LS modes, then read Q-test."""

    maximum_budget = config.budgets[-1]
    if maximum_budget > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds the FullKV token count")
    order_config = OutputGreedyConfig(
        budgets=config.budgets,
        candidate_pool_size=config.candidate_pool_size,
        include_post_refit_mass_greedy=False,
        include_vp_routing=False,
        hybrid_cutoffs=(),
        epsilon=config.epsilon,
    )
    order_result = select_mass_and_frozen_vp_orders(
        problem,
        omp,
        order_config,
        selector_kinds=config.selector_kinds,
        progress=progress,
    )
    multi_config = _multi_budget_config(problem, config)
    y_fit = teacher_output(
        problem.q_fit,
        problem.full_k,
        problem.full_v,
        problem.attention_bias_fit,
    )
    qfit_digest = tensor_digest(problem.q_fit)
    qfit_multiset_digest = tensor_row_multiset_digest(problem.q_fit)
    caches: Dict[Tuple[str, str, int], JointBudgetCache] = {}
    method_records: List[Dict] = []
    shared_beta_diagnostics: Dict[str, Dict] = {}
    audit_states: Dict[str, Dict[str, object]] = {}

    # Fit every Q-fit state before held-out queries are touched.
    for selector_id, order in order_result.orders.items():
        ordered_indices = tuple(int(value) for value in order)
        ordered_keys = problem.full_k[
            torch.tensor(ordered_indices, dtype=torch.long, device=problem.full_k.device)
        ].float()
        fitted_prefix_budgets = (
            config.evaluation_budgets
            if config.value_transition_audit
            else config.budgets
        )
        per_budget_beta = {
            budget: omp.fit_beta_for_indices(
                problem.full_k,
                problem.q_fit,
                list(ordered_indices[:budget]),
                problem.attention_bias_fit,
            ).float()
            for budget in fitted_prefix_budgets
        }
        needs_shared_beta = bool(
            set(config.fit_modes).intersection(
                {"shared_beta_only", "joint_shared_sum"}
            )
            or config.value_transition_audit
        )
        shared_beta: Optional[torch.Tensor] = None
        beta_diagnostics: Dict = {}
        if needs_shared_beta:
            shared_beta, beta_diagnostics = solve_shared_beta(
                omp, problem, ordered_indices, multi_config
            )
            shared_beta = shared_beta.float()
        shared_beta_diagnostics[selector_id] = beta_diagnostics
        maximum_beta = (
            per_budget_beta[maximum_budget].clone()
            if "max_budget_anchor" in config.fit_modes
            else None
        )

        per_budget_design = {
            budget: compact_design(
                problem.q_fit,
                ordered_keys[:budget],
                per_budget_beta[budget],
            )
            for budget in fitted_prefix_budgets
        }
        shared_beta_design = (
            {
                budget: compact_design(
                    problem.q_fit,
                    ordered_keys[:budget],
                    shared_beta[:budget],
                )
                for budget in fitted_prefix_budgets
            }
            if shared_beta is not None
            else {}
        )
        maximum_beta_design = (
            {
                budget: compact_design(
                    problem.q_fit,
                    ordered_keys[:budget],
                    maximum_beta[:budget],
                )
                for budget in fitted_prefix_budgets
            }
            if maximum_beta is not None
            else {}
        )
        independent_value = {
            budget: solve_value_lsq(per_budget_design[budget], y_fit, ridge=0.0)
            for budget in fitted_prefix_budgets
        }
        shared_beta_independent_value = (
            {
                budget: solve_value_lsq(
                    shared_beta_design[budget], y_fit, ridge=0.0
                )
                for budget in fitted_prefix_budgets
            }
            if "shared_beta_only" in config.fit_modes
            or config.value_transition_audit
            else {}
        )
        shared_value = (
            fit_joint_value(per_budget_design, y_fit, multi_config)
            if "shared_value_only" in config.fit_modes
            or config.value_transition_audit
            else None
        )
        joint_shared_value = (
            fit_joint_value(shared_beta_design, y_fit, multi_config)
            if "joint_shared_sum" in config.fit_modes
            or config.value_transition_audit
            else None
        )
        maximum_value = (
            solve_value_lsq(
                maximum_beta_design[maximum_budget], y_fit, ridge=0.0
            )
            if "max_budget_anchor" in config.fit_modes
            else None
        )
        parameter_digests = (
            (
                tensor_digest(shared_beta),
                tensor_digest(shared_value),
                tensor_digest(joint_shared_value),
            )
            if config.value_transition_audit
            else ()
        )
        audit_states[selector_id] = {
            "ordered_indices": ordered_indices,
            "ordered_keys": ordered_keys,
            "per_budget_beta": per_budget_beta,
            "per_budget_design": per_budget_design,
            "independent_value": independent_value,
            "shared_beta": shared_beta,
            "shared_beta_independent_value": shared_beta_independent_value,
            "shared_value": shared_value,
            "joint_shared_value": joint_shared_value,
            "parameter_digests": parameter_digests,
        }

        for mode in config.fit_modes:
            strict, budget_specific_beta, budget_specific_value = FIT_MODE_FLAGS[mode]
            for budget in config.budgets:
                if mode == "independent_refit":
                    beta = per_budget_beta[budget]
                    value = independent_value[budget]
                elif mode == "shared_beta_only":
                    assert shared_beta is not None
                    beta = shared_beta[:budget]
                    value = shared_beta_independent_value[budget]
                elif mode == "shared_value_only":
                    assert shared_value is not None
                    beta = per_budget_beta[budget]
                    value = shared_value[:budget]
                elif mode == "joint_shared_sum":
                    assert shared_beta is not None
                    assert joint_shared_value is not None
                    beta = shared_beta[:budget]
                    value = joint_shared_value[:budget]
                elif mode == "max_budget_anchor":
                    assert maximum_beta is not None
                    assert maximum_value is not None
                    beta = maximum_beta[:budget]
                    value = maximum_value[:budget]
                else:  # protected by config validation
                    raise AssertionError(f"unhandled fit mode: {mode}")
                beta_source, value_source = _mode_sources(
                    mode, budget, maximum_budget
                )
                cache = JointBudgetCache(
                    selector_id=selector_id,
                    fit_mode=mode,
                    budget_tokens=budget,
                    indices=ordered_indices[:budget],
                    keys=ordered_keys[:budget].detach().clone(),
                    beta=beta.detach().clone(),
                    value=value.detach().clone(),
                    beta_source=beta_source,
                    value_source=value_source,
                    strict_elastic=strict,
                    budget_specific_beta=budget_specific_beta,
                    budget_specific_value=budget_specific_value,
                )
                if not bool(torch.isfinite(cache.beta).all().item()) or not bool(
                    torch.isfinite(cache.value).all().item()
                ):
                    raise FloatingPointError("joint-budget parameter contains NaN or Inf")
                caches[(selector_id, mode, budget)] = cache

    # Prefix invariants are checked before evaluation and exposed as scalars.
    beta_prefix_consistent = True
    value_prefix_consistent = True
    for selector_id in order_result.orders:
        for mode in config.fit_modes:
            strict, budget_specific_beta, budget_specific_value = FIT_MODE_FLAGS[mode]
            maximum_cache = caches[(selector_id, mode, maximum_budget)]
            for budget in config.budgets:
                cache = caches[(selector_id, mode, budget)]
                if not budget_specific_beta:
                    beta_prefix_consistent = beta_prefix_consistent and torch.equal(
                        cache.beta, maximum_cache.beta[:budget]
                    )
                if not budget_specific_value:
                    value_prefix_consistent = value_prefix_consistent and torch.equal(
                        cache.value, maximum_cache.value[:budget]
                    )
                if strict and (
                    budget_specific_beta or budget_specific_value
                ):
                    raise AssertionError("strict Elastic mode has budget-specific parameters")
    if not beta_prefix_consistent or not value_prefix_consistent:
        raise AssertionError("shared parameters are not exact maximum-tensor prefixes")

    pairwise_value_tax_records: List[Dict] = []
    if config.pairwise_value_tax_audit:
        for selector_id, state in audit_states.items():
            pairwise_value_tax_records.extend(
                _pairwise_value_tax_records_for_selector(
                    problem=problem,
                    selector_id=selector_id,
                    ordered_indices=state["ordered_indices"],
                    per_budget_beta=state["per_budget_beta"],
                    per_budget_design=state["per_budget_design"],
                    y_fit=y_fit,
                    config=config,
                )
            )

    # Pairwise Value tax is deliberately Q-fit-only.  Legacy joint-budget
    # modes retain their held-out behavior unchanged.
    test_targets = (
        ()
        if config.pairwise_value_tax_audit
        else _build_test_target_cache(problem)
    )

    dense_prefix_tax_records: List[Dict] = []
    value_transition_records: List[Dict] = []
    dense_parameter_digests_unchanged = True
    maximum_prefix_scaling_error = 0.0
    maximum_shapley_closure_error = 0.0
    audit_digests_before: Dict[str, Tuple[str, ...]] = {}
    audit_digests_after: Dict[str, Tuple[str, ...]] = {}
    if config.value_transition_audit:
        for selector_id, state in audit_states.items():
            audit_digests_before[selector_id] = state["parameter_digests"]
            selector_dense = _dense_prefix_records_for_selector(
                problem=problem,
                selector_id=selector_id,
                ordered_indices=state["ordered_indices"],
                ordered_keys=state["ordered_keys"],
                config=config,
                y_fit=y_fit,
                per_budget_beta=state["per_budget_beta"],
                independent_value=state["independent_value"],
                shared_beta=state["shared_beta"],
                shared_beta_independent_value=state[
                    "shared_beta_independent_value"
                ],
                shared_value=state["shared_value"],
                joint_shared_value=state["joint_shared_value"],
                test_targets=test_targets,
            )
            selector_transitions = _value_transition_records_for_selector(
                problem=problem,
                selector_id=selector_id,
                ordered_indices=state["ordered_indices"],
                ordered_keys=state["ordered_keys"],
                config=config,
                y_fit=y_fit,
                shared_beta=state["shared_beta"],
                dense_rows=selector_dense,
                test_targets=test_targets,
            )
            dense_prefix_tax_records.extend(selector_dense)
            value_transition_records.extend(selector_transitions)
            after_digests = (
                tensor_digest(state["shared_beta"]),
                tensor_digest(state["shared_value"]),
                tensor_digest(state["joint_shared_value"]),
            )
            audit_digests_after[selector_id] = after_digests
            dense_parameter_digests_unchanged = (
                dense_parameter_digests_unchanged
                and after_digests == state["parameter_digests"]
            )
            maximum_prefix_scaling_error = max(
                maximum_prefix_scaling_error,
                *(
                    float(row["prefix_scaling_identity_relative_error"])
                    for row in selector_transitions
                ),
            )
            maximum_shapley_closure_error = max(
                maximum_shapley_closure_error,
                *(
                    float(row["shapley_closure_relative_error"])
                    for row in selector_transitions
                ),
            )
        if not dense_parameter_digests_unchanged:
            raise AssertionError("dense prefix evaluation mutated shared parameters")

    # Registered caches remain frozen while the original fit grid is evaluated.
    for selector_id in order_result.orders:
        for mode in config.fit_modes:
            strict, budget_specific_beta, budget_specific_value = FIT_MODE_FLAGS[mode]
            for budget_index, (budget, weight) in enumerate(
                zip(config.budgets, config.budget_weights)
            ):
                cache = caches[(selector_id, mode, budget)]
                design = compact_design(problem.q_fit, cache.keys, cache.beta)
                prediction = design @ cache.value.float()
                fit_output_sse = float(
                    (prediction.double() - y_fit.double()).square().sum().item()
                )
                fit_target_sse = float(y_fit.double().square().sum().item())
                mass_sse, mass_relative, mass_ratio = _mass_metrics(
                    problem,
                    problem.q_fit,
                    cache.indices,
                    cache.beta,
                    config.epsilon,
                    attention_bias=problem.attention_bias_fit,
                )
                test = (
                    _empty_test_metrics()
                    if config.pairwise_value_tax_audit
                    else _test_metrics(
                        problem, cache, config.epsilon, test_targets
                    )
                )
                method_records.append(
                    {
                        "sample_id": problem.sample_id,
                        "layer_id": problem.layer_id,
                        "kv_head_id": problem.kv_head_id,
                        "selector_id": selector_id,
                        "fit_mode": mode,
                        "budget_index": budget_index,
                        "budget_tokens": budget,
                        "budget_weight": float(weight),
                        "support_hash": support_digest(cache.indices),
                        "support_indices": ",".join(
                            str(index) for index in cache.indices
                        ),
                        "qfit_digest": qfit_digest,
                        "qfit_multiset_digest": qfit_multiset_digest,
                        "l_output_fit": fit_output_sse
                        / max(fit_target_sse, config.epsilon),
                        "fit_output_sse": fit_output_sse,
                        "fit_target_sse": fit_target_sse,
                        "mass_objective_sse_fit": mass_sse,
                        "mass_objective_relative_sse_fit": mass_relative,
                        "mass_sse_fit": mass_ratio,
                        **test,
                        "beta_source": cache.beta_source,
                        "value_source": cache.value_source,
                        "mass_solver": "lstsq_clamp",
                        "value_solver": "ordinary_lstsq",
                        "gradient_optimizer_used": False,
                        "nnls_iters": 0,
                        "strict_elastic": strict,
                        "budget_specific_beta": budget_specific_beta,
                        "budget_specific_value": budget_specific_value,
                        "multi_budget_loss": mode
                        in {
                            "shared_beta_only",
                            "shared_value_only",
                            "joint_shared_sum",
                        },
                        "budget_objective": (
                            "maximum_budget_only"
                            if mode == "max_budget_anchor"
                            else (
                                "independent_budget"
                                if mode == "independent_refit"
                                else "weighted_budget_sum"
                            )
                        ),
                        "selection_split": "q_fit",
                        "fit_split": "q_fit",
                        "evaluation_split": (
                            None
                            if config.pairwise_value_tax_audit
                            else "q_test"
                        ),
                        "heldout_after_qfit_frozen": not config.pairwise_value_tax_audit,
                        "beta_prefix_of_maximum": not budget_specific_beta,
                        "value_prefix_of_maximum": not budget_specific_value,
                        "parameters_finite": True,
                    }
                )

    joint_records: List[Dict] = []
    by_method = {
        (row["selector_id"], row["fit_mode"], row["budget_tokens"]): row
        for row in method_records
    }
    for selector_id in order_result.orders:
        for mode in config.fit_modes:
            rows = [
                by_method[(selector_id, mode, budget)]
                for budget in config.budgets
            ]
            test_values = [row["l_output_test"] for row in rows]
            joint_records.append(
                {
                    "sample_id": problem.sample_id,
                    "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id,
                    "selector_id": selector_id,
                    "fit_mode": mode,
                    "budgets": ",".join(str(value) for value in config.budgets),
                    "budget_weights": ",".join(
                        f"{value:.17g}" for value in config.budget_weights
                    ),
                    "j_output_fit": sum(
                        weight * row["l_output_fit"]
                        for weight, row in zip(config.budget_weights, rows)
                    ),
                    "j_output_test": (
                        None
                        if any(value is None for value in test_values)
                        else sum(
                            weight * float(value)
                            for weight, value in zip(
                                config.budget_weights, test_values
                            )
                        )
                    ),
                    "j_mass_fit": sum(
                        weight * row["mass_objective_relative_sse_fit"]
                        for weight, row in zip(config.budget_weights, rows)
                    ),
                    "strict_elastic": FIT_MODE_FLAGS[mode][0],
                    "budget_specific_beta": FIT_MODE_FLAGS[mode][1],
                    "budget_specific_value": FIT_MODE_FLAGS[mode][2],
                    "budgets_aggregated_within_head": True,
                    "gradient_optimizer_used": False,
                    "parameters_finite": all(
                        row["parameters_finite"] for row in rows
                    ),
                }
            )

    diagnostics = {
        **order_result.diagnostics,
        "fit_modes": ",".join(config.fit_modes),
        "budgets": ",".join(str(value) for value in config.budgets),
        "budget_weights": ",".join(
            f"{value:.17g}" for value in config.budget_weights
        ),
        "joint_budget_method_record_count": len(method_records),
        "joint_objective_record_count": len(joint_records),
        "trajectory_record_count": len(order_result.trajectory_records),
        "value_transition_audit": bool(config.value_transition_audit),
        "evaluation_budgets": ",".join(
            str(value) for value in config.evaluation_budgets
        ),
        "value_transition_beta_regimes": ",".join(
            config.value_transition_beta_regimes
        ),
        "dense_prefix_tax_record_count": len(dense_prefix_tax_records),
        "value_transition_record_count": len(value_transition_records),
        "pairwise_value_tax_audit": bool(config.pairwise_value_tax_audit),
        "pairwise_value_tax_record_count": len(pairwise_value_tax_records),
        "pairwise_value_tax_pair_count": len(
            pairwise_value_tax_budget_pairs(config.budgets)
        )
        if config.pairwise_value_tax_audit
        else 0,
        "pairwise_value_tax_rank_rtol": float(
            config.pairwise_value_tax_rank_rtol
        ),
        "pairwise_value_tax_low_curvature_relative_cutoff": float(
            config.pairwise_value_tax_low_curvature_relative_cutoff
        ),
        "pairwise_value_tax_qfit_only": bool(config.pairwise_value_tax_audit),
        "maximum_pairwise_decomposition_error_relative_target": max(
            (
                float(row["decomposition_error_relative_target"])
                for row in pairwise_value_tax_records
            ),
            default=0.0,
        ),
        "maximum_pairwise_residualized_identity_error_relative_target": max(
            (
                float(row["residualized_high_identity_error_relative_target"])
                for row in pairwise_value_tax_records
            ),
            default=0.0,
        ),
        "pairwise_value_tax_scalar_records_only": all(
            not isinstance(value, torch.Tensor)
            for row in pairwise_value_tax_records
            for value in row.values()
        ),
        "pairwise_value_tax_nested_support_verified": all(
            bool(row.get("nested_support_verified"))
            for row in pairwise_value_tax_records
        ),
        "heldout_teacher_target_cache_entries": sum(
            len(group) for group in test_targets
        ),
        "heldout_targets_never_passed_to_solver": True,
        "dense_parameter_digests_unchanged": bool(
            dense_parameter_digests_unchanged
        ),
        "shared_parameter_digests_before_dense_evaluation": (
            audit_digests_before
        ),
        "shared_parameter_digests_after_dense_evaluation": (
            audit_digests_after
        ),
        "maximum_prefix_scaling_identity_relative_error": (
            maximum_prefix_scaling_error
        ),
        "maximum_shapley_closure_relative_error": (
            maximum_shapley_closure_error
        ),
        "parameters_finite": all(
            bool(row["parameters_finite"]) for row in method_records
        ),
        "shared_beta_prefix_consistent": bool(beta_prefix_consistent),
        "shared_value_prefix_consistent": bool(value_prefix_consistent),
        "strict_mode_prefix_consistent": bool(
            beta_prefix_consistent and value_prefix_consistent
        ),
        "gradient_optimizer_used": False,
        "mass_solver": "lstsq_clamp",
        "value_solver": "ordinary_lstsq",
        "nnls_iters": 0,
        "shared_beta_diagnostics": str(shared_beta_diagnostics),
    }
    return VPJointBudgetResult(
        method_records=method_records,
        joint_objective_records=joint_records,
        trajectory_records=order_result.trajectory_records,
        dense_prefix_tax_records=dense_prefix_tax_records,
        value_transition_records=value_transition_records,
        pairwise_value_tax_records=pairwise_value_tax_records,
        diagnostics=diagnostics,
        orders=order_result.orders,
        caches=caches,
    )


def _group_rows(rows: Sequence[Mapping], keys: Sequence[str]) -> Dict[Tuple, List[Mapping]]:
    grouped: Dict[Tuple, List[Mapping]] = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    return grouped


def _safe_gain(reference: float, candidate: float, epsilon: float = 1e-12) -> float:
    return (float(reference) - float(candidate)) / max(float(reference), epsilon)


def _aggregate_metric_rows(
    pair_rows: Sequence[Mapping],
    metric_names: Sequence[str],
    identity_names: Sequence[str],
) -> List[Dict]:
    """Aggregate head-level metrics as head median, then seed median."""

    seed_keys = ("sample_id", "dataset_index", "layer_id", "fit_seed", *identity_names)
    seed_rows: List[Dict] = []
    for key, rows in _group_rows(pair_rows, seed_keys).items():
        row = {name: value for name, value in zip(seed_keys, key)}
        row.update(
            {
                "record_level": "seed_head_median",
                "head_count": len(rows),
                "budgets_treated_as_independent_samples": False,
            }
        )
        for metric in metric_names:
            values = [float(item[metric]) for item in rows if item.get(metric) is not None]
            row[f"head_median_{metric}"] = median(values) if values else None
        seed_rows.append(row)

    cell_keys = ("sample_id", "dataset_index", "layer_id", *identity_names)
    cell_rows: List[Dict] = []
    for key, rows in _group_rows(seed_rows, cell_keys).items():
        row = {name: value for name, value in zip(cell_keys, key)}
        row.update(
            {
                "record_level": "article_layer_cell",
                "seed_count": len(rows),
                "heads_aggregated_before_seeds": True,
            }
        )
        for metric in metric_names:
            field_name = f"head_median_{metric}"
            values = [
                float(item[field_name])
                for item in rows
                if item.get(field_name) is not None
            ]
            row[f"seed_median_head_median_{metric}"] = (
                median(values) if values else None
            )
            row[f"positive_seed_count_{metric}"] = sum(value > 0 for value in values)
        cell_rows.append(row)

    summary_rows: List[Dict] = []
    for level, extra_keys in (
        ("global_summary", ()),
        ("layer_summary", ("layer_id",)),
    ):
        keys = (*extra_keys, *identity_names)
        for key, rows in _group_rows(cell_rows, keys).items():
            row = {name: value for name, value in zip(keys, key)}
            row.update({"record_level": level, "cell_count": len(rows)})
            for metric in metric_names:
                field_name = f"seed_median_head_median_{metric}"
                values = [
                    float(item[field_name])
                    for item in rows
                    if item.get(field_name) is not None
                ]
                row[f"cell_median_{metric}"] = median(values) if values else None
                row[f"positive_cell_count_{metric}"] = sum(value > 0 for value in values)
                row[f"negative_cell_count_{metric}"] = sum(value < 0 for value in values)
            summary_rows.append(row)
    return [*seed_rows, *cell_rows, *summary_rows]


PAIRWISE_VALUE_TAX_SUMMARY_METRICS = (
    "t_norm",
    "t_rel",
    "shared_low_budget_tax_sse",
    "shared_high_budget_tax_sse",
    "shared_low_budget_tax_relative_target",
    "shared_high_budget_tax_relative_target",
    "value_drift_frobenius",
    "value_drift_relative_mu_b",
    "d_b_sq",
    "d_B_sq",
    "d_b_sq_relative_target",
    "d_B_sq_relative_target",
    "top1_curvature_mode_tax_fraction",
    "top5_curvature_mode_tax_fraction",
    "top10_curvature_mode_tax_fraction",
    "low_curvature_tax_fraction",
)


def _pairwise_bootstrap_seed(parts: Sequence[object]) -> int:
    payload = "|".join(str(value) for value in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _bootstrap_median_interval(
    values: Sequence[float],
    replicates: int,
    seed: int,
) -> Tuple[float, float, float]:
    if not values:
        raise ValueError("bootstrap median requires at least one value")
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    rng = random.Random(int(seed))
    bootstrap = sorted(
        median(rng.choices(values, k=len(values))) for _ in range(replicates)
    )

    def quantile(probability: float) -> float:
        if len(bootstrap) == 1:
            return float(bootstrap[0])
        position = probability * (len(bootstrap) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        fraction = position - lower
        return float(
            bootstrap[lower] * (1.0 - fraction)
            + bootstrap[upper] * fraction
        )

    return quantile(0.025), quantile(0.5), quantile(0.975)


def build_pairwise_value_tax_summary(
    records: Sequence[Mapping[str, object]],
    bootstrap_replicates: int = 10_000,
) -> List[Dict]:
    """Aggregate pair metrics as head median, seed median, then article median."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if not records:
        return []
    pair_fields = (
        "selector_id",
        "from_budget",
        "to_budget",
        "is_adjacent",
        "is_doubling",
        "is_anchor32",
        "pair_family_count",
    )
    head_group_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        *pair_fields,
    )
    head_medians: List[Dict] = []
    for key, rows in _group_rows(records, head_group_fields).items():
        row = {name: value for name, value in zip(head_group_fields, key)}
        row["head_count"] = len(rows)
        for metric in PAIRWISE_VALUE_TAX_SUMMARY_METRICS:
            values = [
                float(item[metric])
                for item in rows
                if item.get(metric) is not None
            ]
            row[f"head_median_{metric}"] = median(values) if values else None
        head_medians.append(row)

    seed_group_fields = (
        "sample_id",
        "dataset_index",
        "layer_id",
        *pair_fields,
    )
    article_cells: List[Dict] = []
    for key, rows in _group_rows(head_medians, seed_group_fields).items():
        row = {name: value for name, value in zip(seed_group_fields, key)}
        row["seed_count"] = len(rows)
        row["head_count_min"] = min(int(item["head_count"]) for item in rows)
        row["head_count_max"] = max(int(item["head_count"]) for item in rows)
        for metric in PAIRWISE_VALUE_TAX_SUMMARY_METRICS:
            field = f"head_median_{metric}"
            values = [
                float(item[field])
                for item in rows
                if item.get(field) is not None
            ]
            row[f"seed_median_head_median_{metric}"] = (
                median(values) if values else None
            )
        article_cells.append(row)

    summary_fields = ("layer_id", *pair_fields)
    summaries: List[Dict] = []
    for key, rows in _group_rows(article_cells, summary_fields).items():
        row = {name: value for name, value in zip(summary_fields, key)}
        row.update(
            {
                "record_level": "layer_pair_article_summary",
                "article_count": len(rows),
                "seed_count_min": min(int(item["seed_count"]) for item in rows),
                "seed_count_max": max(int(item["seed_count"]) for item in rows),
                "head_count_min": min(int(item["head_count_min"]) for item in rows),
                "head_count_max": max(int(item["head_count_max"]) for item in rows),
                "bootstrap_replicates": int(bootstrap_replicates),
                "aggregation_order": "kv_head_median_then_seed_median_then_article_median",
            }
        )
        for metric in PAIRWISE_VALUE_TAX_SUMMARY_METRICS:
            field = f"seed_median_head_median_{metric}"
            values = [
                float(item[field])
                for item in rows
                if item.get(field) is not None
            ]
            row[f"article_count_{metric}"] = len(values)
            if not values:
                row[f"article_median_{metric}"] = None
                row[f"bootstrap_median_p025_{metric}"] = None
                row[f"bootstrap_median_p500_{metric}"] = None
                row[f"bootstrap_median_p975_{metric}"] = None
                continue
            lower, center, upper = _bootstrap_median_interval(
                values,
                bootstrap_replicates,
                _pairwise_bootstrap_seed((*key, metric)),
            )
            row[f"article_median_{metric}"] = median(values)
            row[f"bootstrap_median_p025_{metric}"] = lower
            row[f"bootstrap_median_p500_{metric}"] = center
            row[f"bootstrap_median_p975_{metric}"] = upper
        summaries.append(row)
    return summaries


def build_selector_joint_summary(
    joint_records: Sequence[Mapping],
) -> List[Dict]:
    """Summarize Frozen-VP versus Mass-OMP after per-head budget sums."""

    frozen_ids = sorted(
        {
            str(row["selector_id"])
            for row in joint_records
            if str(row["selector_id"]).startswith("frozen_vp_greedy_top")
        }
    )
    if len(frozen_ids) > 1:
        raise ValueError("selector summary contains multiple Frozen-VP method IDs")
    if not frozen_ids:
        return []
    frozen_id = frozen_ids[0]
    unit_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
        "fit_mode",
    )
    pairs: List[Dict] = []
    for key, rows in _group_rows(joint_records, unit_keys).items():
        by_selector = {str(row["selector_id"]): row for row in rows}
        if MASS_METHOD_ID not in by_selector or frozen_id not in by_selector:
            continue
        mass = by_selector[MASS_METHOD_ID]
        frozen = by_selector[frozen_id]
        pairs.append(
            {
                **{name: value for name, value in zip(unit_keys, key)},
                "record_level": "pair_unit",
                "mass_selector_id": MASS_METHOD_ID,
                "frozen_selector_id": frozen_id,
                "frozen_gain_fit": _safe_gain(
                    mass["j_output_fit"], frozen["j_output_fit"]
                ),
                "frozen_gain_test": (
                    None
                    if mass.get("j_output_test") is None
                    or frozen.get("j_output_test") is None
                    else _safe_gain(
                        mass["j_output_test"], frozen["j_output_test"]
                    )
                ),
                "mass_j_output_fit": mass["j_output_fit"],
                "frozen_j_output_fit": frozen["j_output_fit"],
                "mass_j_output_test": mass.get("j_output_test"),
                "frozen_j_output_test": frozen.get("j_output_test"),
                "budgets_aggregated_within_head": True,
            }
        )
    aggregated = _aggregate_metric_rows(
        pairs,
        ("frozen_gain_fit", "frozen_gain_test"),
        ("fit_mode",),
    )
    return [*pairs, *aggregated]


def build_parameter_sharing_summary(
    joint_records: Sequence[Mapping],
) -> List[Dict]:
    """Report signed beta/Value sharing costs and their interaction."""

    required = set(SHARING_TAX_FIT_MODES)
    unit_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
        "selector_id",
    )
    pairs: List[Dict] = []
    for key, rows in _group_rows(joint_records, unit_keys).items():
        by_mode = {str(row["fit_mode"]): row for row in rows}
        if not required.issubset(by_mode):
            continue
        base = by_mode["independent_refit"]
        beta = by_mode["shared_beta_only"]
        value = by_mode["shared_value_only"]
        joint = by_mode["joint_shared_sum"]
        anchor = by_mode.get("max_budget_anchor")
        row = {
            **{name: value_ for name, value_ in zip(unit_keys, key)},
            "record_level": "pair_unit",
            "budgets_aggregated_within_head": True,
        }
        for split in ("fit", "test"):
            field_name = f"j_output_{split}"
            values = [by_mode[mode].get(field_name) for mode in required]
            if any(item is None for item in values):
                for metric in (
                    "delta_beta",
                    "delta_value",
                    "delta_joint",
                    "interaction_beta_value",
                    "joint_vs_anchor_gain",
                ):
                    row[f"{metric}_{split}"] = None
                continue
            delta_beta = float(beta[field_name]) - float(base[field_name])
            delta_value = float(value[field_name]) - float(base[field_name])
            delta_joint = float(joint[field_name]) - float(base[field_name])
            row[f"delta_beta_{split}"] = delta_beta
            row[f"delta_value_{split}"] = delta_value
            row[f"delta_joint_{split}"] = delta_joint
            row[f"interaction_beta_value_{split}"] = (
                delta_joint - delta_beta - delta_value
            )
            row[f"joint_vs_anchor_gain_{split}"] = (
                None
                if anchor is None or anchor.get(field_name) is None
                else _safe_gain(anchor[field_name], joint[field_name])
            )
        pairs.append(row)
    metrics = tuple(
        f"{name}_{split}"
        for split in ("fit", "test")
        for name in (
            "delta_beta",
            "delta_value",
            "delta_joint",
            "interaction_beta_value",
            "joint_vs_anchor_gain",
        )
    )
    aggregated = _aggregate_metric_rows(pairs, metrics, ("selector_id",))
    return [*pairs, *aggregated]


def _linear_quantile(values: Sequence[float], probability: float) -> Optional[float]:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    position = probability * (len(finite) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return finite[lower]
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def _present_floats(rows: Sequence[Mapping], field_name: str) -> List[float]:
    return [
        float(row[field_name])
        for row in rows
        if row.get(field_name) is not None
        and math.isfinite(float(row[field_name]))
    ]


def build_layer_budget_tax_summary(
    joint_records: Sequence[Mapping], epsilon: float = 1e-12
) -> List[Dict]:
    """Build paired per-budget Elastic tax with head->seed->article aggregation."""

    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    required = set(SHARING_TAX_FIT_MODES)
    unit_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "kv_head_id",
        "fit_seed",
        "selector_id",
        "budget_tokens",
    )
    components = ("beta", "value", "joint", "interaction_beta_value")
    metric_names = tuple(
        name
        for split in ("fit", "test")
        for name in (
            f"independent_loss_{split}",
            *(f"delta_{component}_{split}" for component in components),
            *(
                f"relative_delta_{component}_{split}"
                for component in components
            ),
        )
    )
    tax_metric_names = tuple(
        name for name in metric_names if not name.startswith("independent_loss_")
    )

    head_pairs: List[Dict] = []
    for key, rows in _group_rows(joint_records, unit_keys).items():
        by_mode = {str(row["fit_mode"]): row for row in rows}
        if not required.issubset(by_mode):
            continue
        base = by_mode["independent_refit"]
        beta = by_mode["shared_beta_only"]
        value = by_mode["shared_value_only"]
        joint = by_mode["joint_shared_sum"]
        row = {
            **{name: value_ for name, value_ in zip(unit_keys, key)},
            "record_level": "head_pair",
        }
        for split in ("fit", "test"):
            field_name = f"l_output_{split}"
            losses = {
                "independent": base.get(field_name),
                "beta": beta.get(field_name),
                "value": value.get(field_name),
                "joint": joint.get(field_name),
            }
            if any(item is None for item in losses.values()):
                row[f"independent_loss_{split}"] = None
                for component in components:
                    row[f"delta_{component}_{split}"] = None
                    row[f"relative_delta_{component}_{split}"] = None
                continue
            independent = float(losses["independent"])
            delta_beta = float(losses["beta"]) - independent
            delta_value = float(losses["value"]) - independent
            delta_joint = float(losses["joint"]) - independent
            interaction = delta_joint - delta_beta - delta_value
            denominator = abs(independent) + epsilon
            row[f"independent_loss_{split}"] = independent
            for component, delta in (
                ("beta", delta_beta),
                ("value", delta_value),
                ("joint", delta_joint),
                ("interaction_beta_value", interaction),
            ):
                row[f"delta_{component}_{split}"] = delta
                row[f"relative_delta_{component}_{split}"] = delta / denominator
        head_pairs.append(row)

    seed_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "fit_seed",
        "selector_id",
        "budget_tokens",
    )
    seed_rows: List[Dict] = []
    for key, rows in _group_rows(head_pairs, seed_keys).items():
        row = {
            **{name: value for name, value in zip(seed_keys, key)},
            "record_level": "seed_layer_budget",
            "head_count": len(rows),
        }
        for metric in metric_names:
            values = _present_floats(rows, metric)
            row[f"head_median_{metric}"] = median(values) if values else None
            if metric in tax_metric_names:
                row[f"positive_head_count_{metric}"] = sum(
                    value > 0 for value in values
                )
                row[f"positive_head_fraction_{metric}"] = (
                    sum(value > 0 for value in values) / len(values)
                    if values
                    else None
                )
        for split in ("fit", "test"):
            metric = f"relative_delta_joint_{split}"
            values = _present_floats(rows, metric)
            q25 = _linear_quantile(values, 0.25)
            q75 = _linear_quantile(values, 0.75)
            row[f"head_q25_{metric}"] = q25
            row[f"head_q75_{metric}"] = q75
            row[f"head_iqr_{metric}"] = (
                None if q25 is None or q75 is None else q75 - q25
            )
        seed_rows.append(row)

    article_keys = (
        "sample_id",
        "dataset_index",
        "layer_id",
        "selector_id",
        "budget_tokens",
    )
    article_rows: List[Dict] = []
    for key, rows in _group_rows(seed_rows, article_keys).items():
        row = {
            **{name: value for name, value in zip(article_keys, key)},
            "record_level": "article_layer_budget",
            "seed_count": len(rows),
            "heads_aggregated_before_seeds": True,
        }
        for metric in metric_names:
            values = _present_floats(rows, f"head_median_{metric}")
            row[f"seed_median_head_median_{metric}"] = (
                median(values) if values else None
            )
            if metric in tax_metric_names:
                row[f"positive_seed_count_{metric}"] = sum(
                    value > 0 for value in values
                )
        for split in ("fit", "test"):
            metric = f"relative_delta_joint_{split}"
            fractions = _present_floats(
                rows, f"positive_head_fraction_{metric}"
            )
            q25_values = _present_floats(rows, f"head_q25_{metric}")
            q75_values = _present_floats(rows, f"head_q75_{metric}")
            iqrs = _present_floats(rows, f"head_iqr_{metric}")
            row[f"seed_median_positive_head_fraction_{metric}"] = (
                median(fractions) if fractions else None
            )
            row[f"seed_median_head_iqr_{metric}"] = (
                median(iqrs) if iqrs else None
            )
            row[f"seed_median_head_q25_{metric}"] = (
                median(q25_values) if q25_values else None
            )
            row[f"seed_median_head_q75_{metric}"] = (
                median(q75_values) if q75_values else None
            )
        article_rows.append(row)

    layer_budget_rows: List[Dict] = []
    for key, rows in _group_rows(
        article_rows, ("layer_id", "selector_id", "budget_tokens")
    ).items():
        layer_id, selector_id, budget_tokens = key
        row = {
            "layer_id": layer_id,
            "selector_id": selector_id,
            "budget_tokens": budget_tokens,
            "record_level": "layer_budget_summary",
            "article_count": len(rows),
        }
        for metric in metric_names:
            field_name = f"seed_median_head_median_{metric}"
            values = _present_floats(rows, field_name)
            row[f"article_median_{metric}"] = median(values) if values else None
            if metric in tax_metric_names:
                row[f"positive_article_count_{metric}"] = sum(
                    value > 0 for value in values
                )
                row[f"positive_article_fraction_{metric}"] = (
                    sum(value > 0 for value in values) / len(values)
                    if values
                    else None
                )
        for split in ("fit", "test"):
            metric = f"relative_delta_joint_{split}"
            fractions = _present_floats(
                rows, f"seed_median_positive_head_fraction_{metric}"
            )
            q25_values = _present_floats(
                rows, f"seed_median_head_q25_{metric}"
            )
            q75_values = _present_floats(
                rows, f"seed_median_head_q75_{metric}"
            )
            iqrs = _present_floats(rows, f"seed_median_head_iqr_{metric}")
            row[f"median_positive_head_fraction_{metric}"] = (
                median(fractions) if fractions else None
            )
            row[f"median_head_iqr_{metric}"] = (
                median(iqrs) if iqrs else None
            )
            row[f"article_median_head_q25_{metric}"] = (
                median(q25_values) if q25_values else None
            )
            row[f"article_median_head_q75_{metric}"] = (
                median(q75_values) if q75_values else None
            )
        layer_budget_rows.append(row)

    layer_rows: List[Dict] = []
    for key, rows in _group_rows(layer_budget_rows, ("layer_id", "selector_id")).items():
        layer_id, selector_id = key
        by_budget = {
            int(row["budget_tokens"]): row
            for row in rows
            if row.get("article_median_relative_delta_joint_test") is not None
        }
        values = [
            float(row["article_median_relative_delta_joint_test"])
            for row in by_budget.values()
        ]
        low_values = [
            float(row["article_median_relative_delta_joint_test"])
            for budget, row in by_budget.items()
            if budget <= 6
        ]
        high_values = [
            float(row["article_median_relative_delta_joint_test"])
            for budget, row in by_budget.items()
            if budget >= 8
        ]
        affected_budget_count = sum(
            float(row["article_median_relative_delta_joint_test"]) >= 0.01
            and float(
                row.get(
                    "median_positive_head_fraction_relative_delta_joint_test"
                )
                or 0.0
            )
            >= 0.75
            for row in by_budget.values()
        )
        layer_rows.append(
            {
                "layer_id": layer_id,
                "selector_id": selector_id,
                "record_level": "layer_summary",
                "budget_count": len(by_budget),
                "budgets": ",".join(str(value) for value in sorted(by_budget)),
                "worst_prefix_relative_delta_joint_test": (
                    max(values) if values else None
                ),
                "max_abs_prefix_relative_delta_joint_test": (
                    max(abs(value) for value in values) if values else None
                ),
                "crossover_range_relative_delta_joint_test": (
                    max(values) - min(values) if values else None
                ),
                "low_budget_median_relative_delta_joint_test": (
                    median(low_values) if low_values else None
                ),
                "high_budget_median_relative_delta_joint_test": (
                    median(high_values) if high_values else None
                ),
                "affected_budget_count_1pct_75pct_heads": affected_budget_count,
            }
        )

    return [
        *head_pairs,
        *seed_rows,
        *article_rows,
        *layer_budget_rows,
        *layer_rows,
    ]


__all__ = [
    "FIT_MODE_FLAGS",
    "JOINT_FIT_MODES",
    "JOINT_SELECTOR_KINDS",
    "PAIRWISE_VALUE_TAX_LOW_CURVATURE_RELATIVE_CUTOFF",
    "PAIRWISE_VALUE_TAX_SUMMARY_METRICS",
    "SHARING_TAX_FIT_MODES",
    "VALUE_TRANSITION_BETA_REGIMES",
    "JointBudgetCache",
    "VPJointBudgetConfig",
    "VPJointBudgetResult",
    "build_parameter_sharing_summary",
    "build_pairwise_value_tax_summary",
    "build_layer_budget_tax_summary",
    "build_selector_joint_summary",
    "pairwise_value_tax_budget_pairs",
    "run_vp_joint_budget_experiment",
]
