"""Paper-response spectrum audit for one fixed OMP trajectory.

This module keeps the response covariance from ``The Risk of KV Cache
Compression`` separate from the (optional) output refit.  The response Gram is
formed in token space, so it never materializes a
``token x token x query x value_dim`` tensor.
"""

from __future__ import annotations

import math
import time
import hashlib
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    compact_design,
    pad_design,
    teacher_output,
)
from compaction.analysis.routing_diagnostics import (
    build_routing_paired_summary,
    heldout_routing_records,
)


ResponseSpectrumProblem = DualBudgetProblem
ProgressCallback = Callable[[Mapping[str, object]], None]


@dataclass(frozen=True)
class ResponseSpectrumConfig:
    """Controls for a scalar-only OMP response-spectrum audit."""

    budgets: Tuple[int, ...]
    response_dtype: str = "bfloat16"
    response_query_chunk: int = 32
    spec_max_queries: Optional[int] = None
    spec_seed: int = 0
    beta_max_iter: int = 20
    beta_tolerance: float = 1e-7
    response_eigen_rtol: float = 1e-7
    projection_rtol: float = 1e-8
    projection_check_tolerance: float = 1e-7
    response_greedy_candidate_chunk: int = 256
    run_response_greedy: bool = True
    refit_response_greedy: bool = False
    fit_shared_value: bool = False
    fit_high_budget_beta_shared_value: bool = False
    routing_transition_pairs: Tuple[Tuple[int, int], ...] = ()
    routing_oracle_rank_rtol: float = 1e-12
    routing_decomposition_tolerance: float = 1e-8
    barycenter_warning_threshold: float = 1e-4
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        budgets = tuple(int(value) for value in self.budgets)
        if not budgets or any(value <= 0 for value in budgets):
            raise ValueError("budgets must be non-empty and positive")
        if any(left >= right for left, right in zip(budgets, budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        if self.response_dtype not in {"bfloat16", "float16"}:
            raise ValueError("response_dtype must be bfloat16 or float16")
        if self.response_query_chunk not in {16, 32}:
            raise ValueError("response_query_chunk must be 16 or 32")
        if self.spec_max_queries is not None and self.spec_max_queries <= 0:
            raise ValueError("spec_max_queries must be positive when provided")
        if self.beta_max_iter <= 0 or self.beta_tolerance < 0:
            raise ValueError("invalid beta optimization controls")
        if self.response_eigen_rtol <= 0 or self.projection_rtol <= 0:
            raise ValueError("response/projection rank tolerances must be positive")
        if self.projection_check_tolerance <= 0:
            raise ValueError("projection_check_tolerance must be positive")
        if self.response_greedy_candidate_chunk <= 0:
            raise ValueError("response_greedy_candidate_chunk must be positive")
        if self.refit_response_greedy and not self.run_response_greedy:
            raise ValueError("response-greedy refit requires response-greedy ordering")
        if self.fit_shared_value and len(budgets) < 2:
            raise ValueError("shared-Value fitting requires at least two budgets")
        if self.fit_high_budget_beta_shared_value and len(budgets) < 2:
            raise ValueError("high-budget-beta shared-Value fitting requires at least two budgets")
        if self.fit_high_budget_beta_shared_value and not self.refit_response_greedy:
            raise ValueError("high-budget-beta shared-Value fitting requires paired response-greedy refit")
        pairs = tuple((int(start), int(stop)) for start, stop in self.routing_transition_pairs)
        if len(set(pairs)) != len(pairs):
            raise ValueError("routing transition pairs must be unique")
        if any(start <= 0 or stop <= start for start, stop in pairs):
            raise ValueError("routing transition pairs must satisfy 0 < from < to")
        if any(start not in budgets or stop not in budgets for start, stop in pairs):
            raise ValueError("routing transition endpoints must be requested budgets")
        if pairs and not self.refit_response_greedy:
            raise ValueError("routing transition audit requires paired response-greedy refit")
        if self.routing_oracle_rank_rtol <= 0 or self.routing_decomposition_tolerance <= 0:
            raise ValueError("routing transition numerical tolerances must be positive")
        if self.barycenter_warning_threshold <= 0 or self.epsilon <= 0:
            raise ValueError("invalid numerical controls")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "routing_transition_pairs", pairs)


@dataclass
class _SupportFit:
    indices: Tuple[int, ...]
    beta: torch.Tensor
    value: torch.Tensor
    fit_sse: float
    initial_losses: Dict[str, float]
    best_initialization: str
    optimization_records: List[Dict]


@dataclass
class _SharedValueFit:
    """One maximum-width Value shared by budget-specific beta prefixes."""

    value: torch.Tensor
    fit_sse_by_budget: Dict[int, float]
    joint_fit_sse: float
    joint_target_sse: float


@dataclass
class _HighBudgetBetaSharedValueFit:
    """A shared Value paired with direct prefixes of one maximum-budget beta."""

    shared_value_fit: _SharedValueFit
    beta_by_budget: Dict[int, torch.Tensor]


@dataclass
class _RoutingProjectionOracle:
    value: torch.Tensor
    loss: float
    numerical_rank: int
    rank_cutoff: float
    sigma_max: float
    sigma_min_positive: float
    condition_number: float
    pseudoinverse_operator_norm: float
    value_frobenius_norm: float


@dataclass
class ResponseSpectrumResult:
    """JSON-safe audit result.  Runtime tensors are deliberately not exposed."""

    state_records: List[Dict]
    routing_transition_records: List[Dict]
    comparison_records: List[Dict]
    routing_diagnostics: List[Dict]
    routing_paired_summary: List[Dict]
    diagnostics: Dict


def _center(beta: torch.Tensor) -> torch.Tensor:
    return beta - beta.mean()


def _loss(design: torch.Tensor, value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (design @ value - target).square().sum()


def _fit_support(
    problem: ResponseSpectrumProblem,
    omp: OMPCompaction,
    indices: Sequence[int],
    target: torch.Tensor,
    config: ResponseSpectrumConfig,
) -> _SupportFit:
    """Best-found variable-projection beta/Value refit for a fixed support."""

    support = tuple(int(index) for index in indices)
    if not support or len(set(support)) != len(support):
        raise ValueError("support must contain unique indices")
    selected = torch.tensor(support, device=problem.full_k.device, dtype=torch.long)
    keys = problem.full_k.index_select(0, selected)
    staged = omp.fit_beta_for_indices(
        problem.full_k, problem.q_fit, list(support), problem.attention_bias_fit
    ).detach().float()
    starts = (("staged_beta", staged), ("zero_beta", torch.zeros_like(staged)))
    unique_starts: List[Tuple[str, torch.Tensor]] = []
    for name, start in starts:
        centered = _center(start)
        if not any(torch.allclose(centered, old, atol=1e-7, rtol=0.0) for _, old in unique_starts):
            unique_starts.append((name, centered))

    best: Optional[_SupportFit] = None
    initial_losses: Dict[str, float] = {}
    records: List[Dict] = []
    for name, start in unique_starts:
        raw_beta = torch.nn.Parameter(start.clone())

        def profiled_loss() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            beta = _center(raw_beta)
            design = compact_design(problem.q_fit, keys, beta)
            value = torch.linalg.lstsq(design, target).solution
            return _loss(design, value, target), design, value

        with torch.no_grad():
            start_loss, _, _ = profiled_loss()
        initial_losses[name] = float(start_loss.item())
        optimizer = torch.optim.LBFGS(
            [raw_beta],
            lr=0.5,
            max_iter=config.beta_max_iter,
            max_eval=max(2, 2 * config.beta_max_iter),
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_change=config.beta_tolerance,
        )
        evaluations = 0
        stop_reason = "max_iter"

        def closure() -> torch.Tensor:
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad(set_to_none=True)
            objective, _, _ = profiled_loss()
            if not bool(torch.isfinite(objective).item()):
                raise FloatingPointError("non-finite variable-projection objective")
            objective.backward()
            return objective

        try:
            optimizer.step(closure)
        except (RuntimeError, FloatingPointError) as exc:
            stop_reason = f"optimizer_failure:{type(exc).__name__}"
        with torch.no_grad():
            final_loss, _, final_value = profiled_loss()
            if not bool(torch.isfinite(final_loss).item()):
                raise RuntimeError("variable-projection refit returned non-finite loss")
            fit = _SupportFit(
                indices=support,
                beta=_center(raw_beta.detach()).float().clone(),
                value=final_value.detach().float().clone(),
                fit_sse=float(final_loss.item()),
                initial_losses={},
                best_initialization=name,
                optimization_records=[],
            )
        records.append(
            {
                "initialization": name,
                "initial_loss": initial_losses[name],
                "final_loss": fit.fit_sse,
                "lbfgs_function_evaluations": evaluations,
                "stop_reason": stop_reason,
            }
        )
        if best is None or fit.fit_sse < best.fit_sse:
            best = fit

    assert best is not None
    best.initial_losses = initial_losses
    best.optimization_records = records
    return best


def _validation_sse(problem: ResponseSpectrumProblem, fit: _SupportFit) -> Tuple[float, float]:
    selected = torch.tensor(fit.indices, device=problem.full_k.device, dtype=torch.long)
    keys = problem.full_k.index_select(0, selected)
    numerator = 0.0
    denominator = 0.0
    for group in problem.test_query_groups:
        queries = group.queries.reshape(-1, group.queries.shape[-1])
        target = teacher_output(queries, problem.full_k, problem.full_v)
        design = compact_design(queries, keys, fit.beta)
        numerator += float((design @ fit.value - target).double().square().sum().item())
        denominator += float(target.double().square().sum().item())
    return numerator, denominator


def _routing_projection_oracle(
    routing: torch.Tensor,
    target: torch.Tensor,
    config: ResponseSpectrumConfig,
) -> _RoutingProjectionOracle:
    """FP64 truncated-SVD projection oracle for one fixed routing matrix."""

    design = routing.detach().double()
    target64 = target.detach().double()
    if not bool(torch.isfinite(design).all().item()):
        raise FloatingPointError("routing projection oracle received non-finite design")
    # One FP64 economy SVD both defines the numerical rank and gives the
    # minimum-norm least-squares Value.  Do not fall back to normal equations:
    # their conditioning would obscure the diagnostic we want to measure.
    left, singular_values, right = torch.linalg.svd(design, full_matrices=False)
    if singular_values.numel() == 0:
        raise RuntimeError("routing projection oracle received an empty design")
    sigma_max = float(singular_values[0].item())
    cutoff = max(config.epsilon, sigma_max * config.routing_oracle_rank_rtol)
    keep = singular_values > cutoff
    rank = int(keep.sum().item())
    if rank == 0:
        value = torch.zeros(
            (design.shape[1], target64.shape[1]), device=design.device, dtype=torch.float64
        )
        residual = target64
        sigma_min = 0.0
        condition = 0.0
        pinv_norm = 0.0
    else:
        left = left[:, :rank]
        right = right[:rank, :]
        retained = singular_values[:rank]
        projected_target = left.T @ target64
        value = right.T @ (projected_target / retained.unsqueeze(1))
        residual = target64 - left @ projected_target
        sigma_min = float(retained[-1].item())
        condition = sigma_max / sigma_min
        pinv_norm = 1.0 / sigma_min
    loss = float(residual.square().sum().item())
    if not math.isfinite(loss) or loss < 0.0 or not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError("routing projection oracle returned non-finite values")
    return _RoutingProjectionOracle(
        value=value.detach().clone(),
        loss=loss,
        numerical_rank=rank,
        rank_cutoff=cutoff,
        sigma_max=sigma_max,
        sigma_min_positive=sigma_min,
        condition_number=condition,
        pseudoinverse_operator_norm=pinv_norm,
        value_frobenius_norm=float(value.norm().item()),
    )


def _routing_transition_records(
    problem: ResponseSpectrumProblem,
    target: torch.Tensor,
    selection_method: str,
    supports: Mapping[int, Sequence[int]],
    fits_by_budget: Mapping[int, _SupportFit],
    config: ResponseSpectrumConfig,
    progress: Optional[ProgressCallback] = None,
) -> List[Dict]:
    """Attribute a budget-block change to append gain, routing, beta, and solver effects."""

    records: List[Dict] = []
    for from_budget, to_budget in config.routing_transition_pairs:
        if progress is not None:
            progress({
                "stage": "routing_transition_start",
                "selection_method": selection_method,
                "from_budget": from_budget,
                "to_budget": to_budget,
            })
        old_fit = fits_by_budget[from_budget]
        full_fit = fits_by_budget[to_budget]
        old_indices = tuple(int(index) for index in supports[from_budget])
        full_indices = tuple(int(index) for index in supports[to_budget])
        if tuple(old_fit.indices) != old_indices or tuple(full_fit.indices) != full_indices:
            raise ValueError("routing transition fit does not match its declared support")
        if full_indices[:from_budget] != old_indices:
            raise ValueError("routing transition supports must be direct prefixes")

        old_keys = problem.full_k.index_select(
            0, torch.as_tensor(old_indices, device=problem.full_k.device, dtype=torch.long)
        ).double()
        appended_indices = full_indices[from_budget:]
        appended_keys = problem.full_k.index_select(
            0, torch.as_tensor(appended_indices, device=problem.full_k.device, dtype=torch.long)
        ).double()
        full_keys = problem.full_k.index_select(
            0, torch.as_tensor(full_indices, device=problem.full_k.device, dtype=torch.long)
        ).double()
        queries = problem.q_fit.double()
        scale = math.sqrt(problem.full_k.shape[1])
        old_logits = queries @ old_keys.T / scale + old_fit.beta.double().unsqueeze(0)
        old_log_partition = torch.logsumexp(old_logits, dim=1, keepdim=True)
        routing_old = torch.exp(old_logits - old_log_partition)
        appended_logits = (
            queries @ appended_keys.T / scale
            + full_fit.beta[from_budget:].double().unsqueeze(0)
        )
        append_ratio = torch.exp(appended_logits - old_log_partition)
        routing_append = torch.cat((routing_old, append_ratio), dim=1)
        routing_normalized = routing_append / (1.0 + append_ratio.sum(dim=1, keepdim=True))
        full_logits = queries @ full_keys.T / scale + full_fit.beta.double().unsqueeze(0)
        routing_full = torch.softmax(full_logits, dim=1)
        if not all(bool(torch.isfinite(item).all().item()) for item in (
            routing_old, routing_append, routing_normalized, routing_full,
        )):
            raise FloatingPointError("non-finite routing transition state")

        oracle_old = _routing_projection_oracle(routing_old, target, config)
        oracle_append = _routing_projection_oracle(routing_append, target, config)
        oracle_normalized = _routing_projection_oracle(routing_normalized, target, config)
        oracle_full = _routing_projection_oracle(routing_full, target, config)
        actual_fit_sse = float(
            (routing_full @ full_fit.value.double() - target.double()).square().sum().item()
        )
        if not math.isfinite(actual_fit_sse) or actual_fit_sse < 0.0:
            raise FloatingPointError("routing transition stored Value returned invalid loss")
        gain = oracle_old.loss - oracle_append.loss
        routing_cost = oracle_normalized.loss - oracle_append.loss
        beta_cost = oracle_full.loss - oracle_normalized.loss
        decomposition_error = (oracle_old.loss - oracle_full.loss) - (gain - routing_cost - beta_cost)
        relative_decomposition_error = abs(decomposition_error) / max(
            abs(oracle_old.loss), abs(oracle_full.loss), config.epsilon
        )
        if relative_decomposition_error > config.routing_decomposition_tolerance:
            raise RuntimeError(
                f"routing transition decomposition failed for {selection_method} "
                f"{from_budget}->{to_budget}: relative_error={relative_decomposition_error}"
            )
        record = {
            "selection_method": selection_method,
            "from_budget": from_budget,
            "to_budget": to_budget,
            "beta_from_source": "independent_best_found_refit",
            "beta_to_source": "independent_best_found_refit",
            "routing_oracle_rank_rtol": config.routing_oracle_rank_rtol,
            "routing_decomposition_tolerance": config.routing_decomposition_tolerance,
            "routing_loss_from_sse": oracle_old.loss,
            "routing_loss_append_sse": oracle_append.loss,
            "routing_loss_normalized_sse": oracle_normalized.loss,
            "routing_loss_full_sse": oracle_full.loss,
            "routing_append_gain_sse": gain,
            "routing_deformation_cost_sse": routing_cost,
            "beta_change_cost_sse": beta_cost,
            "routing_decomposition_error_sse": decomposition_error,
            "routing_decomposition_relative_error": relative_decomposition_error,
            "full_routing_projection_loss_sse": oracle_full.loss,
            "full_routing_actual_fit_sse_fp64": actual_fit_sse,
            "full_routing_recorded_fit_sse": full_fit.fit_sse,
            "full_routing_solver_gap_sse": actual_fit_sse - oracle_full.loss,
            "full_routing_numerical_rank": oracle_full.numerical_rank,
            "full_routing_rank_cutoff": oracle_full.rank_cutoff,
            "full_routing_sigma_max": oracle_full.sigma_max,
            "full_routing_sigma_min_positive": oracle_full.sigma_min_positive,
            "full_routing_condition_number": oracle_full.condition_number,
            "full_routing_pseudoinverse_operator_norm": oracle_full.pseudoinverse_operator_norm,
            "full_routing_oracle_value_frobenius_norm": oracle_full.value_frobenius_norm,
        }
        records.append(record)
        if progress is not None:
            progress({
                "stage": "routing_transition_complete",
                "selection_method": selection_method,
                "from_budget": from_budget,
                "to_budget": to_budget,
                "routing_append_gain_sse": gain,
                "routing_deformation_cost_sse": routing_cost,
                "beta_change_cost_sse": beta_cost,
                "full_routing_solver_gap_sse": record["full_routing_solver_gap_sse"],
            })
    return records


def _fit_shared_value(
    problem: ResponseSpectrumProblem,
    supports: Mapping[int, Sequence[int]],
    fits_by_budget: Mapping[int, _SupportFit],
    target: torch.Tensor,
    target_sse: float,
    config: ResponseSpectrumConfig,
) -> _SharedValueFit:
    """Fit one Value table against stacked designs with independent beta per budget.

    Each row block uses the fixed, independently refit beta for that budget.
    The maximum-width Value is the sole jointly fitted object:
    ``min_V sum_b ||pad(X_b(beta_b)) V - Y||_F^2``.
    """

    maximum_budget = config.budgets[-1]
    maximum_support = tuple(int(index) for index in supports[maximum_budget])
    if any(
        tuple(int(index) for index in supports[budget]) != maximum_support[:budget]
        for budget in config.budgets
    ):
        raise ValueError("shared-Value fitting requires supports that are direct prefixes")
    if set(fits_by_budget) != set(config.budgets):
        raise ValueError("shared-Value fitting requires one beta fit per budget")

    designs: Dict[int, torch.Tensor] = {}
    for budget in config.budgets:
        fit = fits_by_budget[int(budget)]
        if tuple(fit.indices) != tuple(int(index) for index in supports[budget]):
            raise ValueError("shared-Value beta fit does not match its support")
        selected = torch.as_tensor(
            fit.indices, device=problem.full_k.device, dtype=torch.long
        )
        keys = problem.full_k.index_select(0, selected)
        designs[int(budget)] = compact_design(problem.q_fit, keys, fit.beta)

    stacked_design = torch.cat(
        [pad_design(designs[int(budget)], maximum_budget) for budget in config.budgets],
        dim=0,
    )
    stacked_target = torch.cat([target for _ in config.budgets], dim=0)
    value = torch.linalg.lstsq(stacked_design, stacked_target).solution.float()
    if not bool(torch.isfinite(value).all().item()):
        raise RuntimeError("shared-Value least squares returned non-finite Value")

    fit_sse_by_budget: Dict[int, float] = {}
    for budget in config.budgets:
        residual = designs[int(budget)].float() @ value[:budget] - target.float()
        loss = float(residual.double().square().sum().item())
        if not math.isfinite(loss) or loss < 0.0:
            raise RuntimeError(f"shared-Value fit returned invalid loss at budget={budget}")
        fit_sse_by_budget[int(budget)] = loss
    return _SharedValueFit(
        value=value.detach().clone(),
        fit_sse_by_budget=fit_sse_by_budget,
        joint_fit_sse=sum(fit_sse_by_budget.values()),
        joint_target_sse=float(target_sse) * len(config.budgets),
    )


def _fit_high_budget_beta_shared_value(
    problem: ResponseSpectrumProblem,
    supports: Mapping[int, Sequence[int]],
    fits_by_budget: Mapping[int, _SupportFit],
    target: torch.Tensor,
    target_sse: float,
    config: ResponseSpectrumConfig,
) -> _HighBudgetBetaSharedValueFit:
    """Use direct prefixes of the maximum-budget fully-refit beta with one Value.

    Unlike ``_fit_shared_value``, the small-budget beta values are not allowed
    to use their independently refit optima.  They are exact prefixes of the
    maximum-budget beta, making the routing parameters directly truncatable.
    """

    maximum_budget = config.budgets[-1]
    if maximum_budget not in fits_by_budget:
        raise ValueError("high-budget-beta shared-Value fitting requires the maximum beta")
    anchor = fits_by_budget[maximum_budget]
    if anchor.beta.numel() != maximum_budget:
        raise ValueError("maximum-budget beta has an unexpected length")
    anchored_fits: Dict[int, _SupportFit] = {}
    beta_by_budget: Dict[int, torch.Tensor] = {}
    for budget in config.budgets:
        beta_prefix = anchor.beta[:budget].detach().clone()
        beta_by_budget[int(budget)] = beta_prefix
        anchored_fits[int(budget)] = _SupportFit(
            indices=tuple(int(index) for index in supports[budget]),
            beta=beta_prefix,
            value=torch.empty(
                budget,
                problem.full_v.shape[1],
                device=problem.full_v.device,
                dtype=torch.float32,
            ),
            fit_sse=math.inf,
            initial_losses={},
            best_initialization="highest_budget_beta_prefix",
            optimization_records=[],
        )
    return _HighBudgetBetaSharedValueFit(
        shared_value_fit=_fit_shared_value(
            problem, supports, anchored_fits, target, target_sse, config
        ),
        beta_by_budget=beta_by_budget,
    )


def _response_compute_dtype(device: torch.device, configured: str) -> torch.dtype:
    # CPU low-precision matmul is not consistently supported across PyTorch builds.
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if configured == "bfloat16" else torch.float16


def _spec_query_indices(
    query_count: int,
    maximum: Optional[int],
    seed: int,
) -> torch.Tensor:
    if maximum is None or maximum >= query_count:
        return torch.arange(query_count, dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randperm(query_count, generator=generator)[:maximum].sort().values


def _standard_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_bias: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 log-alpha, alpha, and FullKV attention output."""

    logits = queries.to(compute_dtype) @ keys.to(compute_dtype).T
    logits = logits.float() / math.sqrt(keys.shape[1])
    if attention_bias is not None:
        logits = logits + torch.broadcast_to(attention_bias.float(), logits.shape)
    log_alpha = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    alpha = torch.exp(log_alpha)
    output = alpha @ values.float()
    return log_alpha, alpha, output


def _slice_qfit_attention_bias(
    attention_bias: Optional[torch.Tensor],
    query_indices: torch.Tensor,
    full_query_count: int,
) -> Optional[torch.Tensor]:
    """Select Q-fit bias rows only when its penultimate axis is query-indexed."""

    if attention_bias is None:
        return None
    if attention_bias.ndim >= 2 and attention_bias.shape[-2] == full_query_count:
        return attention_bias.index_select(-2, query_indices.to(attention_bias.device))
    return attention_bias


def _response_factor_from_gram(
    gram: torch.Tensor,
    config: ResponseSpectrumConfig,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Return a stable factor ``Z`` such that the retained Gram is ``Z.T @ Z``.

    The response Gram is accumulated in FP32 for throughput, then decomposed in
    FP64.  Negative and numerical-zero eigenvalues are removed before any
    support projection is evaluated.
    """

    eigenvalues_ascending, eigenvectors_ascending = torch.linalg.eigh(gram.double())
    eigenvalues = eigenvalues_ascending.flip(0)
    eigenvectors = eigenvectors_ascending.flip(1)
    maximum = max(float(eigenvalues[0].item()), 0.0)
    cutoff = max(config.epsilon, maximum * config.response_eigen_rtol)
    keep = eigenvalues > cutoff
    retained = eigenvalues[keep]
    if retained.numel() == 0:
        raise RuntimeError("response covariance has no positive numerical eigenvalues")
    factor = retained.sqrt().unsqueeze(1) * eigenvectors[:, keep].T
    retained_energy = float(retained.sum().item())
    raw_positive_energy = float(eigenvalues.clamp_min(0.0).sum().item())
    return factor, retained, {
        "response_eigen_cutoff": cutoff,
        "response_retained_rank": int(retained.numel()),
        "response_retained_energy": retained_energy,
        "response_discarded_positive_energy": max(0.0, raw_positive_energy - retained_energy),
    }


def _projection_residual_from_factor(
    factor: torch.Tensor,
    selected_indices: Sequence[int],
    total_energy: float,
    config: ResponseSpectrumConfig,
) -> float:
    """Compute selected-column response residual with a rank-aware SVD basis."""

    selected = torch.tensor(list(selected_indices), device=factor.device, dtype=torch.long)
    selected_factor = factor.index_select(1, selected)
    left, singular_values, _ = torch.linalg.svd(selected_factor, full_matrices=False)
    if singular_values.numel() == 0:
        return 1.0
    cutoff = max(config.epsilon, float(singular_values[0].item()) * config.projection_rtol)
    rank = int((singular_values > cutoff).sum().item())
    if rank == 0:
        return 1.0
    basis = left[:, :rank]
    explained = float((basis.T @ factor).square().sum().item())
    return max(0.0, min(1.0, (total_energy - explained) / max(total_energy, config.epsilon)))


def _response_greedy_order(
    factor: torch.Tensor,
    maximum_budget: int,
    config: ResponseSpectrumConfig,
    progress: Optional[ProgressCallback] = None,
) -> List[int]:
    """Greedily select original response columns by their global explained energy.

    This is an offline diagnostic oracle.  It is deliberately not the deployed
    OMP method and operates only on the paper-response factor ``Z``.
    """

    token_count = factor.shape[1]
    if maximum_budget > token_count:
        raise ValueError("response-greedy maximum budget exceeds token count")
    selected: List[int] = []
    selected_mask = torch.zeros(token_count, dtype=torch.bool, device=factor.device)
    basis = factor.new_zeros((factor.shape[0], 0))
    total_energy = float(factor.square().sum().item())
    started = time.perf_counter()
    if progress is not None:
        progress({
            "stage": "response_greedy_start",
            "maximum_budget": maximum_budget,
            "candidate_chunk": config.response_greedy_candidate_chunk,
        })

    for step in range(maximum_budget):
        best_index = None
        best_score = float("-inf")
        for start in range(0, token_count, config.response_greedy_candidate_chunk):
            stop = min(token_count, start + config.response_greedy_candidate_chunk)
            indices = torch.arange(start, stop, device=factor.device)
            active = ~selected_mask[start:stop]
            if not bool(active.any().item()):
                continue
            candidate = factor[:, start:stop]
            residual = candidate
            if basis.shape[1]:
                residual = residual - basis @ (basis.T @ residual)
                # Reorthogonalization protects long greedy trajectories.
                residual = residual - basis @ (basis.T @ residual)
            norms = residual.norm(dim=0)
            valid = active & (norms > config.epsilon)
            if not bool(valid.any().item()):
                continue
            directions = residual[:, valid] / norms[valid].unsqueeze(0)
            scores = (directions.T @ factor).square().sum(dim=1) / max(total_energy, config.epsilon)
            local_score, local_position = torch.max(scores, dim=0)
            score = float(local_score.item())
            if score > best_score:
                valid_indices = indices[valid]
                best_index = int(valid_indices[int(local_position.item())].item())
                best_score = score
        if best_index is None:
            raise RuntimeError("response-greedy exhausted numerical response directions")
        column = factor[:, best_index:best_index + 1]
        residual = column
        if basis.shape[1]:
            residual = residual - basis @ (basis.T @ residual)
            residual = residual - basis @ (basis.T @ residual)
        norm = residual.norm()
        if float(norm.item()) <= config.epsilon:
            raise RuntimeError("response-greedy selected a numerically dependent response column")
        basis = torch.cat((basis, residual / norm), dim=1)
        selected_mask[best_index] = True
        selected.append(best_index)
        budget = step + 1
        if progress is not None and (budget in config.budgets or budget == maximum_budget):
            residual_value = _projection_residual_from_factor(factor, selected, total_energy, config)
            progress({
                "stage": "response_greedy_checkpoint",
                "budget_tokens": budget,
                "selected_response_residual": residual_value,
                "incremental_explained_energy": best_score,
                "elapsed_seconds": time.perf_counter() - started,
            })
    if progress is not None:
        progress({"stage": "response_greedy_complete", "elapsed_seconds": time.perf_counter() - started})
    return selected


def _validate_projection_curve(
    metrics: Mapping[int, Mapping[str, float]],
    residual_field: str,
    config: ResponseSpectrumConfig,
) -> None:
    """Enforce the two response-projection invariants for nested supports."""

    previous = None
    for budget in sorted(metrics):
        row = metrics[budget]
        residual = float(row[residual_field])
        tail = float(row["intrinsic_spectral_tail_tau"])
        if residual + config.projection_check_tolerance < tail:
            raise RuntimeError(
                f"{residual_field} violates spectral lower bound at budget={budget}: "
                f"residual={residual}, tail={tail}"
            )
        if previous is not None and residual > previous + config.projection_check_tolerance:
            raise RuntimeError(
                f"{residual_field} violates prefix monotonicity at budget={budget}: "
                f"previous={previous}, current={residual}"
            )
        previous = residual


def _full_prefix_projection_curve(
    factor: torch.Tensor,
    order: Sequence[int],
    eigenvalues: torch.Tensor,
    config: ResponseSpectrumConfig,
    label: str,
) -> Dict[int, Tuple[float, float]]:
    """QR-evaluate every prefix and enforce response bounds at every step.

    The returned map is ``budget -> (residual, intrinsic_tail)``.  Callers may
    report only sparse budgets, but the two invariants are checked for every
    adjacent prefix up to the maximum requested budget.
    """

    total_energy = max(float(factor.square().sum().item()), config.epsilon)
    basis = factor.new_zeros((factor.shape[0], 0))
    explained = 0.0
    previous_residual = None
    curve: Dict[int, Tuple[float, float]] = {}
    for position, index in enumerate(order, start=1):
        column = factor[:, int(index):int(index) + 1]
        residual = column
        if basis.shape[1]:
            residual = residual - basis @ (basis.T @ residual)
            residual = residual - basis @ (basis.T @ residual)
        norm = residual.norm()
        if float(norm.item()) > config.epsilon:
            direction = residual / norm
            explained += float((direction.T @ factor).square().sum().item())
            basis = torch.cat((basis, direction), dim=1)
        response_residual = max(0.0, min(1.0, (total_energy - explained) / total_energy))
        tail = float(eigenvalues[position:].sum().item()) / total_energy
        if response_residual + config.projection_check_tolerance < tail:
            raise RuntimeError(
                f"{label} violates spectral lower bound at budget={position}: "
                f"residual={response_residual}, tail={tail}"
            )
        if previous_residual is not None and response_residual > previous_residual + config.projection_check_tolerance:
            raise RuntimeError(
                f"{label} violates prefix monotonicity at budget={position}: "
                f"previous={previous_residual}, current={response_residual}"
            )
        curve[position] = (response_residual, max(0.0, min(1.0, tail)))
        previous_residual = response_residual
    return curve


def _response_gram_and_metrics(
    problem: ResponseSpectrumProblem,
    supports: Mapping[int, Sequence[int]],
    config: ResponseSpectrumConfig,
    progress: Optional[ProgressCallback] = None,
    return_factor: bool = False,
):
    """Build the paper-response Gram in chunks and return scalar spectrum metrics."""

    device = problem.full_k.device
    compute_dtype = _response_compute_dtype(device, config.response_dtype)
    q_indices = _spec_query_indices(problem.q_fit.shape[0], config.spec_max_queries, config.spec_seed)
    queries = problem.q_fit.index_select(0, q_indices.to(device))
    count = int(queries.shape[0])
    token_count = int(problem.full_k.shape[0])
    values = problem.full_v.float()
    value_gram = values @ values.T
    value_norm_bound = float(values.norm(dim=1).max().item())

    log_p_unnormalized = problem.full_k.float().square().sum(dim=1) / (2.0 * math.sqrt(problem.full_k.shape[1]))
    log_p = log_p_unnormalized - torch.logsumexp(log_p_unnormalized, dim=0)
    sqrt_p = torch.exp(0.5 * log_p)
    gram = torch.zeros((token_count, token_count), device=device, dtype=torch.float32)
    barycenter_energy = 0.0
    barycenter_numerator_energy = 0.0
    barycenter_denominator_energy = 0.0
    log_s_min = float("inf")
    log_s_max = float("-inf")
    peak_before = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        peak_before = int(torch.cuda.memory_allocated(device))
    started = time.perf_counter()
    chunk_count = math.ceil(count / config.response_query_chunk)
    if progress is not None:
        progress({
            "stage": "response_gram_start",
            "q_spec_rows": count,
            "token_count": token_count,
            "chunk_size": config.response_query_chunk,
            "chunk_count": chunk_count,
            "response_dtype_requested": config.response_dtype,
            "response_compute_dtype_effective": str(compute_dtype).replace("torch.", ""),
        })

    for start in range(0, count, config.response_query_chunk):
        chunk = queries[start:start + config.response_query_chunk]
        source_indices = q_indices[start:start + chunk.shape[0]]
        bias = _slice_qfit_attention_bias(
            problem.attention_bias_fit,
            source_indices,
            problem.q_fit.shape[0],
        )
        log_alpha, _, output = _standard_attention(
            chunk, problem.full_k, values, bias, compute_dtype
        )
        log_s = log_alpha - 0.5 * log_p.unsqueeze(0)
        if not bool(torch.isfinite(log_s).all().item()):
            raise FloatingPointError("non-finite log_s while constructing response Gram")
        log_s_min = min(log_s_min, float(log_s.min().item()))
        log_s_max = max(log_s_max, float(log_s.max().item()))
        response_scale = torch.exp(log_s)
        if not bool(torch.isfinite(response_scale).all().item()):
            raise FloatingPointError("non-finite alpha/sqrt(p) while constructing response Gram")
        dot_value_output = output @ values.T
        output_norm_squared = output.square().sum(dim=1)
        gram.add_((response_scale.T @ response_scale) * value_gram)
        scaled_dot = response_scale * dot_value_output
        gram.sub_(scaled_dot.T @ response_scale)
        gram.sub_(response_scale.T @ scaled_dot)
        gram.add_(response_scale.T @ (response_scale * output_norm_squared.unsqueeze(1)))
        denominator_scale = response_scale - sqrt_p.unsqueeze(0)
        gram.add_(value_norm_bound ** 2 * (denominator_scale.T @ denominator_scale))

        # This derives the barycenter from the same weighted response columns:
        # sqrt(p_i) z_i = p_i Gamma_i, rather than from an algebraic shortcut.
        weight = response_scale * sqrt_p.unsqueeze(0)
        mass = weight.sum(dim=1)
        numerator = weight @ values - mass.unsqueeze(1) * output
        denominator = value_norm_bound * (mass - 1.0)
        numerator_energy = float(numerator.double().square().sum().item())
        denominator_energy = float(denominator.double().square().sum().item())
        barycenter_numerator_energy += numerator_energy
        barycenter_denominator_energy += denominator_energy
        barycenter_energy += numerator_energy + denominator_energy
        if progress is not None:
            progress({
                "stage": "response_gram_chunk",
                "chunk_index": start // config.response_query_chunk + 1,
                "chunk_count": chunk_count,
                "query_start": start,
                "query_stop": start + int(chunk.shape[0]),
                "elapsed_seconds": time.perf_counter() - started,
            })

    gram.div_(float(count))
    gram.copy_(0.5 * (gram + gram.T))
    if progress is not None:
        progress({"stage": "response_eigendecomposition_start", "elapsed_seconds": time.perf_counter() - started})
    factor, eigenvalues, factor_diagnostics = _response_factor_from_gram(gram, config)
    trace = max(float(factor.square().sum().item()), config.epsilon)
    barycenter_norm = math.sqrt(barycenter_energy / float(count))
    barycenter_relative_norm = barycenter_norm / math.sqrt(trace)
    denominator_relative_norm = math.sqrt(barycenter_denominator_energy / float(count)) / math.sqrt(trace)
    numerator_relative_norm = math.sqrt(barycenter_numerator_energy / float(count)) / math.sqrt(trace)

    maximum_budget = max(supports)
    omp_order = list(supports[maximum_budget])
    if any(list(supports[budget]) != omp_order[:budget] for budget in supports):
        raise ValueError("OMP supports must be direct prefixes of one maximum order")
    omp_curve = _full_prefix_projection_curve(
        factor, omp_order, eigenvalues, config, "OMP response projection"
    )
    metrics: Dict[int, Dict[str, float]] = {}
    for budget in supports:
        selected_residual, tail = omp_curve[int(budget)]
        metrics[int(budget)] = {
            "intrinsic_spectral_tail_tau": tail,
            "selected_response_residual": selected_residual,
            "selection_excess_response_residual": selected_residual - tail,
        }
    _validate_projection_curve(metrics, "selected_response_residual", config)
    response_geometry_seconds = time.perf_counter() - started

    response_greedy_diagnostics: Dict[str, object] = {
        "response_greedy_enabled": bool(config.run_response_greedy),
    }
    greedy_supports: Optional[Dict[int, Tuple[int, ...]]] = None
    if config.run_response_greedy:
        greedy_started = time.perf_counter()
        greedy_order = _response_greedy_order(
            factor, config.budgets[-1], config, progress
        )
        greedy_curve = _full_prefix_projection_curve(
            factor, greedy_order, eigenvalues, config, "Response-Greedy projection"
        )
        for budget in config.budgets:
            greedy_residual, _ = greedy_curve[int(budget)]
            row = metrics[int(budget)]
            row["response_greedy_response_residual"] = greedy_residual
            row["response_greedy_excess_response_residual"] = (
                greedy_residual - row["intrinsic_spectral_tail_tau"]
            )
            row["omp_minus_response_greedy_response_residual"] = (
                row["selected_response_residual"] - greedy_residual
            )
        _validate_projection_curve(metrics, "response_greedy_response_residual", config)
        greedy_supports = {
            int(budget): tuple(int(index) for index in greedy_order[:budget])
            for budget in config.budgets
        }
        digest = hashlib.sha256(
            ",".join(str(index) for index in greedy_order).encode("utf-8")
        ).hexdigest()
        response_greedy_diagnostics.update({
            "response_greedy_seconds": time.perf_counter() - greedy_started,
            "response_greedy_order_count": len(greedy_order),
            "response_greedy_order_sha256": digest,
        })

    peak_bytes = None
    if device.type == "cuda":
        peak_bytes = max(0, int(torch.cuda.max_memory_allocated(device)) - peak_before)
    diagnostics: Dict[str, object] = {
        "response_gram_seconds": response_geometry_seconds,
        "response_total_seconds": time.perf_counter() - started,
        "response_compute_dtype_effective": str(compute_dtype).replace("torch.", ""),
        "response_dtype_requested": config.response_dtype,
        "response_query_chunk": config.response_query_chunk,
        "q_spec_rows": count,
        "response_token_count": token_count,
        "response_value_max_norm": value_norm_bound,
        "response_trace": trace,
        "response_effective_rank": int(eigenvalues.numel()),
        "response_log_p_min": float(log_p.min().item()),
        "response_log_p_max": float(log_p.max().item()),
        "response_log_s_min": log_s_min,
        "response_log_s_max": log_s_max,
        "response_barycenter_relative_norm": barycenter_relative_norm,
        "response_barycenter_numerator_relative_norm": numerator_relative_norm,
        "response_barycenter_denominator_relative_norm": denominator_relative_norm,
        "response_barycenter_warning": barycenter_relative_norm > config.barycenter_warning_threshold,
        "response_peak_allocated_bytes": peak_bytes,
        **factor_diagnostics,
        **response_greedy_diagnostics,
    }
    if progress is not None:
        progress({
            "stage": "response_spectrum_complete",
            "elapsed_seconds": diagnostics["response_total_seconds"],
            "response_trace": trace,
            "response_effective_rank": diagnostics["response_effective_rank"],
            "response_barycenter_relative_norm": barycenter_relative_norm,
            "response_barycenter_warning": diagnostics["response_barycenter_warning"],
        })
    if return_factor:
        return metrics, diagnostics, greedy_supports, factor, eigenvalues
    return metrics, diagnostics, greedy_supports


def _frozen_response_metrics(
    factor: torch.Tensor,
    eigenvalues: torch.Tensor,
    supports: Mapping[int, Sequence[int]],
    config: ResponseSpectrumConfig,
    label: str,
) -> Dict[int, Dict[str, float]]:
    """Evaluate one frozen nested support family in a response factor."""

    maximum_budget = max(supports)
    order = list(supports[maximum_budget])
    if any(list(supports[budget]) != order[:budget] for budget in supports):
        raise ValueError(f"{label} supports must be direct prefixes")
    curve = _full_prefix_projection_curve(factor, order, eigenvalues, config, label)
    result: Dict[int, Dict[str, float]] = {}
    for budget in supports:
        residual, tail = curve[int(budget)]
        result[int(budget)] = {
            "r_resp": residual,
            "spectral_tail": tail,
            "excess_response_residual": residual - tail,
        }
    _validate_projection_curve(
        {budget: {
            "response_residual": row["r_resp"],
            "intrinsic_spectral_tail_tau": row["spectral_tail"],
        } for budget, row in result.items()},
        "response_residual",
        config,
    )
    return result


def _heldout_response_problem(problem: ResponseSpectrumProblem) -> ResponseSpectrumProblem:
    """Flatten all held-out query rows with equal query weight for Gram evaluation."""

    queries = torch.cat(
        [group.queries.reshape(-1, group.queries.shape[-1]) for group in problem.test_query_groups],
        dim=0,
    )
    if queries.shape[0] == 0:
        raise ValueError("held-out response geometry requires at least one query")
    return ResponseSpectrumProblem(
        sample_id=problem.sample_id,
        layer_id=problem.layer_id,
        kv_head_id=problem.kv_head_id,
        full_k=problem.full_k,
        full_v=problem.full_v,
        q_fit=queries,
        test_query_groups=(),
        attention_bias_fit=None,
    )


def run_omp_response_spectrum_audit(
    problem: ResponseSpectrumProblem,
    omp: OMPCompaction,
    config: ResponseSpectrumConfig,
    progress: Optional[ProgressCallback] = None,
) -> ResponseSpectrumResult:
    """Run one canonical OMP order, response diagnostics, and frozen refits."""

    if config.budgets[-1] > problem.full_k.shape[0]:
        raise ValueError("maximum budget exceeds FullKV token count")
    if omp.drop_key_beta_cutoff is not None:
        raise ValueError("response audit requires OMP key dropping disabled")
    if progress is not None:
        progress({
            "stage": "omp_selection_start",
            "maximum_budget": config.budgets[-1],
            "budget_count": len(config.budgets),
        })
    selection_started = time.perf_counter()
    canonical_order = omp.get_full_selection_order(
        problem.full_k,
        problem.q_fit,
        max_keys=config.budgets[-1],
        attention_bias=problem.attention_bias_fit,
    )
    supports = {budget: canonical_order[:budget] for budget in config.budgets}
    if progress is not None:
        progress({
            "stage": "omp_selection_complete",
            "elapsed_seconds": time.perf_counter() - selection_started,
            "selected_key_count": len(canonical_order),
        })
    response_metrics, response_diagnostics, response_greedy_supports, fit_factor, fit_eigenvalues = _response_gram_and_metrics(
        problem, supports, config, progress, return_factor=True
    )
    if config.refit_response_greedy and response_greedy_supports is None:
        raise RuntimeError("response-greedy refit requested without a response-greedy order")
    fit_omp_geometry = _frozen_response_metrics(
        fit_factor, fit_eigenvalues, supports, config, "OMP Q-fit response geometry"
    )
    fit_response_greedy_geometry = (
        _frozen_response_metrics(
            fit_factor,
            fit_eigenvalues,
            response_greedy_supports,
            config,
            "Response-Greedy Q-fit response geometry",
        )
        if response_greedy_supports is not None
        else None
    )
    target = teacher_output(
        problem.q_fit, problem.full_k, problem.full_v, problem.attention_bias_fit
    )
    target_sse = max(float(target.double().square().sum().item()), config.epsilon)
    state_records: List[Dict] = []
    frozen: List[Tuple[Dict, _SupportFit, str]] = []
    omp_fits_by_budget: Dict[int, _SupportFit] = {}
    response_greedy_fits_by_budget: Dict[int, _SupportFit] = {}
    for budget in config.budgets:
        if progress is not None:
            progress({"stage": "budget_refit_start", "budget_tokens": int(budget)})
        started = time.perf_counter()
        fit = _fit_support(problem, omp, supports[budget], target, config)
        record = {
            "sample_id": problem.sample_id,
            "layer_id": problem.layer_id,
            "kv_head_id": problem.kv_head_id,
            "budget_tokens": int(budget),
            **response_metrics[int(budget)],
            "r_resp_fit": fit_omp_geometry[int(budget)]["r_resp"],
            "r_resp_fit_spectral_tail": fit_omp_geometry[int(budget)]["spectral_tail"],
            "r_resp_fit_excess": fit_omp_geometry[int(budget)]["excess_response_residual"],
            "fit_sse": fit.fit_sse,
            "fit_target_sse": target_sse,
            "fit_relative_frobenius_squared": fit.fit_sse / target_sse,
            "fit_oracle_kind": "best_found_refit",
            "fit_best_initialization": fit.best_initialization,
            "fit_initial_losses": fit.initial_losses,
            "fit_optimization_records": fit.optimization_records,
            "elapsed_seconds_qfit_refit": time.perf_counter() - started,
            "validation_sse": None,
            "validation_target_sse": None,
            "validation_relative_frobenius_squared": None,
            "heldout_after_qfit_frozen": False,
        }
        state_records.append(record)
        omp_fits_by_budget[int(budget)] = fit
        frozen.append((record, fit, "omp"))
        if progress is not None:
            progress({
                "stage": "budget_refit_complete",
                "budget_tokens": int(budget),
                "fit_relative_frobenius_squared": record["fit_relative_frobenius_squared"],
                "elapsed_seconds": record["elapsed_seconds_qfit_refit"],
            })

    if config.refit_response_greedy:
        assert response_greedy_supports is not None
        for budget in config.budgets:
            if progress is not None:
                progress({
                    "stage": "response_greedy_budget_refit_start",
                    "budget_tokens": int(budget),
                })
            started = time.perf_counter()
            fit = _fit_support(
                problem, omp, response_greedy_supports[int(budget)], target, config
            )
            record = state_records[config.budgets.index(int(budget))]
            record.update({
                "response_greedy_r_resp_fit": fit_response_greedy_geometry[int(budget)]["r_resp"],
                "response_greedy_r_resp_fit_spectral_tail": fit_response_greedy_geometry[int(budget)]["spectral_tail"],
                "response_greedy_r_resp_fit_excess": fit_response_greedy_geometry[int(budget)]["excess_response_residual"],
                "response_greedy_fit_sse": fit.fit_sse,
                "response_greedy_fit_target_sse": target_sse,
                "response_greedy_fit_relative_frobenius_squared": fit.fit_sse / target_sse,
                "response_greedy_fit_oracle_kind": "best_found_refit",
                "response_greedy_fit_best_initialization": fit.best_initialization,
                "response_greedy_fit_initial_losses": fit.initial_losses,
                "response_greedy_fit_optimization_records": fit.optimization_records,
                "response_greedy_elapsed_seconds_qfit_refit": time.perf_counter() - started,
                "response_greedy_validation_sse": None,
                "response_greedy_validation_target_sse": None,
                "response_greedy_validation_relative_frobenius_squared": None,
                "response_greedy_heldout_after_qfit_frozen": False,
            })
            frozen.append((record, fit, "response_greedy"))
            response_greedy_fits_by_budget[int(budget)] = fit
            if progress is not None:
                progress({
                    "stage": "response_greedy_budget_refit_complete",
                    "budget_tokens": int(budget),
                    "response_greedy_fit_relative_frobenius_squared": record[
                        "response_greedy_fit_relative_frobenius_squared"
                    ],
                    "elapsed_seconds": record["response_greedy_elapsed_seconds_qfit_refit"],
                })

    routing_transition_records: List[Dict] = []
    if config.routing_transition_pairs:
        assert response_greedy_supports is not None
        routing_transition_records.extend(_routing_transition_records(
            problem,
            target,
            "omp",
            supports,
            omp_fits_by_budget,
            config,
            progress,
        ))
        routing_transition_records.extend(_routing_transition_records(
            problem,
            target,
            "response_greedy",
            response_greedy_supports,
            response_greedy_fits_by_budget,
            config,
            progress,
        ))

    shared_value_diagnostics: Dict[str, object] = {
        "shared_value_fit_enabled": bool(config.fit_shared_value),
    }
    if config.fit_shared_value:
        shared_jobs: List[Tuple[str, Mapping[int, Sequence[int]], Mapping[int, _SupportFit], str]] = [
            ("omp", supports, omp_fits_by_budget, "shared_value"),
        ]
        if config.refit_response_greedy:
            assert response_greedy_supports is not None
            shared_jobs.append((
                "response_greedy",
                response_greedy_supports,
                response_greedy_fits_by_budget,
                "response_greedy_shared_value",
            ))
        for selection_method, shared_supports, fits_by_budget, validation_method in shared_jobs:
            if progress is not None:
                progress({
                    "stage": "shared_value_fit_start",
                    "selection_method": selection_method,
                    "budget_count": len(config.budgets),
                    "maximum_budget": config.budgets[-1],
                })
            started = time.perf_counter()
            shared_fit = _fit_shared_value(
                problem,
                shared_supports,
                fits_by_budget,
                target,
                target_sse,
                config,
            )
            field_prefix = "" if selection_method == "omp" else "response_greedy_"
            for budget in config.budgets:
                record = state_records[config.budgets.index(int(budget))]
                original_fit = fits_by_budget[int(budget)]
                per_budget_fit = _SupportFit(
                    indices=original_fit.indices,
                    beta=original_fit.beta,
                    value=shared_fit.value[:budget].detach().clone(),
                    fit_sse=shared_fit.fit_sse_by_budget[int(budget)],
                    initial_losses={},
                    best_initialization="joint_value_lstsq",
                    optimization_records=[],
                )
                record.update({
                    f"{field_prefix}shared_value_fit_sse": per_budget_fit.fit_sse,
                    f"{field_prefix}shared_value_fit_target_sse": target_sse,
                    f"{field_prefix}shared_value_fit_relative_frobenius_squared": per_budget_fit.fit_sse / target_sse,
                    f"{field_prefix}shared_value_fit_oracle_kind": "joint_value_lstsq",
                    f"{field_prefix}shared_value_beta_source": "per_budget_best_found_refit",
                    f"{field_prefix}shared_value_joint_objective_sse": shared_fit.joint_fit_sse,
                    f"{field_prefix}shared_value_joint_target_sse": shared_fit.joint_target_sse,
                    f"{field_prefix}shared_value_joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
                    f"{field_prefix}shared_value_elapsed_seconds_joint_qfit_fit": time.perf_counter() - started,
                    f"{field_prefix}shared_value_validation_sse": None,
                    f"{field_prefix}shared_value_validation_target_sse": None,
                    f"{field_prefix}shared_value_validation_relative_frobenius_squared": None,
                    f"{field_prefix}shared_value_heldout_after_qfit_frozen": False,
                })
                frozen.append((record, per_budget_fit, validation_method))
            shared_value_diagnostics.update({
                f"{selection_method}_shared_value_joint_fit_sse": shared_fit.joint_fit_sse,
                f"{selection_method}_shared_value_joint_target_sse": shared_fit.joint_target_sse,
                f"{selection_method}_shared_value_joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
            })
            if progress is not None:
                progress({
                    "stage": "shared_value_fit_complete",
                    "selection_method": selection_method,
                    "joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
                    "elapsed_seconds": time.perf_counter() - started,
                })

    high_budget_beta_shared_value_diagnostics: Dict[str, object] = {
        "high_budget_beta_shared_value_fit_enabled": bool(
            config.fit_high_budget_beta_shared_value
        ),
    }
    if config.fit_high_budget_beta_shared_value:
        assert response_greedy_supports is not None
        high_beta_jobs: List[Tuple[str, Mapping[int, Sequence[int]], Mapping[int, _SupportFit], str]] = [
            ("omp", supports, omp_fits_by_budget, "high_budget_beta_shared_value"),
            (
                "response_greedy",
                response_greedy_supports,
                response_greedy_fits_by_budget,
                "response_greedy_high_budget_beta_shared_value",
            ),
        ]
        for selection_method, shared_supports, fits_by_budget, validation_method in high_beta_jobs:
            if progress is not None:
                progress({
                    "stage": "high_budget_beta_shared_value_fit_start",
                    "selection_method": selection_method,
                    "budget_count": len(config.budgets),
                    "maximum_budget": config.budgets[-1],
                })
            started = time.perf_counter()
            anchored_fit = _fit_high_budget_beta_shared_value(
                problem,
                shared_supports,
                fits_by_budget,
                target,
                target_sse,
                config,
            )
            shared_fit = anchored_fit.shared_value_fit
            field_prefix = "" if selection_method == "omp" else "response_greedy_"
            for budget in config.budgets:
                record = state_records[config.budgets.index(int(budget))]
                per_budget_fit = _SupportFit(
                    indices=tuple(int(index) for index in shared_supports[budget]),
                    beta=anchored_fit.beta_by_budget[int(budget)],
                    value=shared_fit.value[:budget].detach().clone(),
                    fit_sse=shared_fit.fit_sse_by_budget[int(budget)],
                    initial_losses={},
                    best_initialization="highest_budget_beta_prefix_joint_value_lstsq",
                    optimization_records=[],
                )
                record.update({
                    f"{field_prefix}high_budget_beta_shared_value_fit_sse": per_budget_fit.fit_sse,
                    f"{field_prefix}high_budget_beta_shared_value_fit_target_sse": target_sse,
                    f"{field_prefix}high_budget_beta_shared_value_fit_relative_frobenius_squared": per_budget_fit.fit_sse / target_sse,
                    f"{field_prefix}high_budget_beta_shared_value_fit_oracle_kind": "joint_value_lstsq",
                    f"{field_prefix}high_budget_beta_shared_value_beta_source": "highest_budget_best_found_refit_prefix",
                    f"{field_prefix}high_budget_beta_shared_value_joint_objective_sse": shared_fit.joint_fit_sse,
                    f"{field_prefix}high_budget_beta_shared_value_joint_target_sse": shared_fit.joint_target_sse,
                    f"{field_prefix}high_budget_beta_shared_value_joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
                    f"{field_prefix}high_budget_beta_shared_value_elapsed_seconds_joint_qfit_fit": time.perf_counter() - started,
                    f"{field_prefix}high_budget_beta_shared_value_validation_sse": None,
                    f"{field_prefix}high_budget_beta_shared_value_validation_target_sse": None,
                    f"{field_prefix}high_budget_beta_shared_value_validation_relative_frobenius_squared": None,
                    f"{field_prefix}high_budget_beta_shared_value_heldout_after_qfit_frozen": False,
                })
                frozen.append((record, per_budget_fit, validation_method))
            high_budget_beta_shared_value_diagnostics.update({
                f"{selection_method}_high_budget_beta_shared_value_joint_fit_sse": shared_fit.joint_fit_sse,
                f"{selection_method}_high_budget_beta_shared_value_joint_target_sse": shared_fit.joint_target_sse,
                f"{selection_method}_high_budget_beta_shared_value_joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
            })
            if progress is not None:
                progress({
                    "stage": "high_budget_beta_shared_value_fit_complete",
                    "selection_method": selection_method,
                    "joint_relative_frobenius_squared": shared_fit.joint_fit_sse / max(shared_fit.joint_target_sse, config.epsilon),
                    "elapsed_seconds": time.perf_counter() - started,
                })

    comparison_records: List[Dict] = []
    routing_diagnostics: List[Dict] = []
    routing_paired_summary: List[Dict] = []
    if config.refit_response_greedy:
        assert response_greedy_supports is not None
        # Evaluate a fresh held-out response Gram only after all Q-fit fits are frozen.
        test_config = replace(
            config,
            run_response_greedy=False,
            refit_response_greedy=False,
            fit_shared_value=False,
            fit_high_budget_beta_shared_value=False,
            routing_transition_pairs=(),
            spec_max_queries=None,
        )
        test_problem = _heldout_response_problem(problem)
        _, _, _, test_factor, test_eigenvalues = _response_gram_and_metrics(
            test_problem, supports, test_config, None, return_factor=True
        )
        test_omp_geometry = _frozen_response_metrics(
            test_factor, test_eigenvalues, supports, test_config,
            "OMP Q-test response geometry",
        )
        test_response_greedy_geometry = _frozen_response_metrics(
            test_factor, test_eigenvalues, response_greedy_supports, test_config,
            "Response-Greedy Q-test response geometry",
        )
        for budget_index, budget in enumerate(config.budgets):
            omp_fit = omp_fits_by_budget[int(budget)]
            rg_fit = response_greedy_fits_by_budget[int(budget)]
            routing_diagnostics.extend(heldout_routing_records(
                sample_id=problem.sample_id, layer_id=problem.layer_id,
                kv_head_id=problem.kv_head_id, method_id="omp", method="OMP",
                budget_index=budget_index, budget_tokens=int(budget),
                full_k=problem.full_k, full_v=problem.full_v,
                test_query_groups=problem.test_query_groups, indices=omp_fit.indices,
                beta=omp_fit.beta, deployed_value=omp_fit.value, epsilon=config.epsilon,
            ))
            routing_diagnostics.extend(heldout_routing_records(
                sample_id=problem.sample_id, layer_id=problem.layer_id,
                kv_head_id=problem.kv_head_id, method_id="response_greedy",
                method="Response-Greedy", budget_index=budget_index,
                budget_tokens=int(budget), full_k=problem.full_k, full_v=problem.full_v,
                test_query_groups=problem.test_query_groups, indices=rg_fit.indices,
                beta=rg_fit.beta, deployed_value=rg_fit.value, epsilon=config.epsilon,
            ))
            record = state_records[budget_index]
            record.update({
                "r_resp_test": test_omp_geometry[int(budget)]["r_resp"],
                "r_resp_test_spectral_tail": test_omp_geometry[int(budget)]["spectral_tail"],
                "r_resp_test_excess": test_omp_geometry[int(budget)]["excess_response_residual"],
                "response_greedy_r_resp_test": test_response_greedy_geometry[int(budget)]["r_resp"],
                "response_greedy_r_resp_test_spectral_tail": test_response_greedy_geometry[int(budget)]["spectral_tail"],
                "response_greedy_r_resp_test_excess": test_response_greedy_geometry[int(budget)]["excess_response_residual"],
            })

    # No Q_val is accessed until every independent and shared-Value Q_fit fit has frozen.
    for record, fit, method in frozen:
        method_info = {
            "omp": ("", "budget_validation"),
            "response_greedy": ("response_greedy_", "response_greedy_budget_validation"),
            "shared_value": ("shared_value_", "shared_value_budget_validation"),
            "response_greedy_shared_value": (
                "response_greedy_shared_value_",
                "response_greedy_shared_value_budget_validation",
            ),
            "high_budget_beta_shared_value": (
                "high_budget_beta_shared_value_",
                "high_budget_beta_shared_value_budget_validation",
            ),
            "response_greedy_high_budget_beta_shared_value": (
                "response_greedy_high_budget_beta_shared_value_",
                "response_greedy_high_budget_beta_shared_value_budget_validation",
            ),
        }
        prefix, stage_prefix = method_info[method]
        if progress is not None:
            progress({
                "stage": f"{stage_prefix}_start",
                "budget_tokens": record["budget_tokens"],
            })
        validation_sse, validation_target_sse = _validation_sse(problem, fit)
        record[f"{prefix}validation_sse"] = validation_sse
        record[f"{prefix}validation_target_sse"] = validation_target_sse
        record[f"{prefix}validation_relative_frobenius_squared"] = validation_sse / max(validation_target_sse, config.epsilon)
        record[f"{prefix}heldout_after_qfit_frozen"] = True
        if progress is not None:
            progress({
                "stage": f"{stage_prefix}_complete",
                "budget_tokens": record["budget_tokens"],
                f"{prefix}validation_relative_frobenius_squared": record[
                    f"{prefix}validation_relative_frobenius_squared"
                ],
            })

    if config.refit_response_greedy:
        for budget_index, budget in enumerate(config.budgets):
            record = state_records[budget_index]
            comparison_records.extend((
                {
                    "sample_id": problem.sample_id, "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id, "budget_index": budget_index,
                    "budget_tokens": int(budget), "method_id": "omp", "method": "OMP",
                    "selection_split": "q_fit", "evaluation_split": "q_test",
                    "r_resp_fit": record["r_resp_fit"],
                    "r_resp_fit_spectral_tail": record["r_resp_fit_spectral_tail"],
                    "r_resp_fit_excess": record["r_resp_fit_excess"],
                    "r_resp_test": record["r_resp_test"],
                    "r_resp_test_spectral_tail": record["r_resp_test_spectral_tail"],
                    "r_resp_test_excess": record["r_resp_test_excess"],
                    "l_fit": record["fit_relative_frobenius_squared"],
                    "l_deploy_test": record["validation_relative_frobenius_squared"],
                },
                {
                    "sample_id": problem.sample_id, "layer_id": problem.layer_id,
                    "kv_head_id": problem.kv_head_id, "budget_index": budget_index,
                    "budget_tokens": int(budget), "method_id": "response_greedy",
                    "method": "Response-Greedy", "selection_split": "q_fit",
                    "evaluation_split": "q_test",
                    "r_resp_fit": record["response_greedy_r_resp_fit"],
                    "r_resp_fit_spectral_tail": record["response_greedy_r_resp_fit_spectral_tail"],
                    "r_resp_fit_excess": record["response_greedy_r_resp_fit_excess"],
                    "r_resp_test": record["response_greedy_r_resp_test"],
                    "r_resp_test_spectral_tail": record["response_greedy_r_resp_test_spectral_tail"],
                    "r_resp_test_excess": record["response_greedy_r_resp_test_excess"],
                    "l_fit": record["response_greedy_fit_relative_frobenius_squared"],
                    "l_deploy_test": record["response_greedy_validation_relative_frobenius_squared"],
                },
            ))
        routing_paired_summary = build_routing_paired_summary(routing_diagnostics, config.epsilon)

    return ResponseSpectrumResult(
        state_records=state_records,
        routing_transition_records=routing_transition_records,
        comparison_records=comparison_records,
        routing_diagnostics=routing_diagnostics,
        routing_paired_summary=routing_paired_summary,
        diagnostics={
            "experiment": "omp_paper_response_spectrum_audit",
            "claim_boundary": "empirical Q-fit response geometry and frozen held-out attention-output only; no minimax or downstream claim",
            "canonical_order_count": 1,
            "budget_count": len(config.budgets),
            "routing_transition_record_count": len(routing_transition_records),
            "comparison_record_count": len(comparison_records),
            "routing_diagnostic_count": len(routing_diagnostics),
            "tensor_artifacts_saved": False,
            **response_diagnostics,
            **shared_value_diagnostics,
            **high_budget_beta_shared_value_diagnostics,
        },
    )


__all__ = [
    "ResponseSpectrumConfig",
    "ProgressCallback",
    "ResponseSpectrumProblem",
    "ResponseSpectrumResult",
    "run_omp_response_spectrum_audit",
]
