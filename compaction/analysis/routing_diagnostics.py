"""Held-out B/A routing diagnostics shared by compact-cache experiments.

The module deliberately separates Key-induced routing capacity from the
paper-response token-subspace audit.  ``B`` uses the FullKV normalizer while
``A`` uses the compact normalizer; neither oracle loss reads the deployed
compact Value.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple

import torch

from compaction.analysis.dual_budget_kv import TestQueryGroup


def _quantile(values: torch.Tensor, probability: float) -> float:
    return float(torch.quantile(values.float(), probability).item())


def _basis(matrix: torch.Tensor, epsilon: float) -> Tuple[torch.Tensor, int]:
    left, singular_values, _ = torch.linalg.svd(matrix.float(), full_matrices=False)
    if singular_values.numel() == 0 or float(singular_values[0].item()) == 0.0:
        return matrix.new_zeros((matrix.shape[0], 0)), 0
    cutoff = max(matrix.shape) * torch.finfo(left.dtype).eps * singular_values[0]
    cutoff = max(float(cutoff.item()), epsilon)
    rank = int((singular_values > cutoff).sum().item())
    return left[:, :rank], rank


def _oracle_loss(basis: torch.Tensor, target: torch.Tensor, epsilon: float) -> float:
    residual = target.float()
    if basis.shape[1]:
        residual = residual - basis @ (basis.T @ residual)
    return float(
        (residual.double().square().sum() / (target.double().square().sum() + epsilon)).item()
    )


def heldout_routing_records(
    *,
    sample_id: str,
    layer_id: int,
    kv_head_id: int,
    method_id: str,
    method: str,
    budget_index: int,
    budget_tokens: int,
    full_k: torch.Tensor,
    full_v: torch.Tensor,
    test_query_groups: Sequence[TestQueryGroup],
    indices: Sequence[int],
    beta: torch.Tensor,
    deployed_value: torch.Tensor,
    epsilon: float,
) -> List[Dict]:
    """Return per-question/head held-out B/A and frozen-Value diagnostics."""

    index = torch.as_tensor(indices, device=full_k.device, dtype=torch.long)
    weights = torch.exp(beta.float())
    if index.numel() != budget_tokens or weights.numel() != budget_tokens:
        raise ValueError("support, beta, and budget must have the same width")
    if not bool(torch.isfinite(weights).all().item()):
        raise FloatingPointError("non-finite compact routing weights")
    rows: List[Dict] = []
    for group in test_query_groups:
        for local_head, query_head_id in enumerate(group.query_head_indices):
            queries = group.queries[local_head].float()
            logits = queries @ full_k.float().T / math.sqrt(full_k.shape[1])
            shifted = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
            z_full = shifted.sum(dim=1)
            numerator = shifted[:, index] * weights.unsqueeze(0)
            z_compact = numerator.sum(dim=1)
            if bool((z_compact <= 0).any().item()):
                raise FloatingPointError("non-positive compact normalizer")
            p = shifted / z_full.unsqueeze(1)
            b = numerator / z_full.unsqueeze(1)
            a = numerator / z_compact.unsqueeze(1)
            m = z_compact / z_full
            p_support = p[:, index]
            p_norm_squared = p.double().square().sum()

            def distribution_loss(compact: torch.Tensor) -> float:
                numerator_loss = (
                    p_norm_squared
                    - 2 * (compact.double() * p_support.double()).sum()
                    + compact.double().square().sum()
                ).clamp_min(0)
                return float((numerator_loss / (p_norm_squared + epsilon)).item())

            b_basis, rank_b = _basis(b, epsilon)
            a_basis, rank_a = _basis(a, epsilon)
            overlap = 0.0
            if rank_a and rank_b:
                overlap = float((a_basis.T @ b_basis).double().square().sum().item())
            target = p @ full_v.float()
            l_p_b = distribution_loss(b)
            l_p_a = distribution_loss(a)
            l_y_b = _oracle_loss(b_basis, target, epsilon)
            l_y_a = _oracle_loss(a_basis, target, epsilon)
            deployed = a @ deployed_value.float()
            deployed_residual = deployed.double() - target.double()
            log_m = torch.log(m)
            centered_log_m = log_m - log_m.mean()
            rows.append(
                {
                    "sample_id": str(sample_id),
                    "question_id": group.question_id,
                    "layer_id": int(layer_id),
                    "kv_head_id": int(kv_head_id),
                    "query_head_id": int(query_head_id),
                    "method_id": method_id,
                    "method": method,
                    "budget_index": int(budget_index),
                    "budget_tokens": int(budget_tokens),
                    "evaluation_split": "q_test",
                    "routing_only": True,
                    "oracle_routing_space": True,
                    "max_abs_b_row_sum_minus_m": float(
                        (b.sum(dim=1) - m).abs().max().item()
                    ),
                    "max_abs_a_row_sum_minus_one": float(
                        (a.sum(dim=1) - 1).abs().max().item()
                    ),
                    "max_abs_a_minus_m_inverse_b": float(
                        (a - b / m.unsqueeze(1)).abs().max().item()
                    ),
                    "e_mass_query_equal": float(((m - 1).double().square().mean()).item()),
                    "e_mass_zfull_squared_weighted": float(
                        (((z_full.double().square() * (m.double() - 1).square()).sum())
                        / (z_full.double().square().sum() + epsilon)).item()
                    ),
                    "mean_log_mass_ratio": float(log_m.mean().item()),
                    "std_log_mass_ratio": float(log_m.std(unbiased=False).item()),
                    "p90_abs_centered_log_mass_ratio": _quantile(centered_log_m.abs(), 0.90),
                    "l_p_b": l_p_b,
                    "l_p_a": l_p_a,
                    "delta_norm_p": l_p_b - l_p_a,
                    "d_dist_l1_mean": float((a - b).abs().sum(dim=1).mean().item()),
                    "d_sub": math.sqrt(max(0.0, rank_a + rank_b - 2 * overlap)),
                    "rank_bc": rank_b,
                    "rank_ac": rank_a,
                    "l_y_b": l_y_b,
                    "l_y_a": l_y_a,
                    "delta_norm_y": l_y_b - l_y_a,
                    "l_deploy_test": float(
                        (deployed_residual.square().sum()
                        / (target.double().square().sum() + epsilon)).item()
                    ),
                }
            )
    return rows


def build_routing_paired_summary(
    records: Sequence[Mapping[str, object]], epsilon: float = 1e-12
) -> List[Dict]:
    """Summarize Response-Greedy minus OMP at matched held-out rows."""

    metrics = (
        "e_mass_query_equal", "e_mass_zfull_squared_weighted",
        "mean_log_mass_ratio", "std_log_mass_ratio", "p90_abs_centered_log_mass_ratio", "l_p_b",
        "l_p_a", "delta_norm_p", "d_dist_l1_mean", "d_sub", "l_y_b",
        "l_y_a", "delta_norm_y", "l_deploy_test",
    )
    pairs: Dict[Tuple, Dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in records:
        key = (
            str(row["sample_id"]), str(row["question_id"]), int(row["layer_id"]),
            int(row["kv_head_id"]), int(row["query_head_id"]),
            int(row["budget_index"]), int(row["budget_tokens"]),
        )
        pairs[key][str(row["method_id"])] = row
    output: List[Dict] = []
    for metric in metrics:
        grouped: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
        for key, methods in pairs.items():
            if set(methods) != {"omp", "response_greedy"}:
                raise ValueError("routing pairing requires exactly OMP and Response-Greedy")
            grouped[(key[-2], key[-1])].append((
                float(methods["omp"][metric]), float(methods["response_greedy"][metric])
            ))
        for (budget_index, budget_tokens), values in sorted(grouped.items()):
            omp = [pair[0] for pair in values]
            rg = [pair[1] for pair in values]
            output.append({
                "evaluation_split": "q_test", "metric": metric,
                "delta_convention": "response_greedy_minus_omp",
                "budget_index": budget_index, "budget_tokens": budget_tokens,
                "paired_unit_count": len(values),
                "omp_mean": sum(omp) / len(omp),
                "response_greedy_mean": sum(rg) / len(rg),
                "response_greedy_minus_omp_mean": sum(r - o for o, r in values) / len(values),
                "response_greedy_minus_omp_relative_mean": sum(
                    (r - o) / max(abs(o), epsilon) for o, r in values
                ) / len(values),
            })
    return output
