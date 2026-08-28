import math
import unittest
from unittest import mock

import torch

from compaction.analysis import vp_joint_budget as vp_joint_budget_module
from compaction.analysis.output_greedy import MASS_METHOD_ID, OutputGreedyProblem
from compaction.analysis.value_projection import (
    PairwiseValueTaxOracle,
    pairwise_shared_prefix_value_tax,
)
from compaction.analysis.vp_joint_budget import (
    VPJointBudgetConfig,
    build_pairwise_value_tax_summary,
    pairwise_value_tax_budget_pairs,
)
from scripts.run_output_greedy_audit import (
    _validate_args,
    _vp_joint_budget_execution_summary,
    build_parser,
)


FORMAL_BUDGETS = tuple(range(32, 513, 32))


class PairwiseValueTaxOracleTest(unittest.TestCase):
    def test_identical_preferred_value_has_zero_tax(self):
        low = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        high_prefix = low.clone()
        high_suffix = torch.zeros((2, 1), dtype=torch.float64)
        target = 3.0 * low
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertAlmostEqual(result["t_obs_sse"], 0.0, places=10)
        self.assertAlmostEqual(result["t_pred_sse"], 0.0, places=10)
        self.assertAlmostEqual(result["d_b_sq"], 0.0, places=10)
        self.assertAlmostEqual(result["d_B_sq"], 0.0, places=10)

    def test_scalar_conflict_matches_parallel_sum(self):
        low = torch.tensor([[1.0]], dtype=torch.float64)
        high_prefix = torch.tensor([[2.0]], dtype=torch.float64)
        high_suffix = torch.zeros((1, 1), dtype=torch.float64)
        target = torch.tensor([[2.0]], dtype=torch.float64)
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        expected = 4.0 / 5.0
        self.assertAlmostEqual(result["t_obs_sse"], expected, places=10)
        self.assertAlmostEqual(result["t_pred_sse"], expected, places=10)
        self.assertLess(result["decomposition_error_relative_target"], 1e-12)

    def test_suffix_absorbs_prefix_conflict(self):
        low = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        high_prefix = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        high_suffix = high_prefix.clone()
        target = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertGreater(result["value_drift_frobenius"], 1.0)
        self.assertEqual(result["h_B_to_p_numerical_rank"], 0)
        self.assertAlmostEqual(result["t_obs_sse"], 0.0, places=10)
        self.assertAlmostEqual(result["t_pred_sse"], 0.0, places=10)

    def test_rank_deficient_disjoint_sensitivity_ignores_raw_drift(self):
        low = torch.tensor(
            [[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64
        )
        high_prefix = torch.tensor(
            [[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64
        )
        high_suffix = torch.zeros((2, 1), dtype=torch.float64)
        target = torch.ones((2, 1), dtype=torch.float64)
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertGreater(result["value_drift_frobenius"], 1.0)
        self.assertEqual(result["q_parallel_sum_numerical_rank"], 0)
        self.assertAlmostEqual(result["t_obs_sse"], 0.0, places=10)
        self.assertAlmostEqual(result["t_pred_sse"], 0.0, places=10)

    def test_noncommuting_curvatures_match_direct_shared_lsq(self):
        generator = torch.Generator().manual_seed(7)
        low = torch.randn((12, 3), generator=generator, dtype=torch.float64)
        high_prefix = torch.randn(
            (12, 3), generator=generator, dtype=torch.float64
        )
        high_suffix = torch.randn(
            (12, 2), generator=generator, dtype=torch.float64
        )
        target = torch.randn((12, 4), generator=generator, dtype=torch.float64)
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertLess(result["decomposition_error_relative_target"], 1e-9)
        self.assertLess(
            result["residualized_high_identity_error_relative_target"], 1e-9
        )
        self.assertLessEqual(
            result["t_obs_sse"],
            min(result["d_b_sq"], result["d_B_sq"]) + 1e-9,
        )

    def test_curvature_mode_fractions_use_q_eigenvalue_order(self):
        scales = torch.tensor(
            [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0],
            dtype=torch.float64,
        )
        low = torch.eye(10, dtype=torch.float64)
        high_prefix = torch.diag(scales.sqrt())
        high_suffix = torch.zeros((10, 1), dtype=torch.float64)
        target = torch.ones((10, 1), dtype=torch.float64)
        result = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertGreater(result["q_parallel_sum_numerical_rank"], 0)
        self.assertGreaterEqual(
            result["top5_curvature_mode_tax_fraction"],
            result["top1_curvature_mode_tax_fraction"],
        )
        self.assertGreaterEqual(
            result["top10_curvature_mode_tax_fraction"],
            result["top5_curvature_mode_tax_fraction"],
        )
        self.assertAlmostEqual(
            result["top10_curvature_mode_tax_fraction"], 1.0, places=10
        )
        self.assertGreater(result["low_curvature_mode_count"], 0)
        self.assertGreaterEqual(result["low_curvature_tax_fraction"], 0.0)

    def test_oracle_metrics_are_scalar_only(self):
        low = torch.eye(2, dtype=torch.float64)
        high_prefix = torch.tensor(
            [[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64
        )
        high_suffix = torch.zeros((2, 1), dtype=torch.float64)
        target = torch.ones((2, 1), dtype=torch.float64)
        metrics = pairwise_shared_prefix_value_tax(
            low, high_prefix, high_suffix, target, 1e-12
        ).metrics
        self.assertTrue(
            all(not isinstance(value, torch.Tensor) for value in metrics.values())
        )


class PairwiseValueTaxProtocolTest(unittest.TestCase):
    def test_pairwise_audit_is_disabled_by_default(self):
        self.assertFalse(VPJointBudgetConfig().pairwise_value_tax_audit)

    def test_formal_pair_union_has_36_unique_rows(self):
        pairs = pairwise_value_tax_budget_pairs(FORMAL_BUDGETS)
        self.assertEqual(len(pairs), 36)
        keys = {(row["from_budget"], row["to_budget"]) for row in pairs}
        self.assertEqual(len(keys), 36)
        overlap = next(
            row
            for row in pairs
            if row["from_budget"] == 32 and row["to_budget"] == 64
        )
        self.assertTrue(overlap["is_adjacent"])
        self.assertTrue(overlap["is_doubling"])
        self.assertTrue(overlap["is_anchor32"])
        self.assertEqual(overlap["pair_family_count"], 3)

    def test_pairwise_config_locks_protocol(self):
        config = VPJointBudgetConfig(
            budgets=FORMAL_BUDGETS,
            fit_modes=("independent_refit",),
            selector_kinds=(MASS_METHOD_ID,),
            pairwise_value_tax_audit=True,
        )
        self.assertTrue(config.pairwise_value_tax_audit)
        with self.assertRaisesRegex(ValueError, "budgets=32,64"):
            VPJointBudgetConfig(
                budgets=(32, 64),
                fit_modes=("independent_refit",),
                selector_kinds=(MASS_METHOD_ID,),
                pairwise_value_tax_audit=True,
            )

    def test_pairwise_cli_and_execution_gate_lock_formal_counts(self):
        budget_text = ",".join(str(value) for value in FORMAL_BUDGETS)
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--vp-joint-budget",
                "--pairwise-value-tax-audit",
                "--joint-selectors",
                "mass_omp",
                "--joint-fit-modes",
                "independent_refit",
                "--budgets",
                budget_text,
                "--seeds",
                "0,1",
            ]
        )
        _validate_args(args)
        self.assertTrue(args.pairwise_value_tax_audit)
        diagnostics = [
            {
                "parameters_finite": True,
                "strict_mode_prefix_consistent": True,
                "output_greedy_executed": False,
                "rerouting_vp_executed": False,
                "pairwise_value_tax_qfit_only": True,
                "heldout_teacher_target_cache_entries": 0,
                "pairwise_value_tax_pair_count": 36,
                "pairwise_value_tax_record_count": 36,
                "maximum_pairwise_decomposition_error_relative_target": 1e-12,
                "maximum_pairwise_residualized_identity_error_relative_target": 1e-12,
                "pairwise_value_tax_scalar_records_only": True,
                "pairwise_value_tax_nested_support_verified": True,
            }
        ]
        summary = _vp_joint_budget_execution_summary(
            failures=[],
            diagnostics=diagnostics,
            qfit_digest_registry={("toy", 0, 12, 0): {0: "a", 1: "b"}},
            seeds=(0, 1),
            expected_unit_count=1,
            method_record_count=len(FORMAL_BUDGETS),
            objective_record_count=1,
            trajectory_record_count=512,
            budgets=FORMAL_BUDGETS,
            fit_modes=("independent_refit",),
            selector_ids=(MASS_METHOD_ID,),
            pairwise_value_tax_record_count=36,
            pairwise_value_tax_audit=True,
        )
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(
            summary["expected_pairwise_value_tax_record_count"], 36
        )

    def test_pairwise_record_builder_emits_36_scalar_rows(self):
        config = VPJointBudgetConfig(
            budgets=FORMAL_BUDGETS,
            fit_modes=("independent_refit",),
            selector_kinds=(MASS_METHOD_ID,),
            pairwise_value_tax_audit=True,
        )
        problem = OutputGreedyProblem(
            sample_id="toy",
            layer_id=12,
            kv_head_id=0,
            full_k=torch.zeros((512, 2)),
            full_v=torch.zeros((512, 2)),
            q_fit=torch.zeros((2, 2)),
            test_query_groups=(),
        )
        per_budget_beta = {
            budget: torch.full((budget,), float(budget))
            for budget in FORMAL_BUDGETS
        }
        per_budget_design = {
            budget: torch.zeros((2, budget)) for budget in FORMAL_BUDGETS
        }
        scalar_metrics = {
            "t_obs_sse": 0.0,
            "t_pred_sse": 0.0,
            "decomposition_error_relative_target": 0.0,
            "residualized_high_identity_error_relative_target": 0.0,
        }
        with mock.patch.object(
            vp_joint_budget_module,
            "pairwise_shared_prefix_value_tax",
            return_value=PairwiseValueTaxOracle(metrics=scalar_metrics),
        ) as oracle:
            rows = vp_joint_budget_module._pairwise_value_tax_records_for_selector(
                problem=problem,
                selector_id=MASS_METHOD_ID,
                ordered_indices=tuple(range(512)),
                per_budget_beta=per_budget_beta,
                per_budget_design=per_budget_design,
                y_fit=torch.zeros((2, 2)),
                config=config,
            )
        self.assertEqual(len(rows), 36)
        self.assertEqual(oracle.call_count, 36)
        self.assertTrue(all(row["qtest_evaluated"] is False for row in rows))
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in rows
                for value in row.values()
            )
        )
        self.assertGreater(
            len({(row["beta_hash_from"], row["beta_hash_to"]) for row in rows}),
            1,
        )

    def test_summary_aggregates_head_then_seed_then_article(self):
        records = []
        for article_index in range(2):
            for seed in (0, 1):
                for head in (0, 1):
                    value = float(100 * article_index + 10 * seed + head)
                    records.append(
                        {
                            "sample_id": f"article-{article_index}",
                            "dataset_index": article_index,
                            "layer_id": 12,
                            "fit_seed": seed,
                            "kv_head_id": head,
                            "selector_id": MASS_METHOD_ID,
                            "from_budget": 32,
                            "to_budget": 64,
                            "is_adjacent": True,
                            "is_doubling": True,
                            "is_anchor32": True,
                            "pair_family_count": 3,
                            **{
                                metric: value
                                for metric in (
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
                            },
                        }
                    )
        summary = build_pairwise_value_tax_summary(
            records, bootstrap_replicates=101
        )
        self.assertEqual(len(summary), 1)
        row = summary[0]
        self.assertEqual(row["article_count"], 2)
        self.assertEqual(row["seed_count_min"], 2)
        self.assertEqual(row["head_count_min"], 2)
        self.assertTrue(math.isclose(row["article_median_t_norm"], 55.5))
        self.assertLessEqual(
            row["bootstrap_median_p025_t_norm"],
            row["bootstrap_median_p975_t_norm"],
        )


if __name__ == "__main__":
    unittest.main()
