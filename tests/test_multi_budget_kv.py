import math
import inspect
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetConfig,
    pad_design,
    run_dual_budget_experiment,
    solve_value_lsq,
    teacher_output,
)
from compaction.analysis.multi_budget_kv import (
    DEFAULT_METHOD_IDS,
    M9Config,
    MultiBudgetConfig,
    MultiBudgetCache,
    MultiBudgetProblem,
    TestQueryGroup,
    ValueMinimaxConfig,
    compute_budgets,
    fit_joint_value,
    fit_joint_value_with_weights,
    fit_value_oracles,
    run_multi_budget_experiment,
    teacher_lse,
    _pairwise_normalized_value_tax_records,
    _pairwise_value_tax_records,
    _validate_value_factor_pair,
    _value_factor_metrics,
)
from scripts.run_multi_budget_kv import (
    DEFAULT_MODEL_NAME,
    _build_gap_rows,
    _build_pairwise_normalized_value_tax_decision,
    _build_pairwise_normalized_value_tax_summary,
    _build_pairwise_value_tax_decision,
    _build_pairwise_value_tax_summary,
    _build_value_factor_decision,
    _build_value_factor_summary,
    _build_value_regret_summaries,
    _json_safe,
    _scalar_stats,
    _validate_scalar_output_dir,
    _select_layers,
    _validate_args,
    build_parser,
)
import scripts.run_multi_budget_kv as multi_budget_runner


class MultiBudgetKVTest(unittest.TestCase):
    def setUp(self):
        q = torch.arange(48 * 3, dtype=torch.float32).reshape(48, 3)
        self.q_fit = torch.sin(q * 0.173) + torch.cos(q * 0.071)
        self.full_k = torch.tensor(
            [
                [1.0, 0.0, 0.4],
                [0.0, 1.0, -0.3],
                [-1.0, 0.2, 0.1],
                [0.3, -0.7, 1.0],
                [0.8, 0.4, -0.2],
                [-0.4, 0.9, 0.6],
                [0.2, -0.1, -0.9],
                [0.7, -0.8, 0.3],
            ],
            dtype=torch.float32,
        )
        self.full_v = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.5],
                [0.3, -0.2],
                [0.8, 1.2],
                [-0.4, 0.7],
                [1.3, -0.5],
                [0.2, 0.9],
            ],
            dtype=torch.float32,
        )
        test_queries = torch.tensor(
            [
                [[0.2, 0.5, -0.1], [0.7, -0.2, 0.4], [-0.5, 0.8, 0.1]],
                [[-0.1, 0.2, 0.9], [0.4, 0.3, -0.7], [0.6, -0.4, 0.2]],
            ],
            dtype=torch.float32,
        )
        self.problem = MultiBudgetProblem(
            sample_id="fixed",
            layer_id=2,
            kv_head_id=1,
            full_k=self.full_k,
            full_v=self.full_v,
            q_fit=self.q_fit,
            test_query_groups=(
                TestQueryGroup(
                    question_id="q0",
                    queries=test_queries,
                    query_head_indices=(2, 3),
                    last_question_token_index=2,
                ),
            ),
        )
        self.config = MultiBudgetConfig(
            budgets=(2, 3, 4),
            budget_ratios=(0.25, 0.375, 0.5),
        )
        self.omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )

    def test_config_supports_three_and_five_normalized_budgets(self):
        self.assertEqual(self.config.budgets, (2, 3, 4))
        self.assertAlmostEqual(sum(self.config.budget_weights), 1.0)
        five = MultiBudgetConfig(
            budgets=(1, 2, 3, 4, 5),
            budget_ratios=(0.05, 0.0625, 0.075, 0.0875, 0.10),
            budget_weights=(1, 2, 3, 4, 5),
        )
        self.assertEqual(len(five.budget_weights), 5)
        self.assertAlmostEqual(sum(five.budget_weights), 1.0)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            MultiBudgetConfig(
                budgets=(2, 2, 4),
                budget_ratios=(0.25, 0.375, 0.5),
            )
        with self.assertRaisesRegex(ValueError, "ridge=0"):
            MultiBudgetConfig(
                budgets=(2, 4),
                budget_ratios=(0.25, 0.5),
                ridge=1e-3,
            )
        self.assertEqual(M9Config().outer_iters, 5)
        with self.assertRaisesRegex(ValueError, "outer_iters"):
            M9Config(outer_iters=-1)
        with self.assertRaisesRegex(ValueError, "lse_weight"):
            M9Config(lse_weight=0.0)

    def test_ratio_rounding_rejects_budget_collisions(self):
        self.assertEqual(
            compute_budgets(4000, (0.05, 0.0625, 0.075, 0.0875, 0.10)),
            (200, 250, 300, 350, 400),
        )
        with self.assertRaisesRegex(ValueError, "do not yield strictly increasing"):
            compute_budgets(8, (0.05, 0.0625, 0.075, 0.0875, 0.10))

    def test_one_omp_trajectory_builds_all_method_budget_caches(self):
        with patch.object(
            self.omp,
            "compute_prefix_checkpoints",
            wraps=self.omp.compute_prefix_checkpoints,
        ) as checkpoint_call:
            result = run_multi_budget_experiment(
                self.problem, self.omp, self.config
            )
        checkpoint_call.assert_called_once()
        self.assertEqual(len(result.caches), 9)
        self.assertEqual(result.pairwise_value_tax_records, [])
        self.assertEqual(result.pairwise_normalized_value_tax_records, [])
        self.assertEqual(result.diagnostics["cache_count"], 9)
        maximum_indices = result.omp_checkpoints[4]["indices"]
        for budget in self.config.budgets:
            self.assertEqual(
                result.omp_checkpoints[budget]["indices"],
                maximum_indices[:budget],
            )

    def test_five_budgets_produce_fifteen_caches(self):
        config = MultiBudgetConfig(
            budgets=(1, 2, 3, 4, 5),
            budget_ratios=(0.05, 0.0625, 0.075, 0.0875, 0.10),
        )
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            config,
            pairwise_value_tax_audit=True,
        )
        self.assertEqual(len(result.caches), 15)
        self.assertEqual(len(result.pairwise_value_tax_records), 10)
        self.assertEqual(result.diagnostics["expected_cache_count"], 15)
        self.assertTrue(result.diagnostics["m6k_value_prefix_exact_all"])
        self.assertTrue(result.diagnostics["m7k_value_prefix_exact_all"])

    def test_m7k_uses_per_budget_beta_and_one_shared_value(self):
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M7K",)
        )
        maximum = result.caches[("M7K", 4)]
        for budget in self.config.budgets:
            cache = result.caches[("M7K", budget)]
            self.assertTrue(
                torch.equal(cache.beta, result.omp_checkpoints[budget]["beta"])
            )
            self.assertTrue(torch.equal(cache.values, maximum.values[:budget]))
            self.assertEqual(cache.beta_source, "trajectory_budget_checkpoint")
            self.assertEqual(
                cache.value_source, "joint_value_per_budget_beta_prefix"
            )

    def test_value_factor_audit_decomposes_fit_and_test_as_scalars(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K"),
            value_factor_audit=True,
        )
        self.assertEqual(len(result.value_factor_fit_records), 3)
        self.assertEqual(len(result.value_factor_test_records), 6)
        for row in (
            *result.value_factor_fit_records,
            *result.value_factor_test_records,
        ):
            self.assertAlmostEqual(
                row["tax_output_sse"],
                row["quadratic_output_sse"] + row["cross_output_sse"],
                places=6,
            )
            self.assertAlmostEqual(
                row["quadratic_output_sse"], row["dg_product_sse"], places=6
            )
            self.assertLessEqual(
                row["decomposition_closure_error_relative"], 1e-5
            )
            self.assertTrue(row["all_metrics_finite"])
            self.assertFalse(
                any(isinstance(value, torch.Tensor) for value in row.values())
            )
        indexed_fit = {
            (row["method_id"], row["budget_index"]): row
            for row in result.fit_records
        }
        for row in result.value_factor_fit_records:
            budget_index = row["budget_index"]
            expected = (
                indexed_fit[("M7K", budget_index)]["fit_frobenius_squared"]
                - indexed_fit[("M3K", budget_index)]["fit_frobenius_squared"]
            )
            self.assertAlmostEqual(row["tax_output_sse"], expected, places=6)
        self.assertTrue(result.diagnostics["value_factor_scalar_records_only"])

    def test_value_factor_metrics_keep_negative_test_cross_term(self):
        metrics = _value_factor_metrics(
            torch.tensor([[1.0]]),
            torch.tensor([[0.0]]),
            torch.tensor([[1.0]]),
            torch.tensor([[0.0]]),
            torch.tensor([[0.0]]),
            budget_tokens=1,
            epsilon=1e-12,
        )
        self.assertEqual(metrics["value_disagreement_frobenius_squared"], 1.0)
        self.assertEqual(metrics["quadratic_output_sse"], 1.0)
        self.assertEqual(metrics["cross_output_sse"], -2.0)
        self.assertEqual(metrics["tax_output_sse"], -1.0)
        self.assertEqual(metrics["functional_sensitivity"], 1.0)
        self.assertEqual(metrics["decomposition_closure_error_sse"], 0.0)

    def test_value_factor_metrics_handle_zero_disagreement_without_epsilon_bias(self):
        value = torch.tensor([[1.0]])
        prediction = torch.tensor([[0.5]])
        metrics = _value_factor_metrics(
            value,
            value.clone(),
            prediction,
            prediction.clone(),
            torch.tensor([[0.0]]),
            budget_tokens=1,
            epsilon=1e-12,
        )
        self.assertEqual(metrics["value_disagreement_frobenius_squared"], 0.0)
        self.assertEqual(metrics["functional_sensitivity"], 0.0)
        self.assertEqual(metrics["quadratic_output_sse"], 0.0)
        self.assertEqual(metrics["tax_output_sse"], 0.0)

    def test_value_factor_audit_requires_m3k_m7k_and_identical_routing(self):
        with self.assertRaisesRegex(ValueError, "requires methods M3K and M7K"):
            run_multi_budget_experiment(
                self.problem,
                self.omp,
                self.config,
                ("M3K",),
                value_factor_audit=True,
            )
        independent = MultiBudgetCache(
            "M3K", 0, 0.25, 2, [0, 1], self.full_k[:2],
            torch.zeros(2), self.full_v[:2], "beta", "value"
        )
        shared = MultiBudgetCache(
            "M7K", 0, 0.25, 2, [0, 1], self.full_k[:2],
            torch.ones(2), self.full_v[:2], "beta", "value"
        )
        with self.assertRaisesRegex(ValueError, "identical M3K/M7K beta"):
            _validate_value_factor_pair(independent, shared)

    def test_value_factor_summary_and_decision_reproduce_qtest_gap(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K"),
            value_factor_audit=True,
        )
        fit_rows = [
            {**row, "fit_seed": 0} for row in result.value_factor_fit_records
        ]
        test_factor_rows = [
            {**row, "fit_seed": 0} for row in result.value_factor_test_records
        ]
        method_test_rows = [
            {**row, "fit_seed": 0} for row in result.test_records
        ]
        summary, articles = _build_value_factor_summary(
            fit_rows, test_factor_rows
        )
        self.assertTrue(summary)
        self.assertEqual({row["split"] for row in summary}, {"q_fit", "q_test"})
        self.assertEqual({row["record_level"] for row in articles}, {"article_layer"})
        decision = _build_value_factor_decision(
            fit_rows,
            test_factor_rows,
            method_test_rows,
            articles,
        )
        self.assertTrue(decision["gates"]["closure_valid"])
        self.assertTrue(decision["gates"]["qtest_pairs_complete"])
        self.assertTrue(decision["gates"]["qtest_gap_reproduced"])
        self.assertLessEqual(
            decision["observed"][
                "qtest_gap_reproduction_max_absolute_error"
            ],
            1e-6,
        )

    def _direct_pair_inputs(self, designs, target, config):
        values, losses, scales, weights = fit_value_oracles(
            designs, target, config
        )
        raw_value = fit_joint_value(designs, target, config)
        normalized_value = fit_joint_value_with_weights(
            designs,
            target,
            config.budgets,
            tuple(weights[budget] for budget in config.budgets),
            0.0,
        )
        return values, losses, scales, raw_value, normalized_value

    def test_pairwise_value_tax_audit_emits_all_pairs_and_closes(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K"),
            pairwise_value_tax_audit=True,
        )
        records = result.pairwise_value_tax_records
        self.assertEqual(len(records), 3)
        self.assertEqual(
            {(row["from_budget_index"], row["to_budget_index"]) for row in records},
            {(0, 1), (0, 2), (1, 2)},
        )
        for row in records:
            self.assertEqual(row["split"], "q_fit")
            self.assertTrue(row["qfit_only"])
            self.assertEqual(row["q_fit_row_count"], self.q_fit.shape[0])
            self.assertAlmostEqual(
                row["l_from_star_sse"],
                result.value_oracle_losses[row["from_budget_tokens"]],
                places=6,
            )
            self.assertAlmostEqual(
                row["l_to_star_sse"],
                result.value_oracle_losses[row["to_budget_tokens"]],
                places=6,
            )
            self.assertGreaterEqual(row["from_directional_tax_sse"], 0.0)
            self.assertGreaterEqual(row["to_directional_tax_sse"], 0.0)
            self.assertAlmostEqual(
                row["t_obs_sse"],
                row["from_directional_tax_sse"]
                + row["to_directional_tax_sse"],
                places=9,
            )
            self.assertLessEqual(
                row["t_obs_sse"],
                row["all_budget_tax_sse"]
                + 1e-9 * max(row["target_output_sse"], self.config.epsilon),
            )
            self.assertEqual(
                row["value_solver"],
                "fp32_torch_linalg_lstsq_full_design",
            )
            self.assertTrue(row["uses_full_routing_design"])
            self.assertNotIn("pair_joint_numerical_rank", row)
            self.assertFalse(
                any(isinstance(value, torch.Tensor) for value in row.values())
            )
        self.assertEqual(result.diagnostics["pairwise_value_tax_pair_count"], 3)
        self.assertTrue(
            result.diagnostics["pairwise_value_tax_scalar_records_only"]
        )

    def test_pairwise_value_tax_requires_methods_and_equal_weights(self):
        with self.assertRaisesRegex(ValueError, "requires methods M3K and M7K"):
            run_multi_budget_experiment(
                self.problem,
                self.omp,
                self.config,
                ("M3K",),
                pairwise_value_tax_audit=True,
            )
        unequal = MultiBudgetConfig(
            budgets=(2, 3, 4),
            budget_ratios=(0.25, 0.375, 0.5),
            budget_weights=(1.0, 1.0, 2.0),
        )
        with self.assertRaisesRegex(ValueError, "equal budget weights"):
            run_multi_budget_experiment(
                self.problem,
                self.omp,
                unequal,
                ("M3K", "M7K"),
                pairwise_value_tax_audit=True,
            )
    def test_pairwise_raw_matches_explicit_fp32_direct_lstsq(self):
        generator = torch.Generator().manual_seed(17)
        low = torch.randn(19, 2, generator=generator, dtype=torch.float64)
        high_prefix = torch.randn(
            19, 2, generator=generator, dtype=torch.float64
        )
        high_suffix = torch.randn(
            19, 2, generator=generator, dtype=torch.float64
        )
        high = torch.cat((high_prefix, high_suffix), dim=1)
        target = torch.randn(19, 3, generator=generator, dtype=torch.float64)
        config = MultiBudgetConfig(
            budgets=(2, 4),
            budget_ratios=(0.25, 0.5),
        )
        designs = {2: low, 4: high}
        values, losses, _, raw_value, _ = self._direct_pair_inputs(
            designs, target, config
        )
        rows, _ = _pairwise_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            raw_value,
        )
        explicit_design = torch.cat(
            (math.sqrt(0.5) * pad_design(low.float(), 4),
             math.sqrt(0.5) * high.float()),
            dim=0,
        )
        explicit_target = torch.cat(
            (math.sqrt(0.5) * target.float(),
             math.sqrt(0.5) * target.float()),
            dim=0,
        )
        explicit_value = torch.linalg.lstsq(
            explicit_design, explicit_target
        ).solution
        explicit_low_loss = float(
            (low.float() @ explicit_value[:2] - target.float())
            .double().square().sum().item()
        )
        explicit_high_loss = float(
            (high.float() @ explicit_value - target.float())
            .double().square().sum().item()
        )
        self.assertAlmostEqual(
            rows[0]["l_shared_from_sse"], explicit_low_loss, places=5
        )
        self.assertAlmostEqual(
            rows[0]["l_shared_to_sse"], explicit_high_loss, places=5
        )

    def test_pairwise_summary_and_decision_use_layer_stratified_article_bootstrap(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K"),
            pairwise_value_tax_audit=True,
        )
        records = [
            {**row, "dataset_index": 0, "fit_seed": 0}
            for row in result.pairwise_value_tax_records
        ]
        summary = _build_pairwise_value_tax_summary(records)
        self.assertEqual(len(summary), 3)
        self.assertTrue(
            all(row["bootstrap_replicates"] == 10_000 for row in summary)
        )
        decision = _build_pairwise_value_tax_decision(
            records,
            [{**result.diagnostics, "fit_seed": 0}],
            failure_count=0,
            budget_count=3,
            expected_unit_count=1,
        )
        self.assertTrue(decision["scientific_pass"])
        self.assertEqual(len(decision["layer_decisions"]), 1)
        self.assertTrue(
            decision["gates"]["direct_solver_convention_unique"]
        )
        self.assertTrue(decision["gates"]["all_budget_bound_valid"])
        incomplete = _build_pairwise_value_tax_decision(
            records[:-1],
            [{**result.diagnostics, "fit_seed": 0}],
            failure_count=0,
            budget_count=3,
            expected_unit_count=1,
        )
        self.assertFalse(incomplete["scientific_pass"])
        self.assertFalse(incomplete["gates"]["record_count_complete"])
        self.assertFalse(incomplete["gates"]["pair_count_complete_per_unit"])
        dominance_bad = [dict(row) for row in records]
        dominance_bad[0]["pair_directional_negative_violation"] = 1e-3
        dominance_decision = _build_pairwise_value_tax_decision(
            dominance_bad,
            [{**result.diagnostics, "fit_seed": 0}],
            failure_count=0,
            budget_count=3,
            expected_unit_count=1,
        )
        self.assertFalse(dominance_decision["scientific_pass"])
        self.assertFalse(
            dominance_decision["gates"]["m3k_dominance_valid"]
        )
        stationarity_bad = [dict(row) for row in records]
        stationarity_bad[0]["pair_joint_stationarity_relative"] = 1e-3
        stationarity_decision = _build_pairwise_value_tax_decision(
            stationarity_bad,
            [{**result.diagnostics, "fit_seed": 0}],
            failure_count=0,
            budget_count=3,
            expected_unit_count=1,
        )
        self.assertFalse(stationarity_decision["scientific_pass"])
        self.assertFalse(
            stationarity_decision["gates"][
                "normal_equation_stationarity_valid"
            ]
        )

    def test_pairwise_normalized_value_tax_emits_all_pairs_and_closes(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K-NS"),
            pairwise_normalized_value_tax_audit=True,
        )
        records = result.pairwise_normalized_value_tax_records
        self.assertEqual(len(records), 3)
        self.assertEqual(result.pairwise_value_tax_records, [])
        for row in records:
            self.assertEqual(
                row["joint_objective"], "normalized_production_m3k_loss"
            )
            self.assertEqual(
                row["normalization_source"],
                "production_fp32_m3k_direct_lstsq",
            )
            self.assertAlmostEqual(
                row["l_from_star_sse"],
                result.value_oracle_losses[row["from_budget_tokens"]],
                places=6,
            )
            self.assertGreaterEqual(
                row["from_directional_normalized_regret"], 0.0
            )
            self.assertGreaterEqual(
                row["to_directional_normalized_regret"], 0.0
            )
            self.assertAlmostEqual(
                row["pair_normalized_tax"],
                row["from_directional_normalized_regret"]
                + row["to_directional_normalized_regret"],
                places=9,
            )
            self.assertLessEqual(
                row["pair_normalized_tax"],
                row["all_budget_normalized_tax"] + 1e-9,
            )
            self.assertTrue(row["all_metrics_finite"])
            self.assertFalse(
                any(isinstance(value, torch.Tensor) for value in row.values())
            )
        self.assertTrue(
            result.diagnostics[
                "pairwise_normalized_value_tax_scalar_records_only"
            ]
        )

    def test_pairwise_normalized_audit_validates_methods_and_weights(self):
        with self.assertRaisesRegex(ValueError, "requires methods M3K and M7K-NS"):
            run_multi_budget_experiment(
                self.problem,
                self.omp,
                self.config,
                ("M3K",),
                pairwise_normalized_value_tax_audit=True,
            )
        unequal = MultiBudgetConfig(
            budgets=(2, 3, 4),
            budget_ratios=(0.25, 0.375, 0.5),
            budget_weights=(1.0, 1.0, 2.0),
        )
        with self.assertRaisesRegex(ValueError, "requires equal budget weights"):
            run_multi_budget_experiment(
                self.problem,
                self.omp,
                unequal,
                ("M3K", "M7K-NS"),
                pairwise_normalized_value_tax_audit=True,
            )

    def test_five_budget_normalized_audit_emits_ten_pairs(self):
        config = MultiBudgetConfig(
            budgets=(1, 2, 3, 4, 5),
            budget_ratios=(0.05, 0.0625, 0.075, 0.0875, 0.10),
        )
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            config,
            ("M3K", "M7K-NS"),
            pairwise_normalized_value_tax_audit=True,
        )
        self.assertEqual(len(result.pairwise_normalized_value_tax_records), 10)

    def test_pairwise_audits_do_not_call_qr_or_svd(self):
        with patch.object(
            torch.linalg, "qr", side_effect=AssertionError("unexpected QR")
        ), patch.object(
            torch.linalg, "svd", side_effect=AssertionError("unexpected SVD")
        ):
            result = run_multi_budget_experiment(
                self.problem,
                self.omp,
                self.config,
                ("M3K", "M7K", "M7K-NS"),
                pairwise_value_tax_audit=True,
                pairwise_normalized_value_tax_audit=True,
            )
        self.assertEqual(len(result.pairwise_value_tax_records), 3)
        self.assertEqual(len(result.pairwise_normalized_value_tax_records), 3)
        self.assertTrue(
            all(
                row["value_solver"]
                == "fp32_torch_linalg_lstsq_full_design"
                for row in result.pairwise_value_tax_records
                + result.pairwise_normalized_value_tax_records
            )
        )

    def test_pairwise_normalized_matches_explicit_fp32_direct_lstsq(self):
        generator = torch.Generator().manual_seed(29)
        low = torch.randn(17, 2, generator=generator, dtype=torch.float64)
        high = torch.randn(17, 4, generator=generator, dtype=torch.float64)
        target = torch.randn(17, 3, generator=generator, dtype=torch.float64)
        config = MultiBudgetConfig(
            budgets=(2, 4),
            budget_ratios=(0.25, 0.5),
        )
        designs = {2: low, 4: high}
        values, losses, scales, _, normalized_value = self._direct_pair_inputs(
            designs, target, config
        )
        rows, _ = _pairwise_normalized_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            normalized_value,
            scales,
        )
        row = rows[0]
        scales = (
            row["from_normalization_scale_sse"],
            row["to_normalization_scale_sse"],
        )
        inverse = (1.0 / scales[0], 1.0 / scales[1])
        total = sum(inverse)
        weights = (inverse[0] / total, inverse[1] / total)
        direct_design = torch.cat(
            (
                math.sqrt(weights[0]) * pad_design(low, 4),
                math.sqrt(weights[1]) * high,
            ),
            dim=0,
        )
        direct_target = torch.cat(
            (
                math.sqrt(weights[0]) * target,
                math.sqrt(weights[1]) * target,
            ),
            dim=0,
        )
        weighted_value = torch.linalg.lstsq(
            direct_design.float(), direct_target.float()
        ).solution
        shared_low = float(
            (low.float() @ weighted_value[:2] - target.float())
            .double().square().sum().item()
        )
        shared_high = float(
            (high.float() @ weighted_value - target.float())
            .double().square().sum().item()
        )
        direct_normalized_tax = (
            (shared_low - losses[2]) / scales[0]
            + (shared_high - losses[4]) / scales[1]
        )
        self.assertAlmostEqual(
            row["pair_tax_signed"], direct_normalized_tax, places=5
        )

    def test_pairwise_normalized_zero_conflict_and_suffix_absorption(self):
        x = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)
        z = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64)
        w = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64)
        config = MultiBudgetConfig(
            budgets=(1, 2),
            budget_ratios=(0.25, 0.5),
        )
        for high, target in (
            (torch.cat((x, z), dim=1), 2.0 * x + w),
            (torch.cat((2.0 * x, x), dim=1), x + w),
        ):
            designs = {1: x, 2: high}
            values, losses, scales, _, normalized_value = (
                self._direct_pair_inputs(designs, target, config)
            )
            rows, _ = _pairwise_normalized_value_tax_records(
                self.problem,
                designs,
                target,
                config,
                values,
                losses,
                normalized_value,
                scales,
            )
            self.assertLessEqual(rows[0]["pair_normalized_tax"], 1e-5)
            self.assertLessEqual(
                rows[0]["all_budget_normalized_tax"], 1e-5
            )

    def test_pairwise_normalized_directional_regret_is_asymmetric(self):
        x = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)
        z = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64)
        w = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64)
        target = 2.0 * x + z
        config = MultiBudgetConfig(
            budgets=(1, 2),
            budget_ratios=(0.25, 0.5),
        )
        designs = {1: x, 2: torch.cat((z, w), dim=1)}
        values, losses, scales, _, normalized_value = self._direct_pair_inputs(
            designs, target, config
        )
        rows, _ = _pairwise_normalized_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            normalized_value,
            scales,
        )
        row = rows[0]
        self.assertAlmostEqual(
            row["from_directional_normalized_regret"], 0.04, places=5
        )
        self.assertAlmostEqual(
            row["to_directional_normalized_regret"], 0.16, places=5
        )
        self.assertNotAlmostEqual(
            row["from_directional_normalized_regret"],
            row["to_directional_normalized_regret"],
            places=5,
        )

    def test_normalized_and_raw_sum_choose_different_shared_value(self):
        x = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)
        z = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64)
        w = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64)
        high = torch.cat((z, w), dim=1)
        target = 2.0 * x + z
        config = MultiBudgetConfig(
            budgets=(1, 2),
            budget_ratios=(0.25, 0.5),
        )
        designs = {1: x, 2: high}
        values, losses, scales, raw_value, normalized_value = (
            self._direct_pair_inputs(designs, target, config)
        )
        normalized, _ = _pairwise_normalized_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            normalized_value,
            scales,
        )
        raw, _ = _pairwise_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            raw_value,
        )
        self.assertAlmostEqual(
            normalized[0]["l_shared_from_sse"], 1.04, places=5
        )
        self.assertAlmostEqual(raw[0]["l_shared_from_sse"], 1.25, places=5)

    def test_pairwise_normalized_is_invariant_to_per_budget_loss_scale(self):
        generator = torch.Generator().manual_seed(311)
        low = torch.randn(19, 2, generator=generator, dtype=torch.float64)
        high = torch.randn(19, 4, generator=generator, dtype=torch.float64)
        target = torch.randn(19, 3, generator=generator, dtype=torch.float64)
        low_scale = 3.0
        high_scale = 7.0
        inverse_total = 1.0 / low_scale + 1.0 / high_scale
        low_weight = (1.0 / low_scale) / inverse_total
        high_weight = (1.0 / high_scale) / inverse_total
        base_design = torch.cat(
            (
                math.sqrt(low_weight) * pad_design(low.float(), 4),
                math.sqrt(high_weight) * high.float(),
            ),
            dim=0,
        )
        base_target = torch.cat(
            (
                math.sqrt(low_weight) * target.float(),
                math.sqrt(high_weight) * target.float(),
            ),
            dim=0,
        )
        multiplier = math.sqrt(11.0)
        scaled_inverse_total = 1.0 / low_scale + 1.0 / (11.0 * high_scale)
        scaled_low_weight = (1.0 / low_scale) / scaled_inverse_total
        scaled_high_weight = (
            1.0 / (11.0 * high_scale)
        ) / scaled_inverse_total
        scaled_design = torch.cat(
            (
                math.sqrt(scaled_low_weight) * pad_design(low.float(), 4),
                math.sqrt(scaled_high_weight) * multiplier * high.float(),
            ),
            dim=0,
        )
        scaled_target = torch.cat(
            (
                math.sqrt(scaled_low_weight) * target.float(),
                math.sqrt(scaled_high_weight) * multiplier * target.float(),
            ),
            dim=0,
        )
        base_value = torch.linalg.lstsq(base_design, base_target).solution
        scaled_value = torch.linalg.lstsq(
            scaled_design, scaled_target
        ).solution
        self.assertTrue(torch.allclose(base_value, scaled_value, atol=1e-5))

    def test_pairwise_normalized_near_collinear_design_is_finite(self):
        x = torch.tensor([[1.0], [0.0], [1.0]], dtype=torch.float64)
        z = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64)
        low = torch.cat((x, x + 1e-4 * z), dim=1)
        high = torch.cat((x, x + 1e-4 * z, z), dim=1)
        target = torch.tensor([[1.0], [2.0], [1.0]], dtype=torch.float64)
        config = MultiBudgetConfig(
            budgets=(2, 3),
            budget_ratios=(0.25, 0.5),
        )
        designs = {2: low, 3: high}
        values, losses, scales, _, normalized_value = self._direct_pair_inputs(
            designs, target, config
        )
        rows, _ = _pairwise_normalized_value_tax_records(
            self.problem,
            designs,
            target,
            config,
            values,
            losses,
            normalized_value,
            scales,
        )
        row = rows[0]
        self.assertTrue(row["all_metrics_finite"])
        self.assertNotIn("from_numerical_rank", row)

    def test_pairwise_normalized_summary_and_decision_are_independent(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K-NS"),
            pairwise_normalized_value_tax_audit=True,
        )
        records = [
            {**row, "dataset_index": 0, "fit_seed": 0}
            for row in result.pairwise_normalized_value_tax_records
        ]
        summary = _build_pairwise_normalized_value_tax_summary(records)
        self.assertEqual(len(summary), 3)
        decision = _build_pairwise_normalized_value_tax_decision(
            records,
            [{**result.diagnostics, "fit_seed": 0}],
            failure_count=0,
            budget_count=3,
            expected_unit_count=1,
        )
        self.assertTrue(decision["scientific_pass"])
        self.assertTrue(
            decision["gates"]["normalization_convention_unique"]
        )
        self.assertEqual(
            decision["observed"]["normalization_sources"],
            ["production_fp32_m3k_direct_lstsq"],
        )

    def test_m3k_oracles_feed_normalized_sum_and_minimax_variants(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M3K", "M7K", "M7K-NS", "M7K-MM"),
            value_minimax_config=ValueMinimaxConfig(
                max_iters=40,
                relative_gap_tolerance=1e-4,
            ),
        )
        self.assertEqual(len(result.caches), 12)
        self.assertAlmostEqual(sum(result.normalized_sum_weights.values()), 1.0)
        maximum_values = {
            method: result.caches[(method, 4)].values
            for method in ("M7K", "M7K-NS", "M7K-MM")
        }
        for budget in self.config.budgets:
            m3 = result.caches[("M3K", budget)]
            for method in ("M7K", "M7K-NS", "M7K-MM"):
                cache = result.caches[(method, budget)]
                self.assertTrue(torch.equal(cache.keys, m3.keys))
                self.assertTrue(torch.equal(cache.beta, m3.beta))
                self.assertTrue(
                    torch.equal(cache.values, maximum_values[method][:budget])
                )
        m3_records = [
            row for row in result.fit_records if row["method_id"] == "M3K"
        ]
        self.assertTrue(
            all(row["normalized_excess_regret"] <= 1e-6 for row in m3_records)
        )
        if result.value_minimax_certified:
            worst = {}
            for method in ("M7K", "M7K-NS", "M7K-MM"):
                worst[method] = max(
                    row["normalized_excess_regret"]
                    for row in result.fit_records
                    if row["method_id"] == method
                )
            self.assertLessEqual(
                worst["M7K-MM"], min(worst["M7K"], worst["M7K-NS"]) + 1e-4
            )

    def test_normalized_sum_matches_explicit_oracle_weighted_stacking(self):
        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        checkpoints = self.omp.compute_prefix_checkpoints(
            self.full_k, self.q_fit, list(self.config.budgets)
        )
        ordered_keys = checkpoints[4]["keys"]
        designs = {}
        for budget in self.config.budgets:
            logits = (
                self.q_fit @ ordered_keys[:budget].T / math.sqrt(ordered_keys.shape[1])
                + checkpoints[budget]["beta"]
            )
            designs[budget] = torch.softmax(logits, dim=-1, dtype=torch.float32)
        _, _, scales, weights = fit_value_oracles(designs, y_fit, self.config)
        actual = fit_joint_value_with_weights(
            designs,
            y_fit,
            self.config.budgets,
            tuple(weights[budget] for budget in self.config.budgets),
        )
        expected = fit_joint_value(
            designs,
            y_fit,
            MultiBudgetConfig(
                budgets=self.config.budgets,
                budget_ratios=self.config.budget_ratios,
                budget_weights=tuple(1.0 / scales[b] for b in self.config.budgets),
            ),
        )
        self.assertTrue(torch.allclose(actual, expected))

    def test_oracle_scale_floor_is_positive_for_exact_zero_loss(self):
        config = MultiBudgetConfig(
            budgets=(1, 2), budget_ratios=(0.25, 0.5), epsilon=1e-8
        )
        target = torch.zeros(3, 1)
        designs = {
            1: torch.ones(3, 1),
            2: torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]),
        }
        _, losses, scales, weights = fit_value_oracles(designs, target, config)
        self.assertTrue(all(loss == 0.0 for loss in losses.values()))
        self.assertTrue(all(scale > 0.0 for scale in scales.values()))
        self.assertTrue(all(math.isfinite(weight) for weight in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_m9_zero_outer_iters_matches_m7k_initialization(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M7K", "M9"),
            m9_config=M9Config(outer_iters=0),
        )
        self.assertEqual(len(result.m9_optimization_records), 1)
        self.assertEqual(result.m9_stop_reason, "outer_iters_zero")
        maximum = result.caches[("M9", 4)]
        for budget in self.config.budgets:
            m7 = result.caches[("M7K", budget)]
            m9 = result.caches[("M9", budget)]
            self.assertTrue(torch.equal(m9.beta, m7.beta))
            self.assertTrue(torch.equal(m9.values, m7.values))
            self.assertTrue(torch.equal(m9.values, maximum.values[:budget]))
            self.assertEqual(
                m9.beta_source, "joint_optimized_per_budget_beta"
            )
            self.assertEqual(
                m9.value_source,
                "joint_value_joint_optimized_beta_prefix",
            )

    def test_m9_profiled_objective_keeps_best_finite_state(self):
        result = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M9",),
            m9_config=M9Config(outer_iters=1, beta_max_iter=1),
        )
        records = result.m9_optimization_records
        selected = [row for row in records if row["selected_as_best"]]
        self.assertEqual(len(selected), 1)
        self.assertLessEqual(
            selected[0]["total_loss"], records[0]["total_loss"] + 1e-7
        )
        self.assertTrue(result.diagnostics["m9_value_prefix_exact_all"])
        self.assertTrue(
            all(torch.isfinite(beta).all() for beta in result.m9_beta_by_budget.values())
        )
        beta_tensors = list(result.m9_beta_by_budget.values())
        self.assertEqual(
            len({id(beta) for beta in beta_tensors}),
            len(beta_tensors),
        )

    def test_teacher_lse_includes_attention_bias(self):
        bias = torch.linspace(-0.4, 0.3, self.full_k.shape[0]).unsqueeze(0)
        actual = teacher_lse(self.q_fit, self.full_k, bias)
        logits = self.q_fit @ self.full_k.T / math.sqrt(self.full_k.shape[1])
        expected = torch.logsumexp(logits + bias, dim=1)
        self.assertTrue(torch.allclose(actual, expected))

    def test_m9_only_does_not_fit_m7k_value_separately(self):
        with patch(
            "compaction.analysis.multi_budget_kv.fit_joint_value",
            wraps=fit_joint_value,
        ) as value_call:
            result = run_multi_budget_experiment(
                self.problem,
                self.omp,
                self.config,
                ("M9",),
                m9_config=M9Config(outer_iters=0),
            )
        self.assertEqual(value_call.call_count, 1)
        self.assertEqual(set(method for method, _ in result.caches), {"M9"})

    def test_m6k_uses_one_shared_beta_and_one_shared_value(self):
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M6K",)
        )
        maximum = result.caches[("M6K", 4)]
        self.assertIsNotNone(result.shared_beta)
        for budget in self.config.budgets:
            cache = result.caches[("M6K", budget)]
            self.assertTrue(torch.equal(cache.beta, result.shared_beta[:budget]))
            self.assertTrue(torch.equal(cache.values, maximum.values[:budget]))
            self.assertEqual(cache.beta_source, "shared_beta_prefix")

    def test_m3k_values_are_the_per_budget_lsq_solutions(self):
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M3K",)
        )
        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        for budget in self.config.budgets:
            cache = result.caches[("M3K", budget)]
            logits = (
                self.q_fit @ cache.keys.T / math.sqrt(cache.keys.shape[1])
                + cache.beta
            )
            design = torch.softmax(logits, dim=-1, dtype=torch.float32)
            expected = solve_value_lsq(design, y_fit, 0.0)
            self.assertTrue(torch.allclose(cache.values, expected))
            self.assertEqual(cache.value_source, "per_budget_lsq")

    def test_three_budget_joint_value_matches_manual_stacking(self):
        designs = {
            2: torch.tensor([[1.0, 0.0], [0.5, 0.5]]),
            3: torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]]),
            4: torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]]
            ),
        }
        target = torch.tensor([[1.0, -1.0], [0.2, 0.7]])
        actual = fit_joint_value(designs, target, self.config)
        padded = []
        targets = []
        for budget, weight in zip(
            self.config.budgets, self.config.budget_weights
        ):
            padded.append(
                math.sqrt(weight)
                * torch.nn.functional.pad(designs[budget], (0, 4 - budget))
            )
            targets.append(math.sqrt(weight) * target)
        expected = torch.linalg.lstsq(
            torch.cat(padded, dim=0), torch.cat(targets, dim=0)
        ).solution
        self.assertTrue(torch.allclose(actual, expected))

    def test_qtest_changes_metrics_but_not_fitted_caches(self):
        result_a = run_multi_budget_experiment(
            self.problem, self.omp, self.config
        )
        changed_problem = MultiBudgetProblem(
            sample_id="fixed",
            layer_id=2,
            kv_head_id=1,
            full_k=self.full_k,
            full_v=self.full_v,
            q_fit=self.q_fit,
            test_query_groups=(
                TestQueryGroup(
                    question_id="changed",
                    queries=self.problem.test_query_groups[0].queries * -3.0,
                    query_head_indices=(2, 3),
                ),
            ),
        )
        result_b = run_multi_budget_experiment(
            changed_problem, self.omp, self.config
        )
        for key in result_a.caches:
            self.assertTrue(
                torch.equal(result_a.caches[key].beta, result_b.caches[key].beta)
            )
            self.assertTrue(
                torch.equal(result_a.caches[key].values, result_b.caches[key].values)
            )
        self.assertNotEqual(
            result_a.test_records[0]["global_relative_frobenius_squared"],
            result_b.test_records[0]["global_relative_frobenius_squared"],
        )

        normalized_a = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M3K", "M7K-NS")
        )
        normalized_b = run_multi_budget_experiment(
            changed_problem, self.omp, self.config, ("M3K", "M7K-NS")
        )
        self.assertEqual(
            normalized_a.value_oracle_losses, normalized_b.value_oracle_losses
        )
        self.assertEqual(
            normalized_a.normalized_sum_weights,
            normalized_b.normalized_sum_weights,
        )
        for key in normalized_a.caches:
            self.assertTrue(
                torch.equal(
                    normalized_a.caches[key].values,
                    normalized_b.caches[key].values,
                )
            )

    def test_qtest_does_not_change_m9_fit_or_trace(self):
        m9_config = M9Config(outer_iters=1, beta_max_iter=1)
        result_a = run_multi_budget_experiment(
            self.problem,
            self.omp,
            self.config,
            ("M9",),
            m9_config=m9_config,
        )
        changed_problem = MultiBudgetProblem(
            sample_id="fixed",
            layer_id=2,
            kv_head_id=1,
            full_k=self.full_k,
            full_v=self.full_v,
            q_fit=self.q_fit,
            test_query_groups=(
                TestQueryGroup(
                    question_id="changed",
                    queries=self.problem.test_query_groups[0].queries * 2.5,
                    query_head_indices=(2, 3),
                ),
            ),
        )
        result_b = run_multi_budget_experiment(
            changed_problem,
            self.omp,
            self.config,
            ("M9",),
            m9_config=m9_config,
        )
        for budget in self.config.budgets:
            self.assertTrue(
                torch.equal(
                    result_a.caches[("M9", budget)].keys,
                    result_b.caches[("M9", budget)].keys,
                )
            )
            self.assertTrue(
                torch.allclose(
                    result_a.caches[("M9", budget)].beta,
                    result_b.caches[("M9", budget)].beta,
                )
            )
            self.assertTrue(
                torch.allclose(
                    result_a.caches[("M9", budget)].values,
                    result_b.caches[("M9", budget)].values,
                )
            )
        self.assertEqual(
            result_a.m9_optimization_records,
            result_b.m9_optimization_records,
        )

    def test_two_budget_matches_existing_m3_m6_m7_at_ridge_zero(self):
        dual_config = DualBudgetConfig(
            low_budget=2,
            high_budget=4,
            ridge=0.0,
            lambda_low=1.0,
            lambda_high=1.0,
            joint_nnls_iters=0,
        )
        multi_config = MultiBudgetConfig(
            budgets=(2, 4),
            budget_ratios=(0.25, 0.5),
            budget_weights=(1.0, 1.0),
        )
        dual = run_dual_budget_experiment(
            self.problem, self.omp, dual_config, ("M3", "M6", "M7")
        )
        multi = run_multi_budget_experiment(
            self.problem, self.omp, multi_config, ("M3K", "M6K", "M7K")
        )
        mapping = {
            ("M3K", 2): ("M3", "low"),
            ("M3K", 4): ("M3", "high"),
            ("M6K", 2): ("M6", "low"),
            ("M6K", 4): ("M6", "high"),
            ("M7K", 2): ("M7", "low"),
            ("M7K", 4): ("M7", "high"),
        }
        for multi_key, dual_key in mapping.items():
            self.assertTrue(
                torch.allclose(
                    multi.caches[multi_key].beta,
                    dual.caches[dual_key].beta,
                    rtol=1e-5,
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    multi.caches[multi_key].values,
                    dual.caches[dual_key].values,
                    rtol=1e-5,
                    atol=1e-6,
                )
            )


class MultiBudgetRunnerTest(unittest.TestCase):
    def test_cli_defaults_match_formal_five_budget_run(self):
        args = build_parser().parse_args(["--output-dir", "logs/test"])
        self.assertEqual(args.methods, DEFAULT_METHOD_IDS)
        self.assertNotIn("M9", args.methods)
        self.assertEqual(
            args.budget_ratios, (0.05, 0.0625, 0.075, 0.0875, 0.10)
        )
        self.assertEqual(args.ridge, 0.0)
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(
            args.model_name,
            "/share/home/22551317/Models/Qwen3-4B",
        )
        self.assertEqual(args.model_name, DEFAULT_MODEL_NAME)
        self.assertFalse(args.pairwise_value_tax_audit)
        self.assertFalse(args.pairwise_normalized_value_tax_audit)
        self.assertFalse(hasattr(args, "pairwise_value_tax_rank_rtol"))
        _validate_args(args)

        explicit = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K,M7K-NS,M7K-MM",
                "--output-dir",
                "logs/test",
            ]
        )
        self.assertEqual(
            explicit.methods, ("M3K", "M7K", "M7K-NS", "M7K-MM")
        )
        self.assertEqual(explicit.m9_outer_iters, 5)
        self.assertEqual(explicit.m9_beta_max_iter, 5)
        self.assertEqual(explicit.value_minimax_max_iters, 100)
        self.assertEqual(explicit.value_minimax_relative_gap_tol, 1e-5)
        _validate_args(explicit)

    def test_cli_validates_weight_count_and_ridge(self):
        args = build_parser().parse_args(
            [
                "--budget-ratios",
                "0.05,0.075,0.10",
                "--budget-weights",
                "1,1",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "one value per budget"):
            _validate_args(args)
        args = build_parser().parse_args(
            ["--ridge", "0.001", "--output-dir", "logs/test"]
        )
        with self.assertRaisesRegex(ValueError, "requires --ridge 0"):
            _validate_args(args)

    def test_cli_value_factor_audit_requires_m3k_and_m7k(self):
        args = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K",
                "--value-factor-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        _validate_args(args)
        self.assertTrue(args.value_factor_audit)
        missing = build_parser().parse_args(
            [
                "--methods",
                "M3K",
                "--value-factor-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires --methods M3K,M7K"):
            _validate_args(missing)
        unequal = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K",
                "--budget-weights",
                "1,1,1,1,2",
                "--value-factor-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires equal budget weights"):
            _validate_args(unequal)

    def test_cli_pairwise_value_tax_audit_validates_contract(self):
        args = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K",
                "--pairwise-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        _validate_args(args)
        self.assertTrue(args.pairwise_value_tax_audit)
        missing = build_parser().parse_args(
            [
                "--methods",
                "M3K",
                "--pairwise-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires --methods M3K,M7K"):
            _validate_args(missing)
        unequal = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K",
                "--budget-weights",
                "1,1,1,1,2",
                "--pairwise-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires equal budget weights"):
            _validate_args(unequal)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            build_parser().parse_args(
                [
                    "--pairwise-value-tax-rank-rtol",
                    "0",
                    "--output-dir",
                    "logs/test",
                ]
            )

    def test_cli_pairwise_normalized_value_tax_audit_validates_contract(self):
        args = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K-NS",
                "--pairwise-normalized-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        _validate_args(args)
        self.assertTrue(args.pairwise_normalized_value_tax_audit)
        missing = build_parser().parse_args(
            [
                "--methods",
                "M3K",
                "--pairwise-normalized-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(
            ValueError, "requires --methods M3K,M7K-NS"
        ):
            _validate_args(missing)
        unequal = build_parser().parse_args(
            [
                "--methods",
                "M3K,M7K-NS",
                "--budget-weights",
                "1,1,1,1,2",
                "--pairwise-normalized-value-tax-audit",
                "--output-dir",
                "logs/test",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires equal budget weights"):
            _validate_args(unequal)

    def test_representative1_selects_one_global_layer(self):
        self.assertEqual(_select_layers("representative1", [0, 3, 5, 8]), [5])

    def test_gap_rows_are_budget_paired_and_skip_missing_methods(self):
        rows = []
        for budget_index, ratio, tokens in ((0, 0.05, 20), (1, 0.10, 40)):
            for method, value in (
                ("M3K", 0.10 + budget_index),
                ("M6K", 0.16 + budget_index),
                ("M7K", 0.12 + budget_index),
            ):
                rows.append(
                    {
                        "sample_id": "a",
                        "fit_seed": 0,
                        "method_id": method,
                        "budget_index": budget_index,
                        "budget_ratio": ratio,
                        "budget_tokens": tokens,
                        "global_relative_frobenius_squared": value,
                    }
                )
        gap_rows, summary, worst_rows, worst_summary = _build_gap_rows(rows)
        self.assertEqual(len(gap_rows), 6)
        indexed = {
            (row["gap"], row["budget_index"]): row["value"] for row in gap_rows
        }
        self.assertAlmostEqual(
            indexed[("shared_value_cost_per_budget_beta", 0)], 0.02
        )
        self.assertAlmostEqual(
            indexed[("shared_beta_value_total_cost", 0)], 0.06
        )
        self.assertAlmostEqual(
            indexed[("budget_conditioned_beta_gain", 0)], 0.04
        )
        self.assertEqual(len(summary), 6)
        self.assertEqual(len(worst_rows), 3)
        self.assertEqual(len(worst_summary), 3)

        missing = [row for row in rows if row["method_id"] != "M6K"]
        gap_rows, _, _, _ = _build_gap_rows(missing)
        self.assertEqual(
            {row["gap"] for row in gap_rows},
            {"shared_value_cost_per_budget_beta"},
        )

        with_m9 = rows + [
            {
                "sample_id": "a",
                "fit_seed": 0,
                "method_id": "M9",
                "budget_index": budget_index,
                "budget_ratio": ratio,
                "budget_tokens": tokens,
                "global_relative_frobenius_squared": 0.11 + budget_index,
            }
            for budget_index, ratio, tokens in (
                (0, 0.05, 20),
                (1, 0.10, 40),
            )
        ]
        gap_rows, summary, worst_rows, worst_summary = _build_gap_rows(with_m9)
        indexed = {
            (row["gap"], row["budget_index"]): row["value"] for row in gap_rows
        }
        self.assertEqual(len(gap_rows), 10)
        self.assertAlmostEqual(indexed[("m9_residual_hierarchy_cost", 0)], 0.01)
        self.assertAlmostEqual(indexed[("joint_beta_value_gain", 0)], 0.01)
        self.assertEqual(len(summary), 10)
        self.assertEqual(len(worst_rows), 5)
        self.assertEqual(len(worst_summary), 5)

    def test_value_regret_summary_excludes_uncertified_minimax(self):
        rows = []
        for method, certified, offset in (
            ("M3K", None, 0.0),
            ("M7K", None, 0.2),
            ("M7K-MM", True, 0.1),
            ("M7K-MM", False, 9.0),
        ):
            sample_id = "bad" if certified is False else "good"
            for budget_index, ratio in ((0, 0.05), (1, 0.10)):
                rows.append(
                    {
                        "sample_id": sample_id,
                        "fit_seed": 0,
                        "layer_id": 1,
                        "kv_head_id": 2,
                        "method_id": method,
                        "budget_index": budget_index,
                        "budget_ratio": ratio,
                        "budget_tokens": 10 + budget_index,
                        "fit_excess_frobenius_squared": offset + budget_index,
                        "normalized_excess_regret": offset + budget_index,
                        "minimax_certified": certified,
                    }
                )
        summary, worst_records, worst_summary = _build_value_regret_summaries(rows)
        self.assertFalse(
            any(
                row["method_id"] == "M7K-MM"
                and row["normalized_regret_mean"] >= 9.0
                for row in summary
            )
        )
        self.assertEqual(
            len([row for row in worst_records if row["method_id"] == "M7K-MM"]),
            1,
        )
        self.assertIn("M7K-MM", {row["method_id"] for row in worst_summary})

    def test_gap_rows_include_normalized_m7_variants(self):
        rows = []
        for method, value in (
            ("M3K", 0.10),
            ("M7K", 0.20),
            ("M7K-NS", 0.16),
            ("M7K-MM", 0.14),
        ):
            rows.append(
                {
                    "sample_id": "a",
                    "fit_seed": 0,
                    "method_id": method,
                    "budget_index": 0,
                    "budget_ratio": 0.05,
                    "budget_tokens": 20,
                    "global_relative_frobenius_squared": value,
                }
            )
        gap_rows, _, _, _ = _build_gap_rows(rows)
        indexed = {row["gap"]: row["value"] for row in gap_rows}
        self.assertAlmostEqual(indexed["normalized_sum_shared_value_cost"], 0.06)
        self.assertAlmostEqual(indexed["minimax_shared_value_cost"], 0.04)
        self.assertAlmostEqual(indexed["normalized_sum_gain_vs_equal"], 0.04)
        self.assertAlmostEqual(indexed["minimax_gain_vs_equal"], 0.06)

    def test_runner_refuses_tensor_serialization_and_has_no_tensor_writer(self):
        with self.assertRaisesRegex(TypeError, "non-scalar Tensor"):
            _json_safe(torch.ones(2))
        self.assertEqual(_json_safe(torch.tensor(3.0)), 3.0)
        self.assertEqual(
            _scalar_stats(
                {
                    "final_n_queries_per_kv_head": 12,
                    "subsample_indices_kv": [1, 2, 3],
                    "query_tensor": torch.ones(2, 2),
                }
            ),
            {"final_n_queries_per_kv_head": 12},
        )
        source = inspect.getsource(multi_budget_runner)
        self.assertNotIn("torch.save", source)
        self.assertNotIn("def _artifact_payload", source)
        self.assertNotIn("artifact_dir =", source)

    def test_scalar_output_dir_rejects_legacy_tensor_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _validate_scalar_output_dir(output_dir)
            legacy = output_dir / "old.pt"
            legacy.touch()
            with self.assertRaisesRegex(ValueError, "legacy tensor"):
                _validate_scalar_output_dir(output_dir)


if __name__ == "__main__":
    unittest.main()
