import math
import unittest
from unittest.mock import patch

import torch

from compaction.analysis import am_value_conditioning as conditioning
from compaction.analysis.am_value_conditioning import (
    AMValueConditioningConfig,
    _HeldoutPair,
    _factor_stored_fp32_design,
    _metric_values,
    _noise_target,
    _solve_fp32_gels_no_fallback,
    run_am_value_conditioning_audit,
    select_conditioning_strata,
)
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from scripts import run_am_value_conditioning_audit as runner


class FakeOMP:
    nnls_iters = 0
    drop_key_beta_cutoff = None

    def __init__(self, beta_by_budget):
        self.beta_by_budget = beta_by_budget

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        return {
            budget: {
                "indices": list(range(budget)),
                "keys": keys[:budget].clone(),
                "beta": torch.tensor(
                    self.beta_by_budget[budget], dtype=torch.float32, device=keys.device
                ),
            }
            for budget in budgets
        }


def make_problem(*, zero_values=False):
    full_k = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=torch.float32
    )
    full_v = torch.zeros((4, 2), dtype=torch.float32) if zero_values else torch.tensor(
        [[1.0, 0.2], [0.1, 1.2], [-0.3, 0.5], [0.4, -0.2]], dtype=torch.float32
    )
    q_fit = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.8, 0.2]],
        dtype=torch.float32,
    )
    group = TestQueryGroup(
        question_id="q0",
        queries=torch.tensor([[[0.6, 0.4], [-0.5, 0.2]]], dtype=torch.float32),
        query_head_indices=(0,),
    )
    return DualBudgetProblem(
        sample_id="article-0",
        layer_id=1,
        kv_head_id=0,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=(group,),
    )


class ConditioningSelectionTest(unittest.TestCase):
    def test_selects_distinct_low_and_high_condition_articles(self):
        rows = [
            {
                "dataset_index": index,
                "sample_id": f"a{index}",
                "fit_seed": 0,
                "budget": 32,
                "layer_id": 23,
                "kv_head_id": 0,
                "routing_design_condition_number": condition,
            }
            for index, condition in enumerate((10.0, 5.0, 20.0))
        ]
        manifest = select_conditioning_strata(
            rows, budgets=(32,), layer_ids=(23,), kv_head_ids=(0, 1)
        )
        selected = [row for row in manifest if row["selection_status"] == "selected"]
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0]["selection_role"], "low_condition")
        self.assertEqual(selected[0]["dataset_index"], 1)
        self.assertEqual(selected[1]["selection_role"], "high_condition")
        self.assertEqual(selected[1]["dataset_index"], 2)
        unavailable = [row for row in manifest if row["selection_status"] != "selected"]
        self.assertEqual(len(unavailable), 1)
        self.assertEqual(
            unavailable[0]["selection_status"], "unavailable_insufficient_valid_articles"
        )


class ConditioningMetricTest(unittest.TestCase):
    def test_default_config_preserves_full_256_source_checkpoint_schedule(self):
        config = AMValueConditioningConfig()
        self.assertEqual(config.trajectory_checkpoint_budgets[0], 2)
        self.assertEqual(config.trajectory_checkpoint_budgets[-1], 256)
        self.assertEqual(len(config.trajectory_checkpoint_budgets), 87)

    def test_orthogonal_design_has_no_artificial_gain_amplification(self):
        design = torch.eye(2, dtype=torch.float32)
        factor = _factor_stored_fp32_design(design)
        y_fit = torch.tensor([[3.0], [4.0]], dtype=torch.float32)
        baseline = factor.solve(y_fit)
        target = y_fit.double() + 1e-4 * y_fit.double()
        metrics = _metric_values(
            baseline_value=baseline,
            perturbed_value=factor.solve(target),
            design_fit=design,
            y_fit=y_fit,
            heldout_pairs=(),
            eta_realized=1e-4,
            qtest_status="resolved",
        )
        self.assertAlmostEqual(metrics["g_v"], 1.0, places=8)
        self.assertAlmostEqual(metrics["g_fit"], 1.0, places=8)

    def test_weak_value_direction_can_be_benign_on_heldout_design(self):
        design = torch.diag(torch.tensor([1.0, 1e-6], dtype=torch.float32))
        factor = _factor_stored_fp32_design(design)
        y_fit = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        baseline = factor.solve(y_fit)
        perturbation = torch.tensor([[0.0], [1e-4]], dtype=torch.float64)
        heldout = _HeldoutPair(
            question_id="does-not-see-weak-direction",
            design=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            target=torch.tensor([[1.0]], dtype=torch.float32),
        )
        metrics = _metric_values(
            baseline_value=baseline,
            perturbed_value=factor.solve(y_fit.double() + perturbation),
            design_fit=design,
            y_fit=y_fit,
            heldout_pairs=(heldout,),
            eta_realized=1e-4,
            qtest_status="resolved",
        )
        self.assertGreater(metrics["g_v"], 1e5)
        self.assertAlmostEqual(metrics["g_test"], 0.0, places=10)

    def test_heldout_design_exposing_weak_direction_leaks_output_instability(self):
        design = torch.diag(torch.tensor([1.0, 1e-6], dtype=torch.float32))
        factor = _factor_stored_fp32_design(design)
        y_fit = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        baseline = factor.solve(y_fit)
        perturbation = torch.tensor([[0.0], [1e-4]], dtype=torch.float64)
        heldout = _HeldoutPair(
            question_id="sees-weak-direction",
            design=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
            target=torch.tensor([[1.0]], dtype=torch.float32),
        )
        metrics = _metric_values(
            baseline_value=baseline,
            perturbed_value=factor.solve(y_fit.double() + perturbation),
            design_fit=design,
            y_fit=y_fit,
            heldout_pairs=(heldout,),
            eta_realized=1e-4,
            qtest_status="resolved",
        )
        self.assertGreater(metrics["g_v"], 1e5)
        self.assertGreater(metrics["g_test"], 1e5)

    def test_machine_precision_rank_uses_stored_fp32_double_cast(self):
        design = torch.diag(torch.tensor([1.0, 1e-8], dtype=torch.float32))
        factor = _factor_stored_fp32_design(design)
        expected = torch.finfo(torch.float64).eps * max(design.shape) * 1.0
        self.assertEqual(factor.numerical_rank, 2)
        self.assertAlmostEqual(factor.numerical_rank_cutoff, expected, places=24)
        with self.assertRaisesRegex(Exception, "stored production FP32"):
            _factor_stored_fp32_design(design.double())

    def test_noise_realized_norm_matches_registered_eta_in_fp64(self):
        y_fit = torch.ones((3, 2), dtype=torch.float32)
        target = _noise_target(y_fit, eta=1e-4, noise_seed=2)
        realized = (target - y_fit.double()).norm() / y_fit.double().norm()
        self.assertAlmostEqual(float(realized.item()), 1e-4, places=12)


class ConditioningAuditTest(unittest.TestCase):
    def test_audit_freezes_support_beta_routing_and_never_uses_qtest_for_solver(self):
        result = run_am_value_conditioning_audit(
            make_problem(),
            FakeOMP({2: (0.0, 0.0), 3: (0.1, -0.1, 0.0), 4: (0.1, -0.1, 0.0, 0.0)}),
            AMValueConditioningConfig(
                budgets=(2, 3),
                trajectory_maximum_budget=4,
                noise_levels=(1e-4,),
                noise_seeds=(0,),
            ),
        )
        self.assertEqual(result.ordered_indices, (0, 1, 2, 3))
        self.assertTrue(result.diagnostics["support_prefix_exact"])
        self.assertTrue(result.diagnostics["frozen_tensors_unchanged"])
        self.assertTrue(result.diagnostics["qtest_used_for_fitting"] is False)
        self.assertEqual(len(result.conditioning_records), 4)
        self.assertEqual(len(result.target_perturbation_records), 4)
        self.assertTrue(
            all(row["qtest_used_for_fitting"] is False for row in result.target_perturbation_records)
        )
        self.assertTrue(
            all(row["frozen_tensors_unchanged"] for row in result.target_perturbation_records)
        )
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in result.conditioning_records + result.target_perturbation_records
                for value in row.values()
            )
        )

    def test_zero_baseline_keeps_undefined_status_rows(self):
        result = run_am_value_conditioning_audit(
            make_problem(zero_values=True),
            FakeOMP({2: (0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}),
            AMValueConditioningConfig(
                budgets=(2,),
                trajectory_maximum_budget=4,
                noise_levels=(1e-4,),
                noise_seeds=(0,),
            ),
        )
        rows = [
            row
            for row in result.target_perturbation_records
            if row["solver"] == "fp64_numerical_rank_svd"
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metric_status"], "undefined_eta_realized_zero_or_nonfinite")

    def test_gels_failure_is_status_only_without_a_recovery_solver(self):
        design = torch.eye(2, dtype=torch.float32)
        target = torch.ones((2, 1), dtype=torch.float32)
        with patch.object(torch.linalg, "lstsq", side_effect=RuntimeError("synthetic gels failure")):
            with self.assertRaises(RuntimeError):
                _solve_fp32_gels_no_fallback(design, target)
        self.assertNotIn("pinv", conditioning._solve_fp32_gels_no_fallback.__code__.co_names)
        self.assertNotIn("cholesky", conditioning._solve_fp32_gels_no_fallback.__code__.co_names)

    def test_solver_failure_keeps_fp64_rows_and_fp32_status_rows(self):
        with patch.object(
            conditioning,
            "_solve_fp32_gels_no_fallback",
            side_effect=RuntimeError("synthetic gels failure"),
        ):
            result = run_am_value_conditioning_audit(
                make_problem(),
                FakeOMP({2: (0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}),
                AMValueConditioningConfig(
                    budgets=(2,),
                    trajectory_maximum_budget=4,
                    noise_levels=(1e-4,),
                    noise_seeds=(0,),
                ),
            )
        fp64 = [
            row
            for row in result.target_perturbation_records
            if row["solver"] == "fp64_numerical_rank_svd"
        ]
        fp32 = [
            row
            for row in result.target_perturbation_records
            if row["solver"] == "fp32_gels_no_fallback"
        ]
        self.assertEqual(fp64[0]["solver_status"], "resolved")
        self.assertEqual(fp32[0]["solver_status"], "solver_failed")
        self.assertTrue(any(row.get("solver") == "fp32_gels_no_fallback" for row in result.failures))


class ConditioningRunnerTest(unittest.TestCase):
    def test_cli_locks_current_fitter_and_matches_default_grid(self):
        parser = runner.build_parser()
        args = parser.parse_args(["--output-dir", "out", "--source-run-dir", "source"])
        self.assertEqual(args.budgets, conditioning.DEFAULT_AM_VALUE_CONDITIONING_BUDGETS)
        self.assertEqual(args.nnls_iters, 0)
        args.nnls_iters = 1
        with self.assertRaisesRegex(ValueError, "locks --nnls-iters=0"):
            runner._validate_args(args)


if __name__ == "__main__":
    unittest.main()
