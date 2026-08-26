import unittest

import torch

from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from compaction.analysis.refit_stability import (
    RefitStabilityConfig,
    _routing_metrics,
    _value_pair_metrics,
    run_refit_stability_audit,
)
from scripts import run_refit_stability_audit as runner


class FakeOMP:
    nnls_iters = 0
    drop_key_beta_cutoff = None
    nnls_lower_bound = None
    nnls_upper_bound = None

    def __init__(self, beta_by_budget, *, non_prefix=False):
        self.beta_by_budget = beta_by_budget
        self.non_prefix = non_prefix

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        output = {}
        for budget in budgets:
            indices = list(range(budget))
            if self.non_prefix and budget == budgets[-1]:
                indices[:2] = [1, 0]
            output[budget] = {
                "indices": indices,
                "keys": keys[indices].clone(),
                "beta": torch.tensor(
                    self.beta_by_budget[budget], dtype=torch.float32, device=keys.device
                ),
            }
        return output


def make_problem(with_qtest=True):
    full_k = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    )
    full_v = torch.tensor(
        [[1.0, 0.2], [0.1, 1.2], [-0.3, 0.5], [0.4, -0.2]]
    )
    q_fit = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.8, 0.2]]
    )
    groups = ()
    if with_qtest:
        groups = (
            TestQueryGroup(
                question_id="question-0",
                queries=torch.tensor([[[0.6, 0.4], [-0.5, 0.2]]]),
                query_head_indices=(0,),
            ),
        )
    return DualBudgetProblem(
        sample_id="article-0",
        layer_id=1,
        kv_head_id=0,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=groups,
    )


class RefitStabilityMetricTest(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        self.assertEqual(RefitStabilityConfig().budgets, tuple(range(2, 33)))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            RefitStabilityConfig(budgets=(2, 2, 3))
        with self.assertRaisesRegex(ValueError, "start at two"):
            RefitStabilityConfig(budgets=(1, 2))

    def test_common_beta_shift_has_zero_conditional_drift(self):
        result = run_refit_stability_audit(
            make_problem(),
            FakeOMP({2: (0.0, 0.0), 3: (1.0, 1.0, 0.0), 4: (1.0, 1.0, 0.0, 0.0)}),
            RefitStabilityConfig(budgets=(2, 3, 4)),
        )
        row = next(
            item
            for item in result.routing_records
            if item["from_budget"] == 2 and item["to_budget"] == 3
        )
        self.assertAlmostEqual(row["d_beta_centered_rms"], 0.0, places=6)
        self.assertAlmostEqual(row["d_a_relative_frobenius"], 0.0, places=6)
        self.assertGreater(row["d_a_raw_old_relative_frobenius"], 0.0)
        self.assertLess(row["conditional_routing_equivalence_relative_error"], 1e-6)
        self.assertTrue(result.diagnostics["heldout_teacher_targets_materialized_after_fit"])
        self.assertEqual(len(result.budget_records), 3)
        self.assertEqual(len(result.routing_records), 3)
        self.assertEqual(len(result.value_records), 3)
        self.assertTrue(all(row["qtest_used_for_fitting"] is False for row in result.value_records))

    def test_relative_beta_reordering_changes_routing(self):
        result = run_refit_stability_audit(
            make_problem(with_qtest=False),
            FakeOMP({2: (0.0, 0.0), 3: (1.0, -1.0, 0.0), 4: (1.0, -1.0, 0.0, 0.0)}),
            RefitStabilityConfig(budgets=(2, 3, 4)),
        )
        row = next(
            item
            for item in result.routing_records
            if item["from_budget"] == 2 and item["to_budget"] == 3
        )
        self.assertGreater(row["d_beta_centered_rms"], 0.1)
        self.assertGreater(row["d_a_relative_frobenius"], 0.1)
        self.assertIsNone(row["d_a_test_relative_frobenius"])
        value_row = next(
            item
            for item in result.value_records
            if item["from_budget"] == 2 and item["to_budget"] == 3
        )
        self.assertIsNone(value_row["c_v_test_signed_relative_target"])

    def test_local_drift_can_be_small_while_anchor_drift_accumulates(self):
        result = run_refit_stability_audit(
            make_problem(with_qtest=False),
            FakeOMP(
                {
                    2: (0.0, 0.0),
                    3: (0.08, -0.08, 0.0),
                    4: (0.70, -0.70, 0.0, 0.0),
                }
            ),
            RefitStabilityConfig(budgets=(2, 3, 4)),
        )
        local = next(
            row for row in result.routing_records
            if row["from_budget"] == 2 and row["to_budget"] == 3
        )
        anchor = next(
            row for row in result.routing_records
            if row["from_budget"] == 2 and row["to_budget"] == 4
        )
        self.assertLess(local["d_a_relative_frobenius"], anchor["d_a_relative_frobenius"])
        self.assertGreater(anchor["old_routing_sigma_min_positive"], 0.0)

    def test_value_decomposition_is_exact_and_can_expose_competition(self):
        low = torch.eye(2, dtype=torch.float64)
        target = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        incompatible = torch.zeros((2, 1), dtype=torch.float64)
        compatible = target.clone()
        metrics, _ = _value_pair_metrics(
            low_design=low,
            conditional_design=low,
            high_old_value=incompatible,
            low_value=target,
            target=target,
            epsilon=1e-12,
            rank_rtol=1e-12,
        )
        self.assertAlmostEqual(_routing_metrics(low, low, 1e-12)["d_a_relative_frobenius"], 0.0)
        self.assertGreater(metrics["c_v_fit_relative_target"], 0.9)
        self.assertLess(metrics["decomposition_closure_relative"], 1e-12)
        compatible_metrics, _ = _value_pair_metrics(
            low_design=low,
            conditional_design=low,
            high_old_value=compatible,
            low_value=target,
            target=target,
            epsilon=1e-12,
            rank_rtol=1e-12,
        )
        self.assertAlmostEqual(compatible_metrics["c_v_fit_relative_target"], 0.0, places=12)

    def test_rank_deficiency_and_nonfinite_beta_are_explicit(self):
        rank_deficient = torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
        target = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        _, oracle = _value_pair_metrics(
            low_design=rank_deficient,
            conditional_design=rank_deficient,
            high_old_value=torch.zeros((2, 1), dtype=torch.float64),
            low_value=torch.zeros((2, 1), dtype=torch.float64),
            target=target,
            epsilon=1e-12,
            rank_rtol=1e-12,
        )
        self.assertLess(oracle.numerical_rank, rank_deficient.shape[1])
        with self.assertRaisesRegex(FloatingPointError, "invalid beta checkpoint"):
            run_refit_stability_audit(
                make_problem(with_qtest=False),
                FakeOMP({2: (0.0, 0.0), 3: (float("nan"), 0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}),
                RefitStabilityConfig(budgets=(2, 3, 4)),
            )

    def test_non_prefix_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not an exact maximum prefix"):
            run_refit_stability_audit(
                make_problem(with_qtest=False),
                FakeOMP({2: (0.0, 0.0), 3: (0.0, 0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}, non_prefix=True),
                RefitStabilityConfig(budgets=(2, 3, 4)),
            )


class RefitStabilityRunnerTest(unittest.TestCase):
    def test_cli_defaults_and_solver_lock(self):
        parser = runner.build_parser()
        args = parser.parse_args(["--output-dir", "out"])
        self.assertEqual(args.budgets, tuple(range(2, 33)))
        self.assertEqual(args.nnls_iters, 0)
        args.nnls_iters = 5
        with self.assertRaisesRegex(ValueError, "locks --nnls-iters=0"):
            runner._validate_args(args)


if __name__ == "__main__":
    unittest.main()
