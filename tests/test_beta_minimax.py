import unittest
from unittest.mock import patch

import numpy as np
import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.beta_minimax import (
    DEFAULT_WEIGHT_MULTIPLIERS,
    BetaMinimaxConfig,
    BetaMinimaxProblem,
    compute_budgets,
    coordinate_weight_vectors,
    display_beta,
    inactive_mask,
    regret_scales,
    run_beta_minimax_audit,
    solve_minimax_joint,
    solve_nonnegative_lsq,
    solve_weighted_joint,
)
from scripts.run_beta_minimax import build_parser


class BetaMinimaxUtilityTest(unittest.TestCase):
    def test_budget_ratios_round_strictly(self):
        self.assertEqual(compute_budgets(100, (0.05, 0.10, 0.20)), (5, 10, 20))
        with self.assertRaisesRegex(ValueError, "strictly increasing token budgets"):
            compute_budgets(8, (0.05, 0.10))
        with self.assertRaisesRegex(ValueError, "at least two"):
            compute_budgets(100, (0.1,))

    def test_two_budget_coordinate_sweep_is_exactly_nine_ratios(self):
        vectors = coordinate_weight_vectors((5, 10), DEFAULT_WEIGHT_MULTIPLIERS)
        self.assertEqual(len(vectors), 9)
        ratios = sorted(round(vector[1] / vector[0], 12) for vector in vectors)
        expected = sorted(round(value, 12) for value in DEFAULT_WEIGHT_MULTIPLIERS)
        self.assertEqual(ratios, expected)
        for vector in vectors:
            self.assertAlmostEqual(sum(vector) / len(vector), 1.0)

    def test_multi_budget_coordinate_sweep_grows_linearly(self):
        vectors = coordinate_weight_vectors((2, 4, 6), DEFAULT_WEIGHT_MULTIPLIERS)
        self.assertEqual(len(vectors), 1 + 3 * 8)

    def test_zero_oracle_uses_epsilon_target_scale(self):
        scales = regret_scales({2: 0.0, 4: 3.0}, 25.0, 1e-12)
        self.assertEqual(scales[2], 25e-12)
        self.assertEqual(scales[4], 3.0)

    def test_zero_weights_are_inactive_without_changing_display_input(self):
        weights = np.asarray([0.0, 1e-10, 2.0], dtype=np.float64)
        original = weights.copy()
        mask = inactive_mask(weights, 1e-8)
        beta = display_beta(weights)
        self.assertEqual(mask.tolist(), [True, True, False])
        self.assertTrue(np.isfinite(beta).all())
        np.testing.assert_array_equal(weights, original)

    def test_parser_exposes_beta_only_interface_and_all_articles(self):
        args = build_parser().parse_args(
            [
                "--budget-ratios",
                "0.05,0.10,0.15",
                "--n-articles",
                "-1",
                "--output-dir",
                "logs/test",
            ]
        )
        self.assertEqual(args.budget_ratios, (0.05, 0.10, 0.15))
        self.assertEqual(args.n_articles, -1)
        self.assertFalse(args.run_weighted_sweep)
        self.assertFalse(args.compute_support_gap)
        self.assertFalse(hasattr(args, "methods"))
        self.assertFalse(hasattr(args, "ridge"))

    def test_parser_accepts_full_audit_opt_ins(self):
        args = build_parser().parse_args(
            [
                "--run-weighted-sweep",
                "--compute-support-gap",
                "--output-dir",
                "logs/test",
            ]
        )
        self.assertTrue(args.run_weighted_sweep)
        self.assertTrue(args.compute_support_gap)


class BetaMinimaxSolverTest(unittest.TestCase):
    def setUp(self):
        self.config = BetaMinimaxConfig(
            weight_multipliers=(1.0,),
            solver_tolerance=1e-8,
            feasibility_tolerance=1e-7,
            solver_max_iters=500,
        )
        self.design = np.asarray(
            [
                [1.0, 0.2, 0.0],
                [0.1, 1.0, 0.3],
                [1.0, 0.8, 0.4],
                [0.4, 0.2, 1.0],
                [0.8, 0.5, 0.6],
                [0.3, 1.2, 0.7],
            ],
            dtype=np.float64,
        )
        self.target = np.asarray([1.2, 1.0, 1.8, 0.9, 1.5, 1.4], dtype=np.float64)
        self.budgets = (1, 2, 3)

    def test_independent_weighted_and_minimax_share_true_nonnegative_solver(self):
        oracles = {
            budget: solve_nonnegative_lsq(
                self.design[:, :budget], self.target, self.config
            )
            for budget in self.budgets
        }
        for solution in oracles.values():
            self.assertIsInstance(solution.loss, float)
            self.assertGreaterEqual(float(solution.weights.min()), 0.0)
            self.assertEqual(solution.diagnostics["solver_status"], "optimal")

        target_norm_squared = float(np.dot(self.target, self.target))
        oracle_losses = {budget: solution.loss for budget, solution in oracles.items()}
        scales = regret_scales(
            oracle_losses, target_norm_squared, self.config.regret_epsilon
        )
        weighted = solve_weighted_joint(
            self.design,
            self.target,
            self.budgets,
            (1.0, 1.0, 1.0),
            self.config,
        )
        minimax = solve_minimax_joint(
            self.design,
            self.target,
            self.budgets,
            oracle_losses,
            scales,
            self.config,
        )

        def max_regret(weights):
            values = []
            for budget in self.budgets:
                residual = self.design[:, :budget] @ weights[:budget] - self.target
                loss = float(np.dot(residual, residual))
                values.append(
                    max(0.0, (loss - oracle_losses[budget]) / scales[budget])
                )
            return max(values)

        high_anchor = oracles[self.budgets[-1]].weights
        self.assertAlmostEqual(
            minimax.t_recomputed,
            max_regret(minimax.weights),
            delta=2e-6,
        )
        self.assertLessEqual(
            minimax.t_recomputed,
            max_regret(weighted.weights) + 2e-6,
        )
        self.assertLessEqual(
            minimax.t_recomputed,
            max_regret(high_anchor) + 2e-6,
        )


class BetaMinimaxEndToEndTest(unittest.TestCase):
    def setUp(self):
        q = torch.arange(36 * 3, dtype=torch.float32).reshape(36, 3)
        self.q_fit = torch.sin(q * 0.173) + torch.cos(q * 0.071)
        self.full_k = torch.tensor(
            [
                [1.0, 0.0, 0.4],
                [0.0, 1.0, -0.3],
                [-1.0, 0.2, 0.1],
                [0.3, -0.7, 1.0],
                [0.8, 0.4, -0.2],
                [-0.4, 0.9, 0.6],
            ],
            dtype=torch.float32,
        )
        self.problem = BetaMinimaxProblem(
            sample_id="fixed",
            layer_id=2,
            kv_head_id=1,
            full_k=self.full_k,
            q_fit=self.q_fit,
        )
        self.omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )

    def test_default_light_audit_runs_one_omp_and_skips_optional_work(self):
        config = BetaMinimaxConfig(weight_multipliers=(1.0,))
        with patch.object(
            self.omp,
            "compute_prefix_checkpoints",
            wraps=self.omp.compute_prefix_checkpoints,
        ) as checkpoint_mock:
            result = run_beta_minimax_audit(
                self.problem, self.omp, (2, 4), config
            )
        self.assertEqual(checkpoint_mock.call_count, 1)
        methods = {row["method_id"] for row in result.regret_records}
        self.assertEqual(
            methods,
            {"independent_oracle", "high_anchor", "minimax_joint"},
        )
        self.assertEqual(result.support_gap_records, [])
        self.assertEqual(result.artifacts["standalone_supports"], {})
        self.assertEqual(result.diagnostics["weight_sweep_point_count"], 0)
        self.assertEqual(result.diagnostics["omp_trajectory_count"], 1)
        self.assertFalse(result.diagnostics["run_weighted_sweep"])
        self.assertFalse(result.diagnostics["compute_support_gap"])
        self.assertEqual(len(result.pareto_records), 2)
        self.assertEqual(len(result.transition_records), 3)

    def test_full_audit_reports_prefix_regret_transitions_support_and_pareto(self):
        config = BetaMinimaxConfig(
            run_weighted_sweep=True,
            compute_support_gap=True,
            weight_multipliers=(1.0,),
            feasibility_tolerance=1e-7,
        )
        result = run_beta_minimax_audit(
            self.problem, self.omp, (2, 4), config
        )
        self.assertEqual(result.budgets, (2, 4))
        self.assertEqual(len(result.ordered_indices), 4)
        methods = {row["method_id"] for row in result.regret_records}
        self.assertEqual(
            methods,
            {
                "independent_oracle",
                "joint_weighted",
                "high_anchor",
                "minimax_joint",
            },
        )
        independent = [
            row
            for row in result.regret_records
            if row["method_id"] == "independent_oracle"
        ]
        self.assertEqual(len(independent), 2)
        for row in independent:
            self.assertAlmostEqual(row["normalized_excess_regret"], 0.0, delta=1e-8)
        self.assertEqual(len(result.support_gap_records), 2)
        self.assertTrue(all("support_jaccard" in row for row in result.support_gap_records))
        self.assertEqual(len(result.transition_records), 4)
        self.assertEqual(len(result.pareto_records), 3)
        minimax_row = next(
            row
            for row in result.pareto_records
            if row["method_id"] == "minimax_joint"
        )
        self.assertLessEqual(
            minimax_row["max_b_regret"],
            max(
                row["max_b_regret"]
                for row in result.pareto_records
                if row["method_id"] == "joint_weighted"
            )
            + 2e-6,
        )
        self.assertEqual(result.diagnostics["solver_backend"], "CVXPY/CLARABEL CPU FP64")
        self.assertEqual(result.diagnostics["weight_sweep_point_count"], 1)
        self.assertEqual(result.diagnostics["omp_trajectory_count"], 2)
        self.assertTrue(result.diagnostics["run_weighted_sweep"])
        self.assertTrue(result.diagnostics["compute_support_gap"])
        self.assertIn("minimax_joint", result.artifacts["shared_solutions"])


if __name__ == "__main__":
    unittest.main()
