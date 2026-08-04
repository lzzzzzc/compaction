import math
import unittest
from unittest.mock import patch

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DEFAULT_METHOD_IDS,
    ORIGINAL_SIX_METHOD_IDS,
    DualBudgetConfig,
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    pad_design,
    relative_frobenius_squared,
    run_dual_budget_experiment,
    run_six_method_experiment,
    solve_value_lsq,
    teacher_output,
)
from evaluation.utils import format_question
from scripts.run_dual_budget_kv import _build_gap_rows, build_parser


class DualBudgetKVTest(unittest.TestCase):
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
        self.problem = DualBudgetProblem(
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
        self.config = DualBudgetConfig(low_budget=2, high_budget=4, ridge=1e-3)
        self.omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )

    def test_omp_checkpoints_preserve_prefix_and_step_beta(self):
        checkpoints = self.omp.compute_prefix_checkpoints(
            self.full_k, self.q_fit, [2, 4]
        )
        self.assertEqual(
            checkpoints[2]["indices"], checkpoints[4]["indices"][:2]
        )
        expected_low = self.omp.fit_beta_for_indices(
            self.full_k, self.q_fit, checkpoints[2]["indices"]
        )
        self.assertTrue(torch.allclose(checkpoints[2]["beta"], expected_low))
        self.assertGreater(
            torch.linalg.vector_norm(
                checkpoints[2]["beta"] - checkpoints[4]["beta"][:2]
            ).item(),
            1e-6,
        )

    def test_checkpoint_api_stops_exactly_when_k_choice_crosses_budget(self):
        omp = OMPCompaction(
            nnls_iters=0,
            k_choice=3,
            nnls_interval=2,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )
        checkpoints = omp.compute_prefix_checkpoints(
            self.full_k, self.q_fit, [2, 5]
        )
        self.assertEqual(len(checkpoints[2]["indices"]), 2)
        self.assertEqual(len(checkpoints[5]["indices"]), 5)
        self.assertEqual(
            checkpoints[2]["indices"], checkpoints[5]["indices"][:2]
        )

    def test_six_methods_use_the_intended_beta_and_value_sources(self):
        result = run_six_method_experiment(self.problem, self.omp, self.config)
        m2_high = result.caches[("M2", "high")]
        m3_low = result.caches[("M3", "low")]
        m4_low = result.caches[("M4", "low")]
        m5_low = result.caches[("M5", "low")]
        m5_high = result.caches[("M5", "high")]
        m6_low = result.caches[("M6", "low")]
        m6_high = result.caches[("M6", "high")]

        self.assertTrue(
            torch.equal(
                m3_low.beta,
                result.omp_checkpoints["trajectory_low"]["beta"],
            )
        )
        self.assertTrue(torch.equal(m4_low.beta, m2_high.beta[:2]))
        self.assertTrue(torch.equal(m4_low.values, m2_high.values[:2]))
        self.assertFalse(torch.allclose(m3_low.beta, m4_low.beta))
        self.assertEqual(m4_low.beta_source, "truncated_high_beta")
        self.assertEqual(m4_low.value_source, "truncated_high_value")
        self.assertTrue(torch.equal(m5_low.beta, m5_high.beta[:2]))
        self.assertTrue(torch.equal(m6_low.beta, m6_high.beta[:2]))
        self.assertTrue(torch.equal(m6_low.values, m6_high.values[:2]))
        self.assertEqual(m5_low.value_source, "independent_low_lsq")
        self.assertEqual(m6_low.value_source, "joint_value_prefix")

    def test_low_and_high_softmax_are_normalized_separately(self):
        result = run_six_method_experiment(self.problem, self.omp, self.config)
        high = result.caches[("M4", "high")]
        low = result.caches[("M4", "low")]
        a_low = compact_design(self.q_fit, low.keys, low.beta)
        a_high = compact_design(self.q_fit, high.keys, high.beta)
        self.assertTrue(torch.allclose(a_low.sum(dim=1), torch.ones(48)))
        self.assertTrue(torch.allclose(a_high.sum(dim=1), torch.ones(48)))
        self.assertFalse(torch.allclose(a_low, a_high[:, :2]))

    def test_m7_uses_per_budget_beta_and_one_shared_maximum_value(self):
        result = run_dual_budget_experiment(
            self.problem, self.omp, self.config, ("M7",)
        )
        self.assertEqual(set(result.caches), {("M7", "low"), ("M7", "high")})
        self.assertEqual(len(result.fit_records), 2)
        self.assertEqual(len(result.test_records), 4)
        self.assertNotIn("joint_beta", result.omp_checkpoints)

        low = result.caches[("M7", "low")]
        high = result.caches[("M7", "high")]
        self.assertTrue(
            torch.equal(
                low.beta, result.omp_checkpoints["trajectory_low"]["beta"]
            )
        )
        self.assertTrue(
            torch.equal(
                high.beta, result.omp_checkpoints["trajectory_high"]["beta"]
            )
        )
        self.assertTrue(torch.equal(low.values, high.values[: self.config.low_budget]))
        self.assertEqual(low.value_source, "joint_value_independent_beta_prefix")
        self.assertEqual(high.value_source, "joint_value_independent_beta")

        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        x_low = compact_design(self.q_fit, low.keys, low.beta)
        x_high = compact_design(self.q_fit, high.keys, high.beta)
        stacked_design = torch.cat(
            (
                math.sqrt(self.config.lambda_low)
                * pad_design(x_low, self.config.high_budget),
                math.sqrt(self.config.lambda_high) * x_high,
            ),
            dim=0,
        )
        stacked_target = torch.cat(
            (
                math.sqrt(self.config.lambda_low) * y_fit,
                math.sqrt(self.config.lambda_high) * y_fit,
            ),
            dim=0,
        )
        expected = solve_value_lsq(
            stacked_design, stacked_target, self.config.ridge
        )
        self.assertTrue(torch.allclose(high.values, expected))

    def test_m7_only_does_not_call_joint_beta_solver(self):
        with patch(
            "compaction.analysis.dual_budget_kv.solve_joint_beta",
            side_effect=AssertionError("joint beta must not run for M7-only"),
        ):
            result = run_dual_budget_experiment(
                self.problem, self.omp, self.config, ("M7",)
            )
        self.assertEqual(set(result.caches), {("M7", "low"), ("M7", "high")})

    def test_m8_uses_high_beta_prefix_and_one_shared_maximum_value(self):
        with patch(
            "compaction.analysis.dual_budget_kv.solve_joint_beta",
            side_effect=AssertionError("joint beta must not run for M8-only"),
        ):
            result = run_dual_budget_experiment(
                self.problem, self.omp, self.config, ("M8",)
            )

        self.assertEqual(set(result.caches), {("M8", "low"), ("M8", "high")})
        self.assertEqual(len(result.fit_records), 2)
        self.assertEqual(len(result.test_records), 4)
        self.assertNotIn("joint_beta", result.omp_checkpoints)
        self.assertNotIn("trajectory_low", result.omp_checkpoints)

        low = result.caches[("M8", "low")]
        high = result.caches[("M8", "high")]
        high_checkpoint = result.omp_checkpoints["trajectory_high"]
        self.assertTrue(torch.equal(high.beta, high_checkpoint["beta"]))
        self.assertTrue(torch.equal(low.beta, high.beta[: self.config.low_budget]))
        self.assertTrue(torch.equal(low.values, high.values[: self.config.low_budget]))
        self.assertEqual(low.beta_source, "trajectory_high_beta_prefix")
        self.assertEqual(high.beta_source, "trajectory_high_checkpoint")
        self.assertEqual(low.value_source, "joint_value_high_beta_prefix")
        self.assertEqual(high.value_source, "joint_value_high_beta")

        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        x_low = compact_design(self.q_fit, low.keys, low.beta)
        x_high = compact_design(self.q_fit, high.keys, high.beta)
        stacked_design = torch.cat(
            (
                math.sqrt(self.config.lambda_low)
                * pad_design(x_low, self.config.high_budget),
                math.sqrt(self.config.lambda_high) * x_high,
            ),
            dim=0,
        )
        stacked_target = torch.cat(
            (
                math.sqrt(self.config.lambda_low) * y_fit,
                math.sqrt(self.config.lambda_high) * y_fit,
            ),
            dim=0,
        )
        expected = solve_value_lsq(
            stacked_design, stacked_target, self.config.ridge
        )
        self.assertTrue(torch.allclose(high.values, expected))

    def test_method_selection_rejects_unknown_and_duplicate_methods(self):
        with self.assertRaisesRegex(ValueError, "unknown method_ids"):
            run_dual_budget_experiment(
                self.problem, self.omp, self.config, ("M9",)
            )
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            run_dual_budget_experiment(
                self.problem, self.omp, self.config, ("M7", "M7")
            )

    def test_qtest_changes_metrics_but_not_fitted_caches(self):
        result_a = run_six_method_experiment(self.problem, self.omp, self.config)
        changed_problem = DualBudgetProblem(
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
        result_b = run_six_method_experiment(
            changed_problem, self.omp, self.config
        )
        for key in result_a.caches:
            self.assertTrue(
                torch.equal(result_a.caches[key].beta, result_b.caches[key].beta)
            )
            self.assertTrue(
                torch.equal(
                    result_a.caches[key].values, result_b.caches[key].values
                )
            )
        self.assertNotEqual(
            result_a.test_records[0]["global_relative_frobenius_squared"],
            result_b.test_records[0]["global_relative_frobenius_squared"],
        )

    def test_m7_fitted_cache_does_not_depend_on_qtest(self):
        result_a = run_dual_budget_experiment(
            self.problem, self.omp, self.config, ("M7",)
        )
        changed_problem = DualBudgetProblem(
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
        result_b = run_dual_budget_experiment(
            changed_problem, self.omp, self.config, ("M7",)
        )
        for key in result_a.caches:
            self.assertTrue(
                torch.equal(result_a.caches[key].beta, result_b.caches[key].beta)
            )
            self.assertTrue(
                torch.equal(
                    result_a.caches[key].values, result_b.caches[key].values
                )
            )
        self.assertNotEqual(
            result_a.test_records[0]["global_relative_frobenius_squared"],
            result_b.test_records[0]["global_relative_frobenius_squared"],
        )

    def test_test_records_keep_gqa_query_heads_separate(self):
        result = run_six_method_experiment(self.problem, self.omp, self.config)
        # M1/M2 have one budget; M3--M6 have two: ten caches total.
        self.assertEqual(len(result.test_records), 20)
        self.assertEqual(
            {record["query_head_id"] for record in result.test_records},
            {2, 3},
        )
        self.assertTrue(
            all(
                record["first_answer_position_error"] is None
                for record in result.test_records
            )
        )

    def test_relative_frobenius_is_squared_and_normalized(self):
        target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        prediction = target + 1.0
        expected = 4.0 / 30.0
        self.assertAlmostEqual(
            relative_frobenius_squared(prediction, target, 1e-12),
            expected,
            places=7,
        )


class FormatQuestionControlTest(unittest.TestCase):
    def test_generation_prompt_can_be_disabled_for_qtest(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return f"generation={kwargs['add_generation_prompt']}"

        tokenizer = Tokenizer()
        self.assertEqual(
            format_question(
                tokenizer,
                "question",
                enable_thinking=False,
                add_generation_prompt=False,
            ),
            "generation=False",
        )


class DualBudgetRunnerTest(unittest.TestCase):
    def test_cli_defaults_to_all_eight_methods(self):
        args = build_parser().parse_args(["--output-dir", "logs/test"])
        self.assertEqual(args.methods, DEFAULT_METHOD_IDS)
        self.assertEqual(DEFAULT_METHOD_IDS, tuple(f"M{i}" for i in range(1, 9)))
        self.assertEqual(ORIGINAL_SIX_METHOD_IDS, tuple(f"M{i}" for i in range(1, 7)))

    def test_cli_accepts_m8_only(self):
        args = build_parser().parse_args(
            ["--methods", "M8", "--output-dir", "logs/test"]
        )
        self.assertEqual(args.methods, ("M8",))

    def test_cli_accepts_m7_only(self):
        args = build_parser().parse_args(
            ["--methods", "M7", "--output-dir", "logs/test"]
        )
        self.assertEqual(args.methods, ("M7",))

    def test_m7_only_has_empty_gap_tables(self):
        article_rows = [
            {
                "sample_id": "a",
                "fit_seed": 0,
                "method_id": "M7",
                "budget": budget,
                "global_relative_frobenius_squared": value,
            }
            for budget, value in (("low", 0.2), ("high", 0.1))
        ]
        self.assertEqual(_build_gap_rows(article_rows), ([], []))

    def test_m8_only_has_empty_gap_tables(self):
        article_rows = [
            {
                "sample_id": "a",
                "fit_seed": 0,
                "method_id": "M8",
                "budget": budget,
                "global_relative_frobenius_squared": value,
            }
            for budget, value in (("low", 0.2), ("high", 0.1))
        ]
        self.assertEqual(_build_gap_rows(article_rows), ([], []))

    def test_m7_vs_m3_reports_independent_beta_shared_value_cost(self):
        article_rows = [
            {
                "sample_id": "a",
                "fit_seed": 0,
                "method_id": method,
                "budget": budget,
                "global_relative_frobenius_squared": value,
            }
            for method, budget, value in (
                ("M3", "low", 0.20),
                ("M3", "high", 0.10),
                ("M7", "low", 0.23),
                ("M7", "high", 0.14),
            )
        ]
        rows, summary = _build_gap_rows(article_rows)
        indexed = {row["gap"]: row["value"] for row in rows}
        self.assertAlmostEqual(
            indexed["shared_value_cost_independent_beta_low"], 0.03
        )
        self.assertAlmostEqual(
            indexed["shared_value_cost_independent_beta_high"], 0.04
        )
        self.assertEqual(
            {row["gap"] for row in summary},
            {
                "shared_value_cost_independent_beta_low",
                "shared_value_cost_independent_beta_high",
            },
        )

    def test_m8_reports_high_beta_prefix_and_total_gaps(self):
        values = {
            ("M1", "low"): 0.20,
            ("M2", "high"): 0.10,
            ("M6", "low"): 0.22,
            ("M6", "high"): 0.16,
            ("M7", "low"): 0.21,
            ("M7", "high"): 0.14,
            ("M8", "low"): 0.23,
            ("M8", "high"): 0.12,
        }
        article_rows = [
            {
                "sample_id": "a",
                "fit_seed": 0,
                "method_id": method,
                "budget": budget,
                "global_relative_frobenius_squared": value,
            }
            for (method, budget), value in values.items()
        ]
        rows, summary = _build_gap_rows(article_rows)
        indexed = {row["gap"]: row["value"] for row in rows}
        self.assertAlmostEqual(
            indexed["high_beta_prefix_cost_under_joint_value_low"], 0.02
        )
        self.assertAlmostEqual(
            indexed["high_beta_prefix_cost_under_joint_value_high"], -0.02
        )
        self.assertAlmostEqual(
            indexed["high_beta_anchor_delta_vs_joint_beta_low"], 0.01
        )
        self.assertAlmostEqual(
            indexed["high_beta_anchor_delta_vs_joint_beta_high"], -0.04
        )
        self.assertAlmostEqual(indexed["m8_total_gap_low"], 0.03)
        self.assertAlmostEqual(indexed["m8_total_gap_high"], 0.02)
        self.assertEqual(
            {row["gap"] for row in summary},
            {
                "high_beta_prefix_cost_under_joint_value_low",
                "high_beta_prefix_cost_under_joint_value_high",
                "high_beta_anchor_delta_vs_joint_beta_low",
                "high_beta_anchor_delta_vs_joint_beta_high",
                "m8_total_gap_low",
                "m8_total_gap_high",
            },
        )


if __name__ == "__main__":
    unittest.main()
