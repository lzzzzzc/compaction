import math
import unittest

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.dual_budget_kv import (
    DualBudgetConfig,
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    relative_frobenius_squared,
    run_six_method_experiment,
)
from evaluation.utils import format_question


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


if __name__ == "__main__":
    unittest.main()
