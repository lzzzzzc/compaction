import math
import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.decoupled_omp import (
    DECOUPLED_METHOD_ID,
    ORIGINAL_METHOD_ID,
    DecoupledOMPConfig,
    DecoupledOMPProblem,
    TestQueryGroup,
    build_paired_summary,
    compute_budgets,
    run_decoupled_omp_experiment,
    select_unit_weight_order,
)
from compaction.analysis.dual_budget_kv import (
    compact_design,
    solve_value_lsq,
    teacher_output,
)
from scripts.run_decoupled_omp import _validate_args, build_parser


def _problem(test_shift: float = 0.0) -> DecoupledOMPProblem:
    token = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    full_k = torch.sin(token * 0.17) + torch.cos(token * 0.07)
    full_v = torch.cos(token * 0.11) - torch.sin(token * 0.03)
    query = torch.arange(12 * 3, dtype=torch.float32).reshape(12, 3)
    q_fit = torch.sin(query * 0.13) + torch.cos(query * 0.19)
    test_query = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    test_query = torch.sin(test_query * 0.23 + test_shift)
    return DecoupledOMPProblem(
        sample_id="sample-a",
        layer_id=2,
        kv_head_id=1,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=(
            TestQueryGroup(
                question_id="q1",
                queries=test_query,
                query_head_indices=(2, 3),
                last_question_token_index=2,
            ),
        ),
        attention_bias_fit=torch.linspace(-0.2, 0.2, 8),
    )


def _omp() -> OMPCompaction:
    return OMPCompaction(
        nnls_iters=0,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        use_abs_corr=False,
        normalize_exp_scores=False,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )


class DecoupledOMPTest(unittest.TestCase):
    def setUp(self):
        self.problem = _problem()
        self.config = DecoupledOMPConfig(
            budgets=(2, 4), budget_ratios=(0.25, 0.5), ridge=0.0
        )

    def test_unit_weight_selector_never_calls_lstsq_and_has_exact_prefix(self):
        with mock.patch(
            "torch.linalg.lstsq",
            side_effect=AssertionError("selector must not fit coefficients"),
        ):
            full = select_unit_weight_order(
                self.problem.full_k,
                self.problem.q_fit,
                self.config.budgets,
                self.problem.attention_bias_fit,
            )
            low = select_unit_weight_order(
                self.problem.full_k,
                self.problem.q_fit,
                (1, 2),
                self.problem.attention_bias_fit,
            )
        self.assertEqual(len(full.order), 4)
        self.assertEqual(full.order[:2], low.order)
        self.assertEqual(len(set(full.order)), 4)
        self.assertEqual(set(full.unit_residual_relative_by_budget), {2, 4})

    def test_experiment_refits_decoupled_beta_once_per_budget(self):
        omp = _omp()
        with mock.patch.object(
            omp,
            "fit_beta_for_indices",
            wraps=omp.fit_beta_for_indices,
        ) as fit_beta:
            result = run_decoupled_omp_experiment(
                self.problem, omp, self.config
            )
        self.assertEqual(fit_beta.call_count, len(self.config.budgets))
        self.assertEqual(
            result.diagnostics["decoupled_posthoc_beta_fit_count"],
            len(self.config.budgets),
        )
        self.assertEqual(result.diagnostics["decoupled_selection_beta_fit_count"], 0)
        self.assertEqual(result.diagnostics["decoupled_selection_value_fit_count"], 0)
        self.assertEqual(len(result.caches), 4)
        low = result.caches[(DECOUPLED_METHOD_ID, 2)]
        high = result.caches[(DECOUPLED_METHOD_ID, 4)]
        self.assertEqual(low.indices, high.indices[:2])
        for row in result.fit_records + result.test_records:
            for key, value in row.items():
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value), key)

    def test_original_arm_matches_current_omp_checkpoint_and_lsq(self):
        omp = _omp()
        result = run_decoupled_omp_experiment(self.problem, omp, self.config)
        checkpoints = omp.compute_prefix_checkpoints(
            self.problem.full_k,
            self.problem.q_fit,
            list(self.config.budgets),
            self.problem.attention_bias_fit,
        )
        y_fit = teacher_output(
            self.problem.q_fit,
            self.problem.full_k,
            self.problem.full_v,
            self.problem.attention_bias_fit,
        )
        for budget in self.config.budgets:
            actual = result.caches[(ORIGINAL_METHOD_ID, budget)]
            checkpoint = checkpoints[budget]
            self.assertEqual(actual.indices, checkpoint["indices"])
            torch.testing.assert_close(actual.beta, checkpoint["beta"].float())
            expected_value = solve_value_lsq(
                compact_design(
                    self.problem.q_fit,
                    checkpoint["keys"].float(),
                    checkpoint["beta"].float(),
                ),
                y_fit,
                ridge=0.0,
            )
            torch.testing.assert_close(actual.values, expected_value)

    def test_qtest_changes_only_test_metrics(self):
        result_a = run_decoupled_omp_experiment(
            self.problem, _omp(), self.config
        )
        changed = _problem(test_shift=1.7)
        result_b = run_decoupled_omp_experiment(changed, _omp(), self.config)
        for key in result_a.caches:
            cache_a = result_a.caches[key]
            cache_b = result_b.caches[key]
            self.assertEqual(cache_a.indices, cache_b.indices)
            torch.testing.assert_close(cache_a.beta, cache_b.beta)
            torch.testing.assert_close(cache_a.values, cache_b.values)
        losses_a = [row["fit_relative_frobenius_squared"] for row in result_a.fit_records]
        losses_b = [row["fit_relative_frobenius_squared"] for row in result_b.fit_records]
        self.assertEqual(losses_a, losses_b)
        test_a = [row["global_relative_frobenius_squared"] for row in result_a.test_records]
        test_b = [row["global_relative_frobenius_squared"] for row in result_b.test_records]
        self.assertNotEqual(test_a, test_b)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            DecoupledOMPConfig(
                budgets=(2, 2), budget_ratios=(0.25, 0.5)
            )
        with self.assertRaisesRegex(ValueError, "do not yield strictly increasing"):
            compute_budgets(8, (0.05, 0.10))
        with self.assertRaisesRegex(ValueError, "maximum budget exceeds"):
            run_decoupled_omp_experiment(
                self.problem,
                _omp(),
                DecoupledOMPConfig(
                    budgets=(4, 9), budget_ratios=(0.5, 1.0)
                ),
            )
        too_few_fit_queries = DecoupledOMPProblem(
            sample_id="short-qfit",
            layer_id=0,
            kv_head_id=0,
            full_k=self.problem.full_k,
            full_v=self.problem.full_v,
            q_fit=self.problem.q_fit[:3],
            test_query_groups=self.problem.test_query_groups,
            attention_bias_fit=self.problem.attention_bias_fit,
        )
        with self.assertRaisesRegex(ValueError, "q_fit has 3 rows"):
            run_decoupled_omp_experiment(
                too_few_fit_queries, _omp(), self.config
            )
        empty_test = DecoupledOMPProblem(
            sample_id="empty",
            layer_id=0,
            kv_head_id=0,
            full_k=self.problem.full_k,
            full_v=self.problem.full_v,
            q_fit=self.problem.q_fit,
            test_query_groups=(),
            attention_bias_fit=self.problem.attention_bias_fit,
        )
        with self.assertRaisesRegex(ValueError, "held-out Q_test"):
            run_decoupled_omp_experiment(empty_test, _omp(), self.config)
        bad_k = self.problem.full_k.clone()
        bad_k[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            DecoupledOMPProblem(
                sample_id="nan",
                layer_id=0,
                kv_head_id=0,
                full_k=bad_k,
                full_v=self.problem.full_v,
                q_fit=self.problem.q_fit,
                test_query_groups=self.problem.test_query_groups,
            )

    def test_paired_summary_clusters_articles_across_variable_token_budgets(self):
        fit_records = []
        test_records = []
        for article_index, (sample_id, token_offset) in enumerate(
            (("a", 0), ("b", 3))
        ):
            for budget_index, ratio in enumerate((0.05, 0.10)):
                budget_tokens = (10, 20)[budget_index] + token_offset
                for method, scale in (
                    (ORIGINAL_METHOD_ID, 1.0),
                    (DECOUPLED_METHOD_ID, 1.2),
                ):
                    common = {
                        "sample_id": sample_id,
                        "fit_seed": article_index,
                        "layer_id": 0,
                        "kv_head_id": 0,
                        "budget_index": budget_index,
                        "budget_ratio": ratio,
                        "budget_tokens": budget_tokens,
                        "method_id": method,
                    }
                    fit_records.append(
                        {
                            **common,
                            "fit_relative_frobenius_squared": scale
                            * (budget_index + 1),
                        }
                    )
                    test_records.append(
                        {
                            **common,
                            "test_frobenius_squared": scale
                            * (budget_index + 1),
                            "test_target_frobenius_squared": 2.0,
                        }
                    )
        summary = build_paired_summary(
            fit_records,
            test_records,
            bootstrap_reps=20,
            bootstrap_seed=7,
        )
        self.assertEqual(len(summary), 4)
        self.assertTrue(all(row["article_count"] == 2 for row in summary))
        self.assertTrue(all(row["paired_unit_count"] == 2 for row in summary))
        self.assertTrue(all(row["absolute_delta_mean"] > 0 for row in summary))


class DecoupledOMPRunnerTest(unittest.TestCase):
    def test_parser_defaults_match_formal_protocol(self):
        args = build_parser().parse_args(["--output-dir", "out"])
        _validate_args(args)
        self.assertEqual(args.budget_ratios, (0.05, 0.10))
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.n_articles, 10)
        self.assertEqual(args.questions_per_article, 3)
        self.assertEqual(args.layers, "representative4")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.query_config, "repeat")
        self.assertEqual(args.queries_per_kv_head, 50000)
        self.assertEqual(args.nnls_iters, 0)
        self.assertEqual(args.ridge, 0.0)

    def test_parser_rejects_nonzero_nnls_iterations(self):
        args = build_parser().parse_args(
            ["--output-dir", "out", "--nnls-iters", "1"]
        )
        with self.assertRaisesRegex(ValueError, "nnls-iters 0"):
            _validate_args(args)


if __name__ == "__main__":
    unittest.main()
