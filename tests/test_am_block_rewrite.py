import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis import am_block_rewrite as block
from compaction.analysis.am_block_rewrite import (
    AMBlockRewriteConfig,
    build_block_rewrite_summary,
    run_am_block_rewrite_audit,
)
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from scripts import run_am_block_rewrite_audit as runner


def make_omp():
    return OMPCompaction(
        nnls_iters=0,
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )


def make_problem(values=None):
    generator = torch.Generator().manual_seed(17)
    full_k = torch.randn(8, 3, generator=generator)
    if values is None:
        full_v = torch.randn(8, 2, generator=generator)
    else:
        full_v = torch.tensor(values, dtype=torch.float32)
    q_fit = torch.randn(12, 3, generator=generator)
    test = TestQueryGroup(
        question_id="q0",
        queries=torch.randn(2, 5, 3, generator=generator),
        query_head_indices=(0, 1),
    )
    return DualBudgetProblem(
        sample_id="article-0",
        layer_id=2,
        kv_head_id=1,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=(test,),
    )


def make_config(candidate_count=3):
    return AMBlockRewriteConfig(
        low_budget=2,
        high_budget=4,
        candidate_count=candidate_count,
    )


class BlockRewriteCoreTest(unittest.TestCase):
    def test_top1_reproduces_canonical_and_refits_before_every_next_score(self):
        result = run_am_block_rewrite_audit(
            make_problem(), make_omp(), make_config(candidate_count=3)
        )
        self.assertTrue(result.diagnostics["canonical_top1_reproduced"])
        self.assertTrue(result.trajectory_records)
        self.assertTrue(
            all(row["beta_refit_before_next_score"] for row in result.trajectory_records)
        )
        top1 = [
            row for row in result.trajectory_records if row["branch_rank_9"] == 1
        ]
        self.assertEqual([row["step"] for row in top1], [3, 4])

    def test_candidate_generation_does_not_depend_on_full_values(self):
        first = make_problem()
        changed = DualBudgetProblem(
            sample_id=first.sample_id,
            layer_id=first.layer_id,
            kv_head_id=first.kv_head_id,
            full_k=first.full_k,
            full_v=first.full_v.flip(0) * 7.0,
            q_fit=first.q_fit,
            test_query_groups=first.test_query_groups,
        )
        result_a = run_am_block_rewrite_audit(first, make_omp(), make_config())
        result_b = run_am_block_rewrite_audit(changed, make_omp(), make_config())
        supports_a = [row["complete_support_indices_text"] for row in result_a.records]
        supports_b = [row["complete_support_indices_text"] for row in result_b.records]
        self.assertEqual(supports_a, supports_b)
        self.assertTrue(
            all(not row["candidate_generation_uses_value"] for row in result_a.records)
        )

    def test_fit_decomposition_is_closed_nonnegative_and_one_row_per_block(self):
        result = run_am_block_rewrite_audit(
            make_problem(), make_omp(), make_config(candidate_count=3)
        )
        self.assertEqual(len(result.records), result.diagnostics["record_count"])
        self.assertTrue(result.diagnostics["per_prefix_rewrite_metrics_emitted"] is False)
        for row in result.records:
            self.assertGreaterEqual(row["g_new_fit_sse"], 0.0)
            self.assertGreaterEqual(row["g_rewrite_fit_sse"], 0.0)
            self.assertGreaterEqual(row["rho_rewrite_fit"], 0.0)
            self.assertLessEqual(row["rho_rewrite_fit"], 1.0)
            self.assertLessEqual(
                row["improvement_closure_error_sse"],
                row["improvement_closure_tolerance_sse"],
            )
            self.assertTrue(row["fit_invariants_passed"])
            self.assertTrue(row["frozen_values_unchanged_during_qtest"])
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in result.records + result.trajectory_records
                for value in row.values()
            )
        )

    def test_zero_target_has_zero_gains_and_zero_rho(self):
        values = [[0.0, 0.0] for _ in range(8)]
        result = run_am_block_rewrite_audit(
            make_problem(values), make_omp(), make_config(candidate_count=2)
        )
        for row in result.records:
            self.assertAlmostEqual(row["g_new_fit_sse"], 0.0, places=12)
            self.assertAlmostEqual(row["g_rewrite_fit_sse"], 0.0, places=12)
            self.assertAlmostEqual(row["rho_rewrite_fit"], 0.0, places=12)

    def test_constant_value_is_suffix_appendable_without_rewrite(self):
        values = [[2.0, -1.0] for _ in range(8)]
        result = run_am_block_rewrite_audit(
            make_problem(values), make_omp(), make_config(candidate_count=2)
        )
        for row in result.records:
            self.assertGreaterEqual(row["g_new_fit_sse"], 0.0)
            self.assertAlmostEqual(row["g_rewrite_fit_sse"], 0.0, places=9)

    def test_random_value_case_exposes_positive_rewrite_for_at_least_one_candidate(self):
        result = run_am_block_rewrite_audit(
            make_problem(), make_omp(), make_config(candidate_count=3)
        )
        self.assertTrue(any(row["g_rewrite_fit_sse"] > 1e-10 for row in result.records))

    def test_qtest_signed_component_makes_ratio_nullable_without_refit(self):
        problem = make_problem([[0.0, 0.0] for _ in range(8)])
        keys = problem.full_k[:4]
        beta = torch.zeros(4)
        low_value = torch.zeros(2, 2, dtype=torch.float64)
        extension_value = torch.ones(4, 2, dtype=torch.float64)
        free_value = torch.zeros(4, 2, dtype=torch.float64)
        metrics = block._test_metrics(
            problem,
            keys,
            beta,
            low_value,
            extension_value,
            free_value,
            low_budget=2,
            epsilon=1e-12,
        )
        self.assertLess(metrics["g_new_test_sse"], 0.0)
        self.assertIsNone(metrics["rho_rewrite_test"])
        self.assertFalse(metrics["qtest_used_for_fitting"])


class FakeBranchOMP:
    k_choice = 1
    nnls_interval = 1
    progressive_schedule = None
    drop_key_beta_cutoff = None
    normalize_exp_scores = False
    use_abs_corr = False
    nnls_iters = 0
    nnls_lower_bound = None
    nnls_upper_bound = None

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        return {
            int(budget): {
                "indices": [0] if int(budget) == 1 else [0, 1, 2],
                "keys": keys[[0]] if int(budget) == 1 else keys[[0, 1, 2]],
                "beta": torch.zeros(int(budget), device=keys.device),
            }
            for budget in budgets
        }

    def _nnls_pg(self, design, target, iters, lower_bound, upper_bound):
        return torch.ones(design.shape[1], device=design.device)


class BlockRewriteDedupTest(unittest.TestCase):
    def test_converged_branches_are_deduplicated_by_complete_support_set(self):
        problem = make_problem()
        config = AMBlockRewriteConfig(low_budget=1, high_budget=3, candidate_count=2)

        def scores(_dictionary, state, _omp):
            result = torch.full((problem.full_k.shape[0],), -1000.0)
            if len(state.indices) == 1:
                result[1] = 10.0
                result[2] = 9.0
            elif 1 in state.indices:
                result[2] = 10.0
            else:
                result[1] = 10.0
            for index in state.indices:
                result[index] = -float("inf")
            return result

        with mock.patch.object(block, "_candidate_scores", side_effect=scores):
            result = run_am_block_rewrite_audit(problem, FakeBranchOMP(), config)
        self.assertEqual(result.diagnostics["step9_candidate_count"], 2)
        self.assertEqual(result.diagnostics["unique_complete_candidate_count"], 1)
        self.assertFalse(result.diagnostics["candidate_diversity_sufficient"])
        self.assertEqual(len(result.records), 1)
        self.assertEqual(result.records[0]["duplicate_complete_trajectory_count"], 1)


class BlockRewriteSummaryTest(unittest.TestCase):
    def test_candidates_are_aggregated_before_heads_seeds_and_articles(self):
        records = []
        for article in (0, 1):
            for seed in (0, 1):
                for head in (0, 1):
                    for candidate, rho in enumerate((0.2 + article, 0.4 + article)):
                        records.append(
                            {
                                "dataset_index": article,
                                "sample_id": f"a{article}",
                                "layer_id": 3,
                                "fit_seed": seed,
                                "kv_head_id": head,
                                "candidate_id": str(candidate),
                                "rho_rewrite_fit": rho,
                                "g_rewrite_fit_relative_target": rho / 2,
                                "g_new_fit_relative_target": 1.0 - rho,
                                "g_rewrite_test_relative_target": rho / 3,
                            }
                        )
        summary = build_block_rewrite_summary(
            records,
            bootstrap_replicates=101,
            expected_seed_count=2,
            expected_kv_head_count=2,
        )
        head_rows = [
            row for row in summary if row["summary_level"] == "candidate_set_within_kv_head"
        ]
        article_rows = [
            row for row in summary if row["summary_level"] == "seed_median_within_article"
        ]
        bootstrap = [row for row in summary if row["summary_level"] == "article_bootstrap"]
        self.assertEqual(len(head_rows), 8)
        self.assertAlmostEqual(
            head_rows[0]["candidate_median_rho_rewrite_fit"], 0.3
        )
        self.assertEqual(len(article_rows), 2)
        self.assertEqual(len(bootstrap), 1)
        self.assertTrue(bootstrap[0]["rho_rewrite_ci_lower_positive"])


class BlockRewriteRunnerTest(unittest.TestCase):
    def test_protocol_stage_locks_smoke_and_confirmation(self):
        smoke_args = runner.build_parser().parse_args(["--output-dir", "out"])
        smoke, smoke_protocol = runner._validate_args(smoke_args)
        self.assertEqual((smoke.low_budget, smoke.high_budget), (8, 16))
        self.assertEqual(smoke.candidate_count, 4)
        self.assertEqual(smoke_protocol["n_articles"], 1)

        confirmation_args = runner.build_parser().parse_args(
            ["--output-dir", "out", "--protocol-stage", "confirmation"]
        )
        confirmation, confirmation_protocol = runner._validate_args(confirmation_args)
        self.assertEqual(confirmation.candidate_count, 32)
        self.assertEqual(confirmation_protocol["n_articles"], 5)
        self.assertEqual(confirmation_protocol["layers"], "representative4")

    def test_decision_separates_engineering_smoke_and_diversity_failure(self):
        records = [{"fit_invariants_passed": True}]
        diagnostics = [
            {
                "canonical_top1_reproduced": True,
                "candidate_diversity_sufficient": True,
            }
        ]
        smoke = runner._build_decision(records, [], diagnostics, [], "smoke")
        self.assertEqual(smoke["status"], "smoke_complete_no_confirmation_claim")
        diagnostics[0]["candidate_diversity_sufficient"] = False
        failed = runner._build_decision(records, [], diagnostics, [], "confirmation")
        self.assertEqual(failed["status"], "candidate_diversity_insufficient")


if __name__ == "__main__":
    unittest.main()
