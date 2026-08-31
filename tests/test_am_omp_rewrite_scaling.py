import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis import am_omp_rewrite_scaling as scaling
from compaction.analysis.am_omp_rewrite_scaling import (
    AMOMPRewriteScalingConfig,
    AMOMPRewriteScalingError,
    build_omp_rewrite_scaling_summary,
    run_am_omp_rewrite_scaling_audit,
)
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from scripts import run_am_omp_rewrite_scaling_audit as runner


def make_omp():
    return OMPCompaction(
        nnls_iters=0,
        k_choice=1,
        nnls_interval=1,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )


def make_problem(values=None, *, test=True):
    generator = torch.Generator().manual_seed(23)
    full_k = torch.randn(10, 3, generator=generator)
    full_v = (
        torch.randn(10, 2, generator=generator)
        if values is None
        else torch.tensor(values, dtype=torch.float32)
    )
    groups = ()
    if test:
        groups = (
            TestQueryGroup(
                question_id="q0",
                queries=torch.randn(2, 5, 3, generator=generator),
                query_head_indices=(0, 1),
            ),
        )
    return DualBudgetProblem(
        sample_id="article-0",
        layer_id=2,
        kv_head_id=1,
        full_k=full_k,
        full_v=full_v,
        q_fit=torch.randn(12, 3, generator=generator),
        test_query_groups=groups,
    )


def make_config():
    return AMOMPRewriteScalingConfig(budgets=(2, 4, 8))


class FakeCheckpointOMP:
    k_choice = 1
    nnls_interval = 1
    progressive_schedule = None
    drop_key_beta_cutoff = None

    def __init__(self, beta_by_budget=None):
        self.beta_by_budget = beta_by_budget or {}

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        return {
            int(budget): {
                "indices": list(range(int(budget))),
                "keys": keys[: int(budget)].clone(),
                "beta": torch.tensor(
                    self.beta_by_budget.get(int(budget), [0.0] * int(budget)),
                    dtype=torch.float32,
                    device=keys.device,
                ),
            }
            for budget in budgets
        }


class RefitCountingOMP(OMPCompaction):
    def __init__(self):
        super().__init__(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )
        self.refit_widths = []

    def _nnls_pg(self, design, target, max_iter, lower_bound=None, upper_bound=None, debug=False):
        self.refit_widths.append(int(design.shape[1]))
        return super()._nnls_pg(
            design,
            target,
            max_iter,
            lower_bound,
            upper_bound,
            debug=debug,
        )


class ScalingCoreTest(unittest.TestCase):
    def test_one_canonical_trajectory_emits_exact_checkpoint_prefixes(self):
        result = run_am_omp_rewrite_scaling_audit(
            make_problem(), make_omp(), make_config()
        )
        self.assertEqual(len(result.records), 2)
        self.assertEqual(len(result.checkpoint_records), 3)
        self.assertEqual(
            [(row["from_budget"], row["to_budget"]) for row in result.records],
            [(2, 4), (4, 8)],
        )
        self.assertTrue(result.diagnostics["support_prefix_exact"])
        self.assertTrue(result.diagnostics["per_budget_beta_refit"])
        self.assertTrue(
            all(row["beta_refit_before_next_score"] for row in result.checkpoint_records)
        )

    def test_standard_omp_refits_beta_at_every_selected_width(self):
        omp = RefitCountingOMP()
        run_am_omp_rewrite_scaling_audit(make_problem(test=False), omp, make_config())
        for width in range(1, 9):
            self.assertIn(width, omp.refit_widths)

    def test_candidate_trajectory_does_not_depend_on_full_values(self):
        first = make_problem()
        second = DualBudgetProblem(
            sample_id=first.sample_id,
            layer_id=first.layer_id,
            kv_head_id=first.kv_head_id,
            full_k=first.full_k,
            full_v=first.full_v.flip(0) * 17.0,
            q_fit=first.q_fit,
            test_query_groups=first.test_query_groups,
        )
        result_a = run_am_omp_rewrite_scaling_audit(first, make_omp(), make_config())
        result_b = run_am_omp_rewrite_scaling_audit(second, make_omp(), make_config())
        self.assertEqual(
            [row["support_hash"] for row in result_a.checkpoint_records],
            [row["support_hash"] for row in result_b.checkpoint_records],
        )
        self.assertEqual(
            [row["beta_hash"] for row in result_a.checkpoint_records],
            [row["beta_hash"] for row in result_b.checkpoint_records],
        )
        self.assertTrue(
            all(
                not row["candidate_generation_uses_value"]
                for row in result_a.checkpoint_records
            )
        )

    def test_each_budget_uses_its_own_checkpoint_beta(self):
        problem = make_problem(test=False)
        beta_by_budget = {
            2: (3.0, -3.0),
            4: (0.1, 0.2, 0.3, 0.4),
        }
        seen = []

        def compact(_queries, keys, beta):
            seen.append((len(keys), beta.detach().clone()))
            rows = problem.q_fit.shape[0]
            value = torch.rand(rows, len(keys), generator=torch.Generator().manual_seed(len(keys)))
            return value / value.sum(dim=1, keepdim=True)

        with mock.patch.object(scaling, "compact_design", side_effect=compact):
            run_am_omp_rewrite_scaling_audit(
                problem,
                FakeCheckpointOMP(beta_by_budget),
                AMOMPRewriteScalingConfig(budgets=(2, 4)),
            )
        used = {width: beta for width, beta in seen[:2]}
        self.assertTrue(torch.equal(used[2], torch.tensor(beta_by_budget[2])))
        self.assertTrue(torch.equal(used[4], torch.tensor(beta_by_budget[4])))

    def test_value_solver_is_default_fp32_lstsq_without_svd_or_pinv(self):
        original = scaling.solve_value_lsq
        calls = []

        def wrapped(design, target, ridge):
            calls.append((design.dtype, target.dtype, ridge))
            return original(design, target, ridge)

        with mock.patch.object(scaling, "solve_value_lsq", side_effect=wrapped), mock.patch(
            "torch.linalg.svd", side_effect=AssertionError("SVD must not be used")
        ), mock.patch(
            "torch.linalg.pinv", side_effect=AssertionError("pinv must not be used")
        ):
            result = run_am_omp_rewrite_scaling_audit(
                make_problem(test=False), make_omp(), make_config()
            )
        self.assertTrue(calls)
        self.assertTrue(
            all(
                dtype == torch.float32
                and target == torch.float32
                and ridge == 0.0
                for dtype, target, ridge in calls
            )
        )
        self.assertTrue(
            all(row["value_solver"] == "torch.linalg.lstsq" for row in result.records)
        )

    def test_lstsq_failure_propagates_without_fallback(self):
        with mock.patch.object(
            scaling, "solve_value_lsq", side_effect=RuntimeError("lstsq failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "lstsq failed"):
                run_am_omp_rewrite_scaling_audit(
                    make_problem(test=False), make_omp(), make_config()
                )

        def nonfinite(design, target, ridge):
            return torch.full(
                (design.shape[1], target.shape[1]),
                float("nan"),
                dtype=torch.float32,
            )

        with mock.patch.object(scaling, "solve_value_lsq", side_effect=nonfinite):
            with self.assertRaisesRegex(RuntimeError, "NaN or Inf"):
                run_am_omp_rewrite_scaling_audit(
                    make_problem(test=False), make_omp(), make_config()
                )

    def test_fit_records_are_scalar_closed_and_budget_normalized(self):
        result = run_am_omp_rewrite_scaling_audit(
            make_problem(), make_omp(), make_config()
        )
        for row in result.records:
            self.assertTrue(row["fit_invariants_passed"])
            self.assertGreaterEqual(row["g_new_fit_sse"], 0.0)
            self.assertGreaterEqual(row["g_rewrite_fit_sse"], 0.0)
            self.assertGreaterEqual(row["rho_rewrite_fit"], 0.0)
            self.assertLessEqual(row["rho_rewrite_fit"], 1.0)
            self.assertAlmostEqual(
                row["g_rewrite_fit_per_added_slot_sse"],
                row["g_rewrite_fit_sse"] / row["delta_budget"],
            )
            self.assertAlmostEqual(
                row["g_rewrite_fit_per_added_slot"],
                row["g_rewrite_fit_sse"]
                / (row["delta_budget"] * max(row["fit_target_sse"], 1e-12)),
            )
            self.assertLessEqual(
                row["improvement_closure_error_sse"],
                row["improvement_closure_tolerance_sse"],
            )
            self.assertTrue(row["frozen_tensors_unchanged_during_qtest"])
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in result.records + result.checkpoint_records
                for value in row.values()
            )
        )

    def test_zero_target_has_zero_rewrite_and_invalid_small_gain_rho(self):
        result = run_am_omp_rewrite_scaling_audit(
            make_problem([[0.0, 0.0] for _ in range(10)], test=False),
            make_omp(),
            make_config(),
        )
        for row in result.records:
            self.assertAlmostEqual(row["g_new_fit_sse"], 0.0, places=12)
            self.assertAlmostEqual(row["g_rewrite_fit_sse"], 0.0, places=12)
            self.assertFalse(row["rho_rewrite_fit_valid"])

    def test_controlled_designs_cover_suffix_only_and_positive_rewrite(self):
        problem = make_problem(test=False)
        basis = torch.eye(4).repeat(3, 1)
        low = basis[:, :2]
        target = low @ torch.tensor([[1.0], [2.0]])
        high_old = basis[:, 2:4]
        residual = target - high_old @ torch.tensor([[1.0], [2.0]])
        high_new_appendable = torch.cat(
            (residual, (basis[:, :1] - basis[:, 1:2])), dim=1
        )
        high_new_rewrite = basis[:, :2]

        def run(high_new):
            def compact(_queries, keys, _beta):
                if len(keys) == 2:
                    return low
                return torch.cat((high_old, high_new), dim=1)

            with mock.patch.object(scaling, "compact_design", side_effect=compact), mock.patch.object(
                scaling, "teacher_output", return_value=target
            ):
                return run_am_omp_rewrite_scaling_audit(
                    problem,
                    FakeCheckpointOMP(),
                    AMOMPRewriteScalingConfig(budgets=(2, 4)),
                ).records[0]

        suffix_only = run(high_new_appendable)
        rewrite = run(high_new_rewrite)
        self.assertGreater(suffix_only["g_new_fit_sse"], 0.0)
        self.assertAlmostEqual(suffix_only["g_rewrite_fit_sse"], 0.0, places=6)
        self.assertGreater(rewrite["g_rewrite_fit_sse"], 0.0)

    def test_qtest_signed_gain_makes_rho_nullable_without_refit(self):
        problem = make_problem([[0.0, 0.0] for _ in range(10)])
        state = scaling._TransitionState(
            from_budget=2,
            to_budget=4,
            keys=problem.full_k[:4],
            beta=torch.zeros(4),
            low_value=torch.zeros(2, 2),
            extension_value=torch.ones(4, 2),
            free_value=torch.zeros(4, 2),
            snapshots=(),
        )
        metrics = scaling._test_metrics(problem, state, 1e-12, 1e-5)
        self.assertLess(metrics["g_new_test_sse"], 0.0)
        self.assertIsNone(metrics["rho_rewrite_test"])
        self.assertFalse(metrics["rho_rewrite_test_valid"])
        self.assertFalse(metrics["qtest_used_for_fitting"])

    def test_negative_gain_beyond_fp32_tolerance_is_structured_failure(self):
        with self.assertRaises(AMOMPRewriteScalingError) as caught:
            scaling._clamp_fit_gain(
                -1.0,
                1e-5,
                component="g_rewrite",
                from_budget=4,
                to_budget=8,
            )
        self.assertEqual(caught.exception.failure_code, "fp32_loss_ordering_failed")
        self.assertEqual(
            scaling._clamp_fit_gain(
                -1e-6,
                1e-5,
                component="g_rewrite",
                from_budget=4,
                to_budget=8,
            ),
            0.0,
        )


class ScalingSummaryTest(unittest.TestCase):
    def test_summary_aggregates_heads_seeds_articles_and_paired_contrasts(self):
        records = []
        transitions = ((4, 8), (8, 16), (16, 32), (32, 64))
        for article in (0, 1):
            for seed in (0, 1):
                for head in (0, 1):
                    for position, (left, right) in enumerate(transitions):
                        value = 0.1 * (position + 1) + 0.01 * article + 0.02 * head
                        records.append(
                            {
                                "dataset_index": article,
                                "sample_id": f"a{article}",
                                "layer_id": 3,
                                "fit_seed": seed,
                                "kv_head_id": head,
                                "from_budget": left,
                                "to_budget": right,
                                "rho_rewrite_fit": value,
                                "rho_rewrite_fit_valid": True,
                                "rho_rewrite_test_valid": position % 2 == 0,
                                "g_rewrite_fit_per_added_slot": value / 2,
                                "g_total_fit_per_added_slot": value * 2,
                                "g_rewrite_test_per_added_slot": value / 3,
                                "g_total_test_per_added_slot": value,
                            }
                        )
        summary = build_omp_rewrite_scaling_summary(
            records,
            bootstrap_replicates=101,
            expected_seed_count=2,
            expected_kv_head_count=2,
            expected_article_count=2,
        )
        head_rows = [
            row for row in summary if row["summary_level"] == "kv_head_median_within_seed"
        ]
        article_rows = [
            row for row in summary if row["summary_level"] == "seed_median_within_article"
        ]
        bootstrap_rows = [
            row for row in summary if row["summary_level"] == "article_bootstrap_transition"
        ]
        contrast_rows = [
            row
            for row in summary
            if row["summary_level"] == "article_bootstrap_adjacent_contrast"
        ]
        self.assertEqual(len(head_rows), 16)
        self.assertEqual(len(article_rows), 8)
        self.assertEqual(len(bootstrap_rows), 4)
        self.assertEqual(len(contrast_rows), 3)
        self.assertAlmostEqual(
            contrast_rows[0]["article_median_delta_rho_rewrite_fit"], 0.1
        )


class ScalingRunnerTest(unittest.TestCase):
    def test_protocol_stage_locks_budgets_and_confirmation_coverage(self):
        smoke_args = runner.build_parser().parse_args(["--output-dir", "out"])
        smoke, smoke_protocol = runner._validate_args(smoke_args)
        self.assertEqual(smoke.budgets, (4, 8, 16, 32, 64))
        self.assertEqual(smoke_protocol["n_articles"], 1)
        self.assertEqual(smoke_protocol["seeds"], (0, 1))

        confirmation_args = runner.build_parser().parse_args(
            ["--output-dir", "out", "--protocol-stage", "confirmation"]
        )
        confirmation, protocol = runner._validate_args(confirmation_args)
        self.assertEqual(confirmation.budgets, smoke.budgets)
        self.assertEqual(protocol["n_articles"], 5)
        self.assertEqual(protocol["layers"], "representative4")

    def test_decision_separates_engineering_smoke_and_confirmation(self):
        records = 4 * [
            {
                "fit_invariants_passed": True,
                "frozen_tensors_unchanged_during_qtest": True,
                "qtest_used_for_fitting": False,
            }
        ]
        diagnostics = [
            {
                "support_prefix_exact": True,
                "per_budget_beta_refit": True,
                "scalar_records_only": True,
                "transition_count": 4,
                "checkpoint_count": 5,
            }
        ]
        smoke = runner._build_decision(records, 5 * [{}], [], diagnostics, [], "smoke")
        self.assertTrue(smoke["engineering_pass"])
        self.assertEqual(smoke["status"], "smoke_complete_no_confirmation_claim")
        summary = [
            {
                "summary_level": "article_bootstrap_transition",
                "article_count_complete": True,
            }
        ]
        confirmation = runner._build_decision(
            records, 5 * [{}], summary, diagnostics, [], "confirmation"
        )
        self.assertEqual(
            confirmation["status"], "confirmation_complete_descriptive_scaling"
        )
        self.assertIsNone(confirmation["scientific_pass"])


if __name__ == "__main__":
    unittest.main()
