import unittest

import torch

from compaction.analysis.am_value_appendability import (
    AMValueAppendabilityConfig,
    AMValueAppendabilityError,
    build_appendability_article_summary,
    run_am_value_appendability_audit,
)
from compaction.analysis.dual_budget_kv import (
    DualBudgetProblem,
    TestQueryGroup,
    compact_design,
    teacher_output,
)
from compaction.analysis.value_projection import (
    fit_frozen_prefix_extension,
    projection_oracle,
)
from scripts import run_am_value_appendability_audit as runner


class FakeOMP:
    drop_key_beta_cutoff = None

    def __init__(self, beta_by_budget):
        self.beta_by_budget = beta_by_budget

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        return {
            int(budget): {
                "indices": list(range(int(budget))),
                "keys": keys[: int(budget)].clone(),
                "beta": torch.tensor(
                    self.beta_by_budget[int(budget)],
                    dtype=torch.float32,
                    device=keys.device,
                ),
            }
            for budget in budgets
        }


class PrefixKeyMismatchOMP(FakeOMP):
    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        checkpoints = super().compute_prefix_checkpoints(
            keys, queries, budgets, attention_bias
        )
        first_budget = int(budgets[0])
        checkpoints[first_budget]["keys"] = checkpoints[first_budget]["keys"].flip(0)
        return checkpoints


def make_problem(values):
    full_k = torch.tensor([[-1.5], [-0.2], [1.1]], dtype=torch.float32)
    q_fit = torch.tensor([[-2.0], [-0.8], [-0.1], [0.6], [1.5], [2.2]])
    group = TestQueryGroup(
        question_id="q0",
        queries=torch.tensor([[[-1.2], [0.25], [1.75]]], dtype=torch.float32),
        query_head_indices=(0,),
    )
    return DualBudgetProblem(
        sample_id="article-0",
        layer_id=3,
        kv_head_id=0,
        full_k=full_k,
        full_v=torch.tensor(values, dtype=torch.float32),
        q_fit=q_fit,
        test_query_groups=(group,),
    )


def make_config():
    return AMValueAppendabilityConfig(
        budgets=(2, 3),
        trajectory_checkpoint_budgets=(2, 3),
    )


class AppendabilityAuditTest(unittest.TestCase):
    def test_frozen_extension_obeys_residual_projection_identity_and_oracle_bound(self):
        prefix = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        suffix = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
        target = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        frozen_prefix_value = torch.tensor([[0.0]], dtype=torch.float64)
        extension = fit_frozen_prefix_extension(
            prefix,
            suffix,
            frozen_prefix_value,
            target,
            epsilon=1e-12,
        )
        residual = target.double() - prefix.double() @ frozen_prefix_value
        expected_projection = projection_oracle(suffix, residual, 1e-12).loss_sse
        self.assertAlmostEqual(
            extension.frozen_loss_sse, expected_projection, places=12
        )
        self.assertAlmostEqual(extension.full_oracle.loss_sse, 0.0, places=12)
        self.assertGreater(extension.rewrite_tax_sse, 0.0)
        self.assertGreaterEqual(
            extension.frozen_loss_sse + extension.nonnegative_tolerance,
            extension.full_oracle.loss_sse,
        )

    def test_appendable_constant_value_has_zero_rewrite_tax(self):
        result = run_am_value_appendability_audit(
            make_problem(((2.0,), (2.0,), (2.0,))),
            FakeOMP({2: (9.0, -9.0), 3: (0.2, -0.3, 0.4)}),
            make_config(),
        )
        self.assertEqual(len(result.fit_records), 1)
        row = result.fit_records[0]
        self.assertEqual((row["from_budget"], row["to_budget"]), (2, 3))
        self.assertAlmostEqual(row["rewrite_tax_sse"], 0.0, places=10)
        self.assertLess(row["frozen_residual_projection_identity_error_sse"], 1e-10)
        self.assertTrue(row["maximum_beta_prefix_used"])
        self.assertTrue(result.diagnostics["support_prefix_exact"])

    def test_rewrite_required_case_has_positive_tax_and_uses_high_beta_prefix(self):
        problem = make_problem(((2.0,), (-1.0,), (0.5,)))
        high_beta = (0.2, -0.3, 0.4)
        result = run_am_value_appendability_audit(
            problem,
            FakeOMP({2: (9.0, -9.0), 3: high_beta}),
            make_config(),
        )
        row = result.fit_records[0]
        self.assertGreater(row["rewrite_tax_sse"], 1e-8)
        y_fit = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        expected_low = projection_oracle(
            compact_design(
                problem.q_fit,
                problem.full_k[:2],
                torch.tensor(high_beta[:2], dtype=torch.float32),
            ),
            y_fit,
            1e-12,
        )
        self.assertAlmostEqual(
            row["l_low_value_oracle_sse"], expected_low.loss_sse, places=10
        )
        self.assertGreater(row["old_routing_deformation_relative_frobenius"], 0.0)
        self.assertGreaterEqual(
            row["rewrite_tax_raw_sse"], -row["rewrite_tax_nonnegative_tolerance"]
        )

    def test_qtest_is_frozen_and_all_public_records_are_scalar(self):
        result = run_am_value_appendability_audit(
            make_problem(((2.0,), (-1.0,), (0.5,))),
            FakeOMP({2: (0.0, 0.0), 3: (0.2, -0.3, 0.4)}),
            make_config(),
        )
        self.assertTrue(result.diagnostics["qtest_used_for_fitting"] is False)
        self.assertTrue(result.diagnostics["frozen_tensors_unchanged"])
        self.assertTrue(result.test_records[0]["qtest_used_for_fitting"] is False)
        self.assertTrue(result.test_records[0]["frozen_tensors_unchanged"])
        self.assertIsNotNone(result.test_records[0]["rewrite_tax_test_relative_target"])
        self.assertEqual(
            result.test_records[0]["rewrite_tax_test_sse"],
            result.test_records[0]["rewrite_tax_test_raw_sse"],
        )
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in result.fit_records + result.test_records
                for value in row.values()
            )
        )

    def test_anchor_transitions_are_added_once_after_adjacent_pairs(self):
        config = AMValueAppendabilityConfig(
            budgets=(2, 3, 4), trajectory_checkpoint_budgets=(2, 3, 4)
        )
        problem = DualBudgetProblem(
            sample_id="a",
            layer_id=0,
            kv_head_id=0,
            full_k=torch.tensor([[-1.0], [0.0], [1.0], [2.0]]),
            full_v=torch.tensor([[1.0], [0.0], [-1.0], [0.5]]),
            q_fit=torch.tensor([[-2.0], [-0.5], [0.2], [0.8], [2.0]]),
        )
        result = run_am_value_appendability_audit(
            problem,
            FakeOMP(
                {
                    2: (0.0, 0.0),
                    3: (0.0, 0.0, 0.0),
                    4: (0.0, 0.0, 0.0, 0.0),
                }
            ),
            config,
        )
        pairs = [(row["from_budget"], row["to_budget"]) for row in result.fit_records]
        self.assertEqual(pairs, [(2, 3), (3, 4), (2, 4)])

    def test_key_prefix_mismatch_is_rejected_even_if_indices_match(self):
        with self.assertRaisesRegex(
            AMValueAppendabilityError, "not exact prefixes"
        ):
            run_am_value_appendability_audit(
                make_problem(((2.0,), (-1.0,), (0.5,))),
                PrefixKeyMismatchOMP({2: (0.0, 0.0), 3: (0.0, 0.0, 0.0)}),
                make_config(),
            )


class AppendabilitySummaryTest(unittest.TestCase):
    def test_summary_aggregates_heads_then_seeds_then_articles(self):
        rows = []
        for article in (0, 1):
            for seed in (0, 1):
                for head, value in enumerate((0.1 + article, 0.3 + article)):
                    rows.append(
                        {
                            "dataset_index": article,
                            "sample_id": f"a{article}",
                            "layer_id": 3,
                            "kv_head_id": head,
                            "fit_seed": seed,
                            "from_budget": 2,
                            "to_budget": 3,
                            "transition_kind": "adjacent",
                            "rewrite_tax_relative_target": value / 2,
                            "rewrite_tax_test_relative_target": value,
                        }
                    )
        summary = build_appendability_article_summary(rows, bootstrap_replicates=101)
        article_rows = [row for row in summary if row["summary_level"] == "article_seed_median"]
        bootstrap_rows = [row for row in summary if row["summary_level"] == "article_bootstrap"]
        self.assertEqual(len(article_rows), 2)
        self.assertEqual(len(bootstrap_rows), 1)
        self.assertEqual(article_rows[0]["seed_count"], 2)
        self.assertEqual(article_rows[0]["article_median_rewrite_tax_test_relative"], 0.2)
        self.assertEqual(bootstrap_rows[0]["article_count"], 2)
        self.assertTrue(bootstrap_rows[0]["qtest_failure_ci_lower_positive"])

    def test_summary_excludes_incomplete_article_seed_or_head_groups_from_bootstrap(self):
        rows = [
            {
                "dataset_index": 0,
                "sample_id": "a0",
                "layer_id": 3,
                "kv_head_id": 0,
                "fit_seed": 0,
                "from_budget": 2,
                "to_budget": 3,
                "transition_kind": "adjacent",
                "rewrite_tax_relative_target": 0.1,
                "rewrite_tax_test_relative_target": 0.1,
            }
        ]
        summary = build_appendability_article_summary(
            rows,
            bootstrap_replicates=11,
            expected_seed_count=2,
            expected_kv_head_count=2,
        )
        article_rows = [
            row for row in summary if row["summary_level"] == "article_seed_median"
        ]
        bootstrap_rows = [
            row for row in summary if row["summary_level"] == "article_bootstrap"
        ]
        self.assertEqual(len(article_rows), 1)
        self.assertFalse(article_rows[0]["seed_count_complete"])
        self.assertFalse(article_rows[0]["all_seed_head_groups_complete"])
        self.assertEqual(bootstrap_rows, [])


class AppendabilityRunnerTest(unittest.TestCase):
    def test_cli_defaults_match_smoke_protocol(self):
        args = runner.build_parser().parse_args(["--output-dir", "out"])
        config = runner._validate_args(args)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "representative1")
        self.assertEqual(args.seeds, (0, 1))
        self.assertEqual(args.queries_per_kv_head, 2048)
        self.assertEqual(config.budgets[-1], 256)

    def test_cli_rejects_non_protocol_qfit_count(self):
        args = runner.build_parser().parse_args(
            ["--output-dir", "out", "--queries-per-kv-head", "1024"]
        )
        with self.assertRaisesRegex(ValueError, "queries-per-kv-head=2048"):
            runner._validate_args(args)

    def test_cli_rejects_noncanonical_budget_grid(self):
        args = runner.build_parser().parse_args(
            ["--output-dir", "out", "--budgets", "32,64,128,256"]
        )
        with self.assertRaisesRegex(ValueError, "locks --budgets"):
            runner._validate_args(args)

    def test_cli_rejects_non_repeat_or_partial_head_protocol(self):
        non_repeat = runner.build_parser().parse_args(
            ["--output-dir", "out", "--query-config", "self"]
        )
        partial_heads = runner.build_parser().parse_args(
            ["--output-dir", "out", "--kv-heads", "0"]
        )
        with self.assertRaisesRegex(ValueError, "query-config=repeat"):
            runner._validate_args(non_repeat)
        with self.assertRaisesRegex(ValueError, "kv-heads=all"):
            runner._validate_args(partial_heads)

    def test_row_serialization_keeps_nested_provenance_as_text(self):
        row = runner._scalar_text_row(
            {"scalar": 1, "nested": {"budgets": [2, 3]}, "items": ("a", "b")}
        )
        self.assertEqual(row["scalar"], 1)
        self.assertIsInstance(row["nested"], str)
        self.assertIsInstance(row["items"], str)
