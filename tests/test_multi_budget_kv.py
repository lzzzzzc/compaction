import inspect
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.multi_budget_kv import (
    DEFAULT_BUDGET_RATIOS,
    DEFAULT_METHOD_IDS,
    METHOD_NAMES,
    MultiBudgetConfig,
    MultiBudgetProblem,
    TestQueryGroup,
    compact_design,
    pad_design,
    relative_frobenius_squared,
    run_multi_budget_experiment,
    solve_value_lsq,
    teacher_output,
)
from evaluation.utils import format_question
from scripts import run_multi_budget_kv as runner
from scripts.run_multi_budget_kv import (
    _build_gap_rows,
    _checkpoint_metadata_rows,
    _json_safe,
    _write_jsonl,
    build_parser,
)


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
            budget_ratios=(0.25, 0.375, 0.50, 0.625),
            budget_weights=(1.0, 2.0, 1.0, 0.5),
            ridge=1e-3,
        )
        self.budgets = self.config.budget_counts(len(self.full_k))
        self.omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )

    def test_config_validates_ratios_weights_and_rounded_counts(self):
        self.assertEqual(self.budgets, (2, 3, 4, 5))
        with self.assertRaisesRegex(ValueError, "at least two"):
            MultiBudgetConfig(budget_ratios=(0.1,), budget_weights=(1.0,))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            MultiBudgetConfig(
                budget_ratios=(0.1, 0.1), budget_weights=(1.0, 1.0)
            )
        with self.assertRaisesRegex(ValueError, "must match"):
            MultiBudgetConfig(
                budget_ratios=(0.1, 0.2), budget_weights=(1.0,)
            )
        with self.assertRaisesRegex(ValueError, "duplicate or non-increasing"):
            MultiBudgetConfig(
                budget_ratios=(0.05, 0.0625, 0.075),
                budget_weights=(1.0, 1.0, 1.0),
            ).budget_counts(8)

    def test_omp_checkpoints_preserve_every_requested_prefix(self):
        checkpoints = self.omp.compute_prefix_checkpoints(
            self.full_k, self.q_fit, self.budgets
        )
        maximum = checkpoints[self.budgets[-1]]["indices"]
        for budget in self.budgets:
            self.assertEqual(checkpoints[budget]["indices"], maximum[:budget])

    def test_defaults_run_m1_m7_m10_at_every_budget(self):
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config
        )
        self.assertEqual(DEFAULT_METHOD_IDS, ("M1", "M7", "M10"))
        self.assertEqual(
            set(result.caches),
            {
                (method_id, index)
                for method_id in DEFAULT_METHOD_IDS
                for index in range(len(self.budgets))
            },
        )
        self.assertEqual(len(result.fit_records), 3 * len(self.budgets))
        self.assertEqual(len(result.test_records), 6 * len(self.budgets))
        for row in result.fit_records + result.test_records:
            self.assertIn("budget_index", row)
            self.assertIn("budget_ratio", row)
            self.assertIn("actual_budget_ratio", row)
            self.assertIn("beta_source", row)
            self.assertIn("value_source", row)

    def test_m1_runs_each_budget_independently(self):
        with patch.object(
            self.omp,
            "compute_prefix_checkpoints",
            wraps=self.omp.compute_prefix_checkpoints,
        ) as mocked:
            result = run_multi_budget_experiment(
                self.problem, self.omp, self.config, ("M1",)
            )
        self.assertEqual(len(mocked.call_args_list), len(self.budgets))
        self.assertEqual(
            [tuple(call.args[2]) for call in mocked.call_args_list],
            [(budget,) for budget in self.budgets],
        )
        self.assertEqual(
            set(result.caches),
            {("M1", index) for index in range(len(self.budgets))},
        )

    def test_m7_uses_per_budget_beta_and_one_joint_value(self):
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M7",)
        )
        trajectory = result.omp_checkpoints["trajectory"]
        maximum_values = result.caches[("M7", len(self.budgets) - 1)].values
        designs = []
        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        for index, budget in enumerate(self.budgets):
            cache = result.caches[("M7", index)]
            self.assertTrue(torch.equal(cache.beta, trajectory[index]["beta"]))
            self.assertTrue(torch.equal(cache.values, maximum_values[:budget]))
            designs.append(compact_design(self.q_fit, cache.keys, cache.beta))

        stacked_design = torch.cat(
            [
                math.sqrt(weight) * pad_design(design, self.budgets[-1])
                for design, weight in zip(designs, self.config.budget_weights)
            ],
            dim=0,
        )
        stacked_target = torch.cat(
            [
                math.sqrt(weight) * y_fit
                for weight in self.config.budget_weights
            ],
            dim=0,
        )
        expected = solve_value_lsq(
            stacked_design, stacked_target, self.config.ridge
        )
        self.assertTrue(torch.allclose(maximum_values, expected))

    def test_m10_fits_each_new_value_block_to_the_current_residual(self):
        with patch(
            "compaction.analysis.multi_budget_kv.solve_joint_beta",
            side_effect=AssertionError("M10 must not fit joint beta"),
        ):
            result = run_multi_budget_experiment(
                self.problem, self.omp, self.config, ("M10",)
            )

        y_fit = teacher_output(self.q_fit, self.full_k, self.full_v)
        trajectory = result.omp_checkpoints["trajectory"]
        first = result.caches[("M10", 0)]
        expected_first = solve_value_lsq(
            compact_design(self.q_fit, first.keys, first.beta),
            y_fit,
            self.config.ridge,
        )
        self.assertTrue(torch.allclose(first.values, expected_first))

        for index in range(1, len(self.budgets)):
            previous = result.caches[("M10", index - 1)]
            current = result.caches[("M10", index)]
            previous_budget = self.budgets[index - 1]
            current_budget = self.budgets[index]
            self.assertTrue(
                torch.equal(previous.values, current.values[:previous_budget])
            )
            self.assertTrue(torch.equal(current.beta, trajectory[index]["beta"]))
            design = compact_design(self.q_fit, current.keys, current.beta)
            residual_before = y_fit - design[:, :previous_budget] @ previous.values
            expected_new = solve_value_lsq(
                design[:, previous_budget:current_budget],
                residual_before,
                self.config.ridge,
            )
            self.assertTrue(
                torch.allclose(current.values[previous_budget:], expected_new)
            )
            before_squared = residual_before.double().square().sum()
            after_squared = (y_fit - design @ current.values).double().square().sum()
            self.assertLessEqual(
                after_squared.item(), before_squared.item() + 1e-7
            )

        self.assertEqual(len(result.stage_diagnostics), len(self.budgets) - 1)
        self.assertTrue(
            all(row["value_prefix_is_exact"] for row in result.stage_diagnostics)
        )

    def test_m3_m4_m5_m6_m8_are_available_at_every_budget(self):
        methods = ("M3", "M4", "M5", "M6", "M8")
        result = run_multi_budget_experiment(
            self.problem, self.omp, self.config, methods
        )
        self.assertEqual(
            set(result.caches),
            {
                (method_id, index)
                for method_id in methods
                for index in range(len(self.budgets))
            },
        )

        m4_max = result.caches[("M4", len(self.budgets) - 1)]
        for index, budget in enumerate(self.budgets):
            cache = result.caches[("M4", index)]
            self.assertTrue(torch.equal(cache.beta, m4_max.beta[:budget]))
            self.assertTrue(torch.equal(cache.values, m4_max.values[:budget]))

        m6_max = result.caches[("M6", len(self.budgets) - 1)]
        m8_max = result.caches[("M8", len(self.budgets) - 1)]
        for index, budget in enumerate(self.budgets):
            m5 = result.caches[("M5", index)]
            m6 = result.caches[("M6", index)]
            m8 = result.caches[("M8", index)]
            self.assertTrue(torch.equal(m5.beta, m6_max.beta[:budget]))
            self.assertTrue(torch.equal(m6.values, m6_max.values[:budget]))
            self.assertTrue(torch.equal(m8.beta, m8_max.beta[:budget]))
            self.assertTrue(torch.equal(m8.values, m8_max.values[:budget]))

    def test_unknown_removed_and_duplicate_methods_are_rejected(self):
        for method_id in ("M2", "M9"):
            with self.assertRaisesRegex(ValueError, "unknown method_ids"):
                run_multi_budget_experiment(
                    self.problem, self.omp, self.config, (method_id,)
                )
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            run_multi_budget_experiment(
                self.problem, self.omp, self.config, ("M10", "M10")
            )

    def test_m10_qtest_changes_metrics_but_not_fitted_caches(self):
        result_a = run_multi_budget_experiment(
            self.problem, self.omp, self.config, ("M10",)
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
            changed_problem, self.omp, self.config, ("M10",)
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

    def test_relative_frobenius_is_squared_and_normalized(self):
        target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        prediction = target + 1.0
        self.assertAlmostEqual(
            relative_frobenius_squared(prediction, target, 1e-12),
            4.0 / 30.0,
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


class MultiBudgetRunnerTest(unittest.TestCase):
    def test_cli_defaults_to_five_budgets_and_three_methods(self):
        args = build_parser().parse_args(["--output-dir", "logs/test"])
        self.assertEqual(args.methods, ("M1", "M7", "M10"))
        self.assertEqual(args.budget_ratios, DEFAULT_BUDGET_RATIOS)
        self.assertIsNone(args.budget_weights)

    def test_cli_accepts_explicit_multi_budget_methods_and_weights(self):
        args = build_parser().parse_args(
            [
                "--methods",
                "M1,M3,M10",
                "--budget-ratios",
                "0.05,0.075,0.1",
                "--budget-weights",
                "1,2,1",
                "--output-dir",
                "logs/test",
            ]
        )
        self.assertEqual(args.methods, ("M1", "M3", "M10"))
        self.assertEqual(args.budget_ratios, (0.05, 0.075, 0.1))
        self.assertEqual(args.budget_weights, (1.0, 2.0, 1.0))

    def test_cli_rejects_removed_m2_and_unused_m9(self):
        for method_id in ("M2", "M9"):
            with self.assertRaises(SystemExit):
                build_parser().parse_args(
                    ["--methods", method_id, "--output-dir", "logs/test"]
                )

    def test_gap_rows_only_compare_m10_to_m1_and_m7(self):
        article_rows = []
        for budget_index, budget_ratio in enumerate((0.05, 0.0625)):
            values = {"M1": 0.20, "M7": 0.15, "M10": 0.18, "M3": 0.01}
            for method_id, value in values.items():
                article_rows.append(
                    {
                        "sample_id": "a",
                        "fit_seed": 0,
                        "method_id": method_id,
                        "budget_index": budget_index,
                        "budget_ratio": budget_ratio,
                        "global_relative_frobenius_squared": value,
                    }
                )
        rows, summary = _build_gap_rows(article_rows)
        self.assertEqual(
            {row["gap"] for row in rows},
            {"m10_vs_independent_gap", "m10_vs_joint_value_gap"},
        )
        self.assertEqual(len(rows), 4)
        for row in rows:
            expected = -0.02 if row["right_method"] == "M1" else 0.03
            self.assertAlmostEqual(row["value"], expected)
            self.assertEqual(row["left_method"], "M10")
            self.assertEqual(row["metric"], "global_relative_frobenius_squared")
        self.assertEqual(
            {row["gap"] for row in summary},
            {"m10_vs_independent_gap", "m10_vs_joint_value_gap"},
        )

    def test_missing_gap_reference_is_skipped(self):
        rows, summary = _build_gap_rows(
            [
                {
                    "sample_id": "a",
                    "fit_seed": 0,
                    "method_id": method_id,
                    "budget_index": 0,
                    "budget_ratio": 0.05,
                    "global_relative_frobenius_squared": value,
                }
                for method_id, value in (("M10", 0.18), ("M1", 0.20))
            ]
        )
        self.assertEqual([row["gap"] for row in rows], ["m10_vs_independent_gap"])
        self.assertEqual(
            [row["gap"] for row in summary], ["m10_vs_independent_gap"]
        )

    def test_json_serialization_rejects_multi_element_tensors(self):
        self.assertEqual(_json_safe(torch.tensor(2.5)), 2.5)
        with self.assertRaisesRegex(TypeError, "multi-element tensor"):
            _json_safe({"raw": torch.ones(2)})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            with self.assertRaisesRegex(TypeError, "multi-element tensor"):
                _write_jsonl(path, [{"raw": torch.ones(2)}])

    def test_checkpoint_metadata_contains_no_raw_cache_arrays(self):
        q = torch.arange(48 * 3, dtype=torch.float32).reshape(48, 3)
        q_fit = torch.sin(q * 0.173) + torch.cos(q * 0.071)
        full_k = torch.randn(8, 3, generator=torch.Generator().manual_seed(1))
        full_v = torch.randn(8, 2, generator=torch.Generator().manual_seed(2))
        problem = MultiBudgetProblem("x", 0, 0, full_k, full_v, q_fit)
        config = MultiBudgetConfig(
            budget_ratios=(0.25, 0.375, 0.5, 0.625),
            budget_weights=(1.0, 1.0, 1.0, 1.0),
        )
        omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )
        result = run_multi_budget_experiment(problem, omp, config, ("M10",))
        counts = config.budget_counts(8)
        rows = _checkpoint_metadata_rows(
            result,
            sample_id="x",
            dataset_index=0,
            fit_seed=0,
            layer_id=0,
            kv_head_id=0,
            budget_counts=counts,
            budget_ratios=config.budget_ratios,
        )
        self.assertTrue(rows)
        forbidden = {"indices", "keys", "beta", "values"}
        for row in rows:
            self.assertTrue(forbidden.isdisjoint(row))
            for value in row.values():
                self.assertTrue(
                    value is None or isinstance(value, (str, bool, int, float))
                )

    def test_runner_has_no_tensor_artifact_persistence(self):
        source = inspect.getsource(runner)
        self.assertNotIn("torch.save", source)
        self.assertNotIn("artifact_manifest", source)
        self.assertNotIn("_artifact_payload", source)

    def test_method_registry_contains_only_supported_ids(self):
        self.assertEqual(
            set(METHOD_NAMES), {"M1", "M3", "M4", "M5", "M6", "M7", "M8", "M10"}
        )


if __name__ == "__main__":
    unittest.main()
