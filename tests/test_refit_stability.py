import unittest
from unittest.mock import patch

import torch

from compaction.analysis import refit_stability
from compaction.analysis.dual_budget_kv import DualBudgetProblem, TestQueryGroup
from compaction.analysis.refit_stability import (
    DEFAULT_REFIT_STABILITY_BUDGETS,
    RefitStabilityConfig,
    RefitStabilityNumericalError,
    RefitStabilityResult,
    _pair_roles,
    _projection_oracle,
    _routing_metrics,
    _selected_pairs,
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
        self.assertEqual(RefitStabilityConfig().budgets, DEFAULT_REFIT_STABILITY_BUDGETS)
        self.assertEqual(len(RefitStabilityConfig().budgets), 87)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            RefitStabilityConfig(budgets=(2, 2, 3))
        with self.assertRaisesRegex(ValueError, "start at two"):
            RefitStabilityConfig(budgets=(1, 2))

    def test_256_grid_has_pre_registered_243_pair_union_and_combined_roles(self):
        pairs = _selected_pairs(DEFAULT_REFIT_STABILITY_BUDGETS)
        self.assertEqual(len(pairs), 243)
        roles = {
            name: sum(1 for _, _, pair_roles in pairs if pair_roles[name])
            for name in ("pair_is_local1", "pair_is_fixed_h4", "pair_is_dyadic", "pair_is_anchor")
        }
        self.assertEqual(roles, {
            "pair_is_local1": 30,
            "pair_is_fixed_h4": 83,
            "pair_is_dyadic": 47,
            "pair_is_anchor": 86,
        })
        fixed_dyadic = _pair_roles(4, 8, 256)
        self.assertTrue(fixed_dyadic["pair_is_fixed_h4"])
        self.assertTrue(fixed_dyadic["pair_is_dyadic"])
        self.assertEqual(fixed_dyadic["pair_kind"], "fixed_h4+dyadic")
        dyadic_anchor = _pair_roles(128, 256, 256)
        self.assertTrue(dyadic_anchor["pair_is_anchor"])
        self.assertTrue(dyadic_anchor["pair_is_dyadic"])
        self.assertEqual(dyadic_anchor["pair_kind"], "dyadic+anchor")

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
        self.assertTrue(all(row["value_metric_status"] == "resolved" for row in result.value_records))
        self.assertEqual(result.numerical_failures, [])
        self.assertTrue(all(row["qtest_used_for_fitting"] is False for row in result.value_records))
        self.assertTrue(all("pair_is_local1" in row for row in result.routing_records))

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
        low_oracle = _projection_oracle(
            low,
            target,
            modeling_rank_rtol=1e-12,
        )
        metrics, _ = _value_pair_metrics(
            low_design=low,
            conditional_design=low,
            high_old_value=incompatible,
            low_numerical_oracle_loss_sse=low_oracle.loss_sse,
            low_value=target,
            target=target,
            epsilon=1e-12,
            modeling_rank_rtol=1e-12,
            dominance_rtol=1e-9,
        )
        self.assertAlmostEqual(_routing_metrics(low, low, 1e-12)["d_a_relative_frobenius"], 0.0)
        self.assertGreater(metrics["c_v_fit_relative_target"], 0.9)
        self.assertLess(metrics["decomposition_closure_relative"], 1e-12)
        compatible_metrics, _ = _value_pair_metrics(
            low_design=low,
            conditional_design=low,
            high_old_value=compatible,
            low_numerical_oracle_loss_sse=low_oracle.loss_sse,
            low_value=target,
            target=target,
            epsilon=1e-12,
            modeling_rank_rtol=1e-12,
            dominance_rtol=1e-9,
        )
        self.assertAlmostEqual(compatible_metrics["c_v_fit_relative_target"], 0.0, places=12)
        self.assertLess(abs(metrics["low_current_fitter_oracle_gap_sse"]), 1e-12)

    def test_numerical_rank_and_unresolved_dominance_are_explicit(self):
        rank_deficient = torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
        target = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        low_oracle = _projection_oracle(
            rank_deficient,
            target,
            modeling_rank_rtol=1e-12,
        )
        _, oracle = _value_pair_metrics(
            low_design=rank_deficient,
            conditional_design=rank_deficient,
            high_old_value=torch.zeros((2, 1), dtype=torch.float64),
            low_numerical_oracle_loss_sse=low_oracle.loss_sse,
            low_value=torch.zeros((2, 1), dtype=torch.float64),
            target=target,
            epsilon=1e-12,
            modeling_rank_rtol=1e-12,
            dominance_rtol=1e-9,
        )
        self.assertLess(oracle.numerical_rank, rank_deficient.shape[1])
        # The second direction is small but above the standard FP64 numerical
        # threshold, so it must not be discarded by the old 1e-12 modelling
        # sensitivity cutoff.
        tiny_but_resolvable = torch.diag(torch.tensor([1.0, 1e-13], dtype=torch.float64))
        tiny_target = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        resolvable_oracle = _projection_oracle(
            tiny_but_resolvable,
            tiny_target,
            modeling_rank_rtol=1e-12,
        )
        self.assertEqual(resolvable_oracle.numerical_rank, 2)
        self.assertEqual(resolvable_oracle.modeling_rank, 1)
        self.assertLess(resolvable_oracle.loss_sse, 1e-20)

        unresolved = torch.diag(torch.tensor([1.0, 1e-18], dtype=torch.float64))
        unresolved_target = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        unresolved_low = _projection_oracle(
            unresolved,
            unresolved_target,
            modeling_rank_rtol=1e-12,
        )
        with self.assertRaises(RefitStabilityNumericalError) as captured:
            _value_pair_metrics(
                low_design=unresolved,
                conditional_design=unresolved,
                high_old_value=torch.tensor([[0.0], [1e18]], dtype=torch.float64),
                low_numerical_oracle_loss_sse=unresolved_low.loss_sse,
                low_value=torch.zeros((2, 1), dtype=torch.float64),
                target=unresolved_target,
                epsilon=1e-12,
                modeling_rank_rtol=1e-12,
                dominance_rtol=1e-9,
                low_budget=2,
                high_budget=3,
            )
        self.assertEqual(captured.exception.failure_code, "numerically_unresolved")
        self.assertEqual(captured.exception.details["from_budget"], 2)
        self.assertIn("truncated_sse", captured.exception.details)

        with self.assertRaises(RefitStabilityNumericalError) as nonfinite:
            _projection_oracle(
                torch.tensor([[1e-100]], dtype=torch.float64),
                torch.tensor([[1e308]], dtype=torch.float64),
                modeling_rank_rtol=1e-12,
            )
        self.assertEqual(nonfinite.exception.failure_code, "oracle_nonfinite")

    def test_rank_deficiency_and_nonfinite_beta_are_explicit(self):
        with self.assertRaisesRegex(FloatingPointError, "invalid beta checkpoint"):
            run_refit_stability_audit(
                make_problem(with_qtest=False),
                FakeOMP({2: (0.0, 0.0), 3: (float("nan"), 0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}),
                RefitStabilityConfig(budgets=(2, 3, 4)),
            )

    def test_unresolved_value_pair_keeps_all_routing_and_later_pairs(self):
        original = refit_stability._value_pair_metrics

        def fail_one_middle_pair(*args, **kwargs):
            if kwargs["low_budget"] == 2 and kwargs["high_budget"] == 4:
                raise RefitStabilityNumericalError(
                    "numerically_unresolved",
                    "synthetic conditional projection dominance conflict",
                    {
                        "from_budget": 2,
                        "to_budget": 4,
                        "candidate_sse": 1.0,
                        "free_sse": 2.0,
                        "truncated_sse": 3.0,
                        "tau_num": 1e-14,
                        "numerical_rank": 2,
                        "modeling_rank": 1,
                        "dominance_tolerance_sse": 1e-9,
                    },
                )
            return original(*args, **kwargs)

        with patch.object(refit_stability, "_value_pair_metrics", side_effect=fail_one_middle_pair):
            result = run_refit_stability_audit(
                make_problem(with_qtest=False),
                FakeOMP({2: (0.0, 0.0), 3: (0.1, -0.1, 0.0), 4: (0.2, -0.2, 0.0, 0.0)}),
                RefitStabilityConfig(budgets=(2, 3, 4)),
            )

        self.assertEqual(len(result.routing_records), 3)
        self.assertEqual(len(result.value_records), 3)
        self.assertEqual(len(result.numerical_failures), 1)
        unresolved = next(
            row for row in result.value_records
            if row["from_budget"] == 2 and row["to_budget"] == 4
        )
        self.assertEqual(unresolved["value_metric_status"], "numerically_unresolved")
        self.assertEqual(unresolved["value_failure_code"], "numerically_unresolved")
        self.assertFalse(
            any(
                key.startswith(("c_v_", "c_a_", "c_prefix_", "decomposition_"))
                for key in unresolved
            )
        )
        later = next(
            row for row in result.value_records
            if row["from_budget"] == 3 and row["to_budget"] == 4
        )
        self.assertEqual(later["value_metric_status"], "resolved")
        routing_unresolved = next(
            row for row in result.routing_records
            if row["from_budget"] == 2 and row["to_budget"] == 4
        )
        self.assertEqual(routing_unresolved["value_metric_status"], "numerically_unresolved")
        self.assertEqual(result.diagnostics["resolved_value_pair_count"], 2)
        self.assertEqual(result.diagnostics["numerically_unresolved_value_pair_count"], 1)
        self.assertFalse(result.diagnostics["value_numerically_complete"])

    def test_nonrecoverable_oracle_error_still_aborts_unit(self):
        def nonfinite_error(*_args, **_kwargs):
            raise RefitStabilityNumericalError(
                "oracle_nonfinite",
                "synthetic non-finite oracle input",
                {"from_budget": 2, "to_budget": 3},
            )

        with patch.object(refit_stability, "_value_pair_metrics", side_effect=nonfinite_error):
            with self.assertRaisesRegex(RefitStabilityNumericalError, "non-finite"):
                run_refit_stability_audit(
                    make_problem(with_qtest=False),
                    FakeOMP({2: (0.0, 0.0), 3: (0.0, 0.0, 0.0), 4: (0.0, 0.0, 0.0, 0.0)}),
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
        self.assertEqual(args.budgets, DEFAULT_REFIT_STABILITY_BUDGETS)
        self.assertEqual(args.nnls_iters, 0)
        args.nnls_iters = 5
        with self.assertRaisesRegex(ValueError, "locks --nnls-iters=0"):
            runner._validate_args(args)

    def test_runner_persists_partial_audit_result_and_failure_event(self):
        result = RefitStabilityResult(
            budget_records=[{"budget": 2}],
            routing_records=[{"from_budget": 2, "to_budget": 3, "value_metric_status": "numerically_unresolved"}],
            value_records=[
                {
                    "from_budget": 2,
                    "to_budget": 3,
                    "value_metric_status": "numerically_unresolved",
                    "value_failure_code": "numerically_unresolved",
                }
            ],
            numerical_failures=[
                {
                    "failure_code": "numerically_unresolved",
                    "from_budget": 2,
                    "to_budget": 3,
                    "error": "RefitStabilityNumericalError: synthetic",
                }
            ],
            diagnostics={"value_numerically_complete": False},
            ordered_indices=(0, 1),
        )
        budget_records = []
        routing_records = []
        value_records = []
        diagnostics = []
        failures = []
        count = runner._append_audit_result(
            result,
            context={"sample_id": "article-0", "dataset_index": 0, "fit_seed": 0},
            layer_id=1,
            kv_head_id=0,
            budget_records=budget_records,
            routing_records=routing_records,
            value_records=value_records,
            diagnostics=diagnostics,
            failures=failures,
        )
        self.assertEqual(count, 1)
        self.assertEqual(len(routing_records), 1)
        self.assertEqual(len(value_records), 1)
        self.assertEqual(value_records[0]["value_metric_status"], "numerically_unresolved")
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["phase"], "refit_stability_value_pair")
        self.assertEqual(failures[0]["failure_code"], "numerically_unresolved")


if __name__ == "__main__":
    unittest.main()
