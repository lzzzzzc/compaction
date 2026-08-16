import json
import tempfile
import unittest
from pathlib import Path

import torch

from compaction.analysis.dual_budget_kv import teacher_output
from compaction.analysis.key_order_audit import (
    KeyOrderAuditConfig,
    KeyOrderAuditProblem,
    TestQueryGroup,
    capacity_field_name,
    capacity_gate_results,
    fit_order_values,
    move_key_before_boundary,
    run_key_order_audit,
    select_qfit_roles,
    select_scored_candidates,
    spearman_correlation,
)
import scripts.run_key_order_audit as runner


class FakeOMP:
    drop_key_beta_cutoff = None

    def compute_prefix_checkpoints(self, K, queries, budgets, attention_bias=None):
        del queries, attention_bias
        maximum = budgets[-1]
        indices = list(range(maximum))
        return {
            maximum: {
                "indices": indices,
                "keys": K[:maximum].clone(),
                "beta": torch.zeros(maximum, device=K.device),
            }
        }

    def fit_beta_for_indices(self, K, queries, selected_indices, attention_bias=None):
        del K, queries, attention_bias
        return torch.zeros(len(selected_indices))


def make_problem():
    torch.manual_seed(7)
    full_k = torch.randn(8, 3)
    full_v = torch.randn(8, 2)
    q_fit = torch.randn(12, 3)
    test_queries = torch.randn(1, 4, 3)
    return KeyOrderAuditProblem(
        sample_id="sample",
        layer_id=1,
        kv_head_id=0,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=(
            TestQueryGroup(
                question_id="q0",
                queries=test_queries,
                query_head_indices=(0,),
            ),
        ),
    )


class KeyOrderAuditCoreTest(unittest.TestCase):
    def test_config_locks_three_budgets_and_strictest_primary_tau(self):
        config = KeyOrderAuditConfig(
            budgets=(2, 3, 4),
            budget_ratios=(0.05, 0.075, 0.1),
        )
        self.assertEqual(config.capacity_taus, (0.001, 0.0025, 0.005))
        with self.assertRaisesRegex(ValueError, "strictest"):
            KeyOrderAuditConfig(
                budgets=(2, 3, 4),
                budget_ratios=(0.05, 0.075, 0.1),
                primary_capacity_tau=0.0025,
            )

    def test_move_preserves_identity_set_and_shifts_intermediate_keys(self):
        order = [10, 11, 12, 13, 14]
        moved = move_key_before_boundary(order, source_position=3, boundary=2)
        self.assertEqual(moved, [10, 13, 11, 12, 14])
        self.assertEqual(set(moved), set(order))
        self.assertEqual(order, [10, 11, 12, 13, 14])

    def test_beta_moves_with_key_identity(self):
        problem = make_problem()
        order = move_key_before_boundary([0, 1, 2, 3], 3, 2)
        beta = {0: 0.0, 1: 0.1, 2: 0.2, 3: 0.3}
        y_fit = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        fit = fit_order_values(
            problem.full_k,
            problem.q_fit,
            y_fit,
            order,
            beta,
            (2, 3, 4),
        )
        self.assertEqual(order, [0, 3, 1, 2])
        self.assertTrue(
            torch.allclose(
                fit.ordered_beta,
                torch.tensor([0.0, 0.3, 0.1, 0.2]),
            )
        )

    def test_capacity_gates_are_inclusive_and_independent(self):
        gates = capacity_gate_results(
            {2: 0.001, 3: -0.1, 4: 0.0005},
            (0.001, 0.0025, 0.005),
        )
        self.assertTrue(gates["matched_tau_0p001"])
        self.assertTrue(gates["matched_tau_0p0025"])
        self.assertTrue(gates["matched_tau_0p005"])
        gates = capacity_gate_results(
            {2: 0.0011, 3: 0.0, 4: 0.0},
            (0.001, 0.0025, 0.005),
        )
        self.assertFalse(gates["matched_tau_0p001"])
        self.assertTrue(gates["matched_tau_0p0025"])

    def test_candidate_strata_are_disjoint_and_deterministic(self):
        records = [
            {
                "source_position": index + 1,
                "combined_score": float(20 - index),
                "score_rank": index + 1,
                "moved_key_index": 100 + index,
            }
            for index in range(20)
        ]
        first = select_scored_candidates(records, 4, seed=17)
        second = select_scored_candidates(records, 4, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)
        self.assertEqual(len({row["source_position"] for row in first}), 12)
        self.assertEqual(
            {stratum: sum(row["stratum"] == stratum for row in first)
             for stratum in ("top", "middle", "random")},
            {"top": 4, "middle": 4, "random": 4},
        )

    def test_primary_oracle_never_uses_relaxed_gate(self):
        base = {
            "delta_l_shared": 0.0,
            "moved_key_index": 1,
            "stratum": "top",
            "selection_order": 1,
            "matched_tau_0p0025": True,
            "matched_tau_0p005": True,
        }
        rows = [
            {
                **base,
                "source_position": 5,
                "combined_score": 2.0,
                "delta_chi_v": -1.0,
                "matched_tau_0p001": False,
            },
            {
                **base,
                "source_position": 6,
                "combined_score": 1.0,
                "delta_chi_v": -0.1,
                "matched_tau_0p001": True,
                "stratum": "random",
                "selection_order": 2,
            },
        ]
        roles = select_qfit_roles(rows, 0.001)
        oracle = next(role for role in roles if role["role"] == "qfit_oracle")
        self.assertEqual(oracle["source_position"], 6)
        self.assertFalse(oracle["oracle_fallback"])

        rows[1]["matched_tau_0p001"] = False
        roles = select_qfit_roles(rows, 0.001)
        oracle = next(role for role in roles if role["role"] == "qfit_oracle")
        self.assertEqual(oracle["source_position"], 5)
        self.assertTrue(oracle["oracle_fallback"])

    def test_shared_loss_decomposes_above_independent_oracles(self):
        problem = make_problem()
        order = [0, 1, 2, 3]
        beta = {index: 0.0 for index in order}
        y_fit = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        fit = fit_order_values(
            problem.full_k,
            problem.q_fit,
            y_fit,
            order,
            beta,
            (2, 3, 4),
        )
        self.assertGreaterEqual(fit.l_shared + 1e-7, fit.l_ind)
        expected_chi = float(
            (
                fit.gap_numerator_per_query.sum()
                / fit.target_squared_per_query.sum()
            ).item()
        )
        self.assertAlmostEqual(fit.chi_v, expected_chi, places=6)

    def test_end_to_end_core_keeps_qtest_roles_qfit_only(self):
        problem = make_problem()
        events = []
        config = KeyOrderAuditConfig(
            budgets=(2, 3, 4),
            budget_ratios=(0.05, 0.075, 0.1),
            moves_per_stratum=1,
            bootstrap_reps=4,
            numerical_repeats=0,
        )
        result = run_key_order_audit(problem, FakeOMP(), config, events.append)
        self.assertEqual(len(result.candidate_score_records), 2)
        self.assertEqual(
            {row["source_position"] for row in result.candidate_score_records},
            {3, 4},
        )
        self.assertEqual(len(result.move_fit_records), 2)
        self.assertEqual(len(result.boundary_summaries), 2)
        self.assertEqual(
            {row["role"] for row in result.selected_move_records},
            {"omp", "score_best", "qfit_oracle", "random"},
        )
        self.assertEqual(len(result.qtest_records), 2 * 4 * 3)
        self.assertFalse(result.diagnostics["tensor_artifacts_saved"])
        self.assertTrue(any(event["stage"] == "move_fit" for event in events))
        self.assertTrue(any(event["stage"] == "qtest_summary" for event in events))
        first_qtest = next(
            index for index, event in enumerate(events) if event["stage"] == "qtest"
        )
        last_boundary_complete = max(
            index
            for index, event in enumerate(events)
            if event["stage"] == "boundary_complete"
        )
        self.assertGreater(first_qtest, last_boundary_complete)

    def test_spearman_has_expected_sign(self):
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [30, 20, 10]), -1.0)


class KeyOrderAuditRunnerTest(unittest.TestCase):
    def test_parser_defaults_match_locked_protocol(self):
        args = runner.build_parser().parse_args(["--output-dir", "out"])
        self.assertEqual(args.queries_per_kv_head, 2048)
        self.assertEqual(args.budget_ratios, (0.05, 0.075, 0.10))
        self.assertEqual(args.capacity_taus, (0.001, 0.0025, 0.005))
        self.assertEqual(args.primary_capacity_tau, 0.001)
        self.assertEqual(args.n_articles, 3)
        runner._validate_args(args)

    def test_representative_layers_and_heads_are_stable(self):
        self.assertEqual(
            runner._select_layers("representative3", list(range(12))),
            [0, 6, 11],
        )
        first = runner._select_head_map([0, 6, 11], 8, 2, 17)
        second = runner._select_head_map([0, 6, 11], 8, 2, 17)
        self.assertEqual(first, second)
        self.assertTrue(all(len(heads) == 2 for heads in first.values()))

    def test_incremental_writer_flushes_move_and_qtest_records(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            writer = runner.AuditOutputWriter(output, progress_every=1)
            move = {
                "stage": "move_fit",
                "sample_id": "s",
                "layer_id": 0,
                "kv_head_id": 0,
                "boundary_tokens": 2,
                "source_position": 3,
                "stratum": "top",
                "combined_score": 1.0,
                "l_ind": 0.1,
                "l_shared": 0.2,
                "chi_v": 0.1,
                "delta_l_ind": 0.0,
                "delta_l_shared": -0.1,
                "delta_chi_v": -0.1,
                "max_capacity_delta": 0.0,
                "matched_tau_0p001": True,
                "matched_tau_0p0025": True,
                "matched_tau_0p005": True,
                "kkt_residual": 1e-8,
                "max_kkt_residual": 1e-8,
                "elapsed_seconds": 0.1,
                "move_index": 1,
                "move_count": 1,
            }
            writer.handle(move)
            qtest = {
                "stage": "qtest",
                "sample_id": "s",
                "role": "score_best",
                "shared_ind_gap": 0.1,
            }
            writer.handle(qtest)
            move_rows = (output / "move_fit_records.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            qtest_rows = (output / "qtest_records.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(move_rows), 1)
            self.assertEqual(len(qtest_rows), 1)
            self.assertEqual(json.loads(move_rows[0])["source_position"], 3)

            with self.assertRaisesRegex(TypeError, "non-scalar Tensor"):
                writer.append("progress.jsonl", {"bad": torch.ones(2)})

    def test_tau_field_names_are_stable_for_csv_schema(self):
        self.assertEqual(capacity_field_name(0.001), "matched_tau_0p001")
        self.assertEqual(capacity_field_name(0.0025), "matched_tau_0p0025")
        self.assertEqual(capacity_field_name(0.005), "matched_tau_0p005")


if __name__ == "__main__":
    unittest.main()
