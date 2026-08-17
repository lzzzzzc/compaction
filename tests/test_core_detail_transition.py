import unittest

import torch

from compaction.analysis.core_detail_transition import (
    CoreDetailConfig,
    CoreDetailProblem,
    _SupportFit,
    candidate_geometry,
    omp_selection_scores,
    run_core_detail_transition_audit,
    select_candidates,
)
from compaction.analysis.dual_budget_kv import TestQueryGroup
import scripts.run_core_detail_transition_audit as runner


class FakeOMP:
    drop_key_beta_cutoff = None
    normalize_exp_scores = False
    use_abs_corr = False

    def compute_prefix_checkpoints(self, keys, queries, budgets, attention_bias=None):
        del queries, attention_bias
        return {
            int(budget): {
                "indices": list(range(int(budget))),
                "keys": keys[: int(budget)].clone(),
                "beta": torch.zeros(int(budget), device=keys.device),
            }
            for budget in budgets
        }

    def fit_beta_for_indices(self, keys, queries, selected_indices, attention_bias=None):
        del keys, queries, attention_bias
        return torch.zeros(len(selected_indices))


def make_problem():
    torch.manual_seed(31)
    return CoreDetailProblem(
        sample_id="synthetic",
        layer_id=1,
        kv_head_id=0,
        full_k=torch.randn(12, 3),
        full_v=torch.randn(12, 2),
        q_fit=torch.randn(16, 3),
        test_query_groups=(
            TestQueryGroup(
                question_id="heldout",
                queries=torch.randn(1, 3, 3),
                query_head_indices=(0,),
            ),
        ),
    )


class CoreDetailTransitionTest(unittest.TestCase):
    def test_config_locks_four_budgets(self):
        config = CoreDetailConfig(
            budgets=(1, 2, 3, 4),
            budget_ratios=(0.025, 0.05, 0.075, 0.10),
        )
        self.assertEqual(config.uniform_candidates, 20)
        with self.assertRaisesRegex(ValueError, "exactly four"):
            CoreDetailConfig(budgets=(1, 2, 3), budget_ratios=(0.1, 0.2, 0.3))

    def test_geometry_c_is_support_independent(self):
        full_attention = torch.tensor(
            [[0.5, 0.2, 0.3], [0.2, 0.6, 0.2], [0.4, 0.1, 0.5]],
            dtype=torch.float32,
        )
        target = torch.tensor([[1.0], [0.0], [0.5]], dtype=torch.float32)
        first = _SupportFit((0,), torch.zeros(1), torch.zeros(1, 1), full_attention[:, :1], 0.0, {}, "zero", [])
        second = _SupportFit((1,), torch.zeros(1), torch.zeros(1, 1), full_attention[:, 1:2], 0.0, {}, "zero", [])
        first_row = candidate_geometry(full_attention, target, first, [2])[0]
        second_row = candidate_geometry(full_attention, target, second, [2])[0]
        self.assertAlmostEqual(first_row["global_structure_c"], second_row["global_structure_c"])
        self.assertNotEqual(first_row["novelty_n"], second_row["novelty_n"])
        self.assertIn("refit_diagnostic_novelty_n", first_row)
        self.assertIn("refit_diagnostic_residual_alignment_d", first_row)

    def test_candidate_selection_is_deterministic_and_marks_omp(self):
        records = [
            {
                "candidate_key_index": index,
                "global_structure_c": float(index),
                "novelty_n": float(index),
                "residual_alignment_d": float(20 - index),
            }
            for index in range(12)
        ]
        config = CoreDetailConfig(
            budgets=(1, 2, 3, 4), budget_ratios=(0.025, 0.05, 0.075, 0.10),
            uniform_candidates=4, contrast_candidates=2,
        )
        first = select_candidates(records, 11, config, 5)
        second = select_candidates(records, 11, config, 5)
        self.assertEqual(first, second)
        omp = next(row for row in first if row["candidate_key_index"] == 11)
        self.assertIn("omp_next", omp["selection_roles"])

    def test_omp_score_masks_selected(self):
        problem = make_problem()
        scores = omp_selection_scores(problem, FakeOMP(), [0, 1], torch.zeros(2))
        self.assertTrue(torch.isneginf(scores[0]))
        self.assertTrue(torch.isneginf(scores[1]))
        self.assertTrue(torch.isfinite(scores[2:]).all())

    def test_end_to_end_defers_heldout_until_all_candidates_freeze(self):
        problem = make_problem()
        config = CoreDetailConfig(
            budgets=(1, 2, 3, 4), budget_ratios=(0.025, 0.05, 0.075, 0.10),
            uniform_candidates=2, contrast_candidates=1, beta_max_iter=1,
        )
        events = []
        result = run_core_detail_transition_audit(problem, FakeOMP(), config, events.append)
        self.assertTrue(result.candidate_records)
        self.assertEqual(len(result.state_records), 4)
        self.assertTrue(all("coverage_rho_geom" in row for row in result.state_records))
        self.assertTrue(all("coverage_rho_refit_diagnostic" in row for row in result.state_records))
        self.assertTrue(all(row["heldout_after_qfit_frozen"] for row in result.candidate_records))
        first_qtest = next(index for index, event in enumerate(events) if event["stage"] == "candidate_qtest")
        last_fit = max(index for index, event in enumerate(events) if event["stage"] == "candidate_fit")
        self.assertGreater(first_qtest, last_fit)
        self.assertFalse(result.diagnostics["tensor_artifacts_saved"])


class CoreDetailRunnerTest(unittest.TestCase):
    def test_parser_defaults_match_stage_a(self):
        args = runner.build_parser().parse_args(["--output-dir", "out"])
        self.assertEqual(args.budget_ratios, (0.025, 0.05, 0.075, 0.10))
        self.assertEqual(args.layers, "representative1")
        self.assertEqual(args.queries_per_kv_head, 2048)
        runner._validate_args(args)


if __name__ == "__main__":
    unittest.main()
