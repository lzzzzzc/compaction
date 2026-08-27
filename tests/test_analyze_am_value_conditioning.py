import unittest

from scripts import analyze_am_value_conditioning as analyzer


def _pair(*, eta, d_g_v, d_g_test, budget=32, layer=23, head=0):
    return {
        "dataset_index_low": 0,
        "dataset_index_high": 4,
        "fit_seed": 0,
        "budget": budget,
        "layer_id": layer,
        "kv_head_id": head,
        "eta_requested": eta,
        "condition_low": 10.0,
        "condition_high": 100.0,
        "d_g_v": d_g_v,
        "d_g_fit": d_g_v,
        "d_g_test": d_g_test,
    }


class ConditioningAnalysisTest(unittest.TestCase):
    def _decision(self, pairs):
        bootstraps = {
            metric: analyzer._bootstrap_matched(
                pairs, metric, samples=40, seed=index
            )
            for index, metric in enumerate(("g_v", "g_fit", "g_test"))
        }
        return analyzer._decision(
            analysis_mode="full",
            bootstraps=bootstraps,
            fatal_problems=(),
            eta_directions=analyzer._eta_direction(pairs, "g_v"),
        )

    def test_benign_non_identifiability_is_a_positive_elastic_branch(self):
        pairs = [
            _pair(eta=1e-6, d_g_v=0.5, d_g_test=0.0),
            _pair(eta=1e-4, d_g_v=0.4, d_g_test=0.0, budget=64),
        ]
        decision = self._decision(pairs)
        self.assertEqual(decision["formal_mechanism_status"], "benign_non_identifiability")
        self.assertEqual(
            decision["next_research_branch"],
            "cross_budget_value_compatibility_and_elastic_shared_value",
        )

    def test_heldout_leakage_requires_both_fp64_contrasts_positive(self):
        pairs = [
            _pair(eta=1e-6, d_g_v=0.5, d_g_test=0.3),
            _pair(eta=1e-4, d_g_v=0.4, d_g_test=0.2, budget=64),
        ]
        decision = self._decision(pairs)
        self.assertEqual(
            decision["formal_mechanism_status"], "heldout_instability_leakage")

    def test_opposite_noise_scales_are_heterogeneous(self):
        pairs = [
            _pair(eta=1e-6, d_g_v=0.5, d_g_test=0.2),
            _pair(eta=1e-4, d_g_v=-0.4, d_g_test=-0.1, budget=64),
        ]
        decision = self._decision(pairs)
        self.assertEqual(decision["formal_mechanism_status"], "incomplete_or_heterogeneous")
        self.assertTrue(decision["systematically_opposite_eta_directions"])

    def test_smoke_never_emits_a_scientific_mechanism_class(self):
        pairs = [_pair(eta=1e-6, d_g_v=0.5, d_g_test=0.3)]
        bootstraps = {
            metric: analyzer._bootstrap_matched(pairs, metric, samples=20, seed=0)
            for metric in ("g_v", "g_fit", "g_test")
        }
        decision = analyzer._decision(
            analysis_mode="smoke",
            bootstraps=bootstraps,
            fatal_problems=(),
            eta_directions=analyzer._eta_direction(pairs, "g_v"),
        )
        self.assertEqual(decision["formal_mechanism_status"], "smoke_only")

    def test_fixed_budget_eta_spearman_never_pools_budgets(self):
        cells = []
        for budget in (32, 64):
            for condition, gain in ((1.0, 1.0), (10.0, 2.0), (100.0, 3.0)):
                cells.append(
                    {
                        "budget": budget,
                        "eta_requested": 1e-4,
                        "stored_design_fp64_condition_number": condition,
                        "g_v": gain if budget == 32 else 4.0 - gain,
                        "g_test": gain,
                    }
                )
        rows = analyzer._spearman_rows(cells, analyzer.FP64_SOLVER)
        gv_rows = [row for row in rows if row["metric"] == "g_v"]
        self.assertEqual(len(gv_rows), 2)
        self.assertEqual({row["budget"] for row in gv_rows}, {32, 64})
        self.assertEqual(gv_rows[0]["observation_count"], 3)



if __name__ == "__main__":
    unittest.main()
