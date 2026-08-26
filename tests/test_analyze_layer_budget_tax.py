import unittest

from scripts.analyze_layer_budget_tax import (
    _decision,
    _representatives,
    _spearman,
)


class LayerBudgetTaxAnalysisTest(unittest.TestCase):
    def test_representative_selection_is_disjoint_and_deterministic(self):
        ranking = [
            {
                "layer_id": layer,
                "worst_prefix_tax": worst,
                "max_abs_prefix_tax": max_abs,
                "crossover_range": crossover,
            }
            for layer, worst, max_abs, crossover in (
                (0, 0.10, 0.10, 0.02),
                (1, 0.09, 0.09, 0.03),
                (2, 0.01, 0.01, 0.01),
                (3, 0.02, 0.02, 0.01),
                (4, 0.07, 0.08, 0.20),
                (5, 0.06, 0.07, 0.18),
            )
        ]
        selected = _representatives(ranking)
        self.assertEqual(selected["hard"], [0, 1])
        self.assertEqual(selected["easy"], [2, 3])
        self.assertEqual(selected["crossover"], [4, 5])
        self.assertEqual(selected["validation_layers"], [0, 1, 2, 3, 4, 5])

    def test_decision_applies_predeclared_thresholds(self):
        ranking = [
            {
                "layer_id": layer,
                "affected_budget_count": 2 if layer < 4 else 0,
                "low_budget_median_tax": float(layer),
                "high_budget_median_tax": float(3 - layer),
            }
            for layer in range(5)
        ]
        rows = []
        for layer in range(5):
            for budget in (2, 4, 6, 8, 12, 16):
                rows.append(
                    {
                        "record_level": "layer_budget_summary",
                        "selector_id": "mass_omp",
                        "layer_id": layer,
                        "budget_tokens": budget,
                        "article_median_relative_delta_joint_test": 0.02,
                        "article_median_relative_delta_beta_test": 0.01,
                        "article_median_relative_delta_value_test": 0.03,
                    }
                )
        decision = _decision(rows, ranking, "mass_omp")
        self.assertEqual(
            decision["prevalence_classification"],
            "candidate_universal_sharing_problem",
        )
        self.assertTrue(decision["layer_budget_interaction"])
        self.assertEqual(decision["sharing_driver"], "value_dominated")
        self.assertAlmostEqual(_spearman([1, 2, 3], [3, 2, 1]), -1.0)

if __name__ == "__main__":
    unittest.main()
