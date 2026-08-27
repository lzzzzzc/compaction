import math
import unittest

from scripts import analyze_refit_stability as analyzer


class RefitStabilityAnalysisTest(unittest.TestCase):
    @staticmethod
    def _budgets():
        return (*range(2, 33), *range(36, 257, 4))

    @staticmethod
    def _roles(low, high):
        return {
            "pair_is_local1": 2 <= low <= 31 and high == low + 1,
            "pair_is_fixed_h4": high == low + 4,
            "pair_is_dyadic": high == 2 * low,
            "pair_is_anchor": high == 256,
        }

    def _synthetic_rows(self, value_for_budget):
        budgets = self._budgets()
        routing_rows = []
        value_rows = []
        budget_rows = []
        # Two seeds and two heads must collapse to two article clusters.
        for article in range(2):
            for fit_seed in range(2):
                for head in range(2):
                    for low_position, low in enumerate(budgets[:-1]):
                        for high in budgets[low_position + 1 :]:
                            roles = self._roles(low, high)
                            if not any(roles.values()):
                                continue
                            value = value_for_budget(low)
                            row = {
                                "sample_id": f"a{article}", "dataset_index": article,
                                "fit_seed": fit_seed, "layer_id": 3, "kv_head_id": head,
                                "from_budget": low, "to_budget": high,
                                "pair_kind": "+".join(name for name, enabled in roles.items() if enabled),
                                "d_beta_centered_rms": value * 0.25,
                                "d_a_relative_frobenius": value,
                                "d_a_test_relative_frobenius": value,
                                "boundary_transition_estimate": False,
                                "suffix_mass_mean": 0.2,
                                "old_routing_condition_number": 2.0,
                                **roles,
                            }
                            routing_rows.append(row)
                            value_rows.append({
                                **row,
                                "c_v_fit_relative_target": value * 0.7,
                                "c_prefix_fit_relative_target": value * 0.9,
                                "c_v_test_signed_relative_target": value * 0.6,
                            })
                    for budget in budgets:
                        budget_rows.append({
                            "sample_id": f"a{article}", "dataset_index": article,
                            "fit_seed": fit_seed, "layer_id": 3, "kv_head_id": head,
                            "budget": budget, "residual_e_fit": value_for_budget(budget),
                        })
        return routing_rows, value_rows, budget_rows

    def _run_analysis(self, value_for_budget, *, failure_count=0):
        routing_rows, value_rows, _ = self._synthetic_rows(value_for_budget)
        curves, per_layer = analyzer._build_stability_curves(routing_rows, value_rows)
        summaries = analyzer._analyze_layers(
            per_layer,
            routing_rows,
            bootstrap_samples=20,
            bootstrap_seed=0,
        )
        overall = analyzer._apply_run_completeness(
            summaries,
            failure_count=failure_count,
        )
        return {
            "overall_transition_status": overall,
            "layer_summaries": summaries,
            "curves": curves,
        }

    def test_three_scale_candidate_and_article_cluster_bootstrap(self):
        def curve(budget):
            if budget <= 40:
                return 10.0 - 1.4 * math.log(budget)
            return 10.0 - 1.4 * math.log(40) - 0.04 * (math.log(budget) - math.log(40))

        self.assertTrue(analyzer.fit_transition_model({budget: curve(budget) for budget in self._budgets()})["supports_transition"])
        decision = self._run_analysis(curve)
        self.assertEqual(decision["overall_transition_status"], "joint_transition_candidate")
        layer = decision["layer_summaries"][0]
        self.assertEqual(layer["article_curve_count_a_fixed_h4"], 2)
        self.assertEqual(layer["transition_status"], "joint_transition_candidate")
        self.assertIsNotNone(layer["candidate_b0_interval"])
        self.assertTrue(layer["a_fixed_h4_density_passed"])
        self.assertTrue(layer["v_dyadic_density_passed"])

    def test_density_sensitivity_vetoes_misaligned_breakpoint(self):
        def curve(budget):
            if budget <= 18:
                return 10.0 - 1.4 * math.log(budget)
            return 10.0 - 1.4 * math.log(18) - 0.03 * (math.log(budget) - math.log(18))

        decision = self._run_analysis(curve)
        layer = decision["layer_summaries"][0]
        self.assertEqual(layer["transition_status"], "heterogeneous_or_unresolved")
        self.assertTrue(layer["density_sensitivity_failed"])
        self.assertIsNone(layer["candidate_b0_interval"])

    def test_no_detected_transition_reports_late_magnitude_and_slope(self):
        decision = self._run_analysis(lambda _budget: 0.8)
        self.assertEqual(decision["overall_transition_status"], "no_detected_transition")
        layer = decision["layer_summaries"][0]
        self.assertEqual(layer["transition_status"], "no_detected_transition")
        self.assertIsNotNone(layer["a_fixed_h4_late_median"])
        # With max budget 256 the dyadic curve has only b=128 in the literal
        # b>=128 late window; report its magnitude, but do not invent a slope.
        self.assertEqual(layer["v_dyadic_late_budget_count"], 1)
        self.assertIsNone(layer["v_dyadic_late_log_b_slope"])
        self.assertNotIn("continuous_stability", str(layer))

    def test_numeric_failure_overrides_formal_decision(self):
        decision = self._run_analysis(lambda _budget: 0.8, failure_count=1)
        self.assertEqual(decision["overall_transition_status"], "incomplete_numeric")
        layer = decision["layer_summaries"][0]
        self.assertEqual(layer["transition_status"], "incomplete_numeric")
        self.assertEqual(layer["descriptive_transition_status"], "no_detected_transition")
        self.assertEqual(layer["formal_transition_status"], "incomplete_numeric")
        self.assertFalse(layer["formal_transition_eligible"])

    def test_unresolved_status_forces_routing_only_analysis_without_failure_file(self):
        routing_rows, value_rows, _ = self._synthetic_rows(lambda _budget: 0.8)
        unresolved = value_rows[0]
        for key in list(unresolved):
            if key.startswith(("c_v_", "c_a_", "c_prefix_", "decomposition_")):
                del unresolved[key]
        unresolved["value_metric_status"] = "numerically_unresolved"
        unresolved["value_failure_code"] = "numerically_unresolved"
        unresolved["value_failure_message"] = "synthetic projection conflict"
        unresolved_count = analyzer._unresolved_value_pair_count(value_rows)
        self.assertEqual(unresolved_count, 1)
        curves, per_layer = analyzer._build_stability_curves(
            routing_rows,
            value_rows,
            include_value_metrics=False,
        )
        summaries = analyzer._analyze_layers(
            per_layer,
            routing_rows,
            bootstrap_samples=20,
            bootstrap_seed=0,
            routing_only=True,
        )
        overall = analyzer._apply_run_completeness(
            summaries,
            failure_count=0,
            unresolved_value_pair_count=unresolved_count,
        )
        self.assertEqual(overall, "incomplete_numeric")
        layer = summaries[0]
        self.assertEqual(layer["transition_status"], "incomplete_numeric")
        self.assertTrue(layer["routing_descriptive_only"])
        self.assertIsNone(layer["candidate_b0_interval"])
        self.assertIn("routing_descriptive_status", layer)
        self.assertFalse(layer["formal_transition_eligible"])
        self.assertTrue(curves)
        self.assertIn("d_beta_fixed_h4", curves[0])
        self.assertIn("a_fixed_h4_fit", curves[0])
        self.assertNotIn("v_fixed_h4_fit", curves[0])
        correlation_row = analyzer._disabled_pair_correlation_rows(
            failure_count=0,
            unresolved_value_pair_count=unresolved_count,
            unresolved_failure_count=0,
        )[0]
        self.assertEqual(correlation_row["analysis_status"], "disabled_incomplete_numeric")
        self.assertNotIn("d_a_c_v_spearman", correlation_row)


if __name__ == "__main__":
    unittest.main()
