import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import analyze_refit_stability as analyzer


def _write_rows(path, rows):
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class RefitStabilityAnalysisTest(unittest.TestCase):
    def test_segmented_model_and_article_cluster_bootstrap(self):
        curve = {}
        for budget in range(2, 13):
            log_budget = math.log(budget)
            if budget <= 6:
                curve[budget] = 4.0 - 1.4 * log_budget
            else:
                curve[budget] = (
                    4.0
                    - 1.4 * math.log(6)
                    - 0.08 * (log_budget - math.log(6))
                )
        self.assertTrue(analyzer.fit_transition_model(curve)["supports_transition"])

        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / "run"
            run_dir.mkdir()
            (run_dir / "run_config.json").write_text(
                json.dumps({"experiment": "omp_independent_refit_transition_stability"}),
                encoding="utf-8",
            )
            routing_rows = []
            value_rows = []
            budget_rows = []
            # Two Q-fit seeds per article ensure the analysis must cluster by
            # article rather than count four independent pseudo-articles.
            for article in range(2):
                for fit_seed in range(2):
                    for head in range(2):
                        for budget, value in curve.items():
                            row = {
                                "sample_id": f"a{article}", "dataset_index": article,
                                "fit_seed": fit_seed, "layer_id": 3, "kv_head_id": head,
                                "from_budget": budget, "to_budget": 12,
                                "pair_is_anchor": True, "pair_is_local": budget == 11,
                                "pair_kind": "anchor", "d_a_relative_frobenius": value,
                                "d_a_test_relative_frobenius": value,
                                "boundary_transition_estimate": False,
                            }
                            routing_rows.append(row)
                            value_rows.append({**row, "c_v_fit_relative_target": value * 0.7})
                            budget_rows.append({
                                "sample_id": f"a{article}", "dataset_index": article,
                                "fit_seed": fit_seed, "layer_id": 3, "kv_head_id": head,
                                "budget": budget, "residual_e_fit": value,
                            })
            _write_rows(run_dir / "routing_stability_records.csv", routing_rows)
            _write_rows(run_dir / "value_compatibility_records.csv", value_rows)
            _write_rows(run_dir / "budget_records.csv", budget_rows)
            output_dir = run_dir / "analysis"
            self.assertEqual(
                analyzer.main([
                    "--run-dir", str(run_dir), "--output-dir", str(output_dir),
                    "--bootstrap-samples", "20", "--bootstrap-seed", "0",
                ]),
                0,
            )
            self.assertTrue((output_dir / "stability_curves.csv").is_file())
            self.assertTrue((output_dir / "transition_model_summary.csv").is_file())
            self.assertTrue((output_dir / "pair_correlation_summary.csv").is_file())
            decision = json.loads(
                (output_dir / "transition_decision.json").read_text(encoding="utf-8")
            )
            self.assertIn("overall_transition_status", decision)
            layer = decision["layer_summaries"][0]
            self.assertEqual(layer["article_curve_count_a_max"], 2)
            self.assertEqual(layer["transition_status"], "joint_transition_candidate")


if __name__ == "__main__":
    unittest.main()
