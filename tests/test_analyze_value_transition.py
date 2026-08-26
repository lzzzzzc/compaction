from contextlib import redirect_stdout
import csv
import io
import json
import os
import shutil
import unittest
from pathlib import Path

from scripts.analyze_value_transition import (
    _classify_selector_signal,
    _confirmation_article_support,
    _confirmation_hard_control_support,
    _layer_jump_scores,
    _mechanism_decision,
    main,
)


FROZEN = "frozen_vp_greedy_top32"


def transition_row(
    layer,
    start,
    jump,
    *,
    selector=FROZEN,
    regime="shared_beta",
    p_full=0.01,
    value_tax=0.01,
):
    return {
        "record_level": "layer_transition_summary",
        "cohort": "discovery",
        "layer_id": layer,
        "selector_id": selector,
        "beta_regime": regime,
        "from_budget": start,
        "to_budget": start + 1,
        "article_median_joint_tax_relative_test_jump": jump,
        "article_median_joint_tax_absolute_test_jump": jump / 10.0,
        "article_median_positive_head_fraction_joint_tax_relative_test_jump": 0.8,
        "article_median_p_full_relative_target": p_full,
        "article_median_shared_value_increment_absolute_fit_high": value_tax,
        "article_median_shared_value_increment_relative_fit_high": value_tax,
        "article_median_conditional_prefix_log10_condition_number": p_full * 100,
        "article_median_shapley_normalization_fraction": 0.7,
        "article_median_shapley_suffix_competition_fraction": 0.3,
        "article_median_valid_frozen_prefix_residual_penalty_test": p_full / 2,
    }


class ValueTransitionAnalysisTest(unittest.TestCase):
    def test_frozen_specific_gate_overrides_global_curve_correlation(self):
        self.assertEqual(
            _classify_selector_signal(
                frozen_pass=True,
                mass_pass=False,
                local_curve_spearman=0.95,
                paired_jump_difference=0.006,
            ),
            "frozen_specific_candidate",
        )

    def test_dense_jump_gate_rejects_grid_spacing_and_selects_real_layer(self):
        rows = []
        for layer in (16, 33):
            for start in range(2, 16):
                jump = 0.001
                if layer == 16 and start == 9:
                    jump = 0.02
                rows.append(transition_row(layer, start, jump))
        scores = {row["layer_id"]: row for row in _layer_jump_scores(rows, FROZEN)}
        self.assertTrue(scores[16]["passes_real_jump_gate"])
        self.assertEqual(scores[16]["best_from_budget"], 9)
        self.assertFalse(scores[33]["passes_real_jump_gate"])

    def test_mechanism_decision_uses_output_penalty_and_zero_beta_control(self):
        rows = []
        for index, start in enumerate((8, 9, 10, 11), start=1):
            shared = transition_row(
                16,
                start,
                0.01 * index,
                p_full=0.01 * index,
                value_tax=0.02 * index,
            )
            zero = transition_row(
                16,
                start,
                0.0,
                regime="zero_beta",
                p_full=0.006 * index,
                value_tax=0.0,
            )
            rows.extend((shared, zero))
        decision = _mechanism_decision(rows, FROZEN)
        self.assertAlmostEqual(
            decision["pfull_vs_shared_value_tax_fit_spearman"], 1.0
        )
        self.assertTrue(decision["mechanism_correlation_gate"])
        self.assertTrue(decision["conditioning_amplifier"])
        self.assertEqual(
            decision["mechanism_attribution"], "normalization_dominated"
        )
        self.assertEqual(
            decision["beta_boundary"],
            "intrinsic_softmax_key_geometry_supported",
        )

    def test_confirmation_requires_three_of_four_articles(self):
        selected = [{"layer_id": 16, "best_from_budget": 9, "best_to_budget": 10}]
        rows = []
        for article, value in enumerate((0.01, 0.02, -0.01, 0.03), start=1):
            rows.append(
                {
                    "sample_id": f"a{article}",
                    "dataset_index": article,
                    "layer_id": 16,
                    "selector_id": FROZEN,
                    "beta_regime": "shared_beta",
                    "from_budget": 9,
                    "to_budget": 10,
                    "seed_median_joint_tax_relative_test_jump": value,
                }
            )
        decision = _confirmation_article_support(rows, selected, FROZEN)
        self.assertTrue(decision["all_transition_hard_layers_confirmed"])

    def test_confirmation_pairs_hard_and_control_within_article(self):
        selected = [{"layer_id": 16, "best_from_budget": 9, "best_to_budget": 10}]
        rows = []
        for article, difference in enumerate((0.2, 0.1, -0.1, 0.3), start=1):
            common = {
                "sample_id": f"a{article}",
                "dataset_index": article,
                "selector_id": FROZEN,
                "beta_regime": "shared_beta",
                "from_budget": 9,
                "to_budget": 10,
            }
            rows.append(
                {
                    **common,
                    "layer_id": 16,
                    "seed_median_p_full_relative_target": 1.0 + difference,
                }
            )
            rows.append(
                {
                    **common,
                    "layer_id": 33,
                    "seed_median_p_full_relative_target": 1.0,
                }
            )
        decision = _confirmation_hard_control_support(
            rows,
            selected,
            33,
            FROZEN,
            "p_full_relative_target",
        )
        self.assertTrue(decision["all_transition_hard_layers_confirmed"])

    def test_main_writes_decision_and_exact_replication_command(self):
        root = Path(__file__).parent / f".value_transition_test_{os.getpid()}"
        root.mkdir()
        try:
            run_dir = root / "discovery"
            output_dir = run_dir / "analysis"
            run_dir.mkdir()
            config = {
                "value_transition_audit": True,
                "budgets": [2, 4, 6, 8, 12, 16],
                "evaluation_budgets": list(range(2, 17)),
                "normalized_budget_weights": [1 / 6] * 6,
                "selector_kinds": ["mass_omp", "frozen_vp"],
                "fit_modes": [
                    "independent_refit",
                    "shared_beta_only",
                    "shared_value_only",
                    "joint_shared_sum",
                ],
                "value_transition_beta_regimes": ["shared_beta", "zero_beta"],
                "arguments": {
                    "model_name": "/models/toy",
                    "dataset": "quality",
                    "questions_per_article": 3,
                    "question_seed": 0,
                    "query_config": "repeat",
                    "queries_per_kv_head": 2048,
                    "candidate_pool_size": 32,
                    "device": "cuda",
                    "dtype": "bfloat16",
                },
            }
            (run_dir / "run_config.json").write_text(
                json.dumps(config), encoding="utf-8"
            )
            dense = []
            transitions = []
            for layer in (16, 20, 33):
                for selector in ("mass_omp", FROZEN):
                    for budget in range(2, 17):
                        for mode in (
                            "independent_refit",
                            "shared_beta_only",
                            "shared_value_only",
                            "joint_shared_sum",
                        ):
                            dense.append(
                                {
                                    "sample_id": "a0",
                                    "dataset_index": 0,
                                    "layer_id": layer,
                                    "kv_head_id": 0,
                                    "fit_seed": 0,
                                    "selector_id": selector,
                                    "fit_mode": mode,
                                    "budget_tokens": budget,
                                    "joint_tax_relative_test": 0.001 * budget,
                                }
                            )
                    for regime in ("shared_beta", "zero_beta"):
                        for start in range(2, 16):
                            jump = 0.001
                            if selector == FROZEN and regime == "shared_beta":
                                if layer == 16 and start == 9:
                                    jump = 0.020
                                if layer == 20 and start == 10:
                                    jump = 0.015
                            row = transition_row(
                                layer,
                                start,
                                jump,
                                selector=selector,
                                regime=regime,
                                p_full=0.01 * (1 + start),
                                value_tax=0.02 * (1 + start),
                            )
                            row.update(
                                {
                                    "sample_id": "a0",
                                    "dataset_index": 0,
                                    "kv_head_id": 0,
                                    "fit_seed": 0,
                                    "joint_tax_relative_test_jump": jump,
                                    "joint_tax_absolute_test_jump": jump / 10,
                                    "p_full_relative_target": row[
                                        "article_median_p_full_relative_target"
                                    ],
                                    "shared_value_increment_absolute_fit_high": row[
                                        "article_median_shared_value_increment_absolute_fit_high"
                                    ],
                                    "shared_value_increment_relative_fit_high": row[
                                        "article_median_shared_value_increment_relative_fit_high"
                                    ],
                                    "conditional_prefix_log10_condition_number": row[
                                        "article_median_conditional_prefix_log10_condition_number"
                                    ],
                                    "shapley_normalization_fraction": 0.7,
                                    "shapley_suffix_competition_fraction": 0.3,
                                    "valid_frozen_prefix_residual_penalty_test": 0.001,
                                }
                            )
                            transitions.append(row)

            def write_csv(path, rows):
                fields = []
                for row in rows:
                    for field in row:
                        if field not in fields:
                            fields.append(field)
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            write_csv(run_dir / "dense_prefix_tax_records.csv", dense)
            write_csv(run_dir / "value_transition_records.csv", transitions)
            with redirect_stdout(io.StringIO()):
                exit_code = main(
                    [
                        "--discovery-run-dir",
                        str(run_dir),
                        "--output-dir",
                        str(output_dir),
                        "--skip-plots",
                    ]
                )
            self.assertEqual(exit_code, 0)
            replication = json.loads(
                (output_dir / "replication_plan.json").read_text(encoding="utf-8")
            )
            self.assertTrue(replication["run_confirmation"])
            self.assertEqual(replication["transition_hard_layers"], [16, 20])
            self.assertEqual(replication["control_layer"], 33)
            self.assertNotIn("\n+", replication["confirmation_command"])
            self.assertIn(
                "--budget-weights 1,1,1,1,1,1",
                replication["confirmation_command"],
            )
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
