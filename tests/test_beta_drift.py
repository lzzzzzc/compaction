import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.beta_drift import (
    BetaDriftConfig,
    BetaMassProblem,
    OracleCheckpoint,
    analyze_beta_sharing,
    analyze_drift_vector,
    budget_checkpoints,
    classify_structure,
    run_beta_drift_analysis,
    solve_clamped_lstsq,
    summarize_beta_sharing,
    summarize_low_rank,
)
from scripts.run_beta_drift import (
    BUDGET_SUMMARY_FIELDS,
    CHECKPOINT_FIELDS,
    DRIFT_VALUE_FIELDS,
    _build_overview,
    _select_beta_layers,
    build_parser,
)


def _diagnostics(relative_residual=0.01):
    return {
        "solver_mode": "clamped_lstsq",
        "raw_lstsq_relative_residual": relative_residual,
        "clamped_relative_residual": relative_residual,
        "raw_lstsq_squared_residual": relative_residual**2,
        "clamped_squared_residual": relative_residual**2,
        "clamp_squared_residual_penalty": 0.0,
        "lower_clamped_count": 0,
        "lower_clamped_fraction": 0.0,
        "upper_clamped_count": 0,
        "upper_clamped_fraction": 0.0,
        "free_weight_count": 0,
        "free_weight_fraction": 1.0,
    }


def _checkpoint(
    budget,
    beta,
    indices=None,
    lower_clamped=None,
    upper_clamped=None,
):
    beta = torch.as_tensor(beta, dtype=torch.float32)
    if indices is None:
        indices = list(range(budget))
    weights = torch.exp(beta)
    raw_weights = weights.clone()
    lower = torch.zeros(budget, dtype=torch.bool)
    upper = torch.zeros(budget, dtype=torch.bool)
    if lower_clamped:
        lower[list(lower_clamped)] = True
        raw_weights[lower] = -1.0
        weights[lower] = 1e-12
        beta[lower] = torch.log(torch.tensor(1e-12))
    if upper_clamped:
        upper[list(upper_clamped)] = True
        raw_weights[upper] = weights[upper] + 1.0
    diagnostics = _diagnostics()
    diagnostics.update(
        {
            "lower_clamped_count": int(lower.sum().item()),
            "lower_clamped_fraction": float(lower.float().mean().item()),
            "upper_clamped_count": int(upper.sum().item()),
            "upper_clamped_fraction": float(upper.float().mean().item()),
            "free_weight_count": int((~(lower | upper)).sum().item()),
            "free_weight_fraction": float((~(lower | upper)).float().mean().item()),
        }
    )
    return OracleCheckpoint(
        budget=budget,
        indices=list(indices),
        beta=beta,
        weights=weights,
        raw_lstsq_weights=raw_weights,
        lower_clamped=lower,
        upper_clamped=upper,
        solver_diagnostics=diagnostics,
    )


def _analyze(current, following, config, noise=1e-6):
    exp_scores = torch.eye(following.budget, dtype=torch.float32)
    target = torch.ones(following.budget, dtype=torch.float32)
    return analyze_drift_vector(
        current,
        following,
        config,
        exp_scores=exp_scores,
        target=target,
        noise_rms_p95=noise,
    )


class ClampedLstsqSolverTest(unittest.TestCase):
    def test_negative_lstsq_coordinate_is_only_clamped_not_reoptimized(self):
        design = torch.tensor([[1.0, 1.0], [1.0, 2.0]])
        target = torch.tensor([1.0, 0.0])
        weights, raw, lower, upper, diagnostics = solve_clamped_lstsq(
            design,
            target,
            lower_bound=1e-12,
            upper_bound=None,
        )
        self.assertTrue(torch.allclose(raw, torch.tensor([2.0, -1.0]), atol=1e-5))
        self.assertTrue(torch.allclose(weights, torch.tensor([2.0, 1e-12]), atol=1e-5))
        self.assertEqual(lower.tolist(), [False, True])
        self.assertEqual(upper.tolist(), [False, False])
        self.assertEqual(diagnostics["solver_mode"], "clamped_lstsq")
        # A true NNLS reoptimization would move the first coordinate to 0.5.
        self.assertGreater(abs(float(weights[0].item()) - 0.5), 1.0)

    def test_lower_and_upper_clamps_are_reported(self):
        weights, raw, lower, upper, diagnostics = solve_clamped_lstsq(
            torch.eye(3),
            torch.tensor([-1.0, 0.5, 3.0]),
            lower_bound=0.1,
            upper_bound=2.0,
        )
        self.assertTrue(torch.allclose(raw, torch.tensor([-1.0, 0.5, 3.0])))
        self.assertTrue(torch.allclose(weights, torch.tensor([0.1, 0.5, 2.0])))
        self.assertEqual(lower.tolist(), [True, False, False])
        self.assertEqual(upper.tolist(), [False, False, True])
        self.assertEqual(diagnostics["free_weight_count"], 1)
        self.assertGreater(diagnostics["clamp_squared_residual_penalty"], 0.0)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "target contains"):
            solve_clamped_lstsq(
                torch.eye(2),
                torch.tensor([float("nan"), 1.0]),
                lower_bound=1e-12,
                upper_bound=None,
            )

    def test_lstsq_failure_has_no_iterative_fallback(self):
        with mock.patch("torch.linalg.lstsq", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                solve_clamped_lstsq(
                    torch.eye(2),
                    torch.ones(2),
                    lower_bound=1e-12,
                    upper_bound=None,
                )


class BetaDriftMetricTest(unittest.TestCase):
    def setUp(self):
        self.config = BetaDriftConfig(
            block_size=2,
            min_budget=2,
            max_budget=8,
            budget_step=2,
            noise_bootstrap_samples=0,
        )

    def test_budget_checkpoints_cap_at_available_tokens(self):
        self.assertEqual(budget_checkpoints(7, self.config), (2, 4, 6))
        self.assertEqual(budget_checkpoints(1, self.config), ())

    def test_ratio_budgets_match_m8_rounding(self):
        config = BetaDriftConfig(
            budget_ratios=(0.05, 0.0625, 0.075, 0.0875, 0.10),
            noise_bootstrap_samples=0,
        )
        self.assertEqual(
            budget_checkpoints(4096, config),
            (205, 256, 307, 358, 410),
        )

    def test_ratio_budgets_reject_rounding_collisions(self):
        config = BetaDriftConfig(
            budget_ratios=(0.05, 0.0625, 0.075, 0.0875, 0.10),
            noise_bootstrap_samples=0,
        )
        with self.assertRaisesRegex(ValueError, "strictly increasing token budgets"):
            budget_checkpoints(10, config)

    def test_ratio_configuration_must_be_strictly_increasing(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            BetaDriftConfig(budget_ratios=(0.10, 0.05))

    def test_zero_drift_is_no_change(self):
        current = _checkpoint(2, [0.2, -0.1])
        following = _checkpoint(4, [0.2, -0.1, 0.0, 0.0])
        summary, _, _ = _analyze(current, following, self.config)
        self.assertEqual(classify_structure(summary, self.config), "no_change")

    def test_constant_drift_is_common_shift(self):
        current = _checkpoint(2, [0.2, -0.1])
        following = _checkpoint(4, [0.7, 0.4, 0.0, 0.0])
        summary, _, _ = _analyze(current, following, self.config)
        self.assertAlmostEqual(summary["shift_energy_ratio"], 1.0, places=6)
        self.assertEqual(classify_structure(summary, self.config), "common_shift")

    def test_piecewise_constant_drift_is_block_change(self):
        config = BetaDriftConfig(
            block_size=2,
            min_budget=4,
            max_budget=6,
            budget_step=2,
            noise_bootstrap_samples=0,
        )
        current = _checkpoint(4, [0.0, 0.0, 0.0, 0.0])
        following = _checkpoint(6, [1.0, 1.0, -1.0, -1.0, 0.0, 0.0])
        summary, _, blocks = _analyze(current, following, config)
        self.assertEqual(len(blocks), 2)
        self.assertAlmostEqual(summary["block_r2"], 1.0, places=6)
        self.assertEqual(classify_structure(summary, config), "block_change")

    def test_support_mismatch_is_rejected(self):
        current = _checkpoint(2, [0.0, 0.0], indices=[0, 1])
        following = _checkpoint(4, [0.0] * 4, indices=[1, 0, 2, 3])
        with self.assertRaisesRegex(ValueError, "support prefix"):
            _analyze(current, following, self.config, noise=0.0)

    def test_clamp_boundary_takes_precedence(self):
        summary = {
            "support_prefix_equal": True,
            "beta_finite": True,
            "weight_floor_fraction": 0.25,
        }
        self.assertEqual(
            classify_structure(summary, self.config),
            "boundary_or_clamp_dominated",
        )

    def test_non_finite_beta_is_marked_boundary_dominated(self):
        current = _checkpoint(2, [0.0, 0.0])
        following = _checkpoint(4, [float("inf"), 0.0, 0.0, 0.0])
        summary, _, _ = _analyze(current, following, self.config, noise=0.0)
        self.assertEqual(
            classify_structure(summary, self.config),
            "boundary_or_clamp_dominated",
        )

    def test_active_set_transition_metrics(self):
        current = _checkpoint(2, [0.0, 0.0], lower_clamped=[1])
        following = _checkpoint(4, [0.0] * 4, lower_clamped=[0, 3])
        summary, _, _ = _analyze(current, following, self.config)
        self.assertEqual(summary["active_retained_count"], 0)
        self.assertEqual(summary["active_dropped_count"], 1)
        self.assertEqual(summary["active_reactivated_count"], 1)
        self.assertEqual(summary["active_jaccard_old_prefix"], 0.0)
        self.assertEqual(summary["new_block_active_count"], 1)
        self.assertEqual(summary["new_block_active_fraction"], 0.5)

    def test_residual_decomposition_and_functional_metrics(self):
        current = _checkpoint(2, [0.0, 0.0])
        following = _checkpoint(4, [0.2, -0.1, 0.3, -0.2])
        summary, _, _ = _analyze(current, following, self.config)
        self.assertLess(summary["residual_decomposition_error"], 1e-12)
        self.assertGreater(summary["delta_weight_l2"], 0.0)
        self.assertGreater(summary["new_block_mass_relative_l2"], 0.0)

    def test_clamped_trajectory_may_worsen_residual(self):
        config = BetaDriftConfig(
            block_size=1,
            min_budget=1,
            max_budget=2,
            budget_step=1,
            noise_bootstrap_samples=0,
        )
        current = _checkpoint(1, [math_log(0.5)])
        following = _checkpoint(2, [math_log(2.0), 0.0], lower_clamped=[1])
        summary, _, _ = _analyze(current, following, config)
        self.assertTrue(summary["residual_worsened"])
        self.assertLess(summary["residual_squared_gain"], 0.0)

    def test_low_rank_summary_recovers_shared_two_direction_structure(self):
        first = torch.tensor([1.0, -1.0, 1.0, -1.0])
        second = torch.tensor([1.0, 1.0, -1.0, -1.0])
        rows = []
        for article in range(10):
            rows.append(
                {
                    "sample_id": f"article-{article}",
                    "m_r": 4,
                    "m_next": 6,
                    "weight_floor_fraction": 0.0,
                    "values": (article + 1) * first + (article % 3 - 1) * second,
                }
            )
        summary, lookup = summarize_low_rank(rows)
        self.assertEqual(len(summary), 1)
        self.assertGreater(summary[0]["rank2_energy"], 0.999)
        self.assertGreater(summary[0]["validation_rank4_energy"], 0.999)
        self.assertIs(summary[0], lookup[(4, 6)])

    def test_low_rank_summary_excludes_clamp_dominated_rows(self):
        rows = [
            {
                "sample_id": "clean",
                "m_r": 2,
                "m_next": 4,
                "weight_floor_fraction": 0.0,
                "values": torch.tensor([1.0, -1.0]),
            },
            {
                "sample_id": "clamped",
                "m_r": 2,
                "m_next": 4,
                "weight_floor_fraction": 0.5,
                "values": torch.tensor([100.0, -100.0]),
            },
        ]
        summary, _ = summarize_low_rank(rows, boundary_fraction_threshold=0.1)
        self.assertEqual(summary[0]["n_samples"], 1)
        self.assertEqual(summary[0]["n_excluded_clamp_samples"], 1)

    def test_unstructured_rule_requires_low_validation_energy(self):
        summary = {
            "support_prefix_equal": True,
            "beta_finite": True,
            "weight_floor_fraction": 0.0,
            "drift_rms": 1.0,
            "noise_rms_p95": 0.01,
            "shift_energy_ratio": 0.1,
            "centered_rms": 0.9,
            "num_old_blocks": 2,
            "block_r2": 0.2,
            "validation_rank4_energy": 0.5,
        }
        self.assertEqual(
            classify_structure(summary, self.config), "unstructured_change"
        )


def math_log(value):
    return float(torch.tensor(value).log().item())


class BetaDriftEndToEndTest(unittest.TestCase):
    def test_small_analysis_uses_one_prefix_order_and_no_values(self):
        q = torch.arange(36, dtype=torch.float32).reshape(12, 3) / 10
        full_k = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
            ]
        )
        problem = BetaMassProblem(
            sample_id="small",
            layer_id=0,
            kv_head_id=0,
            full_k=full_k,
            q_fit=q,
        )
        config = BetaDriftConfig(
            block_size=2,
            min_budget=2,
            max_budget=4,
            budget_step=2,
            noise_bootstrap_samples=0,
        )
        omp = OMPCompaction(
            nnls_iters=0,
            k_choice=1,
            nnls_interval=1,
            drop_key_beta_cutoff=None,
            progressive_schedule=None,
        )
        progress_messages = []
        with mock.patch.object(
            omp,
            "get_full_selection_order",
            wraps=omp.get_full_selection_order,
        ) as selection:
            result = run_beta_drift_analysis(
                problem, omp, config, progress=progress_messages.append
            )
        selection.assert_called_once()
        self.assertEqual(set(result.checkpoints), {2, 4})
        self.assertEqual(
            result.checkpoints[2].indices,
            result.checkpoints[4].indices[:2],
        )
        self.assertFalse(hasattr(result.checkpoints[2], "values"))
        self.assertEqual(len(result.budget_summary_rows), 2)
        self.assertEqual(len(result.summary_rows), 1)
        self.assertEqual(len(result.sharing_rows), 2)
        anchor = next(row for row in result.sharing_rows if row["is_anchor"])
        self.assertEqual(anchor["sharing_gap"], 0.0)
        self.assertEqual(anchor["beta_delta_l2"], 0.0)
        self.assertEqual(len(result.drift_value_rows), 2)
        self.assertEqual(progress_messages[0], "selecting OMP order up to budget 4")
        self.assertIn("budget 2 complete (1/2)", progress_messages)
        self.assertIn("transition 2->4 complete (1/1)", progress_messages)
        self.assertEqual(progress_messages[-1], "beta trajectory complete")

    def test_sharing_uses_maximum_beta_prefix_without_values(self):
        config = BetaDriftConfig(
            block_size=1,
            budget_ratios=(0.5, 1.0),
            noise_bootstrap_samples=0,
        )
        reference = _checkpoint(1, [math_log(1.0)])
        anchor = _checkpoint(2, [math_log(2.0), math_log(1.0)])
        rows = analyze_beta_sharing(
            {1: reference, 2: anchor},
            torch.eye(2),
            torch.ones(2),
            token_count=2,
            config=config,
        )
        low, high = rows
        self.assertAlmostEqual(low["reference_loss"], 0.5)
        self.assertAlmostEqual(low["shared_loss"], 1.0)
        self.assertAlmostEqual(low["sharing_gap"], 0.5)
        self.assertEqual(high["sharing_gap"], 0.0)
        self.assertEqual(low["beta_source"], "maximum_budget_prefix")

    def test_sharing_rejects_non_prefix_support(self):
        config = BetaDriftConfig(
            block_size=1,
            budget_ratios=(0.5, 1.0),
            noise_bootstrap_samples=0,
        )
        reference = _checkpoint(1, [0.0], indices=[1])
        anchor = _checkpoint(2, [0.0, 0.0], indices=[0, 1])
        with self.assertRaisesRegex(ValueError, "not an exact prefix"):
            analyze_beta_sharing(
                {1: reference, 2: anchor},
                torch.eye(2),
                torch.ones(2),
                token_count=2,
                config=config,
            )

    def test_analysis_rejects_too_few_qfit_rows_for_anchor(self):
        problem = BetaMassProblem(
            sample_id="small",
            layer_id=0,
            kv_head_id=0,
            full_k=torch.eye(4),
            q_fit=torch.eye(3, 4),
        )
        config = BetaDriftConfig(
            block_size=1,
            min_budget=2,
            max_budget=4,
            budget_step=2,
            noise_bootstrap_samples=0,
        )
        omp = OMPCompaction(nnls_iters=0)
        with self.assertRaisesRegex(ValueError, "q_fit has 3 queries"):
            run_beta_drift_analysis(problem, omp, config)

    def test_nonzero_omp_iterations_are_rejected(self):
        problem = BetaMassProblem(
            sample_id="small",
            layer_id=0,
            kv_head_id=0,
            full_k=torch.eye(3),
            q_fit=torch.eye(3),
        )
        config = BetaDriftConfig(
            block_size=1,
            min_budget=1,
            max_budget=2,
            budget_step=1,
            noise_bootstrap_samples=0,
        )
        omp = OMPCompaction(nnls_iters=1)
        with self.assertRaisesRegex(ValueError, "nnls_iters=0"):
            run_beta_drift_analysis(problem, omp, config)


class BetaDriftRunnerTest(unittest.TestCase):
    def test_cli_defaults_match_the_declared_experiment(self):
        args = build_parser().parse_args(["--output-dir", "logs/test"])
        self.assertEqual(args.block_size, 256)
        self.assertEqual(args.min_budget, 256)
        self.assertEqual(args.max_budget, 2048)
        self.assertEqual(args.budget_step, 256)
        self.assertEqual(args.query_config, "repeat")
        self.assertEqual(args.queries_per_kv_head, 50000)
        self.assertIsNone(args.budget_ratios)
        self.assertEqual(args.sharing_bootstrap_samples, 2000)
        self.assertFalse(hasattr(args, "oracle_max_iters"))
        self.assertFalse(hasattr(args, "oracle_tolerance"))
        self.assertFalse(hasattr(args, "questions_per_article"))
        self.assertFalse(hasattr(args, "selection_nnls_iters"))

    def test_cli_accepts_five_ratio_sharing_experiment(self):
        args = build_parser().parse_args(
            [
                "--budget-ratios",
                "0.05,0.0625,0.075,0.0875,0.10",
                "--output-dir",
                "logs/test",
            ]
        )
        self.assertEqual(
            args.budget_ratios,
            (0.05, 0.0625, 0.075, 0.0875, 0.10),
        )

    def test_output_schemas_expose_clamp_and_transition_fields(self):
        self.assertIn("raw_lstsq_weight", CHECKPOINT_FIELDS)
        self.assertIn("lower_clamped_fraction", BUDGET_SUMMARY_FIELDS)
        self.assertIn("clamp_squared_residual_penalty", BUDGET_SUMMARY_FIELDS)
        self.assertIn("delta_weight", DRIFT_VALUE_FIELDS)
        self.assertIn("active_transition", DRIFT_VALUE_FIELDS)
        self.assertNotIn("solver_converged", CHECKPOINT_FIELDS)

    def test_representative1_selects_the_middle_global_layer(self):
        self.assertEqual(_select_beta_layers("representative1", [0, 3, 6, 9]), [6])

    def test_overview_reports_label_fraction_and_metric_quantiles(self):
        rows = [
            {
                "m_r": 256,
                "m_next": 512,
                "structure_label": label,
                "drift_rms": value,
                "shift_energy_ratio": 0.5,
                "block_r2": 0.25,
                "validation_rank4_energy": 0.75,
                "active_retention": 0.8,
                "active_jaccard_old_prefix": 0.7,
                "delta_weight_relative_l2": 0.2,
                "old_mass_rerouting_relative_l2": 0.1,
                "new_block_mass_relative_l2": 0.3,
                "residual_squared_gain_normalized": 0.05,
                "residual_worsened": False,
            }
            for label, value in (("common_shift", 1.0), ("no_change", 3.0))
        ]
        overview = _build_overview(rows)
        overall = next(row for row in overview if row["scope"] == "overall")
        self.assertEqual(overall["n_records"], 2)
        self.assertEqual(overall["common_shift_fraction"], 0.5)
        self.assertEqual(overall["no_change_fraction"], 0.5)
        self.assertAlmostEqual(overall["drift_rms_p10"], 1.2)
        self.assertEqual(overall["residual_worsened_count"], 0)

    def test_sharing_summary_bootstraps_articles_and_is_reproducible(self):
        rows = []
        for article, gap in (("a", 1.0), ("b", 2.0), ("c", 3.0)):
            for head in range(2):
                rows.append(
                    {
                        "sample_id": article,
                        "kv_head_id": head,
                        "budget_ratio": 0.05,
                        "budget": 5,
                        "is_anchor": False,
                        "sharing_gap": gap,
                        "clamp_dominated": False,
                        "active_set_changed": False,
                        "boundary_transition": False,
                    }
                )
            rows.append(
                {
                    "sample_id": article,
                    "kv_head_id": 0,
                    "budget_ratio": 0.10,
                    "budget": 10,
                    "is_anchor": True,
                    "sharing_gap": 0.0,
                    "clamp_dominated": False,
                    "active_set_changed": False,
                    "boundary_transition": False,
                }
            )
        first, first_verdict = summarize_beta_sharing(
            rows, bootstrap_samples=100, bootstrap_seed=7
        )
        second, second_verdict = summarize_beta_sharing(
            rows, bootstrap_samples=100, bootstrap_seed=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first_verdict, second_verdict)
        low = next(row for row in first if row["budget_ratio"] == 0.05)
        self.assertEqual(low["n_articles"], 3)
        self.assertTrue(low["significantly_above_bootstrap_noise"])
        self.assertEqual(
            first_verdict["experiment_verdict"], "systematic_truncation_gap"
        )

    def test_zero_sharing_gap_is_classified_as_budget_invariant(self):
        rows = [
            {
                "sample_id": article,
                "budget_ratio": ratio,
                "budget": int(ratio * 100),
                "is_anchor": ratio == 0.10,
                "sharing_gap": 0.0,
                "clamp_dominated": False,
                "active_set_changed": False,
                "boundary_transition": False,
            }
            for article in ("a", "b")
            for ratio in (0.05, 0.0625, 0.075, 0.0875, 0.10)
        ]
        summary, verdict = summarize_beta_sharing(
            rows, bootstrap_samples=20, bootstrap_seed=0
        )
        self.assertEqual(len(summary), 5)
        self.assertEqual(
            verdict["experiment_verdict"], "approximate_budget_invariance"
        )

    def test_boundary_samples_take_precedence_over_systematic_gap(self):
        rows = [
            {
                "sample_id": article,
                "budget_ratio": ratio,
                "budget": int(ratio * 100),
                "is_anchor": ratio == 0.10,
                "sharing_gap": 0.0 if ratio == 0.10 else 0.10 - ratio,
                "clamp_dominated": ratio != 0.10,
                "active_set_changed": ratio != 0.10,
                "boundary_transition": ratio != 0.10,
            }
            for article in ("a", "b", "c")
            for ratio in (0.05, 0.075, 0.10)
        ]
        summary, verdict = summarize_beta_sharing(
            rows, bootstrap_samples=20, bootstrap_seed=0
        )
        lower = [row for row in summary if not row["is_anchor"]]
        self.assertTrue(all(row["boundary_gap_fraction"] == 1.0 for row in lower))
        self.assertEqual(
            verdict["experiment_verdict"], "boundary_transition_dominated"
        )


if __name__ == "__main__":
    unittest.main()
