import math
import unittest

import torch

from compaction.analysis.dual_budget_kv import TestQueryGroup, compact_design, teacher_output
from compaction.analysis.omp_response_spectrum import (
    ResponseSpectrumConfig,
    ResponseSpectrumProblem,
    _SupportFit,
    _fit_high_budget_beta_shared_value,
    _fit_shared_value,
    _projection_residual_from_factor,
    _response_gram_and_metrics,
    _response_greedy_order,
    _routing_projection_oracle,
    _routing_transition_records,
    run_omp_response_spectrum_audit,
)
from compaction.analysis.routing_diagnostics import heldout_routing_records
from scripts.run_omp_response_spectrum_audit import (
    _apply_mechanism_gate,
    build_parser,
)
import scripts.run_omp_response_spectrum_audit as runner


class FakeOMP:
    drop_key_beta_cutoff = None

    def __init__(self):
        self.order_calls = 0

    def get_full_selection_order(self, keys, queries, max_keys=None, attention_bias=None):
        del queries, attention_bias
        self.order_calls += 1
        return list(range(keys.shape[0] if max_keys is None else max_keys))

    def fit_beta_for_indices(self, keys, queries, selected_indices, attention_bias=None):
        del keys, queries, attention_bias
        return torch.zeros(len(selected_indices))


def make_problem(query_count=37):
    torch.manual_seed(123)
    return ResponseSpectrumProblem(
        sample_id="synthetic",
        layer_id=18,
        kv_head_id=0,
        full_k=torch.randn(6, 3),
        full_v=torch.randn(6, 2),
        q_fit=torch.randn(query_count, 3),
        test_query_groups=(
            TestQueryGroup(
                question_id="heldout",
                queries=torch.randn(1, 4, 3),
                query_head_indices=(0,),
            ),
        ),
    )


def explicit_response_gram(problem):
    keys, values, queries = problem.full_k, problem.full_v, problem.q_fit
    logits = queries @ keys.T / math.sqrt(keys.shape[1])
    alpha = torch.softmax(logits, dim=-1)
    output = alpha @ values
    log_p_raw = keys.square().sum(dim=1) / (2.0 * math.sqrt(keys.shape[1]))
    p = torch.softmax(log_p_raw, dim=0)
    a = alpha / p.unsqueeze(0)
    vmax = values.norm(dim=1).max()
    gamma_num = a.unsqueeze(-1) * (values.unsqueeze(0) - output.unsqueeze(1))
    gamma_den = vmax * (a - 1.0)
    gamma = torch.cat((gamma_num, gamma_den.unsqueeze(-1)), dim=-1)
    z = gamma * p.sqrt().view(1, -1, 1)
    flattened = z.permute(1, 0, 2).reshape(keys.shape[0], -1)
    return flattened @ flattened.T / queries.shape[0], gamma, p


class OMPResponseSpectrumTest(unittest.TestCase):
    def test_chunked_metrics_match_explicit_paper_covariance(self):
        problem = make_problem(37)
        config = ResponseSpectrumConfig(budgets=(1, 2, 3), response_query_chunk=16)
        supports = {1: [0], 2: [0, 1], 3: [0, 1, 2]}
        metrics, diagnostics, _ = _response_gram_and_metrics(problem, supports, config)
        gram, gamma, _ = explicit_response_gram(problem)
        eigenvalues = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0.0)
        tau_two = float(eigenvalues[2:].sum() / eigenvalues.sum())
        selected = torch.tensor([0, 1])
        h_ss = gram.index_select(0, selected).index_select(1, selected)
        h_sall = gram.index_select(0, selected)
        explained = float((h_sall * torch.linalg.lstsq(h_ss, h_sall).solution).sum())
        residual = (float(torch.diagonal(gram).sum()) - explained) / float(torch.diagonal(gram).sum())
        self.assertAlmostEqual(metrics[2]["intrinsic_spectral_tail_tau"], tau_two, places=5)
        self.assertAlmostEqual(metrics[2]["selected_response_residual"], residual, places=5)
        self.assertLess(diagnostics["response_barycenter_relative_norm"], 1e-5)

        # If standard alpha were used as a instead, the weighted response is not centered.
        wrong_weighted = gamma.new_zeros(gamma.shape[0], gamma.shape[-1])
        wrong_gamma_num = torch.softmax(problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1]), dim=-1).unsqueeze(-1) * (problem.full_v.unsqueeze(0) - (torch.softmax(problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1]), dim=-1) @ problem.full_v).unsqueeze(1))
        wrong_gamma_den = problem.full_v.norm(dim=1).max() * (torch.softmax(problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1]), dim=-1) - 1.0)
        wrong_weighted = torch.cat((wrong_gamma_num, wrong_gamma_den.unsqueeze(-1)), dim=-1).mean(dim=1)
        self.assertGreater(float(wrong_weighted.norm().item()), 1e-3)

    def test_chunk_sizes_match(self):
        problem = make_problem(37)
        supports = {1: [0], 2: [0, 1], 3: [0, 1, 2]}
        first, first_diag, _ = _response_gram_and_metrics(
            problem, supports, ResponseSpectrumConfig(budgets=(1, 2, 3), response_query_chunk=16)
        )
        second, second_diag, _ = _response_gram_and_metrics(
            problem, supports, ResponseSpectrumConfig(budgets=(1, 2, 3), response_query_chunk=32)
        )
        for budget in supports:
            for key in first[budget]:
                self.assertAlmostEqual(first[budget][key], second[budget][key], places=5)
        self.assertAlmostEqual(first_diag["response_barycenter_relative_norm"], second_diag["response_barycenter_relative_norm"], places=6)

    def test_response_greedy_beats_a_bad_original_token_order(self):
        # Columns 0 and 1 are coordinate axes, whereas column 2 is the best
        # first direction for explaining the complete response cloud.
        factor = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=torch.float64)
        config = ResponseSpectrumConfig(budgets=(1, 2), response_query_chunk=16)
        order = _response_greedy_order(factor, 2, config)
        self.assertEqual(order[0], 2)
        total_energy = float(factor.square().sum().item())
        greedy_residual = _projection_residual_from_factor(factor, order[:1], total_energy, config)
        bad_omp_residual = _projection_residual_from_factor(factor, [0], total_energy, config)
        self.assertLess(greedy_residual, bad_omp_residual)
        self.assertAlmostEqual(
            _projection_residual_from_factor(factor, order[:2], total_energy, config),
            0.0,
            places=12,
        )

    def test_end_to_end_runs_one_order_then_freezes_heldout(self):
        problem = make_problem(37)
        omp = FakeOMP()
        events = []
        result = run_omp_response_spectrum_audit(
            problem,
            omp,
            ResponseSpectrumConfig(budgets=(1, 2, 3), response_query_chunk=16, beta_max_iter=1),
            events.append,
        )
        self.assertEqual(omp.order_calls, 1)
        self.assertEqual(len(result.state_records), 3)
        self.assertEqual(result.routing_transition_records, [])
        self.assertTrue(all(row["heldout_after_qfit_frozen"] for row in result.state_records))
        self.assertTrue(all("selection_excess_response_residual" in row for row in result.state_records))
        self.assertTrue(all("response_greedy_response_residual" in row for row in result.state_records))
        self.assertTrue(all("response_greedy_fit_sse" not in row for row in result.state_records))
        self.assertFalse(result.diagnostics["tensor_artifacts_saved"])
        stages = [event["stage"] for event in events]
        self.assertIn("omp_selection_start", stages)
        self.assertIn("response_gram_chunk", stages)
        self.assertIn("response_eigendecomposition_start", stages)
        self.assertIn("budget_refit_complete", stages)
        self.assertIn("budget_validation_complete", stages)

    def test_response_greedy_refit_is_paired_and_all_fits_precede_heldout(self):
        problem = make_problem(37)
        omp = FakeOMP()
        events = []
        config = ResponseSpectrumConfig(
            budgets=(1, 2, 3),
            response_query_chunk=16,
            beta_max_iter=1,
            refit_response_greedy=True,
            fit_shared_value=True,
            fit_high_budget_beta_shared_value=True,
            routing_transition_pairs=((1, 2), (2, 3)),
        )
        result = run_omp_response_spectrum_audit(
            problem,
            omp,
            config,
            events.append,
        )
        self.assertEqual(omp.order_calls, 1)
        self.assertTrue(all(row["response_greedy_heldout_after_qfit_frozen"] for row in result.state_records))
        self.assertTrue(all(row["response_greedy_shared_value_heldout_after_qfit_frozen"] for row in result.state_records))
        self.assertTrue(all(row["high_budget_beta_shared_value_heldout_after_qfit_frozen"] for row in result.state_records))
        self.assertTrue(all(row["response_greedy_high_budget_beta_shared_value_heldout_after_qfit_frozen"] for row in result.state_records))
        self.assertTrue(all(row["response_greedy_fit_sse"] >= 0.0 for row in result.state_records))
        self.assertTrue(all(row["response_greedy_validation_sse"] >= 0.0 for row in result.state_records))
        self.assertEqual(len(result.comparison_records), 2 * len(config.budgets))
        self.assertEqual(len(result.routing_diagnostics), 2 * len(config.budgets))
        self.assertTrue(all(row["evaluation_split"] == "q_test" for row in result.comparison_records))
        self.assertTrue(all("r_resp_fit" in row and "r_resp_test" in row for row in result.comparison_records))
        self.assertTrue(all("delta_norm_y" in row for row in result.routing_diagnostics))
        self.assertEqual(len(result.routing_transition_records), 4)
        self.assertEqual(
            {(row["selection_method"], row["from_budget"], row["to_budget"])
             for row in result.routing_transition_records},
            {("omp", 1, 2), ("omp", 2, 3), ("response_greedy", 1, 2), ("response_greedy", 2, 3)},
        )
        self.assertTrue(all(
            row["routing_decomposition_relative_error"] <= 1e-8
            for row in result.routing_transition_records
        ))
        stages = [event["stage"] for event in events]
        last_refit = max(
            index for index, stage in enumerate(stages)
            if stage in {
                "budget_refit_complete",
                "response_greedy_budget_refit_complete",
                "shared_value_fit_complete",
                "high_budget_beta_shared_value_fit_complete",
            }
        )
        first_validation = min(
            index for index, stage in enumerate(stages)
            if stage.endswith("validation_start")
        )
        self.assertLess(last_refit, first_validation)
        self.assertLess(
            max(index for index, stage in enumerate(stages) if stage == "routing_transition_complete"),
            first_validation,
        )

    def test_routing_diagnostic_uses_full_scale_b_and_query_equal_mass(self):
        problem = make_problem(37)
        rows = heldout_routing_records(
            sample_id=problem.sample_id,
            layer_id=problem.layer_id,
            kv_head_id=problem.kv_head_id,
            method_id="omp",
            method="OMP",
            budget_index=0,
            budget_tokens=1,
            full_k=problem.full_k,
            full_v=problem.full_v,
            test_query_groups=problem.test_query_groups,
            indices=(0,),
            beta=torch.zeros(1),
            deployed_value=problem.full_v[:1],
            epsilon=1e-12,
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertGreaterEqual(row["e_mass_query_equal"], 0.0)
        self.assertGreaterEqual(row["e_mass_zfull_squared_weighted"], 0.0)
        self.assertLess(row["max_abs_b_row_sum_minus_m"], 1e-5)
        self.assertLess(row["max_abs_a_row_sum_minus_one"], 1e-5)
        self.assertLess(row["max_abs_a_minus_m_inverse_b"], 1e-5)
        self.assertTrue(math.isfinite(row["delta_norm_y"]))
        self.assertTrue(math.isfinite(row["l_deploy_test"]))

    def test_mechanism_gate_freezes_response_greedy_protocol(self):
        args = build_parser().parse_args([
            "--output-dir", "out", "--mechanism-gate", "--budgets", "1,2",
            "--fit-seed", "9", "--query-config", "self-study",
        ])
        _apply_mechanism_gate(args)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.fit_seed, 0)
        self.assertEqual(args.query_config, "repeat")
        self.assertEqual(args.budgets, (4, 8, 16, 32))
        self.assertTrue(args.refit_response_greedy)

    def test_routing_transition_uses_new_beta_tail_and_oracle_rank_cutoff(self):
        problem = make_problem(23)
        target = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        config = ResponseSpectrumConfig(
            budgets=(1, 2),
            response_query_chunk=16,
            refit_response_greedy=True,
            routing_transition_pairs=((1, 2),),
        )
        supports = {1: (0,), 2: (0, 1)}
        old_beta = torch.tensor([0.25])
        full_beta = torch.tensor([-0.40, 0.75])
        fits = {
            1: _SupportFit((0,), old_beta, torch.zeros(1, 2), 0.0, {}, "test", []),
            2: _SupportFit((0, 1), full_beta, torch.zeros(2, 2), 0.0, {}, "test", []),
        }
        records = _routing_transition_records(
            problem, target, "test", supports, fits, config
        )
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertGreater(abs(record["beta_change_cost_sse"]), 1e-8)
        self.assertLess(record["routing_decomposition_relative_error"], 1e-10)

        queries = problem.q_fit.double()
        scale = math.sqrt(problem.full_k.shape[1])
        old_logits = queries @ problem.full_k[:1].double().T / scale + old_beta.double()
        old_log_z = torch.logsumexp(old_logits, dim=1, keepdim=True)
        appended_ratio = torch.exp(
            queries @ problem.full_k[1:2].double().T / scale + full_beta[1:].double() - old_log_z
        )
        expected_normalized = torch.cat(
            (torch.ones_like(old_logits), appended_ratio), dim=1
        ) / (1.0 + appended_ratio)
        expected = _routing_projection_oracle(expected_normalized, target, config).loss
        self.assertAlmostEqual(record["routing_loss_normalized_sse"], expected, places=9)

        rank_one_routing = torch.full((5, 2), 0.5)
        rank_one_target = torch.randn(5, 3)
        oracle = _routing_projection_oracle(rank_one_routing, rank_one_target, config)
        self.assertEqual(oracle.numerical_rank, 1)
        self.assertTrue(math.isfinite(oracle.condition_number))

    def test_response_greedy_refit_requires_greedy_order(self):
        with self.assertRaisesRegex(ValueError, "requires response-greedy ordering"):
            ResponseSpectrumConfig(
                budgets=(1,),
                response_query_chunk=16,
                run_response_greedy=False,
                refit_response_greedy=True,
            )

    def test_shared_value_uses_stacked_per_budget_beta_designs(self):
        problem = make_problem(37)
        omp = FakeOMP()
        events = []
        config = ResponseSpectrumConfig(
            budgets=(1, 2, 3),
            response_query_chunk=16,
            beta_max_iter=1,
            fit_shared_value=True,
        )
        fits = {
            budget: _SupportFit(
                indices=tuple(range(budget)),
                beta=torch.zeros(budget),
                value=torch.empty(budget, problem.full_v.shape[1]),
                fit_sse=0.0,
                initial_losses={},
                best_initialization="test",
                optimization_records=[],
            )
            for budget in config.budgets
        }
        target = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        designs = {
            budget: compact_design(
                problem.q_fit, problem.full_k[:budget], torch.zeros(budget)
            )
            for budget in config.budgets
        }
        shared = _fit_shared_value(
            problem,
            {budget: tuple(range(budget)) for budget in config.budgets},
            fits,
            target,
            float(target.double().square().sum().item()),
            config,
        )
        stacked_design = torch.cat([
            torch.nn.functional.pad(designs[budget], (0, config.budgets[-1] - budget))
            for budget in config.budgets
        ])
        expected_value = torch.linalg.lstsq(
            stacked_design, torch.cat([target for _ in config.budgets])
        ).solution
        for budget in config.budgets:
            expected_sse = float(
                (designs[budget] @ expected_value[:budget] - target).double().square().sum().item()
            )
            self.assertAlmostEqual(shared.fit_sse_by_budget[budget], expected_sse, places=5)

        result = run_omp_response_spectrum_audit(problem, omp, config, events.append)
        for record in result.state_records:
            self.assertGreaterEqual(record["shared_value_fit_sse"] + 1e-5, record["fit_sse"])
            self.assertTrue(record["shared_value_heldout_after_qfit_frozen"])
            self.assertGreaterEqual(record["shared_value_validation_sse"], 0.0)
        self.assertEqual(omp.order_calls, 1)
        stages = [event["stage"] for event in events]
        self.assertIn("shared_value_fit_complete", stages)
        last_qfit = max(
            index for index, stage in enumerate(stages)
            if stage in {"budget_refit_complete", "shared_value_fit_complete"}
        )
        first_validation = min(
            index for index, stage in enumerate(stages)
            if stage.endswith("validation_start")
        )
        self.assertLess(last_qfit, first_validation)

    def test_shared_value_requires_multiple_budgets(self):
        with self.assertRaisesRegex(ValueError, "at least two budgets"):
            ResponseSpectrumConfig(
                budgets=(1,), response_query_chunk=16, fit_shared_value=True
            )

    def test_high_budget_beta_shared_value_uses_exact_anchor_prefix(self):
        problem = make_problem(37)
        config = ResponseSpectrumConfig(
            budgets=(1, 2, 3),
            response_query_chunk=16,
            refit_response_greedy=True,
            fit_high_budget_beta_shared_value=True,
        )
        target = teacher_output(problem.q_fit, problem.full_k, problem.full_v)
        high_beta = torch.tensor([0.7, -0.3, 0.2])
        fits = {
            1: _SupportFit((0,), torch.tensor([-4.0]), torch.empty(1, 2), 0.0, {}, "test", []),
            2: _SupportFit((0, 1), torch.tensor([3.0, 5.0]), torch.empty(2, 2), 0.0, {}, "test", []),
            3: _SupportFit((0, 1, 2), high_beta, torch.empty(3, 2), 0.0, {}, "test", []),
        }
        supports = {budget: tuple(range(budget)) for budget in config.budgets}
        anchored = _fit_high_budget_beta_shared_value(
            problem,
            supports,
            fits,
            target,
            float(target.double().square().sum().item()),
            config,
        )
        self.assertTrue(torch.equal(anchored.beta_by_budget[1], high_beta[:1]))
        self.assertTrue(torch.equal(anchored.beta_by_budget[2], high_beta[:2]))
        designs = {
            budget: compact_design(problem.q_fit, problem.full_k[:budget], high_beta[:budget])
            for budget in config.budgets
        }
        stacked_design = torch.cat([
            torch.nn.functional.pad(designs[budget], (0, config.budgets[-1] - budget))
            for budget in config.budgets
        ])
        expected_value = torch.linalg.lstsq(
            stacked_design, torch.cat([target for _ in config.budgets])
        ).solution
        for budget in config.budgets:
            expected_sse = float(
                (designs[budget] @ expected_value[:budget] - target).double().square().sum().item()
            )
            self.assertAlmostEqual(
                anchored.shared_value_fit.fit_sse_by_budget[budget], expected_sse, places=5
            )

    def test_high_budget_beta_shared_value_requires_response_greedy_refit(self):
        with self.assertRaisesRegex(ValueError, "requires paired response-greedy refit"):
            ResponseSpectrumConfig(
                budgets=(1, 2),
                response_query_chunk=16,
                fit_high_budget_beta_shared_value=True,
            )


class OMPResponseSpectrumRunnerTest(unittest.TestCase):
    def test_parser_defaults_lock_full_response_audit(self):
        args = runner.build_parser().parse_args(["--output-dir", "out"])
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, (0,))
        self.assertEqual(args.budgets[-1], 656)
        self.assertEqual(args.queries_per_kv_head, 2048)
        self.assertEqual(args.response_query_chunk, 32)
        self.assertFalse(args.refit_response_greedy)
        self.assertFalse(args.fit_shared_value)
        self.assertFalse(args.fit_high_budget_beta_shared_value)
        self.assertEqual(args.routing_transition_pairs, ())
        runner._validate_args(args)

    def test_parser_rejects_refit_when_response_greedy_is_skipped(self):
        args = runner.build_parser().parse_args([
            "--output-dir", "out", "--refit-response-greedy", "--skip-response-greedy",
        ])
        with self.assertRaisesRegex(ValueError, "requires Response-Greedy"):
            runner._validate_args(args)

    def test_parser_rejects_single_budget_shared_value_fit(self):
        args = runner.build_parser().parse_args([
            "--output-dir", "out", "--budgets", "4", "--fit-shared-value",
        ])
        with self.assertRaisesRegex(ValueError, "at least two budgets"):
            runner._validate_args(args)

    def test_parser_requires_response_greedy_refit_for_high_beta_shared_value(self):
        args = runner.build_parser().parse_args([
            "--output-dir", "out", "--fit-high-budget-beta-shared-value",
        ])
        with self.assertRaisesRegex(ValueError, "requires --refit-response-greedy"):
            runner._validate_args(args)

    def test_parser_validates_routing_transition_pairs(self):
        args = runner.build_parser().parse_args([
            "--output-dir", "out", "--budgets", "4,8", "--routing-transition-pairs", "4:8",
        ])
        with self.assertRaisesRegex(ValueError, "requires --refit-response-greedy"):
            runner._validate_args(args)
        args = runner.build_parser().parse_args([
            "--output-dir", "out", "--budgets", "4,8", "--routing-transition-pairs", "4:8",
            "--refit-response-greedy",
        ])
        runner._validate_args(args)


if __name__ == "__main__":
    unittest.main()
