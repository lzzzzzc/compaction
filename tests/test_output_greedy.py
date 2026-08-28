import math
import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis import output_greedy as output_greedy_module
from compaction.analysis import vp_joint_budget as vp_joint_budget_module
from compaction.analysis.output_greedy import (
    HYBRID_FULL_GAIN_MIN_RELATIVE,
    MASS_METHOD_ID,
    OutputGreedyConfig,
    OutputGreedyProblem,
    TestQueryGroup,
    _continue_mass_omp_order,
    _candidate_scalar_weights_and_gates,
    _fit_mass_state,
    _fit_support,
    _frozen_vp_losses,
    _output_greedy_order,
    _post_refit_mass_greedy_order,
    _positive_dictionary,
    _rerouting_design,
    _rerouting_vp_losses,
    _resolve_vp_choice,
    build_hybrid_summary,
    build_mass_selector_gap_summary,
    build_output_greedy_paired_summary,
    build_two_step_lookahead_summary,
    build_vp_routing_summary,
    run_output_greedy_audit,
    select_mass_and_frozen_vp_orders,
    support_digest,
    tensor_digest,
    tensor_row_multiset_digest,
)
from compaction.analysis.dual_budget_kv import compact_design, pad_design, solve_value_lsq
from compaction.analysis.vp_joint_budget import (
    JOINT_FIT_MODES,
    JOINT_SELECTOR_KINDS,
    VPJointBudgetConfig,
    _frozen_prefix_penalty,
    _matrix_svd_stats,
    _projection_oracle,
    build_layer_budget_tax_summary,
    build_parameter_sharing_summary,
    build_selector_joint_summary,
    run_vp_joint_budget_experiment,
)
from scripts.run_multi_budget_kv import _select_layers
from scripts.run_output_greedy_audit import (
    _apply_mechanism_gate,
    _early_hybrid_gate,
    _gate_summary,
    _mass_selector_gap_gate,
    _vp_routing_gate,
    _vp_joint_budget_execution_summary,
    build_parser,
)


def make_omp() -> OMPCompaction:
    return OMPCompaction(
        nnls_iters=0,
        c2_method="lsq",
        c2_ridge_lambda=0.0,
        c2_solver="lstsq",
        c2_ridge_scale="fixed",
        k_choice=1,
        nnls_interval=1,
        use_abs_corr=False,
        normalize_exp_scores=False,
        drop_key_beta_cutoff=None,
        progressive_schedule=None,
    )


def make_problem(seed: int = 0, test_offset: float = 0.0) -> OutputGreedyProblem:
    generator = torch.Generator().manual_seed(seed)
    full_k = torch.randn(7, 3, generator=generator)
    full_v = torch.randn(7, 2, generator=generator)
    q_fit = torch.randn(12, 3, generator=generator)
    q_test = torch.randn(2, 5, 3, generator=generator) + test_offset
    return OutputGreedyProblem(
        sample_id="toy",
        layer_id=2,
        kv_head_id=1,
        full_k=full_k,
        full_v=full_v,
        q_fit=q_fit,
        test_query_groups=(
            TestQueryGroup(
                question_id="q0",
                queries=q_test,
                query_head_indices=(2, 3),
                last_question_token_index=4,
            ),
        ),
    )


class OutputGreedyCoreTest(unittest.TestCase):
    def test_qfit_multiset_digest_rejects_permutation_only_changes(self):
        qfit = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
        permuted = qfit[[2, 0, 1]]
        changed = qfit.clone()
        changed[0, 0] += 0.5
        self.assertNotEqual(tensor_digest(qfit), tensor_digest(permuted))
        self.assertEqual(
            tensor_row_multiset_digest(qfit),
            tensor_row_multiset_digest(permuted),
        )
        self.assertNotEqual(
            tensor_row_multiset_digest(qfit),
            tensor_row_multiset_digest(changed),
        )

    def test_output_choice_can_disagree_with_mass_best(self):
        dictionary = torch.tensor(
            [
                [1.0, 1.0, 4.0],
                [1.0, 2.0, 4.0],
                [1.0, 1.0, 1.0],
                [1.0, 2.0, 1.0],
            ]
        )
        target_mass = dictionary.sum(dim=1)
        target_output = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
        order, records = _output_greedy_order(
            dictionary,
            target_mass,
            target_output,
            first_key=0,
            maximum_budget=2,
            omp=make_omp(),
            config=OutputGreedyConfig(budgets=(2,), candidate_pool_size=2),
            progress=None,
        )
        self.assertEqual(order, (0, 1))
        mass_best = next(row for row in records if row["selected_by_mass"])
        output_best = next(row for row in records if row["selected_by_output"])
        self.assertEqual(mass_best["candidate_token_index"], 2)
        self.assertEqual(output_best["candidate_token_index"], 1)
        self.assertFalse(output_best["top1_agreement"])
        self.assertGreater(output_best["mass_to_output_regret"], 0.0)
        self.assertEqual(
            sum(row["selected_by_post_refit_mass"] for row in records), 1
        )
        self.assertTrue(
            all("candidate_post_refit_mass_relative_sse" in row for row in records)
        )

    def test_post_refit_mass_can_disagree_with_correlation_top1(self):
        dictionary = torch.tensor(
            [
                [1.2876813, 1.8047062, 1.5738028, 0.5278937, 0.6703159],
                [1.7597516, 0.1100041, 1.6603340, 1.6144319, 0.9890764],
                [0.6757616, 0.6290087, 0.5842522, 0.9456450, 1.0586417],
                [1.1516449, 1.9914505, 1.6060576, 1.2821405, 1.9790243],
                [0.5090865, 0.4044029, 1.2638253, 0.1834898, 0.1677925],
                [1.0782888, 0.9857914, 1.8426188, 1.2955298, 1.0768235],
            ]
        )
        target_mass = dictionary.sum(dim=1)
        config = OutputGreedyConfig(
            budgets=(4,),
            candidate_pool_size=4,
            include_post_refit_mass_greedy=True,
        )
        with mock.patch(
            "compaction.analysis.output_greedy.solve_value_lsq"
        ) as solve_value:
            order, records = _post_refit_mass_greedy_order(
                dictionary,
                target_mass,
                first_key=0,
                maximum_budget=4,
                omp=make_omp(),
                config=config,
                progress=None,
            )
        solve_value.assert_not_called()
        correlation = next(row for row in records if row["selected_by_correlation"])
        post_refit = next(
            row for row in records if row["selected_by_post_refit_mass"]
        )
        self.assertEqual(correlation["candidate_token_index"], 1)
        self.assertEqual(post_refit["candidate_token_index"], 4)
        self.assertEqual(order[:2], (0, 4))
        self.assertGreater(post_refit["local_post_refit_mass_improvement"], 0.0)
        self.assertFalse(post_refit["top1_agreement"])
        canonical, _ = _continue_mass_omp_order(
            dictionary, target_mass, (0,), 4, make_omp()
        )
        self.assertNotEqual(order[:2], canonical[:2])
        step_three = [row for row in records if row["step"] == 3]
        self.assertTrue(step_three)
        self.assertTrue(
            all(
                row["support_hash_before"] == support_digest(order[:2])
                for row in step_three
            )
        )
        self.assertTrue(
            all(
                row["support_hash_before"] != support_digest(canonical[:2])
                for row in step_three
            )
        )
        before = _fit_mass_state(
            dictionary, target_mass, (0,), make_omp(), 1e-12
        )
        after = _fit_mass_state(
            dictionary, target_mass, (0, 4), make_omp(), 1e-12
        )
        self.assertNotAlmostEqual(
            float(before.weights[0].item()),
            float(after.weights[0].item()),
            places=4,
        )

    def test_post_refit_mass_matches_omp_for_orthogonal_equal_norm_atoms(self):
        dictionary = torch.eye(5)
        target_mass = torch.tensor([1.0, 5.0, 4.0, 3.0, 2.0])
        omp_order, _ = _continue_mass_omp_order(
            dictionary, target_mass, (0,), 4, make_omp()
        )
        config = OutputGreedyConfig(
            budgets=(4,),
            candidate_pool_size=4,
            include_post_refit_mass_greedy=True,
        )
        post_refit_order, records = _post_refit_mass_greedy_order(
            dictionary,
            target_mass,
            first_key=0,
            maximum_budget=4,
            omp=make_omp(),
            config=config,
            progress=None,
        )
        self.assertEqual(post_refit_order, omp_order)
        self.assertTrue(
            all(
                row["candidate_post_refit_mass_relative_sse"]
                <= row["correlation_top1_post_refit_mass_relative_sse"] + 1e-12
                for row in records
                if row["selected_by_post_refit_mass"]
            )
        )

    def test_post_refit_mass_tie_breaks_by_token_index(self):
        dictionary = torch.eye(4)
        target_mass = torch.tensor([1.0, 2.0, 2.0, 0.5])
        config = OutputGreedyConfig(
            budgets=(2,),
            candidate_pool_size=3,
            include_post_refit_mass_greedy=True,
        )
        order, records = _post_refit_mass_greedy_order(
            dictionary,
            target_mass,
            first_key=0,
            maximum_budget=2,
            omp=make_omp(),
            config=config,
            progress=None,
        )
        by_token = {row["candidate_token_index"]: row for row in records}
        self.assertEqual(
            by_token[1]["candidate_post_refit_mass_relative_sse"],
            by_token[2]["candidate_post_refit_mass_relative_sse"],
        )
        self.assertEqual(order, (0, 1))
        self.assertEqual(by_token[1]["candidate_post_refit_mass_rank"], 1)
        self.assertEqual(by_token[2]["candidate_post_refit_mass_rank"], 2)
        self.assertTrue(by_token[1]["selected_by_post_refit_mass"])

    def test_post_refit_mass_order_ignores_values_and_heldout_queries(self):
        config = OutputGreedyConfig(
            budgets=(2, 3),
            candidate_pool_size=3,
            include_post_refit_mass_greedy=True,
        )
        first_problem = make_problem(23, 0.0)
        second_problem = make_problem(23, 9.0)
        second_problem.full_v = second_problem.full_v.flip(0) + 4.0
        first = run_output_greedy_audit(first_problem, make_omp(), config)
        second = run_output_greedy_audit(second_problem, make_omp(), config)
        baseline = run_output_greedy_audit(
            make_problem(23, 0.0),
            make_omp(),
            OutputGreedyConfig(budgets=(2, 3), candidate_pool_size=3),
        )
        method_id = config.post_refit_mass_method_id
        self.assertEqual(first.orders[method_id], second.orders[method_id])
        for budget in config.budgets:
            self.assertTrue(
                torch.equal(
                    first.states[(method_id, budget)].beta,
                    second.states[(method_id, budget)].beta,
                )
            )
        self.assertEqual(len(first.mass_refit_candidate_records), 2 * 3)
        self.assertEqual(len(first.candidate_records), len(baseline.candidate_records))
        self.assertEqual(len(first.trajectory_records), 3 * config.budgets[-1])
        self.assertTrue(
            all(
                row["value_solver"] == "not_used_during_selection"
                for row in first.mass_refit_candidate_records
            )
        )
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in first.mass_refit_candidate_records
                for value in row.values()
            )
        )
    def test_first_key_is_shared_and_orders_are_nested_unique(self):
        result = run_output_greedy_audit(
            make_problem(3),
            make_omp(),
            OutputGreedyConfig(budgets=(2, 3), candidate_pool_size=3),
        )
        output_id = next(
            method_id for method_id in result.orders if method_id != MASS_METHOD_ID
        )
        mass_order = result.orders[MASS_METHOD_ID]
        output_order = result.orders[output_id]
        self.assertEqual(mass_order[0], output_order[0])
        self.assertEqual(len(set(mass_order)), 3)
        self.assertEqual(len(set(output_order)), 3)
        self.assertEqual(len(result.candidate_records), 2 * 3)
        for step in (2, 3):
            rows = [row for row in result.candidate_records if row["step"] == step]
            self.assertEqual(sum(row["selected_by_mass"] for row in rows), 1)
            self.assertEqual(sum(row["selected_by_output"] for row in rows), 1)
        self.assertTrue(
            all(row["forced_shared_first_excluded"] for row in result.support_overlap)
        )

    def test_hybrid_prefix_reuse_tail_and_candidate_count(self):
        baseline = run_output_greedy_audit(
            make_problem(17),
            make_omp(),
            OutputGreedyConfig(budgets=(2, 3, 4), candidate_pool_size=3),
        )
        config = OutputGreedyConfig(
            budgets=(2, 3, 4), candidate_pool_size=3, hybrid_cutoffs=(2, 4)
        )
        result = run_output_greedy_audit(make_problem(17), make_omp(), config)
        output_order = result.orders[config.output_method_id]
        through_two = result.orders[config.hybrid_method_id(2)]
        through_four = result.orders[config.hybrid_method_id(4)]
        self.assertEqual(through_two[:2], output_order[:2])
        self.assertEqual(through_four, output_order)
        self.assertEqual(len(result.candidate_records), len(baseline.candidate_records))
        self.assertTrue(result.diagnostics["mass_continuation_matches_canonical"])
        self.assertEqual(
            len(result.trajectory_records),
            4 * config.budgets[-1],
        )
        tail = [
            row
            for row in result.trajectory_records
            if row["trajectory_method_id"] == config.hybrid_method_id(2)
            and row["step"] > 2
        ]
        self.assertTrue(tail)
        self.assertTrue(all(row["selection_rule"] == "mass_omp_tail" for row in tail))
        self.assertTrue(all(row["recomputed_from_current_support"] for row in tail))
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for row in result.trajectory_records
                for value in row.values()
            )
        )

    def test_mass_tail_recomputes_instead_of_splicing_canonical_suffix(self):
        dictionary = torch.tensor(
            [
                [1.0724611, 1.9058810, 0.3739033, 1.9024339, 0.6924798, 0.9043202],
                [1.6726349, 0.8774784, 1.1442280, 0.1523623, 1.5316749, 1.1224723],
                [0.7264903, 1.5980146, 0.6760702, 0.9616459, 0.3546792, 0.8659147],
                [0.4865650, 0.5983953, 1.5256929, 0.6327766, 1.0218629, 1.9634007],
                [1.9271487, 1.4771008, 1.1283311, 0.6260933, 0.4052388, 1.9428583],
                [1.0805303, 0.3201447, 1.2846305, 1.5756979, 1.2647063, 1.8428656],
            ]
        )
        target_mass = dictionary.sum(dim=1)
        canonical, _ = _continue_mass_omp_order(
            dictionary, target_mass, (5,), 5, make_omp()
        )
        alternate, tail = _continue_mass_omp_order(
            dictionary, target_mass, (5, 0), 5, make_omp()
        )
        spliced = (5, 0, *canonical[2:])
        self.assertEqual(canonical[0], 5)
        self.assertEqual(alternate[:2], (5, 0))
        self.assertNotEqual(alternate, spliced)
        self.assertEqual(tail[0]["support_size_before"], 2)
        self.assertTrue(tail[0]["recomputed_from_current_support"])

    def test_qtest_changes_do_not_change_support_beta_or_fit_value(self):
        config = OutputGreedyConfig(
            budgets=(2, 3), candidate_pool_size=3, hybrid_cutoffs=(2,)
        )
        first = run_output_greedy_audit(make_problem(5, 0.0), make_omp(), config)
        second = run_output_greedy_audit(make_problem(5, 7.0), make_omp(), config)
        self.assertEqual(first.orders, second.orders)
        for key in first.states:
            self.assertTrue(torch.equal(first.states[key].beta, second.states[key].beta))
            self.assertTrue(
                torch.allclose(
                    first.states[key].value,
                    second.states[key].value,
                    atol=1e-5,
                    rtol=1e-6,
                )
            )
        first_test = [row["l_output_test"] for row in first.method_records]
        second_test = [row["l_output_test"] for row in second.method_records]
        self.assertNotEqual(first_test, second_test)

    def test_routing_rows_normalize_and_lsq_matches_pseudoinverse_residual(self):
        problem = make_problem(7)
        dictionary, mass = _positive_dictionary(problem.q_fit, problem.full_k)
        target = (dictionary / mass.unsqueeze(1)) @ problem.full_v
        fit = _fit_support(
            dictionary, mass, target, (0, 2, 4), make_omp(), 1e-12
        )
        self.assertTrue(
            torch.allclose(
                fit.design.sum(dim=1),
                torch.ones(fit.design.shape[0]),
                atol=1e-6,
                rtol=1e-6,
            )
        )
        oracle_value = torch.linalg.pinv(fit.design) @ target
        oracle_residual = fit.design @ oracle_value - target
        oracle_loss = float(
            oracle_residual.double().square().sum().item()
            / target.double().square().sum().item()
        )
        self.assertAlmostEqual(fit.fit_relative_sse, oracle_loss, places=5)

    def test_test_loss_is_pooled_not_mean_of_group_ratios(self):
        problem = make_problem(11)
        result = run_output_greedy_audit(
            problem,
            make_omp(),
            OutputGreedyConfig(budgets=(2,), candidate_pool_size=3),
        )
        for row in result.method_records:
            self.assertAlmostEqual(
                row["l_output_test"],
                row["test_output_sse"] / row["test_target_sse"],
                places=10,
            )
            self.assertTrue(math.isfinite(row["output_cosine_similarity"]))

    def test_hybrid_config_rejects_invalid_cutoffs(self):
        for cutoffs in ((2, 2), (3, 2), (1,), (5,)):
            with self.assertRaises(ValueError):
                OutputGreedyConfig(
                    budgets=(2, 3, 4), candidate_pool_size=3, hybrid_cutoffs=cutoffs
                )

    def test_vp_scalar_fit_freezes_old_weights_and_builds_valid_gate(self):
        problem = make_problem(41)
        dictionary, target_mass = _positive_dictionary(problem.q_fit, problem.full_k)
        target_output = (dictionary / target_mass.unsqueeze(1)) @ problem.full_v.float()
        current = _fit_support(
            dictionary,
            target_mass,
            target_output,
            (0, 1),
            make_omp(),
            1e-12,
        )
        before = current.weights.clone()
        candidates = (2, 3)
        weights, gates, mass_losses = _candidate_scalar_weights_and_gates(
            dictionary,
            current,
            target_mass,
            candidates,
            make_omp(),
            1e-12,
        )
        compact = dictionary[:, [0, 1]] @ current.weights.float()
        residual = target_mass - compact
        expected = []
        for candidate in candidates:
            atom = dictionary[:, candidate]
            expected.append(
                max(
                    float((atom @ residual / atom.square().sum()).item()),
                    1e-12,
                )
            )
        self.assertTrue(
            torch.allclose(weights, torch.tensor(expected), atol=1e-6, rtol=1e-6)
        )
        self.assertTrue(torch.equal(current.weights, before))
        self.assertTrue(bool(((gates > 0) & (gates < 1)).all().item()))
        self.assertTrue(bool(torch.isfinite(mass_losses).all().item()))
        rerouted = _rerouting_design(current.design, gates[:, 0])
        self.assertTrue(
            torch.allclose(
                rerouted.sum(dim=1),
                torch.ones(rerouted.shape[0]),
                atol=1e-6,
                rtol=1e-6,
            )
        )

    def test_frozen_and_rerouting_vp_match_direct_lsq_and_can_disagree(self):
        x = torch.linspace(0.1, 0.9, 6)
        design = torch.stack((x, 1.0 - x), dim=1)
        gates = torch.tensor(
            [
                [0.5168301, 0.4931759],
                [0.2304336, 0.5890073],
                [0.0519593, 0.4440275],
                [0.0328916, 0.7493565],
                [0.6543508, 0.6563658],
                [0.7319494, 0.0221360],
            ]
        )
        target = torch.tensor(
            [-2.3250308, -0.2187917, -1.2459109, -0.7322674, -0.5442590, -0.3163002]
        ).unsqueeze(1)
        value = torch.linalg.lstsq(design, target).solution
        residual = design @ value - target
        current = mock.Mock(
            design=design,
            value=value,
            fit_sse=float(residual.double().square().sum().item()),
            fit_target_sse=float(target.double().square().sum().item()),
        )
        frozen_losses = _frozen_vp_losses(current, target, gates, 1e-12)
        rerouting_losses, rerouting_designs = _rerouting_vp_losses(
            current, target, gates, 1e-12
        )
        for position in range(2):
            frozen_design = torch.cat(
                (design, gates[:, position].unsqueeze(1)), dim=1
            )
            frozen_value = torch.linalg.lstsq(frozen_design, target).solution
            frozen_direct = float(
                (frozen_design @ frozen_value - target)
                .double()
                .square()
                .sum()
                .item()
                / target.double().square().sum().item()
            )
            rerouting_value = torch.linalg.lstsq(
                rerouting_designs[position], target
            ).solution
            rerouting_direct = float(
                (rerouting_designs[position] @ rerouting_value - target)
                .double()
                .square()
                .sum()
                .item()
                / target.double().square().sum().item()
            )
            self.assertAlmostEqual(frozen_losses[position], frozen_direct, places=5)
            self.assertAlmostEqual(
                rerouting_losses[position], rerouting_direct, places=5
            )
        self.assertLess(frozen_losses[0], frozen_losses[1])
        self.assertLess(rerouting_losses[1], rerouting_losses[0])

        one_column = torch.ones(6, 1)
        one_value = torch.linalg.lstsq(one_column, target).solution
        one_residual = one_column @ one_value - target
        one_current = mock.Mock(
            design=one_column,
            value=one_value,
            fit_sse=float(one_residual.double().square().sum().item()),
            fit_target_sse=float(target.double().square().sum().item()),
        )
        one_frozen = _frozen_vp_losses(one_current, target, gates, 1e-12)
        one_rerouting, _ = _rerouting_vp_losses(
            one_current, target, gates, 1e-12
        )
        self.assertTrue(
            all(
                math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-6)
                for left, right in zip(one_frozen, one_rerouting)
            )
        )

        tie_design = torch.ones(2, 1)
        chosen, _, ranks, _, near_tie, _, _, _ = _resolve_vp_choice(
            (2, 1),
            (0.5, 0.5),
            lambda position: tie_design,
            torch.tensor([[1.0], [0.0]]),
            OutputGreedyConfig(budgets=(2,), candidate_pool_size=2),
        )
        self.assertTrue(near_tie)
        self.assertEqual(chosen, 1)
        self.assertEqual(ranks[1], 1)

    def test_vp_paths_are_independent_fixed_budget_trajectories(self):
        config = OutputGreedyConfig(
            budgets=(2, 3, 4),
            candidate_pool_size=3,
            include_vp_routing=True,
        )
        result = run_output_greedy_audit(
            make_problem(47), make_omp(), config
        )
        baseline = run_output_greedy_audit(
            make_problem(47),
            make_omp(),
            OutputGreedyConfig(budgets=(2, 3, 4), candidate_pool_size=3),
        )
        self.assertEqual(len(result.method_records), 4 * 3)
        self.assertEqual(len(result.candidate_records), 3 * 3)
        self.assertEqual(len(result.mass_refit_candidate_records), 0)
        self.assertEqual(len(result.vp_candidate_records), 2 * 3 * 3)
        self.assertEqual(len(result.trajectory_records), 4 * 4)
        self.assertEqual(len(result.selector_timing_records), 3)
        self.assertEqual(
            result.orders[config.output_method_id],
            baseline.orders[config.output_method_id],
        )
        self.assertEqual(
            len(result.candidate_records), len(baseline.candidate_records)
        )
        self.assertEqual(
            set(result.orders),
            {
                MASS_METHOD_ID,
                config.frozen_vp_method_id,
                config.rerouting_vp_method_id,
                config.output_method_id,
            },
        )
        self.assertTrue(
            all(
                "candidate_frozen_vp_loss_fit" in row
                and "candidate_rerouting_vp_loss_fit" in row
                for row in result.candidate_records
            )
        )
        timing = {row["method_id"]: row for row in result.selector_timing_records}
        self.assertEqual(
            timing[config.frozen_vp_method_id]["candidate_value_lsq_count"], 0
        )
        self.assertEqual(
            timing[config.frozen_vp_method_id][
                "candidate_support_mass_refit_count"
            ],
            0,
        )
        self.assertEqual(
            timing[config.rerouting_vp_method_id]["candidate_value_lsq_count"],
            3 * 3,
        )
        self.assertEqual(
            timing[config.rerouting_vp_method_id][
                "candidate_support_mass_refit_count"
            ],
            0,
        )
        self.assertEqual(
            timing[config.frozen_vp_method_id][
                "post_selection_support_refit_count"
            ],
            3,
        )
        self.assertEqual(
            timing[config.rerouting_vp_method_id][
                "post_selection_support_refit_count"
            ],
            3,
        )
        self.assertTrue(
            all(
                row["selected_post_refit_output_loss_fit"] is not None
                for row in result.vp_candidate_records
                if row["selected_by_vp"]
            )
        )
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for rows in (
                    result.candidate_records,
                    result.vp_candidate_records,
                    result.selector_timing_records,
                    result.trajectory_records,
                )
                for row in rows
                for value in row.values()
            )
        )

    def test_qtest_change_does_not_change_vp_qfit_states(self):
        config = OutputGreedyConfig(
            budgets=(2, 3), candidate_pool_size=3, include_vp_routing=True
        )
        first = run_output_greedy_audit(make_problem(53, 0.0), make_omp(), config)
        second = run_output_greedy_audit(make_problem(53, 8.0), make_omp(), config)
        self.assertEqual(first.orders, second.orders)
        for method_id in first.orders:
            for budget in config.budgets:
                self.assertTrue(
                    torch.equal(
                        first.states[(method_id, budget)].beta,
                        second.states[(method_id, budget)].beta,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        first.states[(method_id, budget)].value,
                        second.states[(method_id, budget)].value,
                        atol=1e-5,
                        rtol=1e-6,
                    )
                )
    def test_two_step_oracle_recomputes_inner_screen_and_can_switch(self):
        problem = make_problem(71)
        dictionary = torch.ones(3, 5)
        target_mass = torch.ones(3)
        target_output = torch.zeros(3, 1)
        losses = {
            (0,): 10.0,
            (0, 1): 1.0,
            (0, 2): 2.0,
            (0, 1, 2): 5.0,
            (0, 1, 3): 6.0,
            (0, 2, 3): 4.0,
            (0, 2, 4): 0.5,
        }
        fit_calls = []
        screen_calls = []

        def fake_fit(
            _dictionary,
            _target_mass,
            _target_output,
            indices,
            _omp,
            _epsilon,
        ):
            indices = tuple(indices)
            fit_calls.append(indices)
            loss = losses[indices]
            return output_greedy_module._SupportFit(
                indices=indices,
                weights=torch.ones(len(indices)),
                beta=torch.zeros(len(indices)),
                value=torch.zeros(len(indices), 1),
                fit_sse=loss,
                fit_target_sse=1.0,
                fit_relative_sse=loss,
                mass_sse_fit=0.0,
                mass_objective_sse_fit=0.0,
                mass_objective_target_sse_fit=1.0,
                mass_objective_relative_sse_fit=0.0,
                design=torch.ones(3, len(indices)),
            )

        def fake_screen(_dictionary, _target_mass, fit, _pool_size):
            screen_calls.append(fit.indices)
            candidates = {
                (0,): [1, 2],
                (0, 1): [2, 3],
                (0, 2): [3, 4],
            }[fit.indices]
            return candidates, torch.arange(5, dtype=torch.float32)

        config = OutputGreedyConfig(
            budgets=(2, 3),
            candidate_pool_size=2,
            include_two_step_lookahead=True,
            lookahead_checkpoints=(1,),
        )
        with mock.patch.object(
            output_greedy_module, "_fit_support", side_effect=fake_fit
        ), mock.patch.object(
            output_greedy_module,
            "_mass_candidates_from_fit",
            side_effect=fake_screen,
        ), mock.patch.object(
            output_greedy_module,
            "_test_metrics",
            side_effect=lambda _problem, fit, _epsilon: {
                "l_output_test": fit.fit_relative_sse
            },
        ):
            records, candidates, diagnostics = (
                output_greedy_module._run_two_step_lookahead_audit(
                    dictionary,
                    target_mass,
                    target_output,
                    problem,
                    output_order=(0, 1, 2),
                    omp=make_omp(),
                    config=config,
                    progress=None,
                )
            )

        self.assertEqual(screen_calls, [(0,), (0, 1), (0, 2)])
        self.assertEqual(
            [support for support in fit_calls if len(support) == 3],
            [(0, 1, 2), (0, 1, 3), (0, 2, 3), (0, 2, 4)],
        )
        self.assertEqual(diagnostics["lookahead_second_order_refit_count"], 4)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["switched"])
        self.assertEqual(records[0]["greedy_key"], 1)
        self.assertEqual(records[0]["lookahead_key"], 2)
        self.assertAlmostEqual(records[0]["immediate_price_fit"], 1.0)
        self.assertAlmostEqual(records[0]["future_regret_fit"], 4.5)
        self.assertAlmostEqual(records[0]["future_regret_test"], 4.5)
        self.assertEqual(len(candidates), 2)
        self.assertTrue(
            all(
                row["conditional_candidate_screen_recomputed"]
                and row[
                    "complete_beta_value_refit_per_second_order_support"
                ]
                for row in candidates
            )
        )

    def test_two_step_qtest_cannot_change_qfit_choices_or_fits(self):
        config = OutputGreedyConfig(
            budgets=(2, 3),
            candidate_pool_size=3,
            include_two_step_lookahead=True,
            lookahead_checkpoints=(1,),
        )
        first = run_output_greedy_audit(
            make_problem(73, 0.0), make_omp(), config
        )
        second = run_output_greedy_audit(
            make_problem(73, 9.0), make_omp(), config
        )
        self.assertEqual(len(first.lookahead_records), 1)
        frozen_fields = (
            "greedy_key",
            "lookahead_key",
            "greedy_completion_key",
            "lookahead_completion_key",
            "switched",
            "greedy_immediate_loss_fit",
            "lookahead_immediate_loss_fit",
            "immediate_price_fit",
            "greedy_future_loss_fit",
            "lookahead_future_loss_fit",
            "future_regret_fit",
        )
        for field in frozen_fields:
            self.assertEqual(
                first.lookahead_records[0][field],
                second.lookahead_records[0][field],
            )
        self.assertTrue(
            first.diagnostics[
                "lookahead_qtest_read_after_all_qfit_choices_frozen"
            ]
        )


class VPJointBudgetTest(unittest.TestCase):
    def setUp(self):
        self.config = VPJointBudgetConfig(
            budgets=(2, 3, 4),
            candidate_pool_size=3,
            fit_modes=JOINT_FIT_MODES,
            budget_weights=(1.0, 1.0, 1.0),
        )

    def test_order_only_interface_matches_existing_and_skips_other_selectors(self):
        problem = make_problem(61)
        order_config = OutputGreedyConfig(
            budgets=self.config.budgets,
            candidate_pool_size=self.config.candidate_pool_size,
        )
        with mock.patch(
            "compaction.analysis.output_greedy._output_greedy_order",
            side_effect=AssertionError("Output-Greedy must not run"),
        ), mock.patch(
            "compaction.analysis.output_greedy._rerouting_vp_losses",
            side_effect=AssertionError("Rerouting-VP must not run"),
        ):
            order_only = select_mass_and_frozen_vp_orders(
                problem, make_omp(), order_config
            )
        existing = run_output_greedy_audit(
            problem,
            make_omp(),
            OutputGreedyConfig(
                budgets=self.config.budgets,
                candidate_pool_size=self.config.candidate_pool_size,
                include_vp_routing=True,
            ),
        )
        self.assertEqual(
            order_only.orders[MASS_METHOD_ID], existing.orders[MASS_METHOD_ID]
        )
        self.assertEqual(
            order_only.orders[order_config.frozen_vp_method_id],
            existing.orders[order_config.frozen_vp_method_id],
        )
        self.assertEqual(len(order_only.trajectory_records), 2 * 4)
        self.assertFalse(order_only.diagnostics["output_greedy_executed"])
        self.assertFalse(order_only.diagnostics["rerouting_vp_executed"])

    def test_mass_only_never_scores_frozen_vp(self):
        config = VPJointBudgetConfig(
            budgets=(2, 3, 4),
            candidate_pool_size=3,
            selector_kinds=(MASS_METHOD_ID,),
            fit_modes=(
                "independent_refit",
                "shared_beta_only",
                "shared_value_only",
                "joint_shared_sum",
            ),
        )
        with mock.patch(
            "compaction.analysis.output_greedy._vp_greedy_order",
            side_effect=AssertionError("Frozen-VP must not run"),
        ):
            result = run_vp_joint_budget_experiment(
                make_problem(63), make_omp(), config
            )
        self.assertEqual(set(result.orders), {MASS_METHOD_ID})
        self.assertEqual(len(result.method_records), 1 * 4 * 3)
        self.assertEqual(len(result.joint_objective_records), 1 * 4)
        self.assertEqual(len(result.trajectory_records), 1 * 4)
        self.assertEqual(result.diagnostics["selector_count"], 1)
        self.assertIsNone(result.diagnostics["frozen_vp_method_id"])

    def test_dense_transition_audit_does_not_change_joint_fit(self):
        modes = (
            "independent_refit",
            "shared_beta_only",
            "shared_value_only",
            "joint_shared_sum",
        )
        base = VPJointBudgetConfig(
            budgets=(2, 4),
            candidate_pool_size=3,
            fit_modes=modes,
            budget_weights=(1.0, 1.0),
        )
        audit = VPJointBudgetConfig(
            budgets=(2, 4),
            candidate_pool_size=3,
            fit_modes=modes,
            budget_weights=(1.0, 1.0),
            value_transition_audit=True,
            evaluation_budgets=(2, 3, 4),
            value_transition_beta_regimes=("shared_beta", "zero_beta"),
        )
        problem = make_problem(65)
        base_result = run_vp_joint_budget_experiment(problem, make_omp(), base)
        with mock.patch.object(
            vp_joint_budget_module,
            "teacher_output",
            wraps=vp_joint_budget_module.teacher_output,
        ) as teacher_spy, mock.patch.object(
            vp_joint_budget_module,
            "solve_value_lsq",
            wraps=vp_joint_budget_module.solve_value_lsq,
        ) as value_solver_spy:
            audit_result = run_vp_joint_budget_experiment(
                problem, make_omp(), audit
            )
        self.assertEqual(teacher_spy.call_count, 3)
        self.assertTrue(value_solver_spy.call_args_list)
        self.assertTrue(
            all(
                call.args[1].shape[0] == problem.q_fit.shape[0]
                for call in value_solver_spy.call_args_list
            )
        )
        self.assertEqual(base_result.dense_prefix_tax_records, [])
        self.assertEqual(base_result.value_transition_records, [])
        self.assertEqual(len(base_result.method_records), 2 * 4 * 2)
        self.assertEqual(len(base_result.joint_objective_records), 2 * 4)
        base_rows = {
            (row["selector_id"], row["fit_mode"], row["budget_tokens"]): row
            for row in base_result.method_records
        }
        audit_rows = {
            (row["selector_id"], row["fit_mode"], row["budget_tokens"]): row
            for row in audit_result.method_records
        }
        self.assertEqual(set(base_rows), set(audit_rows))
        for key, base_row in base_rows.items():
            audit_row = audit_rows[key]
            self.assertAlmostEqual(
                base_row["l_output_fit"], audit_row["l_output_fit"], places=6
            )
            self.assertAlmostEqual(
                base_row["l_output_test"], audit_row["l_output_test"], places=6
            )
        self.assertEqual(base_result.orders, audit_result.orders)
        for key in base_result.caches:
            self.assertTrue(
                torch.equal(base_result.caches[key].beta, audit_result.caches[key].beta)
            )
            self.assertTrue(
                torch.allclose(
                    base_result.caches[key].value,
                    audit_result.caches[key].value,
                    atol=1e-5,
                    rtol=1e-6,
                )
            )
        self.assertEqual(len(audit_result.dense_prefix_tax_records), 2 * 4 * 3)
        self.assertEqual(len(audit_result.value_transition_records), 2 * 2 * 2)
        self.assertTrue(
            audit_result.diagnostics["dense_parameter_digests_unchanged"]
        )
        self.assertEqual(
            audit_result.diagnostics[
                "shared_parameter_digests_before_dense_evaluation"
            ],
            audit_result.diagnostics[
                "shared_parameter_digests_after_dense_evaluation"
            ],
        )
        self.assertTrue(
            audit_result.diagnostics[
                "heldout_targets_never_passed_to_solver"
            ]
        )
        self.assertLess(
            audit_result.diagnostics[
                "maximum_prefix_scaling_identity_relative_error"
            ],
            1e-6,
        )
        self.assertLess(
            audit_result.diagnostics["maximum_shapley_closure_relative_error"],
            1e-8,
        )
        for rows in (
            audit_result.dense_prefix_tax_records,
            audit_result.value_transition_records,
        ):
            self.assertTrue(
                all(
                    not isinstance(value, torch.Tensor)
                    for row in rows
                    for value in row.values()
                )
            )
        for row in audit_result.value_transition_records:
            for prefix in (
                "low",
                "normalization",
                "suffix_counterfactual",
                "full",
            ):
                self.assertIn(
                    f"{prefix}_fp32_minus_fp64_oracle_relative_target",
                    row,
                )
            self.assertFalse(row["qtest_used_for_fitting"])

    def test_transition_audit_defaults_to_dense_integer_prefixes(self):
        config = VPJointBudgetConfig(
            budgets=(2, 4, 6),
            candidate_pool_size=3,
            fit_modes=(
                "independent_refit",
                "shared_beta_only",
                "shared_value_only",
                "joint_shared_sum",
            ),
            value_transition_audit=True,
        )
        self.assertEqual(config.evaluation_budgets, (2, 3, 4, 5, 6))

    def test_frozen_prefix_penalty_detects_normalization_and_competition(self):
        target = torch.tensor([[0.0], [0.0], [1.0]])
        routing = torch.tensor([[1.0], [0.0], [0.0]])
        old = _frozen_prefix_penalty(
            routing, None, torch.zeros(1, 1), target, 1e-12
        )
        self.assertAlmostEqual(old[0], 0.0, places=10)
        normalized = _frozen_prefix_penalty(
            0.5 * routing,
            None,
            torch.ones(1, 1),
            routing,
            1e-12,
        )
        self.assertGreater(normalized[0], 0.0)
        suffix = torch.tensor([[1.0], [0.0], [1.0]])
        competition = _frozen_prefix_penalty(
            routing,
            suffix,
            torch.zeros(1, 1),
            target,
            1e-12,
        )
        self.assertGreater(competition[0], 0.0)

        orthogonal_suffix = torch.tensor([[0.0], [1.0], [0.0]])
        orthogonal_target = 2.0 * routing + 3.0 * orthogonal_suffix
        low_oracle = _projection_oracle(
            routing, orthogonal_target, 1e-12
        )
        orthogonal = _frozen_prefix_penalty(
            routing,
            orthogonal_suffix,
            low_oracle.value,
            orthogonal_target,
            1e-12,
        )
        self.assertAlmostEqual(orthogonal[0], 0.0, places=10)

    def test_transition_oracle_conditioning_and_rank_diagnostics(self):
        ill_conditioned = torch.tensor(
            [[1.0, 1.0], [0.0, 1e-7], [1.0, 1.0 + 1e-7]],
            dtype=torch.float64,
        )
        ill_stats = _matrix_svd_stats(ill_conditioned, 1e-12)
        self.assertEqual(ill_stats["numerical_rank"], 2)
        self.assertGreater(ill_stats["condition_number"], 1e6)

        rank_deficient = torch.tensor(
            [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
            dtype=torch.float64,
        )
        rank_stats = _matrix_svd_stats(rank_deficient, 1e-12)
        self.assertEqual(rank_stats["numerical_rank"], 1)
        self.assertFalse(rank_stats["full_column_rank"])

    def test_four_modes_keep_sharing_tax_and_optional_anchor(self):
        modes = (
            "independent_refit",
            "shared_beta_only",
            "shared_value_only",
            "joint_shared_sum",
        )
        rows = [
            {
                "sample_id": "toy",
                "dataset_index": 0,
                "layer_id": 1,
                "kv_head_id": 0,
                "fit_seed": 0,
                "selector_id": MASS_METHOD_ID,
                "fit_mode": mode,
                "j_output_fit": value,
                "j_output_test": value + 0.1,
            }
            for mode, value in zip(modes, (1.0, 1.1, 1.2, 1.4))
        ]
        summary = build_parameter_sharing_summary(rows)
        pair = next(row for row in summary if row["record_level"] == "pair_unit")
        self.assertAlmostEqual(pair["delta_beta_fit"], 0.1)
        self.assertAlmostEqual(pair["delta_value_fit"], 0.2)
        self.assertAlmostEqual(pair["delta_joint_fit"], 0.4)
        self.assertAlmostEqual(pair["interaction_beta_value_fit"], 0.1)
        self.assertIsNone(pair["joint_vs_anchor_gain_fit"])

    def test_layer_budget_tax_pairs_before_head_seed_article_aggregation(self):
        rows = []
        joint_tax = {
            (0, 0): 0.0,
            (0, 1): 2.0,
            (1, 0): 10.0,
            (1, 1): 10.0,
        }
        mode_delta = {
            "independent_refit": 0.0,
            "shared_beta_only": 0.1,
            "shared_value_only": 0.2,
        }
        for seed in (0, 1):
            for head in (0, 1):
                for mode in (
                    "independent_refit",
                    "shared_beta_only",
                    "shared_value_only",
                    "joint_shared_sum",
                ):
                    delta = (
                        joint_tax[(seed, head)]
                        if mode == "joint_shared_sum"
                        else mode_delta[mode]
                    )
                    rows.append(
                        {
                            "sample_id": "toy",
                            "dataset_index": 0,
                            "layer_id": 1,
                            "kv_head_id": head,
                            "fit_seed": seed,
                            "selector_id": MASS_METHOD_ID,
                            "budget_tokens": 2,
                            "fit_mode": mode,
                            "l_output_fit": 1.0 + delta,
                            "l_output_test": 1.0 + delta,
                        }
                    )
        summary = build_layer_budget_tax_summary(rows)
        layer_budget = next(
            row
            for row in summary
            if row["record_level"] == "layer_budget_summary"
        )
        self.assertAlmostEqual(
            layer_budget["article_median_relative_delta_joint_test"], 5.5
        )
        self.assertAlmostEqual(
            layer_budget[
                "median_positive_head_fraction_relative_delta_joint_test"
            ],
            0.75,
        )
        layer = next(
            row for row in summary if row["record_level"] == "layer_summary"
        )
        self.assertEqual(layer["affected_budget_count_1pct_75pct_heads"], 1)

    def test_five_closed_form_modes_and_exact_prefixes(self):
        problem = make_problem(67)
        result = run_vp_joint_budget_experiment(
            problem, make_omp(), self.config
        )
        self.assertEqual(len(result.method_records), 2 * 5 * 3)
        self.assertEqual(len(result.joint_objective_records), 2 * 5)
        self.assertEqual(len(result.trajectory_records), 2 * 4)
        self.assertTrue(result.diagnostics["strict_mode_prefix_consistent"])
        frozen_id = "frozen_vp_greedy_top3"
        self.assertEqual(set(result.orders), {MASS_METHOD_ID, frozen_id})
        for selector_id in result.orders:
            for mode in (
                "shared_beta_only",
                "joint_shared_sum",
                "max_budget_anchor",
            ):
                maximum = result.caches[(selector_id, mode, 4)]
                for budget in self.config.budgets:
                    self.assertTrue(
                        torch.equal(
                            result.caches[(selector_id, mode, budget)].beta,
                            maximum.beta[:budget],
                        )
                    )
            for mode in (
                "shared_value_only",
                "joint_shared_sum",
                "max_budget_anchor",
            ):
                maximum = result.caches[(selector_id, mode, 4)]
                for budget in self.config.budgets:
                    self.assertTrue(
                        torch.equal(
                            result.caches[(selector_id, mode, budget)].value,
                            maximum.value[:budget],
                        )
                    )
        flags = {
            row["fit_mode"]: (
                row["strict_elastic"],
                row["budget_specific_beta"],
                row["budget_specific_value"],
            )
            for row in result.method_records
        }
        self.assertEqual(flags["independent_refit"], (False, True, True))
        self.assertEqual(flags["shared_beta_only"], (False, False, True))
        self.assertEqual(flags["shared_value_only"], (False, True, False))
        self.assertEqual(flags["joint_shared_sum"], (True, False, False))
        self.assertEqual(flags["max_budget_anchor"], (True, False, False))
        self.assertTrue(
            all(
                row["mass_solver"] == "lstsq_clamp"
                and row["value_solver"] == "ordinary_lstsq"
                and row["nnls_iters"] == 0
                and not row["gradient_optimizer_used"]
                for row in result.method_records
            )
        )
        self.assertTrue(
            all(
                not isinstance(value, torch.Tensor)
                for rows in (
                    result.method_records,
                    result.joint_objective_records,
                    result.trajectory_records,
                )
                for row in rows
                for value in row.values()
            )
        )

    def test_mass_beta_checkpoint_and_stacked_value_lsq(self):
        problem = make_problem(71)
        omp = make_omp()
        result = run_vp_joint_budget_experiment(problem, omp, self.config)
        checkpoints = omp.compute_prefix_checkpoints(
            problem.full_k,
            problem.q_fit,
            list(self.config.budgets),
            problem.attention_bias_fit,
        )
        for budget in self.config.budgets:
            cache = result.caches[(MASS_METHOD_ID, "independent_refit", budget)]
            self.assertEqual(list(cache.indices), checkpoints[budget]["indices"])
            self.assertTrue(
                torch.allclose(cache.beta, checkpoints[budget]["beta"].float())
            )

        target = torch.softmax(
            problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1]),
            dim=-1,
        ) @ problem.full_v
        maximum_cache = result.caches[
            (MASS_METHOD_ID, "joint_shared_sum", self.config.budgets[-1])
        ]
        designs = {
            budget: compact_design(
                problem.q_fit,
                result.caches[(MASS_METHOD_ID, "joint_shared_sum", budget)].keys,
                result.caches[(MASS_METHOD_ID, "joint_shared_sum", budget)].beta,
            )
            for budget in self.config.budgets
        }
        stacked_design = torch.cat(
            [
                math.sqrt(1.0 / 3.0) * pad_design(designs[budget], 4)
                for budget in self.config.budgets
            ],
            dim=0,
        )
        stacked_target = torch.cat(
            [math.sqrt(1.0 / 3.0) * target for _ in self.config.budgets],
            dim=0,
        )
        direct = solve_value_lsq(stacked_design, stacked_target, ridge=0.0)
        self.assertTrue(torch.allclose(maximum_cache.value, direct, atol=1e-5))

    def test_shared_value_is_optimal_against_feasible_anchor(self):
        problem = make_problem(73)
        result = run_vp_joint_budget_experiment(problem, make_omp(), self.config)
        target = torch.softmax(
            problem.q_fit @ problem.full_k.T / math.sqrt(problem.full_k.shape[1]),
            dim=-1,
        ) @ problem.full_v
        for selector_id in result.orders:
            shared = result.caches[(selector_id, "shared_value_only", 4)].value
            anchor = result.caches[(selector_id, "max_budget_anchor", 4)].value
            shared_loss = 0.0
            anchor_loss = 0.0
            for budget in self.config.budgets:
                routing_cache = result.caches[
                    (selector_id, "shared_value_only", budget)
                ]
                design = compact_design(
                    problem.q_fit, routing_cache.keys, routing_cache.beta
                )
                shared_loss += float(
                    (design @ shared[:budget] - target).double().square().sum().item()
                )
                anchor_loss += float(
                    (design @ anchor[:budget] - target).double().square().sum().item()
                )
            self.assertLessEqual(shared_loss, anchor_loss + 1e-4)

    def test_qtest_cannot_change_joint_orders_or_parameters(self):
        first = run_vp_joint_budget_experiment(
            make_problem(79, 0.0), make_omp(), self.config
        )
        second = run_vp_joint_budget_experiment(
            make_problem(79, 12.0), make_omp(), self.config
        )
        self.assertEqual(first.orders, second.orders)
        for key in first.caches:
            self.assertTrue(torch.equal(first.caches[key].beta, second.caches[key].beta))
            self.assertTrue(
                torch.allclose(
                    first.caches[key].value,
                    second.caches[key].value,
                    atol=1e-5,
                    rtol=1e-6,
                )
            )

    def test_joint_summaries_start_from_per_head_budget_objectives(self):
        result = run_vp_joint_budget_experiment(
            make_problem(83), make_omp(), self.config
        )
        records = [
            {**row, "dataset_index": 0, "fit_seed": 0}
            for row in result.joint_objective_records
        ]
        selector = build_selector_joint_summary(records)
        sharing = build_parameter_sharing_summary(records)
        pair_selector = [
            row for row in selector if row["record_level"] == "pair_unit"
        ]
        pair_sharing = [
            row for row in sharing if row["record_level"] == "pair_unit"
        ]
        self.assertEqual(len(pair_selector), 5)
        self.assertEqual(len(pair_sharing), 2)
        self.assertTrue(
            all(row["budgets_aggregated_within_head"] for row in pair_selector)
        )
        for row in pair_sharing:
            self.assertAlmostEqual(
                row["interaction_beta_value_fit"],
                row["delta_joint_fit"]
                - row["delta_beta_fit"]
                - row["delta_value_fit"],
            )


class OutputGreedySummaryAndCliTest(unittest.TestCase):
    def test_two_step_summary_aggregates_heads_before_matched_units(self):
        rows = []
        for seed, checkpoint, values in (
            (0, 2, ((True, 0.2, 0.3, 0.1), (False, 0.4, 0.5, -0.1))),
            (1, 2, ((True, 0.6, 0.7, 0.2), (True, 0.8, 0.9, 0.4))),
        ):
            for head, (switched, immediate, fit, test) in enumerate(values):
                rows.append(
                    {
                        "sample_id": "sample",
                        "dataset_index": 0,
                        "layer_id": 18,
                        "kv_head_id": head,
                        "fit_seed": seed,
                        "checkpoint": checkpoint,
                        "endpoint_budget": checkpoint + 2,
                        "switched": switched,
                        "immediate_price_fit": immediate,
                        "future_regret_fit": fit,
                        "future_regret_test": test,
                    }
                )
        summary = build_two_step_lookahead_summary(rows)
        seed_rows = [
            row
            for row in summary
            if row["record_type"] == "seed_checkpoint_head_summary"
        ]
        overall = next(
            row for row in summary if row["record_type"] == "overall_summary"
        )
        self.assertEqual(len(seed_rows), 2)
        self.assertAlmostEqual(seed_rows[0]["switch_rate"], 0.5)
        self.assertAlmostEqual(
            seed_rows[0]["head_median_future_regret_fit"], 0.4
        )
        self.assertEqual(overall["kv_head_decision_count"], 4)
        self.assertEqual(overall["switch_count"], 3)
        self.assertAlmostEqual(overall["switch_rate"], 0.75)
        self.assertEqual(overall["positive_test_unit_count"], 2)

    def test_paired_summary_keeps_exact_seed_head_pairs(self):
        result = run_output_greedy_audit(
            make_problem(13),
            make_omp(),
            OutputGreedyConfig(budgets=(2, 3), candidate_pool_size=3),
        )
        provenance = {"dataset_index": 0, "fit_seed": 0}
        methods = [{**row, **provenance} for row in result.method_records]
        candidates = [{**row, **provenance} for row in result.candidate_records]
        overlap = [{**row, **provenance} for row in result.support_overlap]
        summary = build_output_greedy_paired_summary(
            methods, candidates, overlap
        )
        pair_rows = [row for row in summary if row["record_type"] == "pair_unit"]
        seed_rows = [
            row for row in summary if row["record_type"] == "seed_head_median"
        ]
        budget_rows = [
            row for row in summary if row["record_type"] == "budget_seed_summary"
        ]
        self.assertEqual(len(pair_rows), 2)
        self.assertEqual(len(seed_rows), 2)
        self.assertEqual(len(budget_rows), 2)
        self.assertTrue(all(row["paired"] for row in pair_rows))

    def test_mechanism_gate_freezes_formal_protocol(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--mechanism-gate",
                "--start-article",
                "9",
                "--n-articles",
                "5",
                "--layers",
                "6,30",
                "--kv-heads",
                "0",
                "--seeds",
                "9",
                "--budgets",
                "2,3",
                "--candidate-pool-size",
                "7",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertEqual(args.start_article, 0)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.budgets, (4, 8, 16, 32))
        self.assertEqual(args.candidate_pool_size, 32)
        self.assertEqual(args.queries_per_kv_head, 2048)
        self.assertEqual(args.hybrid_cutoffs, ())

    def test_two_step_lookahead_gate_freezes_oracle_protocol(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--two-step-lookahead-gate",
                "--n-articles",
                "5",
                "--layers",
                "6,30",
                "--seeds",
                "9",
                "--budgets",
                "2,3",
                "--candidate-pool-size",
                "7",
                "--lookahead-checkpoints",
                "1",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertEqual(args.start_article, 0)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.budgets, (4, 8, 16))
        self.assertEqual(args.candidate_pool_size, 32)
        self.assertEqual(args.lookahead_checkpoints, (2, 6, 14))
        self.assertTrue(args.two_step_lookahead_audit)
        self.assertFalse(args.vp_routing)
        self.assertFalse(args.vp_joint_budget)

    def test_early_hybrid_gate_freezes_smoke_protocol(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--early-hybrid-gate",
                "--start-article",
                "9",
                "--budgets",
                "2,3",
                "--hybrid-cutoffs",
                "3",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.budgets, (4, 8, 16))
        self.assertEqual(args.hybrid_cutoffs, (2, 4, 8))
        self.assertEqual(args.candidate_pool_size, 32)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                [
                    "--output-dir",
                    "out",
                    "--mechanism-gate",
                    "--early-hybrid-gate",
                ]
            )

    def test_mass_selector_gap_gate_freezes_smoke_protocol(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--mass-selector-gap-gate",
                "--start-article",
                "9",
                "--budgets",
                "2,3",
                "--hybrid-cutoffs",
                "3",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertEqual(args.start_article, 0)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.budgets, (4, 8, 16))
        self.assertEqual(args.hybrid_cutoffs, ())
        self.assertEqual(args.candidate_pool_size, 32)
        self.assertTrue(args.post_refit_mass_greedy)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                [
                    "--output-dir",
                    "out",
                    "--early-hybrid-gate",
                    "--mass-selector-gap-gate",
                ]
            )

    def test_vp_routing_gate_freezes_smoke_protocol(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--vp-routing-gate",
                "--start-article",
                "9",
                "--budgets",
                "2,3",
                "--post-refit-mass-greedy",
                "--hybrid-cutoffs",
                "3",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertEqual(args.start_article, 0)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.budgets, (4, 8, 16))
        self.assertEqual(args.hybrid_cutoffs, ())
        self.assertEqual(args.candidate_pool_size, 32)
        self.assertTrue(args.vp_routing)
        self.assertFalse(args.post_refit_mass_greedy)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                [
                    "--output-dir",
                    "out",
                    "--mass-selector-gap-gate",
                    "--vp-routing-gate",
                ]
            )

    def test_vp_joint_budget_gate_freezes_technical_smoke(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--vp-joint-budget-gate",
                "--budgets",
                "2,3",
                "--joint-fit-modes",
                "independent_refit",
                "--budget-weights",
                "2,1",
            ]
        )
        _apply_mechanism_gate(args)
        self.assertTrue(args.vp_joint_budget)
        self.assertFalse(args.vp_routing)
        self.assertFalse(args.post_refit_mass_greedy)
        self.assertEqual(args.start_article, 0)
        self.assertEqual(args.n_articles, 1)
        self.assertEqual(args.layers, "18")
        self.assertEqual(args.kv_heads, "all")
        self.assertEqual(args.seeds, (0, 1, 2))
        self.assertEqual(args.budgets, (2, 4, 6, 8, 12, 16))
        self.assertEqual(args.joint_fit_modes, JOINT_FIT_MODES)
        self.assertEqual(args.joint_selectors, JOINT_SELECTOR_KINDS)
        self.assertEqual(args.budget_weights, (1.0,) * 6)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                [
                    "--output-dir",
                    "out",
                    "--vp-routing-gate",
                    "--vp-joint-budget-gate",
                ]
            )

    def test_vp_joint_budget_execution_summary_is_descriptive_only(self):
        registry = {("toy", 0, 18, 0): {0: "a", 1: "b", 2: "c"}}
        diagnostics = [
            {
                "parameters_finite": True,
                "strict_mode_prefix_consistent": True,
                "output_greedy_executed": False,
                "rerouting_vp_executed": False,
            }
        ]
        summary = _vp_joint_budget_execution_summary(
            failures=[],
            diagnostics=diagnostics,
            qfit_digest_registry=registry,
            seeds=(0, 1, 2),
            expected_unit_count=1,
            method_record_count=2 * 5 * 6,
            objective_record_count=2 * 5,
            trajectory_record_count=2 * 16,
            budgets=(2, 4, 6, 8, 12, 16),
            fit_modes=JOINT_FIT_MODES,
            selector_ids=(MASS_METHOD_ID, "frozen_vp_greedy_top32"),
        )
        self.assertEqual(summary["status"], "descriptive_complete")
        self.assertTrue(summary["execution_complete"])
        self.assertFalse(summary["scientific_pass_fail_applied"])

    def test_joint_selector_cli_and_all_layer_alias(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--vp-joint-budget",
                "--joint-selectors",
                "mass_omp",
                "--layers",
                "all",
            ]
        )
        self.assertEqual(args.joint_selectors, (MASS_METHOD_ID,))
        self.assertEqual(_select_layers("all", [0, 2, 4]), [0, 2, 4])

    def test_value_transition_cli_and_dynamic_completion_counts(self):
        args = build_parser().parse_args(
            [
                "--output-dir",
                "out",
                "--vp-joint-budget",
                "--joint-fit-modes",
                "independent_refit,shared_beta_only,shared_value_only,joint_shared_sum",
                "--joint-value-transition-audit",
                "--joint-eval-budgets",
                "2,3,4,5,6,7,8,9,10,11,12,13,14,15,16",
                "--value-transition-beta-regimes",
                "shared_beta,zero_beta",
            ]
        )
        self.assertTrue(args.joint_value_transition_audit)
        self.assertEqual(args.joint_eval_budgets, tuple(range(2, 17)))
        summary = _vp_joint_budget_execution_summary(
            failures=[],
            diagnostics=[
                {
                    "parameters_finite": True,
                    "strict_mode_prefix_consistent": True,
                    "output_greedy_executed": False,
                    "rerouting_vp_executed": False,
                    "dense_parameter_digests_unchanged": True,
                    "shared_parameter_digests_before_dense_evaluation": {
                        "mass_omp": ("a", "b", "c"),
                        "frozen_vp_greedy_top32": ("d", "e", "f"),
                    },
                    "shared_parameter_digests_after_dense_evaluation": {
                        "mass_omp": ("a", "b", "c"),
                        "frozen_vp_greedy_top32": ("d", "e", "f"),
                    },
                    "heldout_targets_never_passed_to_solver": True,
                    "maximum_prefix_scaling_identity_relative_error": 1e-8,
                    "maximum_shapley_closure_relative_error": 1e-10,
                }
            ],
            qfit_digest_registry={("toy", 0, 1, 0): {0: "digest"}},
            seeds=(0,),
            expected_unit_count=1,
            method_record_count=2 * 4 * 6,
            objective_record_count=2 * 4,
            trajectory_record_count=2 * 16,
            budgets=(2, 4, 6, 8, 12, 16),
            fit_modes=(
                "independent_refit",
                "shared_beta_only",
                "shared_value_only",
                "joint_shared_sum",
            ),
            selector_ids=(MASS_METHOD_ID, "frozen_vp_greedy_top32"),
            dense_prefix_record_count=2 * 4 * 15,
            value_transition_record_count=2 * 2 * 14,
            value_transition_audit=True,
            evaluation_budgets=tuple(range(2, 17)),
            value_transition_beta_regimes=("shared_beta", "zero_beta"),
        )
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["expected_dense_prefix_record_count"], 120)
        self.assertEqual(summary["expected_value_transition_record_count"], 56)

    def test_vp_joint_budget_execution_summary_uses_actual_selector_count(self):
        summary = _vp_joint_budget_execution_summary(
            failures=[],
            diagnostics=[
                {
                    "parameters_finite": True,
                    "strict_mode_prefix_consistent": True,
                    "output_greedy_executed": False,
                    "rerouting_vp_executed": False,
                }
            ],
            qfit_digest_registry={("toy", 0, 1, 0): {0: "digest"}},
            seeds=(0,),
            expected_unit_count=1,
            method_record_count=1 * 4 * 6,
            objective_record_count=1 * 4,
            trajectory_record_count=1 * 16,
            budgets=(2, 4, 6, 8, 12, 16),
            fit_modes=(
                "independent_refit",
                "shared_beta_only",
                "shared_value_only",
                "joint_shared_sum",
            ),
            selector_ids=(MASS_METHOD_ID,),
        )
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["selector_count"], 1)

    def test_mass_selector_gap_summary_and_classification(self):
        methods = []
        mass_refit_candidates = []
        for seed in range(3):
            for head in range(2):
                common = {
                    "sample_id": "toy",
                    "dataset_index": 0,
                    "layer_id": 18,
                    "kv_head_id": head,
                    "fit_seed": seed,
                    "budget_tokens": 16,
                    "l_output_fit": 1.0,
                    "l_output_test": 1.0,
                    "mass_objective_relative_sse_fit": 0.20,
                    "support_indices": "0,1,2,3",
                }
                methods.extend(
                    [
                        {**common, "method_id": "mass_omp"},
                        {
                            **common,
                            "method_id": "post_refit_mass_greedy_top32",
                            "l_output_fit": 0.95,
                            "l_output_test": 0.95,
                            "mass_objective_relative_sse_fit": 0.10,
                            "support_indices": "0,1,4,5",
                        },
                        {
                            **common,
                            "method_id": "output_greedy_top32",
                            "l_output_fit": 0.90,
                            "l_output_test": 0.90,
                            "mass_objective_relative_sse_fit": 0.15,
                            "support_indices": "0,1,6,7",
                        },
                    ]
                )
                mass_refit_candidates.append(
                    {
                        "sample_id": "toy",
                        "dataset_index": 0,
                        "layer_id": 18,
                        "kv_head_id": head,
                        "fit_seed": seed,
                        "step": 2,
                        "selected_by_post_refit_mass": True,
                        "top1_agreement": head == 0,
                        "local_post_refit_mass_improvement_relative": 0.20,
                    }
                )
        summary = build_mass_selector_gap_summary(
            methods, mass_refit_candidates
        )
        pair_rows = [
            row
            for row in summary
            if row["record_type"] == "selector_gap_pair_unit"
        ]
        seed_rows = [
            row
            for row in summary
            if row["record_type"] == "selector_gap_seed_head_median"
        ]
        budget = next(
            row
            for row in summary
            if row["record_type"] == "selector_gap_budget_seed_summary"
        )
        self.assertEqual(len(pair_rows), 6)
        self.assertEqual(len(seed_rows), 3)
        self.assertAlmostEqual(budget["median_seed_proxy_recovery_test"], 0.5)
        self.assertEqual(
            budget["mechanism_classification"],
            "mixed_proxy_and_objective_gap",
        )
        self.assertEqual(budget["valid_proxy_recovery_seed_count"], 3)
        self.assertEqual(budget["positive_post_refit_mass_gain_seed_count"], 3)
        self.assertAlmostEqual(
            budget[
                "median_seed_head_median_prm_correlation_top1_agreement_rate"
            ],
            0.5,
        )
        gate = _mass_selector_gap_gate(
            summary,
            execution_complete=True,
            expected_unit_count=24,
            observed_unit_count=24,
        )
        self.assertTrue(gate["classified"])
        self.assertEqual(gate["status"], "mixed_proxy_and_objective_gap")

        for post_refit_loss, expected in (
            (0.925, "correlation_proxy_dominated"),
            (0.975, "mass_output_objective_dominated"),
        ):
            classified_methods = [
                {
                    **row,
                    "l_output_test": post_refit_loss,
                }
                if row["method_id"].startswith("post_refit_mass_greedy_top")
                else dict(row)
                for row in methods
            ]
            classified_summary = build_mass_selector_gap_summary(
                classified_methods, mass_refit_candidates
            )
            classified_gate = _mass_selector_gap_gate(
                classified_summary,
                execution_complete=True,
                expected_unit_count=24,
                observed_unit_count=24,
            )
            self.assertEqual(classified_gate["status"], expected)

        no_gap_methods = [
            {
                **row,
                "l_output_test": 0.995,
            }
            if row["method_id"].startswith("output_greedy_top")
            else dict(row)
            for row in methods
        ]
        no_gap_summary = build_mass_selector_gap_summary(
            no_gap_methods, mass_refit_candidates
        )
        no_gap_gate = _mass_selector_gap_gate(
            no_gap_summary,
            execution_complete=True,
            expected_unit_count=24,
            observed_unit_count=24,
        )
        self.assertFalse(no_gap_gate["classified"])
        self.assertEqual(no_gap_gate["status"], "inconclusive_no_full_og_gap")

        trend_methods = [
            {**row, "budget_tokens": 8}
            for row in methods
        ]
        trend_summary = build_mass_selector_gap_summary(
            trend_methods, mass_refit_candidates
        )
        trend_budget = next(
            row
            for row in trend_summary
            if row["record_type"] == "selector_gap_budget_seed_summary"
        )
        self.assertEqual(
            trend_budget["mechanism_classification"], "not_primary_budget"
        )

    def test_vp_routing_summary_and_gate_classification(self):
        methods = []
        candidates = []
        timings = []
        for seed in range(3):
            for head in range(2):
                common = {
                    "sample_id": "toy",
                    "dataset_index": 0,
                    "layer_id": 18,
                    "kv_head_id": head,
                    "fit_seed": seed,
                    "budget_tokens": 16,
                    "l_output_fit": 1.0,
                    "l_output_test": 1.0,
                    "support_indices": "0,1,2,3",
                }
                methods.extend(
                    [
                        {**common, "method_id": "mass_omp"},
                        {
                            **common,
                            "method_id": "frozen_vp_greedy_top32",
                            "l_output_fit": 0.94,
                            "l_output_test": 0.94,
                            "support_indices": "0,1,4,5",
                        },
                        {
                            **common,
                            "method_id": "rerouting_vp_greedy_top32",
                            "l_output_fit": 0.92,
                            "l_output_test": 0.92,
                            "support_indices": "0,1,5,6",
                        },
                        {
                            **common,
                            "method_id": "output_greedy_top32",
                            "l_output_fit": 0.90,
                            "l_output_test": 0.90,
                            "support_indices": "0,1,6,7",
                        },
                    ]
                )
                candidates.append(
                    {
                        "sample_id": "toy",
                        "dataset_index": 0,
                        "layer_id": 18,
                        "kv_head_id": head,
                        "fit_seed": seed,
                        "step": 2,
                        "candidate_frozen_vp_loss_fit": 0.5,
                        "candidate_rerouting_vp_loss_fit": 0.4,
                        "frozen_vp_output_spearman": 0.8,
                        "rerouting_vp_output_spearman": 0.9,
                        "frozen_vp_output_top1_agreement": True,
                        "rerouting_vp_output_top1_agreement": True,
                        "frozen_vp_output_top4_recall": True,
                        "rerouting_vp_output_top4_recall": True,
                        "frozen_vp_normalized_regret": 0.1,
                        "rerouting_vp_normalized_regret": 0.05,
                    }
                )
                timing_common = {
                    "sample_id": "toy",
                    "dataset_index": 0,
                    "layer_id": 18,
                    "kv_head_id": head,
                    "fit_seed": seed,
                }
                timings.extend(
                    [
                        {
                            **timing_common,
                            "method_id": "output_greedy_top32",
                            "selector_seconds": 10.0,
                        },
                        {
                            **timing_common,
                            "method_id": "frozen_vp_greedy_top32",
                            "selector_seconds": 2.0,
                        },
                        {
                            **timing_common,
                            "method_id": "rerouting_vp_greedy_top32",
                            "selector_seconds": 8.0,
                        },
                    ]
                )
        summary = build_vp_routing_summary(methods, candidates, [], timings)
        budget = next(
            row
            for row in summary
            if row["record_type"] == "vp_budget_seed_summary"
        )
        self.assertAlmostEqual(
            budget["median_seed_frozen_vp_recovery_test"], 0.6
        )
        self.assertAlmostEqual(
            budget["median_seed_rerouting_vp_recovery_test"], 0.8
        )
        gate = _vp_routing_gate(
            summary,
            execution_complete=True,
            expected_unit_count=6,
            observed_unit_count=6,
        )
        self.assertTrue(gate["classified"])
        self.assertEqual(gate["status"], "frozen_vp_partial")
        self.assertAlmostEqual(gate["median_frozen_vp_speedup_vs_output"], 5.0)

        rerouting_required_methods = [
            {
                **row,
                "l_output_fit": 0.98,
                "l_output_test": 0.98,
            }
            if row["method_id"].startswith("frozen_vp_greedy_top")
            else (
                {
                    **row,
                    "l_output_fit": 0.94,
                    "l_output_test": 0.94,
                }
                if row["method_id"].startswith("rerouting_vp_greedy_top")
                else dict(row)
            )
            for row in methods
        ]
        rerouting_summary = build_vp_routing_summary(
            rerouting_required_methods, candidates, [], timings
        )
        rerouting_gate = _vp_routing_gate(
            rerouting_summary,
            execution_complete=True,
            expected_unit_count=6,
            observed_unit_count=6,
        )
        self.assertEqual(rerouting_gate["status"], "softmax_rerouting_required")

        path_methods = [
            {**row, "l_output_fit": 0.99, "l_output_test": 0.99}
            if row["method_id"].startswith(
                ("frozen_vp_greedy_top", "rerouting_vp_greedy_top")
            )
            else dict(row)
            for row in methods
        ]
        path_gate = _vp_routing_gate(
            build_vp_routing_summary(path_methods, candidates, [], timings),
            execution_complete=True,
            expected_unit_count=6,
            observed_unit_count=6,
        )
        self.assertEqual(path_gate["status"], "path_divergence_detected")

        no_gap_methods = [
            {**row, "l_output_fit": 0.995, "l_output_test": 0.995}
            if row["method_id"].startswith("output_greedy_top")
            else dict(row)
            for row in methods
        ]
        no_gap_gate = _vp_routing_gate(
            build_vp_routing_summary(no_gap_methods, candidates, [], timings),
            execution_complete=True,
            expected_unit_count=6,
            observed_unit_count=6,
        )
        self.assertEqual(no_gap_gate["status"], "inconclusive_no_full_og_gap")

    def test_hybrid_summary_retention_and_post_switch_filter(self):
        base = {
            "sample_id": "toy",
            "dataset_index": 0,
            "layer_id": 18,
            "kv_head_id": 0,
            "fit_seed": 0,
            "budget_tokens": 4,
            "support_indices": "0,1,2,3",
            "l_output_fit": 1.0,
            "l_output_test": 1.0,
        }
        methods = [
            {**base, "method_id": "mass_omp", "is_full_output_greedy": False, "hybrid_cutoff": None},
            {**base, "method_id": "output_greedy_top3", "l_output_fit": 0.8, "l_output_test": 0.8, "is_full_output_greedy": True, "hybrid_cutoff": None},
            {**base, "method_id": "og_through_2_omp_tail_top3", "l_output_fit": 0.86, "l_output_test": 0.86, "is_full_output_greedy": False, "hybrid_cutoff": 2},
        ]
        summary = build_hybrid_summary(methods)
        pair = next(row for row in summary if row["record_type"] == "hybrid_pair_unit")
        self.assertAlmostEqual(pair["full_output_gain_test_relative"], 0.2)
        self.assertAlmostEqual(pair["hybrid_gain_test_relative"], 0.14)
        self.assertTrue(pair["retention_test_denominator_valid"])
        self.assertAlmostEqual(pair["hybrid_retention_test"], 0.7)

        at_cutoff = [
            {**row, "budget_tokens": 2}
            for row in methods
        ]
        filtered = build_hybrid_summary(at_cutoff)
        filtered_pair = next(
            row for row in filtered if row["record_type"] == "hybrid_pair_unit"
        )
        self.assertFalse(filtered_pair["is_post_switch_budget"])
        self.assertFalse(filtered_pair["retention_test_denominator_valid"])
        self.assertIsNone(filtered_pair["hybrid_retention_test"])

        weak_full = [
            {**row, "l_output_test": 0.995}
            if row["is_full_output_greedy"]
            else dict(row)
            for row in methods
        ]
        weak_pair = next(
            row
            for row in build_hybrid_summary(weak_full)
            if row["record_type"] == "hybrid_pair_unit"
        )
        self.assertLess(
            weak_pair["full_output_gain_test_relative"],
            HYBRID_FULL_GAIN_MIN_RELATIVE,
        )
        self.assertFalse(weak_pair["retention_test_denominator_valid"])

    def test_early_hybrid_gate_and_multi_cell_base_gate(self):
        smoke_rows = [
            {
                "record_type": "hybrid_budget_seed_summary",
                "sample_id": "toy",
                "dataset_index": 0,
                "layer_id": 18,
                "budget_tokens": 8,
                "hybrid_cutoff": 4,
                "is_post_switch_budget": True,
                "median_seed_head_median_full_output_gain_test_relative": 0.10,
                "median_seed_head_median_hybrid_gain_test_relative": 0.02,
                "median_seed_head_median_hybrid_retention_test": 0.20,
                "positive_hybrid_gain_seed_count": 2,
            },
            {
                "record_type": "hybrid_budget_seed_summary",
                "sample_id": "toy",
                "dataset_index": 0,
                "layer_id": 18,
                "budget_tokens": 16,
                "hybrid_cutoff": 4,
                "is_post_switch_budget": True,
                "median_seed_head_median_full_output_gain_test_relative": 0.10,
                "median_seed_head_median_hybrid_gain_test_relative": 0.07,
                "median_seed_head_median_hybrid_retention_test": 0.70,
                "positive_hybrid_gain_seed_count": 2,
            },
        ]
        gate = _early_hybrid_gate(
            smoke_rows,
            execution_complete=True,
            n_articles=1,
            selected_layers=(18,),
            early_hybrid_smoke=True,
            expected_unit_count=24,
            observed_unit_count=24,
        )
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["status"], "pass")
        no_gap_rows = [dict(row) for row in smoke_rows]
        no_gap_rows[1]["median_seed_head_median_full_output_gain_test_relative"] = 0.005
        no_gap = _early_hybrid_gate(
            no_gap_rows,
            execution_complete=True,
            n_articles=1,
            selected_layers=(18,),
            early_hybrid_smoke=True,
            expected_unit_count=24,
            observed_unit_count=24,
        )
        self.assertEqual(no_gap["status"], "inconclusive_no_full_og_gap")

        formal_rows = []
        for article_index in range(5):
            for layer_id in (6, 18, 30):
                for budget, hybrid_gain in ((8, 0.02), (16, 0.07)):
                    formal_rows.append(
                        {
                            "record_type": "hybrid_budget_seed_summary",
                            "sample_id": f"article_{article_index}",
                            "dataset_index": article_index,
                            "layer_id": layer_id,
                            "budget_tokens": budget,
                            "hybrid_cutoff": 4,
                            "is_post_switch_budget": True,
                            "median_seed_head_median_full_output_gain_test_relative": 0.10,
                            "median_seed_head_median_hybrid_gain_test_relative": hybrid_gain,
                            "median_seed_head_median_hybrid_retention_test": 0.70,
                            "positive_hybrid_gain_seed_count": 3,
                        }
                    )
        formal_gate = _early_hybrid_gate(
            formal_rows,
            execution_complete=True,
            n_articles=5,
            selected_layers=(6, 18, 30),
            early_hybrid_smoke=False,
            expected_unit_count=360,
            observed_unit_count=360,
        )
        self.assertTrue(formal_gate["passed"])
        self.assertEqual(formal_gate["status"], "pass")

        incomplete = _gate_summary(
            [
                {
                    "record_type": "budget_seed_summary",
                    "sample_id": "a",
                    "dataset_index": 0,
                    "layer_id": 6,
                    "budget_tokens": 4,
                    "median_seed_head_median_delta_output_fit_relative": -0.03,
                    "median_seed_head_median_delta_output_test_relative": -0.03,
                    "at_least_two_of_three_test_directions_negative": True,
                },
                {
                    "record_type": "budget_seed_summary",
                    "sample_id": "b",
                    "dataset_index": 1,
                    "layer_id": 18,
                    "budget_tokens": 4,
                    "median_seed_head_median_delta_output_fit_relative": -0.01,
                    "median_seed_head_median_delta_output_test_relative": -0.01,
                    "at_least_two_of_three_test_directions_negative": False,
                },
            ],
            [],
            [],
            [],
            {("a", 0, 6, 0): {0: "digest"}},
            (0,),
            32,
        )
        self.assertEqual(incomplete["budget_cell_summaries"][0]["cell_count"], 2)


if __name__ == "__main__":
    unittest.main()
