import math
import unittest
from unittest import mock

import torch

from compaction.algorithms.omp import OMPCompaction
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
    build_vp_routing_summary,
    run_output_greedy_audit,
    support_digest,
    tensor_digest,
    tensor_row_multiset_digest,
)
from scripts.run_output_greedy_audit import (
    _apply_mechanism_gate,
    _early_hybrid_gate,
    _gate_summary,
    _mass_selector_gap_gate,
    _vp_routing_gate,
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
        provenance = {"dataset_index": 0, "fit_seed": 0}
        summary = build_vp_routing_summary(
            [{**row, **provenance} for row in result.method_records],
            [{**row, **provenance} for row in result.candidate_records],
            [{**row, **provenance} for row in result.vp_candidate_records],
            [
                {**row, **provenance}
                for row in result.selector_timing_records
            ],
        )
        self.assertEqual(
            len(
                [row for row in summary if row["record_type"] == "vp_pair_unit"]
            ),
            len(config.budgets),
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
            self.assertTrue(torch.equal(first.states[key].value, second.states[key].value))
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
                    torch.equal(
                        first.states[(method_id, budget)].value,
                        second.states[(method_id, budget)].value,
                    )
                )


class OutputGreedySummaryAndCliTest(unittest.TestCase):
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
