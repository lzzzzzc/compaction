import math
import unittest

import torch

from compaction.algorithms.omp import OMPCompaction
from compaction.analysis.output_greedy import (
    MASS_METHOD_ID,
    OutputGreedyConfig,
    OutputGreedyProblem,
    TestQueryGroup,
    _fit_support,
    _output_greedy_order,
    _positive_dictionary,
    build_output_greedy_paired_summary,
    run_output_greedy_audit,
    tensor_digest,
    tensor_row_multiset_digest,
)
from scripts.run_output_greedy_audit import _apply_mechanism_gate, build_parser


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

    def test_qtest_changes_do_not_change_support_beta_or_fit_value(self):
        config = OutputGreedyConfig(budgets=(2, 3), candidate_pool_size=3)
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


if __name__ == "__main__":
    unittest.main()
