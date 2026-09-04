"""SVD integration: precision, method isolation and offline four-arm Qwen runs."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from compaction.analysis import query_content_position_control as control
from compaction.analysis import query_value_solver_audit as audit
from compaction.analysis import value_lsq_solvers as solvers
from scripts import run_query_content_position_control as runner
import test_query_content_position_control as legacy


class SVDAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.k, self.v, self.q = torch.randn(24, 8), torch.randn(24, 8), torch.randn(32, 8)
        self.config, self.indices = control.ControlConfig(4, 32, 16), [0, 3, 8, 12]

    def fit(self, group="PP", q=None):
        return control.fit_fixed_support_svd(
            full_k=self.k, full_v=self.v, q_fit=self.q if q is None else q,
            indices=self.indices, config=self.config, metadata=legacy.metadata(group=group))

    def states(self):
        return {(method, group): state for group in control.GROUPS
                for method, state in self.fit(group)[0].items()}

    def test_default_stays_lstsq_and_audit_reuses_identical_solver(self):
        self.assertEqual(runner.build_parser().parse_args([]).value_solver, "lstsq")
        self.assertIs(audit.solve_values, solvers.solve_values)
        self.assertIs(control.solve_values, solvers.solve_values)
        self.assertIs(audit.residual_components64, solvers.residual_components64)

    def test_one_beta_one_svd_and_audit_value_parity(self):
        with mock.patch("torch.linalg.lstsq", wraps=torch.linalg.lstsq) as ls, \
             mock.patch("torch.linalg.svd", wraps=torch.linalg.svd) as svd, \
             mock.patch.object(control, "teacher_output", wraps=control.teacher_output) as teacher, \
             mock.patch.object(control, "compact_design", wraps=control.compact_design) as routing:
            states, spectrum, failures = self.fit()
        self.assertEqual((ls.call_count, svd.call_count, teacher.call_count, routing.call_count), (1, 1, 1, 1))
        self.assertEqual(ls.call_args.args[0].dtype, torch.float32)
        self.assertNotIn("driver", ls.call_args.kwargs)
        self.assertEqual((svd.call_args.args[0].dtype, svd.call_args.args[0].device.type), (torch.float64, "cpu"))
        self.assertFalse(failures)
        self.assertEqual(len(spectrum), self.config.budget)
        reference = states[solvers.SVD32]
        # Hold this test's already fitted beta fixed to compare the two adapters exactly.
        with mock.patch.object(control.StrictControlOMP, "fit_beta_for_indices",
                               return_value=(reference.keys, reference.beta)):
            audited = audit.fit_unit(full_k=self.k, full_v=self.v, q_fit=self.q,
                indices=self.indices, config=self.config, solver="svd_fp64", metadata=legacy.metadata())[0]
        for method, state in states.items():
            torch.testing.assert_close(state.values, audited.values[method], rtol=0, atol=0)
            self.assertEqual(state.fit_record["fit_relative_frobenius_squared"], audited.records[method]["L_fit"])
            self.assertEqual(state.fit_record["R_amp"], audited.records[method]["R_amp"])
        for field in ("support_hash", "keys_hash", "q_fit_hash", "beta_hash", "fit_routing_hash", "fit_teacher_hash"):
            self.assertEqual(len({state.fit_record[field] for state in states.values()}), 1)

    def test_question_teacher_once_routing_per_group_and_no_test_fitting(self):
        states = self.states()
        with mock.patch.object(control, "teacher_output", wraps=control.teacher_output) as teacher, \
             mock.patch.object(control, "compact_design", wraps=control.compact_design) as routing, \
             mock.patch.object(control.StrictControlOMP, "fit_beta_for_indices", side_effect=AssertionError("test beta")), \
             mock.patch.object(control, "solve_values", side_effect=AssertionError("test Value")), \
             mock.patch.object(control, "evaluate_frozen_cache", side_effect=AssertionError("FP32 evaluator")):
            rows, failures = control.evaluate_question_svd(states=states, full_k=self.k, full_v=self.v,
                q_test=self.q[:5], metadata={**legacy.metadata(), "question_id": "q0"})
        self.assertEqual((teacher.call_count, routing.call_count, len(rows)), (1, 4, 8))
        self.assertFalse(failures)
        self.assertEqual(len({r["question_teacher_hash"] for r in rows}), 1)
        self.assertTrue(all(r["parameter_hash_before_test"] == r["parameter_hash_after_test"] for r in rows))

    def test_dtype_sensitive_value_and_matmul_remain_double(self):
        states = self.states()
        values = torch.tensor([[2.**30 + .25], [1.], [-2.**30], [0.]], dtype=torch.float64)
        for state in states.values():
            state.values = values.clone()
            state.parameter_hash = control.parameter_digest(state.keys, state.beta, state.values)
        design, target = torch.ones(1, 4), torch.ones(1, 1)
        with mock.patch.object(control, "teacher_output", return_value=target), \
             mock.patch.object(control, "compact_design", return_value=design):
            rows, failures = control.evaluate_question_svd(states=states, full_k=self.k, full_v=self.v,
                q_test=self.q[:1], metadata={**legacy.metadata(), "question_id": "precision"})
        self.assertFalse(failures)
        self.assertEqual({r["test_residual_frobenius_squared"] for r in rows}, {.0625})
        self.assertNotEqual(solvers.residual_components64(design, values.float(), target)[0], .0625)
        self.assertNotEqual(float(((design @ values.float()) - target).square().sum()), .0625)

    def test_mutated_threshold_does_not_discard_healthy_sibling(self):
        states = self.states()
        states[(solvers.SVD64, "RF")].values.add_(1)
        rows, failures = control.evaluate_question_svd(states=states, full_k=self.k, full_v=self.v,
            q_test=self.q[:3], metadata={**legacy.metadata(), "question_id": "q0"})
        self.assertEqual(len(rows), 7)
        self.assertEqual([(r["method"], r["group"]) for r in failures], [(solvers.SVD64, "RF")])
        self.assertIn("changed before Q-test", failures[0]["error"])

    def test_rank_deficient_routing_keeps_finite_results(self):
        self.k.zero_()  # Identical Keys give a constant routing row and rank one.
        states, _, failures = self.fit()
        self.assertFalse(failures)
        self.assertEqual(set(states), set(solvers.SVD_METHODS))
        for state in states.values():
            self.assertEqual(state.fit_record["routing_rank"], 1)
            self.assertTrue(state.fit_record["routing_rank_deficient"])
            self.assertFalse(state.fit_record["solver_fallback_used"])
            self.assertLess(state.fit_record["fit_relative_frobenius_squared"], 1e-12)

    def test_solver_failure_and_nonfinite_solution_never_fallback(self):
        with mock.patch("torch.linalg.svd", side_effect=RuntimeError("SVD failure")), \
             mock.patch("torch.linalg.pinv") as pinv:
            with self.assertRaisesRegex(RuntimeError, "SVD failure"):
                self.fit()
            pinv.assert_not_called()
        original_finite = solvers.finite
        def nonfinite(values, name):
            if name == f"{solvers.SVD64} Value solution":
                values = values * float("nan")
            return original_finite(values, name)
        with mock.patch.object(solvers, "finite", side_effect=nonfinite), \
             mock.patch("torch.linalg.svd", wraps=torch.linalg.svd) as svd, \
             mock.patch("torch.linalg.pinv") as pinv:
            states, spectrum, failures = self.fit()
        self.assertEqual(set(states), {solvers.SVD32})
        self.assertEqual(failures[0]["method"], solvers.SVD64)
        self.assertIn("NaN", failures[0]["error"])
        self.assertEqual((svd.call_count, len(spectrum)), (1, 4))
        pinv.assert_not_called()

    def test_content_and_position_degeneracies_preserved_through_svd(self):
        p, r = torch.randn(4, 16, 8).bfloat16(), torch.randn(4, 16, 8).bfloat16()
        phase = torch.randn(16, 4).repeat(1, 2)
        cp, sp = phase.cos().bfloat16(), phase.sin().bfloat16()
        cr, sr = (phase + 1).cos().bfloat16(), (phase + 1).sin().bfloat16()
        cases = [(control.construct_groups(p, p, cp, sp, cr, sr), (("PP", "RP"), ("PF", "RF"))),
                 (control.construct_groups(p, r, cp, sp, cp, sp), (("PP", "PF"), ("RP", "RF")))]
        for groups, equal_pairs in cases:
            states = {g: self.fit(g, control.kv_head_rows(q, 0, 2, torch.arange(16)).float())[0]
                      for g, q in groups.items()}
            for a, b in equal_pairs:
                for method in solvers.SVD_METHODS:
                    torch.testing.assert_close(states[a][method].values, states[b][method].values, rtol=1e-5, atol=1e-6)


class MethodSummaryTests(unittest.TestCase):
    @staticmethod
    def questions(head=0, layer=0):
        rows = []
        for method, losses in ((solvers.SVD32, [10., 8., 7., 5.]), (solvers.SVD64, [9., 2., 5., 8.])):
            for group, loss in zip(control.GROUPS, losses):
                for qid, energy in (("q0", 1.), ("q1", 9.)):
                    rows.append({**legacy.metadata(head, group), "layer_id": layer, "method": method,
                        "question_id": qid, "test_residual_frobenius_squared": loss * energy,
                        "test_target_frobenius_squared": energy, "num_test_queries": 3,
                        "support_hash": "shared", "parameter_hash_before_test": method + group,
                        "parameter_hash_after_test": method + group, "evaluation_dtype": "float64",
                        "question_q_hash": qid, "question_teacher_hash": qid,
                        "question_routing_hash": group + qid, "prompt_token_ids_hash": qid})
        return rows

    def test_separate_question_totals_pairs_head_medians_and_layers(self):
        records = self.questions() + self.questions(head=1) + self.questions(layer=1)
        # Only the second head's RF residual differs: median paired gains must reflect it.
        for r in records:
            if r["kv_head_id"] == 1 and r["group"] == "RF":
                r["test_residual_frobenius_squared"] *= 2
        evaluations = control.aggregate_question_records(records, 2)
        paired, summaries = control.build_effect_summaries(evaluations)
        self.assertEqual((len(evaluations), len(paired), len(summaries)), (24, 6, 8))
        summaries = {(r["method"], r["layer_id"]): r for r in summaries if r["summary_level"] == "article_layer"}
        self.assertAlmostEqual(summaries[(solvers.SVD32, 0)]["repeat_gain"], 2.5)
        self.assertAlmostEqual(summaries[(solvers.SVD64, 0)]["repeat_gain"], -3.)
        self.assertAlmostEqual(summaries[(solvers.SVD32, 1)]["repeat_gain"], 5.)
        self.assertAlmostEqual(summaries[(solvers.SVD64, 1)]["interaction"], -10.)

    def test_missing_question_and_missing_group_only_exclude_affected_method(self):
        for removed_questions in ({"q0"}, {"q0", "q1"}):
            records = [r for r in self.questions() if not
                       (r["method"] == solvers.SVD64 and r["group"] == "RF" and r["question_id"] in removed_questions)]
            evaluations = control.aggregate_question_records(records, 2)
            paired, summaries = control.build_effect_summaries(evaluations)
            self.assertEqual(len(evaluations), 7)
            self.assertEqual([r["method"] for r in paired], [solvers.SVD32])
            self.assertEqual({r["method"] for r in summaries}, {solvers.SVD32})

    def test_methods_cannot_complete_each_others_partial_groups(self):
        records = [r for r in self.questions() if
                   (r["method"] == solvers.SVD32) == (r["group"] in ("PP", "PF"))]
        self.assertEqual(control.build_effect_summaries(control.aggregate_question_records(records, 2)), ([], []))


@unittest.skipUnless(legacy.HAS_TRANSFORMERS, "transformers is needed for tiny Qwen tests")
class TinySVDRunTests(unittest.TestCase):
    def pilot(self, device, fail_one_question=False):
        model, tokenizer = legacy.TinyQwenTests.model(device), legacy.TinyQwenTests.tokenizer()
        article = {"article_id": "quality_52845", "article": " ".join(f"word{i}" for i in range(40)),
                   "questions": [{"question_unique_id": f"q{i}", "question": f"word{i} word2",
                                  "options": ["word3", "word4", "word5", "word6"],
                                  "gold_label": "NEVER_FEED_THIS_LABEL"} for i in range(3)]}
        original = control.evaluate_question_svd
        def evaluate(**kwargs):
            rows, failures = original(**kwargs)
            if fail_one_question and kwargs["metadata"]["question_id"] == "q1":
                affected = next(r for r in rows if r["method"] == solvers.SVD64 and r["group"] == "RF")
                rows.remove(affected)
                failures.append({**kwargs["metadata"], "group": "RF", "method": solvers.SVD64,
                                 "stage": "evaluate", "error": "injected missing QuestionQ result"})
            return rows, failures
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch("evaluation.datasets.load_dataset", return_value=[article]), \
             mock.patch("evaluation.utils.load_model_and_tokenizer", return_value=(model, tokenizer)), \
             mock.patch.object(control, "evaluate_question_svd", side_effect=evaluate), \
             mock.patch.object(control, "fit_fixed_support", side_effect=AssertionError("legacy fit called")), \
             mock.patch.object(control, "select_shared_support", wraps=control.select_shared_support) as selection, \
             mock.patch("torch.linalg.svd", wraps=torch.linalg.svd) as svd, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            code = runner.main(["--value-solver", "svd_fp64", "--model-name", "Qwen/tiny-test",
                "--article-indices", "0", "--layers", "1", "--kv-heads", "0", "--budget", "4",
                "--fit-query-count", "32", "--selection-query-count-per-source", "16", "--chunk-size", "16",
                "--system-prompt", "", "--device", device, "--output-dir", directory])
            path = Path(directory)
            manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
            tables = {}
            for name in runner.CSV_FILES + runner.SVD_CSV_FILES:
                with (path / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
                    tables[name] = list(csv.DictReader(stream))
            self.assertEqual(code, int(fail_one_question), tables["failures"])
            self.assertEqual((selection.call_count, svd.call_count), (1, 4))
            self.assertEqual(len(tables["fit_records"]), 8)
            self.assertEqual(len(tables["spectrum"]), 16)
            self.assertEqual(len(tables["question_records"]), 23 if fail_one_question else 24)
            self.assertEqual(len(tables["paired_effects"]), 1 if fail_one_question else 2)
            self.assertEqual(manifest["primary_method"], solvers.SVD32)
            self.assertEqual(manifest["complete_paired_units"], 0 if fail_one_question else 1)
            self.assertEqual(manifest["method_counts"][solvers.SVD32]["paired_unit_coverage"], 1.)
            self.assertEqual(manifest["method_counts"][solvers.SVD64]["paired_unit_coverage"], 0. if fail_one_question else 1.)
            self.assertEqual({r["num_questions"] for r in tables["eval_records"]}, {"3"})
            self.assertEqual(len({r["support_hash"] for r in tables["fit_records"]}), 1)
            for group in control.GROUPS:
                variants = [r for r in tables["fit_records"] if r["group"] == group]
                for field in ("beta_hash", "fit_routing_hash", "fit_teacher_hash"):
                    self.assertEqual(len({r[field] for r in variants}), 1)
            self.assertTrue(all(r["parameter_hash_before_test"] == r["parameter_hash_after_test"]
                                for r in tables["question_records"]))
            self.assertEqual({p.suffix for p in path.iterdir()}, {".csv", ".json"})
            self.assertEqual(len(list(path.iterdir())), 10)
            self.assertIn(f"[output] results_dir={path.resolve()}", output.getvalue())
            self.assertIn(f"[output] manifest={path.resolve() / 'run_manifest.json'}", output.getvalue())
            self.assertIn(f"method={solvers.SVD32}", output.getvalue())

    def test_tiny_cpu_four_groups_both_thresholds(self):
        self.pilot("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_tiny_gpu_four_groups_both_thresholds(self):
        self.pilot("cuda")

    def test_missing_question_retains_other_threshold_and_records_failure(self):
        self.pilot("cpu", fail_one_question=True)


if __name__ == "__main__":
    unittest.main()
