"""Value-only numerical controls and independent tiny-Qwen rerun integration."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from compaction.analysis import query_content_position_control as control
from compaction.analysis import query_value_solver_audit as audit
from scripts import run_query_value_solver_audit as runner


def metadata():
    return {"article_index": 0, "article_id": "quality_52845", "layer_id": 1,
            "kv_head_id": 0, "group": "RF", "seed": 0, "budget": 4, "query_count": 32}


class SolverTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.a, self.y = torch.randn(32, 4), torch.randn(32, 8)

    def test_full_rank_gels_and_svd_agree_and_inputs_stay_fp32(self):
        original = (audit.tensor_hash(self.a), audit.tensor_hash(self.y))
        baseline, _, _ = audit.solve_values(self.a, self.y, audit.GELS)
        solutions, diag, spectrum = audit.solve_values(self.a, self.y, "svd_fp64")
        torch.testing.assert_close(baseline[audit.GELS].double(), solutions[audit.SVD64], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(solutions[audit.SVD64], solutions[audit.SVD32], rtol=0, atol=0)
        self.assertEqual(diag["rank_eps64"], 4)
        self.assertEqual(len(spectrum), 4)
        self.assertEqual(original, (audit.tensor_hash(self.a), audit.tensor_hash(self.y)))
        self.assertEqual(solutions[audit.SVD64].device.type, "cpu")

    def test_rank_deficient_minimum_norm_solution(self):
        a, y = torch.ones(12, 2), torch.full((12, 1), 3.)
        solutions, diag, _ = audit.solve_values(a, y, "svd_fp64")
        self.assertEqual(diag["rank_eps64"], 1)
        torch.testing.assert_close(solutions[audit.SVD64], torch.full((2, 1), 1.5, dtype=torch.float64))
        self.assertLess(audit.residual_components64(a, solutions[audit.SVD64], y)[0], 1e-25)

    def test_two_thresholds_change_rank_norm_and_residual_as_expected(self):
        a, y = torch.diag(torch.tensor([1., 1e-8, 1e-18])), torch.ones(3, 1)
        solutions, diag, spectrum = audit.solve_values(a, y, "svd_fp64")
        self.assertEqual((diag["rank_eps64"], diag["rank_eps32"]), (2, 1))
        self.assertFalse(spectrum[-1]["retained_eps64"])
        sse64 = audit.residual_components64(a, solutions[audit.SVD64], y)[0]
        sse32 = audit.residual_components64(a, solutions[audit.SVD32], y)[0]
        self.assertAlmostEqual(sse64, 1.)
        self.assertAlmostEqual(sse32, 2.)
        self.assertGreater(float(solutions[audit.SVD64].norm()), float(solutions[audit.SVD32].norm()) * 1e7)
        self.assertAlmostEqual(diag["kappa_eff_eps64"], 1e8, delta=10.)

    def test_zero_rank_and_nonfinite_input(self):
        solutions, diag, _ = audit.solve_values(torch.zeros(6, 2), torch.ones(6, 3), "svd_fp64")
        self.assertEqual(diag["rank_eps64"], 0)
        self.assertIsNone(diag["kappa_eff_eps64"])
        self.assertEqual(float(solutions[audit.SVD64].norm()), 0.)
        self.a[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN"):
            audit.solve_values(self.a, self.y, "svd_fp64")

    def test_solver_failures_never_use_another_solver(self):
        with mock.patch("torch.linalg.lstsq", side_effect=RuntimeError("gels failure")), \
             mock.patch("torch.linalg.svd") as svd, mock.patch("torch.linalg.pinv") as pinv:
            with self.assertRaisesRegex(RuntimeError, "gels failure"):
                audit.solve_values(self.a, self.y, audit.GELS)
            svd.assert_not_called()
            pinv.assert_not_called()
        with mock.patch("torch.linalg.svd", side_effect=RuntimeError("SVD failure")), \
             mock.patch("torch.linalg.lstsq") as lstsq, mock.patch("torch.linalg.pinv") as pinv:
            with self.assertRaisesRegex(RuntimeError, "SVD failure"):
                audit.solve_values(self.a, self.y, "svd_fp64")
            lstsq.assert_not_called()
            pinv.assert_not_called()

    def test_common_precision_separates_matmul_error_from_value(self):
        a = torch.ones(1, 3)
        v = torch.tensor([[2.**24], [1.], [-2.**24]])
        y = torch.ones(1, 1)
        sse64, _ = audit.residual_components64(a, v, y)
        self.assertEqual(sse64, 0.)
        self.assertGreater(control.frobenius_components(a @ v, y)[0], 0.)


class FittingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.k, self.v, self.q = torch.randn(24, 8), torch.randn(24, 8), torch.randn(32, 8)
        self.cfg = control.ControlConfig(4, 32, 16)
        self.indices = [1, 3, 8, 15]

    def fit(self, solver, device="cpu"):
        return audit.fit_unit(full_k=self.k.to(device), full_v=self.v.to(device), q_fit=self.q.to(device),
            indices=self.indices, config=self.cfg, solver=solver, metadata=metadata())[0]

    def test_svd_changes_only_value_and_uses_one_beta_fit(self):
        original_lstsq = torch.linalg.lstsq
        with mock.patch("torch.linalg.lstsq", wraps=original_lstsq) as ls, \
             mock.patch("torch.linalg.svd", wraps=torch.linalg.svd) as svd:
            state = self.fit("svd_fp64")
        self.assertEqual(ls.call_count, 1)  # Beta alone, still FP32/default driver.
        self.assertEqual(ls.call_args.args[0].dtype, torch.float32)
        self.assertNotIn("driver", ls.call_args.kwargs)
        self.assertEqual(svd.call_count, 1)
        self.assertEqual(len(state.records), 2)
        for field in ("support_hash", "beta_hash", "fit_routing_hash", "fit_teacher_hash"):
            self.assertEqual(state.records[audit.SVD64][field], state.records[audit.SVD32][field])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_original_cuda_default_path_matches_explicit_gels(self):
        baseline = control.fit_fixed_support(full_k=self.k.cuda(), full_v=self.v.cuda(), q_fit=self.q.cuda(),
            indices=self.indices, config=self.cfg, metadata=metadata())
        new = self.fit(audit.GELS, "cuda")
        self.assertTrue(torch.equal(baseline.beta, new.beta))
        self.assertTrue(torch.equal(baseline.values, new.values[audit.GELS]))
        self.assertEqual(baseline.parameter_hash, new.records[audit.GELS]["parameter_hash"])
        self.assertEqual(baseline.fit_record["fit_relative_frobenius_squared"],
                         new.records[audit.GELS]["L_fit_legacy_fp32"])

    def test_question_isolation_hashes_and_aggregation(self):
        state = self.fit("svd_fp64")
        question_rows = []
        with mock.patch.object(audit.StrictControlOMP, "fit_beta_for_indices", side_effect=AssertionError("no test fitting")), \
             mock.patch.object(audit, "solve_values", side_effect=AssertionError("no test Value solve")):
            for i, n in enumerate((4, 11)):
                q = torch.randn(n, 8) * (i + 1)
                target = audit.teacher_output(q, self.k, self.v)
                question_rows.extend(audit.evaluate_question(state=state, q_test=q, target=target,
                    metadata={**metadata(), "question_id": f"q{i}", "question_prompt_hash": f"prompt{i}"}))
        rows = [r for r in question_rows if r["method"] == audit.SVD64]
        record = state.records[audit.SVD64]
        combined = audit.aggregate_questions(record, rows, 2)
        self.assertAlmostEqual(combined["L_Question"], sum(r["question_sse"] for r in rows) /
                               (sum(r["question_target_energy"] for r in rows) + 1e-12))
        self.assertEqual(combined["num_test_queries"], 15)
        self.assertEqual(audit.aggregate_questions(record, rows[:1], 2)["status"], "incomplete")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.aggregate_questions(record, rows + rows[:1], 3)
        state.values[audit.SVD64].add_(1.)
        with self.assertRaisesRegex(RuntimeError, "changed before"):
            audit.evaluate_question(state=state, q_test=self.q, target=self.v[:1], metadata=metadata())


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def records():
        common = {**metadata(), **{field: "same" for field in audit.INPUT_FIELDS},
                  "status": "success", "L_fit": .3, "L_Question": .5,
                  "value_norm_fro": 2., "value_amplification_ratio": 3., "R_amp": 3.,
                  "L_Question_legacy_fp32": 1e6, "r_tau": 4, "kappa_eff": 10.}
        return [{**common, "method": method} for method in audit.METHODS]

    def test_hash_mismatch_is_reported_without_dropping_comparison(self):
        base, s64, s32 = self.records()
        checks, rows = audit.compare_runs([base], [s64, s32])
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["inputs_match"] for r in rows))
        s64["beta_hash"] = "different"
        _, rows = audit.compare_runs([base], [s64, s32])
        self.assertFalse(rows[0]["inputs_match"])
        self.assertEqual(rows[0]["mismatched_fields"], "beta_hash")
        self.assertEqual(rows[0]["status"], "success")
        s64["support_hash"] = "different"
        _, rows = audit.compare_runs([base], [s64, s32])
        self.assertFalse(rows[0]["support_match"])

    def test_missing_and_duplicate_methods_are_not_complete_pairs(self):
        base, s64, s32 = self.records()
        _, rows = audit.compare_runs([base], [s64])
        self.assertEqual(rows[0]["status"], "incomplete")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.compare_runs([base, base], [s64, s32])
        _, rows = audit.compare_runs([], [], [audit.unit_key(base)])
        self.assertEqual(rows[0]["status"], "incomplete")

    def test_cli_defaults_and_scalar_only_writer(self):
        args = runner.build_parser().parse_args(["--value-solver", "svd_fp64", "--output-dir", "unused"])
        self.assertEqual(args.units, audit.DEFAULT_UNITS)
        with self.assertRaises(Exception):
            runner.parse_units("0/23/2/RF,0/23/2/RF")
        with tempfile.TemporaryDirectory() as directory:
            for bad in (torch.tensor(1.), [1., 2.]):
                with self.assertRaises(TypeError):
                    runner.write_outputs(Path(directory), {"bad": [{"value": bad}]}, {})

    def test_historical_mismatch_is_descriptive(self):
        base, _, _ = self.records()
        base["parameter_hash"] = "new-parameters"
        key = audit.unit_key(base)
        reference = ({key: {"fit_relative_frobenius_squared": ".25", "support_hash": "old",
                             "keys_hash": "old", "parameter_hash": "old"}},
                     {key: {"loss": "1.0"}})
        runner.attach_reference(base, reference)
        self.assertFalse(base["historical_support_match"])
        self.assertFalse(base["historical_parameter_match"])
        self.assertFalse(base["historical_loss_reproduced"])
        self.assertEqual(base["status"], "success")


HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers needed for tiny Qwen integration")
class TinyIndependentRunTests(unittest.TestCase):
    def run_pair(self, device, six_units=False):
        # Reuse the existing actual Qwen/tokenizer fixtures, constructing a fresh
        # model for each run. No shared Q/K/V, beta, support, or model cache.
        from test_query_content_position_control import TinyQwenTests
        article = {"article_id": "quality_52845", "article": " ".join(f"word{i}" for i in range(40)),
                   "questions": [{"question_unique_id": f"q{i}", "question": f"word{i} word2",
                                  "options": ["word3", "word4", "word5", "word6"],
                                  "gold_label": "DO_NOT_FEED_THE_GOLD_LABEL"} for i in range(3)]}
        dataset = [article]
        units = "0/1/0/RF"
        if six_units:
            dataset = [article, None, {**article, "article_id": "quality_62139"}]
            units = "0/1/0/RF,0/1/0/RP,2/1/0/PF,0/1/0/PP,2/1/0/PP,2/1/0/RF"
        unit_count = 6 if six_units else 1
        with tempfile.TemporaryDirectory() as directory:
            directories = [Path(directory) / name for name in ("gels", "svd", "comparison")]
            for solver, output in zip((audit.GELS, "svd_fp64"), directories):
                with mock.patch("evaluation.datasets.load_dataset", return_value=dataset), \
                     mock.patch("evaluation.utils.load_model_and_tokenizer", side_effect=lambda *a, **kw:
                                (TinyQwenTests.model(device), TinyQwenTests.tokenizer())):
                    code = runner.main(["--value-solver", solver, "--model", "Qwen/tiny-test",
                        "--units", units, "--budget", "4", "--fit-query-count", "32",
                        "--selection-query-count-per-source", "16", "--chunk-size", "16", "--system-prompt", "",
                        "--device", device, "--output-dir", str(output)])
                self.assertEqual(code, 0, (output / "failures.csv").read_text(encoding="utf-8-sig"))
                records = runner.read_csv(output / "solver_records.csv")
                self.assertEqual(len(records), unit_count * (1 if solver == audit.GELS else 2))
                self.assertEqual({(int(r["article_index"]), int(r["layer_id"]), int(r["kv_head_id"]), r["group"])
                                  for r in records}, set(runner.parse_units(units)))
                self.assertEqual({int(r["num_questions"]) for r in records}, {3})
                self.assertEqual(len(runner.read_csv(output / "spectrum.csv")), unit_count * 4)
                self.assertEqual({p.suffix for p in output.iterdir()}, {".csv", ".json"})
            code = runner.main(["--compare-runs", str(directories[0]), str(directories[1]),
                                "--output-dir", str(directories[2])])
            self.assertEqual(code, 0)
            manifest = json.loads((directories[2] / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["execution_complete"])
            rows = runner.read_csv(directories[2] / "comparison_summary.csv")
            self.assertEqual(len(rows), unit_count * 2)
            self.assertEqual({r["support_match"] for r in rows}, {"True"})
            if device == "cuda":
                self.assertTrue(all(r["inputs_match"] == "True" for r in rows), rows)

    def test_tiny_cpu_independent_runs_and_merge(self):
        self.run_pair("cpu")

    def test_six_selected_units_across_two_articles(self):
        self.run_pair("cpu", six_units=True)

    def test_preflight_failure_retains_manifest_and_failure_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            missing_model = path / "missing-Qwen3-model"
            output = path / "output"
            code = runner.main(["--value-solver", audit.GELS, "--model", str(missing_model),
                                "--device", "cpu", "--output-dir", str(output)])
            self.assertEqual(code, 1)
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["execution_complete"])
            self.assertEqual(manifest["expected_solver_records"], 6)
            failures = runner.read_csv(output / "failures.csv")
            self.assertEqual(len(failures), 1)
            self.assertIn("model directory is unavailable", failures[0]["error"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_tiny_gpu_independent_runs_and_merge(self):
        self.run_pair("cuda")


if __name__ == "__main__":
    unittest.main()
