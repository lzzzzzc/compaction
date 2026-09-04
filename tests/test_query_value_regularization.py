"""Numerical, gate, and offline runner tests for Value regularization."""
from __future__ import annotations

import csv
import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from compaction.analysis import query_value_regularization as audit
from compaction.analysis.value_lsq_solvers import solve_regularization_grid
from scripts import run_query_value_regularization as runner


class RegularizationSolverTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_full_ls_matches_fp64_pinv_and_grid_diagnostics(self):
        a = torch.randn(32, 5, dtype=torch.float64)
        y = torch.randn(32, 3, dtype=torch.float64)
        variants, common, spectrum = solve_regularization_grid(
            a, y, audit.DEFAULT_RELATIVE_SCALES
        )
        self.assertEqual(len(variants), 9)
        self.assertEqual(len(spectrum), 5)
        full = next(row for row in variants if row["solver_family"] == "full_ls")
        expected = torch.linalg.pinv(
            a, rtol=max(a.shape) * torch.finfo(torch.float64).eps
        ) @ y
        torch.testing.assert_close(full["value"], expected, rtol=1e-10, atol=1e-11)
        self.assertEqual(common["fp64_hard_rank"], 5)
        self.assertLess(full["solver_closure_rel"], 1e-10)

    def test_tsvd_and_ridge_match_their_definitions(self):
        singular = torch.tensor([4.0, 1e-3, 1e-7], dtype=torch.float64)
        a = torch.diag(singular).repeat(4, 1)
        y = torch.randn(12, 2, dtype=torch.float64)
        variants, _, _ = solve_regularization_grid(a, y, (1e-4,))
        tsvd = next(row for row in variants if row["solver_family"] == "tsvd")
        ridge = next(row for row in variants if row["solver_family"] == "ridge")
        self.assertEqual(tsvd["retained_rank"], 2)
        lam = ridge["ridge_lambda"]
        expected_ridge = torch.linalg.solve(
            a.T @ a + lam * torch.eye(3, dtype=torch.float64), a.T @ y
        )
        torch.testing.assert_close(ridge["value"], expected_ridge, rtol=1e-9, atol=1e-10)
        self.assertLess(ridge["solver_closure_rel"], 1e-10)
        self.assertGreater(ridge["effective_rank"], 1.0)
        self.assertLess(ridge["effective_rank"], 3.0)

    def test_relative_scale_is_prediction_invariant_under_design_rescaling(self):
        a = torch.randn(40, 6, dtype=torch.float64)
        y = torch.randn(40, 2, dtype=torch.float64)
        left, _, _ = solve_regularization_grid(a, y, (1e-4,))
        right, _, _ = solve_regularization_grid(7.0 * a, y, (1e-4,))
        for family in ("full_ls", "tsvd", "ridge"):
            lv = next(row for row in left if row["solver_family"] == family)["value"]
            rv = next(row for row in right if row["solver_family"] == family)["value"]
            torch.testing.assert_close(a @ lv, (7.0 * a) @ rv, rtol=1e-9, atol=1e-10)

    def test_rank_deficient_and_invalid_inputs(self):
        column = torch.arange(1, 9, dtype=torch.float64)[:, None]
        a = torch.cat((column, column, torch.zeros_like(column)), dim=1)
        y = torch.randn(8, 2, dtype=torch.float64)
        variants, common, _ = solve_regularization_grid(a, y, (1e-4,))
        self.assertEqual(common["fp64_hard_rank"], 1)
        self.assertTrue(all(torch.isfinite(row["value"]).all() for row in variants))
        with self.assertRaisesRegex(ValueError, "FP64"):
            solve_regularization_grid(a.float(), y.float(), (1e-4,))
        with self.assertRaisesRegex(ValueError, "relative scales"):
            solve_regularization_grid(a, y, (0.0,))


def _synthetic_records(*, pf=True, rp=True, qq_gain=False, proxy_large=False, invalid=False):
    rows = []
    scales = audit.DEFAULT_RELATIVE_SCALES
    for article in range(3):
        for layer in (12, 23):
            for head in range(8):
                for source in audit.SOURCES:
                    unit = {
                        "article_index": article,
                        "article_id": f"quality_{article}",
                        "layer_id": layer,
                        "kv_head_id": head,
                        "seed": 0,
                        "source": source,
                        "budget": 128,
                        "query_count": 2048,
                    }
                    hashes = {
                        name: f"{name}:{article}:{layer}:{head}:{source}"
                        for name in audit.INPUT_HASH_FIELDS
                    }
                    rows.append(
                        {
                            **unit,
                            **hashes,
                            "status": "success",
                            "solver_family": "full_ls",
                            "method": "full_ls",
                            "relative_scale": None,
                            "L_proxy": 1.0,
                            "L_future": 1.0,
                            "solver_closure_rel": 0.0,
                            "qq_same_fit_future": True,
                            "value_norm_fro": 1.0,
                            "value_norm_inf": 1.0,
                            "kappa_fp64_retained": 10.0,
                        }
                    )
                    for family in ("tsvd", "ridge"):
                        for rho in scales:
                            target = family == "ridge" and rho == 1e-4
                            source_gain = (source == "prefill" and pf) or (source == "repeat" and rp)
                            gain = 0.10 if target and source_gain else 0.0
                            if target and source == "questionq" and qq_gain:
                                gain = 0.10
                            proxy = 1.02 if target and proxy_large else 1.005
                            if invalid and target and source == "prefill" and article == 0 and layer == 12 and head == 0:
                                proxy = 0.9
                            rows.append(
                                {
                                    **unit,
                                    **hashes,
                                    "status": "success",
                                    "solver_family": family,
                                    "method": f"{family}_rho_{rho:.0e}",
                                    "relative_scale": rho,
                                    "L_proxy": proxy,
                                    "L_future": 1.0 - gain,
                                    "solver_closure_rel": 0.0,
                                    "qq_same_fit_future": not (target and source == "questionq" and qq_gain),
                                    "value_norm_fro": 1.0,
                                    "value_norm_inf": 1.0,
                                    "kappa_fp64_retained": 10.0,
                                }
                            )
    return rows


class SummaryGateTests(unittest.TestCase):
    def classify(self, records, failures=()):
        pairs = audit.build_paired_tradeoffs(records)
        _, verdict = audit.build_interaction_summary(
            pairs,
            records,
            list(failures),
            expected_records=1296,
            expected_pairs=1152,
        )
        return verdict, pairs

    def test_supported_interaction(self):
        verdict, pairs = self.classify(_synthetic_records())
        self.assertEqual(verdict, "hypothesis_supported_in_screen")
        self.assertEqual(len(pairs), 1152)

    def test_pf_only_and_large_proxy_are_not_supported(self):
        verdict, _ = self.classify(_synthetic_records(rp=False))
        self.assertEqual(verdict, "hypothesis_not_supported_reassess_q_conditioning")
        verdict, _ = self.classify(_synthetic_records(proxy_large=True))
        self.assertEqual(verdict, "hypothesis_not_supported_reassess_q_conditioning")

    def test_qq_gain_or_full_ls_violation_is_numerically_invalid(self):
        verdict, _ = self.classify(_synthetic_records(qq_gain=True))
        self.assertEqual(verdict, "numerically_invalid")
        verdict, pairs = self.classify(_synthetic_records(invalid=True))
        self.assertEqual(verdict, "numerically_invalid")
        self.assertTrue(any(row["full_ls_optimum_violation"] for row in pairs))

    def test_failure_is_incomplete_and_outlier_is_not_removed(self):
        records = _synthetic_records()
        verdict, _ = self.classify(records, failures=[{"error": "injected"}])
        self.assertEqual(verdict, "incomplete")
        records[10]["value_norm_fro"] = 1e30
        flags = audit.build_outlier_flags(records)
        self.assertTrue(any(row["metric"] == "value_norm_fro" for row in flags))
        self.assertTrue(all(not row["excluded_from_summary"] for row in flags))


class TinyRunnerTests(unittest.TestCase):
    def test_question_pool_consumes_all_prompts_without_generation_prefix(self):
        model = SimpleNamespace(
            config=SimpleNamespace(
                _name_or_path="Qwen/tiny-test",
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )

        class Tokenizer:
            def __call__(self, prompt, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]])}

        questions = [
            {"question": "q1", "options": ["a", "b"]},
            {"question": "q2", "options": ["c", "d"]},
        ]
        calls = []

        def capture(**kwargs):
            calls.append(list(kwargs["generated_token_ids"]))
            return torch.randn(1, 4, 2, 3), 2

        with mock.patch.object(runner, "format_question", return_value="prompt") as formatting, \
             mock.patch.object(runner, "extract_query_vectors_from_generation", side_effect=capture), \
             mock.patch.object(runner, "_full_cache_as_compacted", return_value=()):
            pool, stats = runner._all_question_query_pool(
                article_index=0,
                article_id="quality_52845",
                article_text="article",
                questions=questions,
                selected_layers=(0,),
                model=model,
                tokenizer=Tokenizer(),
                full_cache=(),
                seq_len=10,
                query_count=8,
                seed=0,
                run_config_hash="hash",
                device="cpu",
            )
        self.assertEqual(tuple(pool.shape), (1, 2, 8, 3))
        self.assertEqual(len(calls), 2)
        self.assertTrue(stats["all_questions_used"])
        self.assertTrue(stats["sampling_without_replacement"])
        self.assertTrue(all(call.kwargs["add_generation_prompt"] is False for call in formatting.call_args_list))

    def test_offline_three_source_run_and_scalar_artifacts(self):
        torch.manual_seed(31)
        config = SimpleNamespace(
            model_type="qwen3",
            num_key_value_heads=2,
            num_attention_heads=4,
            num_hidden_layers=1,
            _name_or_path="Qwen/tiny-test",
            to_dict=lambda: {"model_type": "qwen3", "num_key_value_heads": 2},
        )
        model = SimpleNamespace(config=config)
        tokenizer = object()
        keys = torch.randn(1, 2, 12, 4)
        values = torch.randn(1, 2, 12, 4)
        cache = ((keys, values),)
        dataset = [
            {
                "article_id": "quality_52845",
                "article": "tiny article",
                "title": "tiny",
                "questions": [{"question": "q", "options": ["a", "b"]}],
            }
        ]

        def pool(source, **kwargs):
            offset = 0.0 if source == "prefill" else 0.25
            value = torch.randn(1, 2, 8, 4) + offset
            return value, {"source": source, "actual_queries_per_kv_head": 8}

        question_pool = torch.randn(1, 2, 8, 4)
        output = Path.cwd() / ".tmp_query_value_regularization_test"
        self.assertFalse(output.exists(), f"stale test directory: {output}")
        output.mkdir()
        try:
            with mock.patch.object(runner, "load_dataset", return_value=dataset), \
                 mock.patch.object(runner, "load_model_and_tokenizer", return_value=(model, tokenizer)), \
                 mock.patch.object(runner, "get_sliding_layer_info", return_value=(set(), None)), \
                 mock.patch.object(
                     runner,
                     "extract_full_kv_cache",
                     return_value=(12, cache, range(12), "formatted", 12),
                 ), \
                 mock.patch.object(runner, "_source_query_pool", side_effect=pool), \
                 mock.patch.object(
                     runner,
                     "_all_question_query_pool",
                     return_value=(
                         question_pool,
                         {"source": "questionq", "actual_queries_per_kv_head": 8},
                     ),
                 ):
                code = runner.main(
                    [
                        "--model-name", "Qwen/tiny-test",
                        "--article-indices", "0",
                        "--layers", "0",
                        "--kv-heads", "0,1",
                        "--budget", "2",
                        "--fit-query-count", "8",
                        "--device", "cpu",
                        "--output-dir", str(output),
                    ]
                )
                self.assertEqual(code, 0)
                manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["physical_units"], 2)
                self.assertEqual(manifest["design_count"], 6)
                self.assertEqual(manifest["successful_solver_records"], 54)
                with (output / "solver_records.csv").open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 54)
                self.assertEqual({row["source"] for row in rows}, set(audit.SOURCES))
                qq = [row for row in rows if row["source"] == "questionq"]
                for head in (0, 1):
                    self.assertEqual(
                        len({row["support_hash"] for row in qq if int(row["kv_head_id"]) == head}),
                        1,
                    )
                self.assertTrue(all(row["proxy_q_hash"] == row["future_q_hash"] for row in qq))
                self.assertEqual({path.suffix for path in output.iterdir()}, {".csv", ".json"})
        finally:
            shutil.rmtree(output)


if __name__ == "__main__":
    unittest.main()
