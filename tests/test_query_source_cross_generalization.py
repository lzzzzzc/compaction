"""Tests for the three-source AM cross-generalization experiment."""
from __future__ import annotations

import csv
import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from compaction.analysis import query_source_cross_generalization as cross
from compaction.analysis.query_value_regularization import SupportBeta, parameter_hash
from compaction.analysis.value_lsq_solvers import solve_regularization_grid
from scripts import run_query_source_cross_generalization as runner


def _synthetic_eval(pattern: str = "mixed") -> list[dict]:
    records = []
    for article in range(3):
        for layer in (12, 23):
            for head in range(8):
                for test_source in cross.TEST_SOURCES:
                    matched = cross.TEST_TO_FIT[test_source]
                    for fit_source in cross.FIT_SOURCES:
                        if pattern == "specialization":
                            loss = 1.0 if fit_source == matched else 1.1
                        elif pattern == "qq_universal":
                            loss = 0.8 if fit_source == "questionq" else 1.0
                        else:
                            loss = 1.0
                        parameter = f"p:{article}:{layer}:{head}:{fit_source}"
                        records.append(
                            {
                                "article_index": article,
                                "article_id": f"quality_{article}",
                                "layer_id": layer,
                                "kv_head_id": head,
                                "seed": 0,
                                "budget": 128,
                                "fit_query_count": 2048,
                                "fit_source": fit_source,
                                "test_source": test_source,
                                "status": "success",
                                "test_q_hash": f"q:{article}:{layer}:{head}:{test_source}",
                                "test_target_hash": f"y:{article}:{layer}:{head}:{test_source}",
                                "L_test": loss,
                                "parameter_hash": parameter,
                                "parameter_hash_before_test": parameter,
                                "parameter_hash_after_test": parameter,
                                "test_refit": False,
                            }
                        )
    return records


class CrossSummaryTests(unittest.TestCase):
    def classify(self, pattern: str, *, failures=0):
        matrix, invalid = cross.build_regret_matrix(_synthetic_eval(pattern))
        self.assertEqual(invalid, 0)
        summary, verdict = cross.build_cell_summary(
            matrix,
            failure_count=failures,
            expected_fit_records=144,
            actual_fit_records=144,
            expected_eval_records=432,
        )
        return matrix, summary, verdict

    def test_target_specific_regret_and_specialization(self):
        matrix, summary, verdict = self.classify("specialization")
        self.assertEqual(len(matrix), 432)
        self.assertEqual(verdict, "source_specialization_supported")
        self.assertTrue(
            all(row["absolute_regret"] == 0 for row in matrix if row["matched_source"])
        )
        self.assertEqual(summary[-1]["prefill_specialization_cells"], 6)
        self.assertEqual(summary[-1]["repeat_specialization_cells"], 6)
        self.assertEqual(summary[-1]["questionq_specialization_cells"], 6)

    def test_qq_universal_mixed_and_incomplete_verdicts(self):
        _, summary, verdict = self.classify("qq_universal")
        self.assertEqual(verdict, "questionq_universally_dominant")
        self.assertEqual(summary[-1]["prefill_questionq_dominant_cells"], 6)
        self.assertEqual(summary[-1]["repeat_questionq_dominant_cells"], 6)
        self.assertEqual(summary[-1]["questionq_questionq_dominant_cells"], 6)
        _, _, verdict = self.classify("mixed")
        self.assertEqual(verdict, "mixed_cross_generalization_pattern")
        _, _, verdict = self.classify("specialization", failures=1)
        self.assertEqual(verdict, "incomplete")

    def test_shared_test_and_frozen_parameter_guards(self):
        records = _synthetic_eval("mixed")
        records[0]["test_q_hash"] = "wrong"
        matrix, invalid = cross.build_regret_matrix(records)
        self.assertEqual(invalid, 1)
        self.assertTrue(any(not row["numerically_valid"] for row in matrix))
        records = _synthetic_eval("mixed")
        records[0]["parameter_hash_after_test"] = "mutated"
        _, invalid = cross.build_regret_matrix(records)
        self.assertEqual(invalid, 1)


class FullLSAndEvaluationTests(unittest.TestCase):
    def test_empty_regularization_grid_is_full_ls_only(self):
        torch.manual_seed(7)
        design = torch.randn(24, 5, dtype=torch.float64)
        target = torch.randn(24, 3, dtype=torch.float64)
        variants, _, spectrum = solve_regularization_grid(design, target, ())
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0]["solver_family"], "full_ls")
        self.assertEqual(len(spectrum), 5)
        expected = torch.linalg.pinv(
            design, rtol=max(design.shape) * torch.finfo(torch.float64).eps
        ) @ target
        torch.testing.assert_close(variants[0]["value"], expected, rtol=1e-10, atol=1e-11)

    def test_frozen_cross_evaluation(self):
        torch.manual_seed(11)
        keys = torch.randn(2, 3)
        beta = torch.randn(2)
        value = torch.randn(2, 3, dtype=torch.float64)
        support = SupportBeta(
            indices=(0, 1),
            keys=keys,
            beta=beta,
            support_hash="s",
            keys_hash="k",
            beta_hash="b",
            elapsed_seconds=0.0,
        )
        metadata = {
            "article_index": 0,
            "article_id": "quality_52845",
            "layer_id": 12,
            "kv_head_id": 0,
            "seed": 0,
            "budget": 2,
            "fit_query_count": 4,
            "fit_source": "prefill",
            "solver_family": "full_ls",
        }
        metadata["parameter_hash"] = parameter_hash(keys, beta, value)
        qtest = torch.randn(5, 3)
        target = torch.randn(5, 3, dtype=torch.float64)
        result = cross.evaluate_frozen_solution(
            state={"value": value, "record": metadata},
            support=support,
            q_test=qtest,
            test_target=target,
            test_source="questionq_test",
            test_query_count=5,
        )
        self.assertFalse(result["test_refit"])
        self.assertEqual(
            result["parameter_hash_before_test"], result["parameter_hash_after_test"]
        )


class TinyRunnerTests(unittest.TestCase):
    def test_tiny_three_by_three_pipeline_and_scalar_artifacts(self):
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

        def source_pool(source, master_query_count, **kwargs):
            offset = 0.0 if source == "prefill" else 0.25
            value = torch.randn(1, 2, master_query_count, 4) + offset
            return value, {
                "source": source,
                "actual_queries_per_kv_head": master_query_count,
                "tensor_persisted": False,
            }

        question_pool = torch.randn(1, 2, 12, 4)
        output = Path.cwd() / ".tmp_query_source_cross_generalization_test"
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
                 mock.patch.object(runner, "_source_query_pool", side_effect=source_pool), \
                 mock.patch.object(
                     runner,
                     "_all_question_query_pool",
                     return_value=(
                         question_pool,
                         {
                             "source": "questionq",
                             "actual_queries_per_kv_head": 12,
                             "all_questions_used": True,
                             "sampling_without_replacement": True,
                             "answer_tokens_used": False,
                             "assistant_generation_prefix_used": False,
                             "tensor_persisted": False,
                         },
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
                        "--test-query-count", "4",
                        "--device", "cpu",
                        "--no-resume",
                        "--output-dir", str(output),
                    ]
                )
            self.assertEqual(code, 0)
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["expected_fit_records"], 6)
            self.assertEqual(manifest["successful_fit_records"], 6)
            self.assertEqual(manifest["expected_eval_records"], 18)
            self.assertEqual(manifest["successful_eval_records"], 18)
            with (output / "cross_eval_records.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                evaluations = list(csv.DictReader(handle))
            self.assertEqual(len(evaluations), 18)
            self.assertEqual({row["fit_source"] for row in evaluations}, set(cross.FIT_SOURCES))
            self.assertEqual({row["test_source"] for row in evaluations}, set(cross.TEST_SOURCES))
            with (output / "query_stats.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                query_stats = list(csv.DictReader(handle))
            self.assertTrue(all(row["fit_test_disjoint"] == "True" for row in query_stats))
            self.assertEqual({path.suffix for path in output.iterdir()}, {".csv", ".json"})
            with self.assertRaises(TypeError):
                runner._write_json(output / "forbidden.json", {"tensor": torch.ones(1)})
        finally:
            shutil.rmtree(output)


if __name__ == "__main__":
    unittest.main()
