import argparse
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import scripts.run_multi_budget_downstream as downstream
from models.cache import CompactedPrefixCache


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return text.split()


class MultiBudgetDownstreamTest(unittest.TestCase):
    def test_parser_defaults_define_lightweight_experiment(self):
        args = downstream.build_parser().parse_args(["--output-dir", "out"])
        self.assertEqual(args.methods, ("M3K", "M7K"))
        self.assertEqual(args.fit_budget_ratios, downstream.FIT_BUDGET_RATIOS)
        self.assertEqual(args.eval_budget_ratios, downstream.EVAL_BUDGET_RATIOS)
        self.assertEqual(args.n_articles, 3)
        self.assertEqual(args.questions_per_article, -1)
        self.assertEqual(args.fit_seed, 0)
        self.assertEqual(args.max_new_tokens, 2048)
        downstream._validate_args(args)

    def test_eval_ratios_must_be_two_fit_endpoints(self):
        args = downstream.build_parser().parse_args(["--output-dir", "out"])
        args.eval_budget_ratios = (0.05, 0.09)
        with self.assertRaisesRegex(ValueError, "must occur once"):
            downstream._validate_args(args)

    def test_assemble_layer_heads_preserves_gqa_head_order(self):
        heads = []
        for head_id in range(2):
            heads.append(
                SimpleNamespace(
                    keys=torch.full((3, 2), 10.0 + head_id),
                    beta=torch.full((3,), 20.0 + head_id),
                    values=torch.full((3, 2), 30.0 + head_id),
                )
            )
        keys, beta, values = downstream._assemble_layer_heads(
            heads, torch.float32
        )
        self.assertEqual(tuple(keys.shape), (1, 2, 3, 2))
        self.assertEqual(tuple(beta.shape), (1, 2, 3))
        self.assertTrue(torch.equal(keys[0, 0], heads[0].keys))
        self.assertTrue(torch.equal(keys[0, 1], heads[1].keys))
        self.assertTrue(torch.equal(values[0, 1], heads[1].values))

    def test_build_cache_uses_all_fit_budgets_and_keeps_sliding_layer(self):
        full_cache = (
            (
                torch.arange(1 * 2 * 200 * 2, dtype=torch.float32).reshape(
                    1, 2, 200, 2
                ),
                torch.ones(1, 2, 200, 2),
            ),
            (
                torch.full((1, 2, 200, 2), 7.0),
                torch.full((1, 2, 200, 2), 8.0),
            ),
        )
        q_fit = torch.ones(2, 2, 20, 2)
        model = SimpleNamespace(
            config=SimpleNamespace(
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
        calls = []

        def fake_run(problem, omp, config, method_ids):
            del omp
            calls.append((problem.layer_id, problem.kv_head_id, config.budgets))
            budget = config.budgets[0]
            cache = SimpleNamespace(
                keys=problem.full_k[:budget].clone(),
                beta=torch.zeros(budget),
                values=problem.full_v[:budget].clone(),
            )
            return SimpleNamespace(caches={(method_ids[0], budget): cache})

        with patch.object(downstream, "run_multi_budget_experiment", fake_run):
            cache, metadata = downstream._build_method_budget_cache(
                full_cache=full_cache,
                q_fit_all=q_fit,
                model=model,
                method_id="M7K",
                target_ratio=0.05,
                fit_budget_ratios=downstream.FIT_BUDGET_RATIOS,
                sample_id="sample",
                omp=object(),
                sliding_layers={1},
            )

        self.assertEqual(len(calls), 2)
        self.assertTrue(all(len(budgets) == 5 for _, _, budgets in calls))
        self.assertEqual([head for _, head, _ in calls], [0, 1])
        self.assertEqual(len(metadata), 2)
        self.assertEqual(tuple(cache[0][0].shape), (1, 2, 10, 2))
        self.assertIs(cache[1][0], full_cache[1][0])
        self.assertIs(cache[1][2], full_cache[1][1])
        self.assertTrue(torch.equal(cache[1][1], torch.zeros(1, 2, 200)))

    def test_sliding_layer_uses_dynamic_cache_layer(self):
        compacted = (
            (
                torch.zeros(1, 1, 2, 2),
                torch.zeros(1, 1, 2),
                torch.zeros(1, 1, 2, 2),
            ),
            (
                torch.ones(1, 1, 4, 2),
                torch.zeros(1, 1, 4),
                torch.ones(1, 1, 4, 2),
            ),
        )
        cache = CompactedPrefixCache(
            compacted,
            original_seq_len=4,
            sliding_layer_indices={1},
            sliding_window=4,
        )
        self.assertTrue(cache.is_sliding(1))

    def test_thinking_fields_cover_closed_and_truncated_reasoning(self):
        tokenizer = FakeTokenizer()
        closed = downstream._thinking_fields(
            "<think>one two three</think> A", tokenizer, 4
        )
        self.assertTrue(closed["think_closed"])
        self.assertEqual(closed["reasoning_tokens"], 3)
        self.assertEqual(closed["final_answer_tokens"], 1)
        open_think = downstream._thinking_fields(
            "<think>one two", tokenizer, 2048
        )
        self.assertFalse(open_think["think_closed"])
        self.assertEqual(open_think["reasoning_tokens"], 2048)
        self.assertEqual(open_think["final_answer_tokens"], 0)

    def test_summary_and_pairing_expect_five_records_per_question(self):
        records = []
        conditions = [
            ("FullKV", None, None, True),
            ("M3K", 0, 0.05, True),
            ("M3K", 4, 0.10, True),
            ("M7K", 0, 0.05, False),
            ("M7K", 4, 0.10, True),
        ]
        for question_id in ("q0", "q1"):
            for method, budget_index, ratio, correct in conditions:
                records.append(
                    {
                        "sample_id": "sample",
                        "fit_seed": 0,
                        "question_id": question_id,
                        "method_id": method,
                        "budget_index": budget_index,
                        "budget_ratio": ratio,
                        "correct": correct,
                        "parse_success": True,
                        "think_closed": True,
                        "hit_max_new_tokens": False,
                        "generated_tokens": 8,
                        "reasoning_tokens": 6,
                        "parsed_answer": 1,
                    }
                )
        self.assertEqual(len(records), 5 * 2)
        summary = downstream._build_qa_summary(records)
        self.assertEqual(len(summary), 5)
        transitions = downstream._build_paired_transitions(records)
        self.assertEqual(len(transitions), 4)
        self.assertEqual(
            sum(row["transition"] == "correct_to_wrong" for row in transitions),
            2,
        )
        elasticity = downstream._build_elasticity_summary(
            records, downstream.EVAL_BUDGET_RATIOS
        )
        self.assertEqual(elasticity[0]["wrong_to_correct"], 2)
        self.assertGreater(elasticity[0]["accuracy_gain"], 0)

    def test_generation_condition_is_thinking_on_greedy_and_2048(self):
        captured = {}

        def fake_format(*args, **kwargs):
            captured["format_kwargs"] = kwargs
            return "formatted"

        def fake_generate(**kwargs):
            captured["generate_kwargs"] = kwargs
            return "<think>brief reasoning</think> B", 5, True

        question = {
            "question": "Which option?",
            "options": ["one", "two", "three", "four"],
            "gold_label": 2,
            "question_unique_id": "q0",
        }
        with patch("evaluation.utils.format_question", fake_format), patch(
            "evaluation.utils.parse_model_choice", return_value=2
        ), patch(
            "models.generate.generate_with_compacted_cache", fake_generate
        ):
            rows = downstream._generate_condition(
                model=object(),
                tokenizer=FakeTokenizer(),
                model_name="/models/Qwen3-4B",
                compacted_cache=((object(), object(), object()),),
                questions=[question],
                sample_id="sample",
                dataset_index=0,
                method_id="M7K",
                budget_index=4,
                budget_ratio=0.10,
                budget_tokens=100,
                original_seq_len=1000,
                fit_seed=0,
                max_new_tokens=2048,
            )
        self.assertTrue(captured["format_kwargs"]["enable_thinking"])
        self.assertFalse(captured["generate_kwargs"]["do_sample"])
        self.assertEqual(captured["generate_kwargs"]["max_new_tokens"], 2048)
        self.assertTrue(rows[0]["correct"])
        self.assertTrue(rows[0]["think_closed"])

    def test_csv_omits_full_response_and_truncates_final_answer(self):
        rows = downstream._qa_csv_rows(
            [{"response_text": "hidden", "final_answer_text": "x" * 300}]
        )
        self.assertNotIn("response_text", rows[0])
        self.assertEqual(len(rows[0]["final_answer_text"]), 256)

    def test_tensor_serialization_and_tensor_artifact_directories_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "Tensor"):
            downstream._json_safe(torch.ones(2))
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "artifacts").mkdir()
            with self.assertRaisesRegex(ValueError, "tensor artifacts"):
                downstream._validate_scalar_output_dir(output_dir)
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "legacy.pt").write_bytes(b"not-a-tensor")
            with self.assertRaisesRegex(ValueError, "tensor artifacts"):
                downstream._validate_scalar_output_dir(output_dir)

    def test_runner_source_never_saves_tensors(self):
        source = inspect.getsource(downstream)
        self.assertNotIn("torch.save", source)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            with patch("torch.save") as save:
                downstream._write_jsonl(path, [{"loss": 0.25}])
            save.assert_not_called()


class GreedyGenerationInterfaceTest(unittest.TestCase):
    def test_generation_functions_default_to_sampling_for_compatibility(self):
        from models.generate import (
            _sampling_generation_kwargs,
            generate_with_compacted_cache,
            generate_with_compacted_cache_batch,
        )

        self.assertTrue(
            inspect.signature(generate_with_compacted_cache).parameters[
                "do_sample"
            ].default
        )
        self.assertTrue(
            inspect.signature(generate_with_compacted_cache_batch).parameters[
                "do_sample"
            ].default
        )
        self.assertEqual(
            _sampling_generation_kwargs(False, 0.7, 20, 0.9),
            {"do_sample": False},
        )
        self.assertEqual(
            _sampling_generation_kwargs(True, 0.7, 20, 0.9),
            {
                "do_sample": True,
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.9,
            },
        )


if __name__ == "__main__":
    unittest.main()
