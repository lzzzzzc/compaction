"""Numerical controls plus an offline tiny-Qwen integration test; no model download."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from compaction.analysis import query_content_position_control as control
from scripts import run_query_content_position_control as runner


def metadata(head=0, group="PP"):
    return {"article_index": 0, "article_id": "quality_52845", "layer_id": 0,
            "kv_head_id": head, "seed": 0, "budget": 4, "query_count": 32, "group": group}


class PairingTests(unittest.TestCase):
    def test_alignment_requires_span_and_token_and_excludes_cross_boundary(self):
        pairs = control.align_body_tokens(
            [9, 10, 11, 12, 13], [(0, 3), (3, 5), (5, 7), (7, 9), (9, 12)], (3, 10),
            [7, 10, 99, 12, 13], [(0, 20), (20, 22), (22, 24), (24, 26), (26, 29)], (20, 27))
        self.assertEqual([(r.prefill_index, r.repeat_index, r.start, r.end) for r in pairs],
                         [(1, 1, 0, 2), (3, 3, 4, 6)])

    def test_split_is_disjoint_before_gqa_and_reproducible(self):
        fit, select = control.split_pair_indices(30, 32, 16, 4, 8)
        self.assertEqual((len(fit), len(select)), (8, 4))
        self.assertFalse(set(fit.tolist()) & set(select.tolist()))
        fit2, select2 = control.split_pair_indices(30, 32, 16, 4, 8)
        self.assertTrue(torch.equal(fit, fit2) and torch.equal(select, select2))

    def test_insufficient_and_nondivisible_counts_fail(self):
        for args in ((10, 32, 16, 4, 0), (30, 31, 16, 4, 0)):
            with self.assertRaises(ValueError):
                control.split_pair_indices(*args)

    def test_gqa_keeps_head_then_token_order(self):
        q = torch.arange(4 * 5 * 2).reshape(4, 5, 2)
        got = control.kv_head_rows(q, 1, 2, torch.tensor([1, 4]))
        self.assertTrue(torch.equal(got, torch.stack([q[2, 1], q[2, 4], q[3, 1], q[3, 4]])))

    def test_rope_identity_and_quarter_turn(self):
        q = torch.tensor([[[1., 2., 3., 4.]]], dtype=torch.bfloat16)
        zeros, ones = torch.zeros((1, 4), dtype=q.dtype), torch.ones((1, 4), dtype=q.dtype)
        self.assertTrue(torch.equal(control.apply_query_rope(q, ones, zeros), q))
        self.assertTrue(torch.equal(control.apply_query_rope(q, zeros, ones),
                                    torch.tensor([[[-3., -4., 1., 2.]]], dtype=q.dtype)))

    def test_content_and_position_degeneracies(self):
        torch.manual_seed(10)
        p, r = torch.randn(4, 10, 8).bfloat16(), torch.randn(4, 10, 8).bfloat16()
        phase = torch.randn(10, 4).repeat(1, 2)
        cp, sp = phase.cos().bfloat16(), phase.sin().bfloat16()
        cr, sr = (phase + 1).cos().bfloat16(), (phase + 1).sin().bfloat16()
        same_content = control.construct_groups(p, p, cp, sp, cr, sr)
        self.assertTrue(torch.equal(same_content["PP"], same_content["RP"]))
        self.assertTrue(torch.equal(same_content["PF"], same_content["RF"]))
        same_position = control.construct_groups(p, r, cp, sp, cp, sp)
        self.assertTrue(torch.equal(same_position["PP"], same_position["PF"]))
        self.assertTrue(torch.equal(same_position["RP"], same_position["RF"]))


class FittingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.k, self.v = torch.randn(24, 8), torch.randn(24, 8)
        self.q = torch.randn(32, 8)
        self.config = control.ControlConfig(4, 32, 16)
        self.indices = control.select_shared_support(self.k, self.q[:16], self.q[16:], self.config)

    def fit(self, q=None, group="PP"):
        return control.fit_fixed_support(full_k=self.k, full_v=self.v,
            q_fit=self.q if q is None else q, indices=self.indices,
            config=self.config, metadata=metadata(group=group))

    def test_same_support_fresh_beta_and_value_per_arm(self):
        states = [self.fit(self.q + i * .2, g) for i, g in enumerate(control.GROUPS)]
        self.assertEqual(len({s.fit_record["keys_hash"] for s in states}), 1)
        self.assertTrue(all(s.indices == self.indices for s in states))
        self.assertFalse(torch.equal(states[0].beta, states[-1].beta))
        # LS stationarity is an independent check that Value matches this arm's final routing.
        for i, s in enumerate(states):
            q = self.q + i * .2
            a = control.compact_design(q, s.keys, s.beta)
            y = control.teacher_output(q, self.k, self.v)
            residual = a.T @ (a @ s.values - y)
            self.assertLess(float(residual.norm()), 2e-4)

    def test_all_keys_identity_reconstruction(self):
        # A budget containing every original key admits the exact full output.
        cfg = control.ControlConfig(24, 64, 32)
        q = torch.randn(64, 8)
        state = control.fit_fixed_support(full_k=self.k, full_v=self.v, q_fit=q,
                                           indices=list(range(24)), config=cfg, metadata=metadata())
        self.assertLess(state.fit_record["fit_relative_frobenius_squared"], 1e-9)

    def test_teacher_once_frozen_evaluation_and_mutation_guard(self):
        states = {g: self.fit(group=g) for g in control.GROUPS}
        with mock.patch.object(control, "teacher_output", wraps=control.teacher_output) as teacher:
            rows = control.evaluate_question(states=states, full_k=self.k, full_v=self.v,
                q_test=torch.randn(12, 8), metadata={**metadata(), "question_id": "q1"})
            self.assertEqual(teacher.call_count, 1)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["parameter_hash_before_test"] == r["parameter_hash_after_test"] for r in rows))
        states["PP"].values.add_(1)
        with self.assertRaisesRegex(RuntimeError, "changed before Q-test"):
            control.evaluate_question(states=states, full_k=self.k, full_v=self.v,
                q_test=torch.randn(12, 8), metadata={**metadata(), "question_id": "q2"})

    def test_beta_failure_has_no_cholesky_fallback(self):
        with mock.patch("torch.linalg.lstsq", side_effect=RuntimeError("solver failed")), \
             mock.patch("torch.linalg.cholesky", side_effect=AssertionError("fallback forbidden")) as cholesky:
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                control.StrictControlOMP()._nnls_pg(torch.randn(8, 2), torch.randn(8))
            cholesky.assert_not_called()

    def test_value_failure_has_no_ridge_fallback(self):
        original = torch.linalg.lstsq
        calls = []
        def solve(a, b, *args, **kwargs):
            calls.append(b.shape[1])
            if b.shape[1] != 1:
                raise RuntimeError("Value failure")
            return original(a, b, *args, **kwargs)
        with mock.patch("torch.linalg.lstsq", side_effect=solve), \
             mock.patch("torch.linalg.cholesky") as cholesky:
            with self.assertRaisesRegex(RuntimeError, "Value failure"):
                self.fit()
            cholesky.assert_not_called()
        self.assertEqual(calls, [1, 8])

    def test_rank_and_nonfinite_controls(self):
        diag = control.routing_diagnostics(torch.ones(30, 4) / 4)
        self.assertEqual(diag["routing_rank"], 1)
        self.assertTrue(diag["routing_rank_deficient"])
        q = self.q.clone()
        q[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.fit(q)


class SummaryTests(unittest.TestCase):
    def records(self, losses, head=0):
        return [{**metadata(head, g), "loss": loss, "support_hash": "shared",
                 "question_ids_hash": "same", "num_test_queries": 10,
                 "num_questions": 2, "test_target_frobenius_squared": 100.}
                for g, loss in zip(control.GROUPS, losses)]

    def test_additive_rf_best_is_not_interaction(self):
        paired, _ = control.build_effect_summaries(self.records([10., 8., 7., 5.]))
        self.assertEqual(paired[0]["interaction"], 0.)
        self.assertEqual(paired[0]["repeat_gain"], 5.)
        self.assertEqual(paired[0]["position_at_repeat_content"], 2.)

    def test_head_pairing_precedes_article_median_and_layers_stay_separate(self):
        records = self.records([10., 8., 7., 5.], 0) + self.records([4., 3., 2., .5], 1)
        other_layer = [{**r, "layer_id": 1} for r in self.records([3., 2., 1., .5], 0)]
        paired, summaries = control.build_effect_summaries(records + other_layer)
        self.assertEqual(len(paired), 3)
        self.assertEqual(len([r for r in summaries if r["summary_level"] == "layer"]), 2)
        first = next(r for r in summaries if r["summary_level"] == "article_layer" and r["layer_id"] == 0)
        self.assertEqual(first["num_complete_heads"], 2)
        self.assertEqual(first["interaction"], .25)

    def test_missing_arm_excluded_and_duplicate_or_mismatched_pair_rejected(self):
        records = self.records([10., 8., 7., 5.])
        self.assertEqual(control.build_effect_summaries(records[:3]), ([], []))
        with self.assertRaises(ValueError):
            control.build_effect_summaries(records + records[:1])
        records[0]["support_hash"] = "different"
        with self.assertRaises(ValueError):
            control.build_effect_summaries(records)

    def test_question_aggregation_sums_sse_and_energy_not_losses(self):
        rows = []
        for qid, sse, energy in (("q1", 2., 4.), ("q2", 3., 100.)):
            rows.append({**metadata(), "question_id": qid, "num_test_queries": 10,
                         "test_residual_frobenius_squared": sse,
                         "test_target_frobenius_squared": energy,
                         "support_hash": "s", "parameter_hash_before_test": "p",
                         "parameter_hash_after_test": "p"})
        result = control.aggregate_question_records(rows, 2)
        self.assertAlmostEqual(result[0]["loss"], 5. / 104.)
        self.assertEqual(control.aggregate_question_records(rows[:1], 2), [])
        rows[0]["parameter_hash_after_test"] = "changed"
        with self.assertRaises(ValueError):
            control.aggregate_question_records(rows, 2)

    def test_scalar_output_rejects_tensor_at_any_depth(self):
        for value in (torch.tensor(1.), {"nested": [torch.zeros(2)]}):
            with self.assertRaises(TypeError):
                runner.scalar_payload(value)
        self.assertEqual(runner.scalar_payload({"x": 1, "heads": [0, 1]}), {"x": 1, "heads": [0, 1]})


HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is needed for tiny Qwen tests")
class TinyQwenTests(unittest.TestCase):
    @staticmethod
    def model(device="cpu"):
        from transformers import Qwen3Config
        from models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
        config = Qwen3Config(vocab_size=80, hidden_size=32, intermediate_size=48,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=8, max_position_embeddings=2048, attention_dropout=0.,
                            pad_token_id=0, bos_token_id=1, eos_token_id=2)
        config._attn_implementation = "sdpa"
        torch.manual_seed(101)
        return Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()

    @staticmethod
    def tokenizer():
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "<|im_start|>": 3, "<|im_end|>": 4}
        for token in ["user", "assistant", "system"] + [f"word{i}" for i in range(45)]:
            vocab[token] = len(vocab)
        raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                    bos_token="[BOS]", eos_token="[EOS]", additional_special_tokens=["<|im_start|>", "<|im_end|>"])
        tokenizer.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        return tokenizer

    def test_native_attention_query_chunk_positions_and_cache_isolation(self):
        from compaction.analysis.query_content_position_capture import capture_queries
        model = self.model()
        ids = torch.tensor([[6, 7, 8, 9, 10, 11, 12]])
        seen = []
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        def sdpa(q, *args, **kwargs):
            seen.append(q.detach().clone())
            return original_sdpa(q, *args, **kwargs)
        with mock.patch("torch.nn.functional.scaled_dot_product_attention", side_effect=sdpa):
            captures, cache = capture_queries(model, ids, [0, 1], [1, 3, 6], chunk_size=3)
        self.assertEqual(len(seen), 6)
        for layer in (0, 1):
            native_q = torch.cat(seen[layer::2], dim=2)[0, :, [1, 3, 6], :]
            self.assertTrue(torch.equal(captures[layer].native_post_rope, native_q))
            self.assertEqual(captures[layer].position_ids.tolist(), [1, 3, 6])
        before = runner.cache_digest(cache, [0, 1])
        suffix, new_cache = capture_queries(model, ids[:, :3], [0, 1], [0, 2], full_cache=cache, chunk_size=2)
        self.assertEqual(suffix[0].position_ids.tolist(), [7, 9])
        self.assertEqual((cache.get_seq_length(), new_cache.get_seq_length()), (7, 10))
        self.assertEqual(before, runner.cache_digest(cache, [0, 1]))
        self.assertFalse(model.model.layers[0].self_attn.q_norm._forward_hooks)

    def test_question_format_default_compatibility_and_no_assistant_prefix(self):
        from evaluation.utils import format_question
        tokenizer = self.tokenizer()
        old = format_question(tokenizer, "word1", ["word2", "word3"], model_name="Qwen3", enable_thinking=False)
        new = format_question(tokenizer, "word1", ["word2", "word3"], model_name="Qwen3", enable_thinking=False,
                              add_generation_prompt=False)
        self.assertEqual(old, new + "<|im_start|>assistant\n")
        self.assertNotIn("assistant", new)

    def run_pilot(self, device):
        model, tokenizer = self.model(device), self.tokenizer()
        article = {"article_id": "quality_52845", "article": " ".join(f"word{i}" for i in range(40)),
                   "questions": [{"question_unique_id": f"q{i}", "question": f"word{i} word2",
                                  "options": ["word3", "word4", "word5", "word6"],
                                  "gold_label": "NEVER_FEED_THIS_LABEL"} for i in range(3)]}
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch("evaluation.datasets.load_dataset", return_value=[article]), \
             mock.patch("evaluation.utils.load_model_and_tokenizer", return_value=(model, tokenizer)):
            code = runner.main(["--model-name", "Qwen/tiny-test", "--article-indices", "0",
                                "--layers", "1", "--kv-heads", "0", "--budget", "4",
                                "--fit-query-count", "32", "--selection-query-count-per-source", "16",
                                "--chunk-size", "16", "--system-prompt", "", "--device", device,
                                "--output-dir", directory])
            path = Path(directory)
            manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
            failures = (path / "failures.csv").read_text(encoding="utf-8-sig")
            self.assertEqual(code, 0, failures)
            self.assertTrue(manifest["execution_complete"])
            self.assertEqual((manifest["actual_fit_records"], manifest["actual_eval_records"]), (4, 4))
            with (path / "eval_records.csv").open(encoding="utf-8-sig", newline="") as stream:
                evaluation = list(csv.DictReader(stream))
            self.assertEqual({int(row["num_questions"]) for row in evaluation}, {3})
            self.assertEqual(len({row["support_hash"] for row in evaluation}), 1)
            self.assertEqual({p.suffix for p in path.iterdir()}, {".csv", ".json"})

    def test_tiny_cpu_end_to_end_all_questions_scalar_artifacts(self):
        self.run_pilot("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_tiny_gpu_single_unit_smoke(self):
        self.run_pilot("cuda")


if __name__ == "__main__":
    unittest.main()
