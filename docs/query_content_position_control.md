# RepeatQ content × RoPE position control

This pilot separates the explicit RoPE rotation at a selected layer from that
layer's normalized, pre-RoPE Q representation. The latter still contains effects
of upstream positions and context. This is a fixed-support mechanism experiment,
not a reproduction of the old independently selected Prefill/Repeat pipelines.

## Protocol

Defaults: Qwen3-4B, QuALITY indices `0,1,2` (IDs `52845,30029,62139`), layers
`12,23`, every KV head, budget 128, seed 0, 2048 fitting queries per KV head.
The expected Qwen3-4B run has 48 paired units and 192 fits/evaluations.

Only article-body tokens with identical body-relative character spans and token
IDs are matched. A shared token-level split supplies disjoint selection and fit
pools before GQA expansion. OMP selects one support from 1024 PP + 1024 RF rows;
each arm then fits its own beta and Value. No QuestionQ enters either stage.

| Arm | Pre-RoPE content | Actual source RoPE positions |
| --- | --- | --- |
| PP | Prefill | Prefill |
| PF | Prefill | Repeat |
| RP | Repeat | Prefill |
| RF | Repeat | Repeat |

The model and RoPE arithmetic use BF16. Selection, beta/Value fitting, and loss
use FP32, with TF32 disabled. Beta uses `torch.linalg.lstsq` followed by clamping
weights to at least `1e-12`; Value uses `torch.linalg.lstsq` with no ridge. OMP
selects one Key and refits at every step. No key deletion, weight upper bound,
progressive schedule, or solver fallback is used. The existing production and
query-source-control solvers are unchanged.

The frozen context K/V includes the entire formatted context, including template
tokens. Reconstruction normalizes over this context alone, without a causal
mask. QuestionQ itself comes from normal causal forward passes over the full
context and each real question/options prompt. All questions and all their prompt
tokens are evaluated; no assistant generation prefix, answer, or gold label is
fed to the model. Repeat/QuestionQ captures each use a cloned full context cache.

## Run

Use the repository numerical environment (Python 3.12, PyTorch 2.8.0,
Transformers 4.57.1 in `requirements.txt`) and a BF16-capable GPU. No vLLM
generation or trained query model is needed. Run from the repository root.

First run the offline tests; the tiny Qwen tests create random weights and a tiny
local tokenizer, and do not download a model:

```bash
python -m unittest discover -s tests -p test_query_content_position_control.py -v
```

Then perform the real-model single-unit smoke:

```bash
python -u scripts/run_query_content_position_control.py --model-name /share/home/22551317/Models/Qwen3-4B --article-indices 0 --layers 12 --kv-heads 0 --output-dir outputs/query_content_position_smoke
```

Finally run the 48-unit pilot:

```bash
python -u scripts/run_query_content_position_control.py --model-name /share/home/22551317/Models/Qwen3-4B --output-dir outputs/query_content_position_qwen3_4b
```

Each output directory must be empty. There is no resume or overwrite mode. To
rerun, supply a new directory. `--chunk-size` controls forward memory usage
(default 1024). The pilot requires a fast tokenizer and static RoPE frequencies;
overlength inputs, insufficient matched tokens, or invalid query counts fail
explicitly rather than triggering truncation, repeated sampling, or rescaling.
Query counts must be divisible by the model's number of attention heads per KV
head. Defaults use 512 fit body tokens + 256 selection body tokens for GQA=4.

## Outputs and interpretation

Only CSV scalar records and a tensor-free JSON manifest are written:

- `fit_records.csv`: one record per arm and unit, support/parameter hashes,
  fit SSE, target energy, and routing rank diagnostics.
- `eval_records.csv`: one record per arm and unit after all questions complete.
  Loss is **sum(SSE) / (sum(target energy) + 1e-12)**, not mean question loss.
- `paired_effects.csv`: complete four-arm units only, with the four losses and
  paired position/content gains, interaction, and `repeat_gain = L_PP - L_RF`.
- `article_layer_summary.csv`: head medians of paired effects within each
  article/layer, then article-median summaries for each layer separately;
  positive fractions are descriptive, not significance tests.
- `query_stats.csv`: token alignment/split provenance, actual positions, counts,
  phase hashes, and provenance for every question prompt.
- `numerical_checks.csv`: native post-RoPE reconstruction, routing rank, and
  original context cache preservation.
- `failures.csv` and `run_manifest.json`: failure stages, configuration, article
  IDs, code/model/runtime provenance, expected/actual counts, and coverage.

The interaction is `L_PF + L_RP - L_PP - L_RF`. A positive value means the joint
gain exceeds the two separate gains. RF being best alone does not establish
interaction. If the paired RF improvement over PP is not stable, report:
“当前固定-support、正文配对设置未复现待解释现象；不据此排除 content 或 position。”

Routing rank deficiencies are reported and never change the solver or fitted
parameters. A finite fit can be retained with this flag; inspect flagged units
before interpreting apparent effects. Any unit missing an arm or a question is
excluded from the paired summary. Completion counts do not imply scientific
support for any explanation; no automatic mechanism classifier is emitted.

## Local validation boundary

Validation on the development machine uses PyTorch 2.9.1+cu128,
Transformers 4.57.1, and an RTX 5060 Ti. The local Conda environment needs
`MKL_THREADING_LAYER=SEQUENTIAL` and `OMP_NUM_THREADS=1` to avoid its duplicate
OpenMP runtime initialization. No `KMP_DUPLICATE_LIB_OK` workaround is used.

The tests cover native SDPA Q equality, actual positions across chunks, cache
isolation, token/GQA pairing, fixed support, independent fits, no fallback,
frozen evaluation, weighted loss aggregation, and the CPU/GPU end-to-end flow.
The real Qwen3-4B model path is on the user's server and is unavailable on the
development machine; the full pilot requires running the commands above there.
