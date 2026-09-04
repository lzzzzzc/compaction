# RepeatQ content × RoPE position control

This pilot separates the explicit RoPE rotation at a selected layer from that
layer's normalized, pre-RoPE Q representation. The latter still contains effects
of upstream positions and context. This is a fixed-support mechanism experiment,
not a reproduction of the old independently selected Prefill/Repeat pipelines.

## Protocol

Defaults: Qwen3-4B, QuALITY indices `0,1,2` (IDs `52845,30029,62139`), layers
`12,23`, every KV head, budget 128, seed 0, 2048 fitting queries per KV head.
The expected Qwen3-4B run has 48 physical paired units. The default `lstsq`
mode produces 192 fits/evaluations. The optional SVD mode performs 192 beta
fits and 192 SVD decompositions, yielding 384 Value fits/evaluations and 48
complete four-arm pairs per threshold (96 method-specific pairs in total).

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

The model and RoPE arithmetic use BF16. By default, selection, beta/Value fitting,
and loss use FP32, with TF32 disabled. Beta uses `torch.linalg.lstsq` followed by clamping
weights to at least `1e-12`; Value uses `torch.linalg.lstsq` with no ridge. OMP
selects one Key and refits at every step. No key deletion, weight upper bound,
progressive schedule, or solver fallback is used. The existing production and
query-source-control solvers are unchanged.

With `--value-solver svd_fp64`, only the final Value solve and evaluation change.
Each arm still fits beta once and computes routing `A` and teacher `Y` once in
FP32. The shared module `compaction/analysis/value_lsq_solvers.py`, also used by
the standalone Value audit, converts these matrices to CPU FP64 and computes
one economy SVD. It returns both fixed thresholds:

| Method | Cutoff | Role in this experiment |
| --- | --- | --- |
| `svd_fp64_eps32` | `sigma_max * max(A.shape) * eps(float32)` | Primary stabilization result |
| `svd_fp64_eps64` | `sigma_max * max(A.shape) * eps(float64)` | Sensitivity control |

Only singular values strictly greater than the cutoff are retained. Values
remain CPU FP64; fit and QuestionQ matrix products and SSE/energy accumulation
also use CPU FP64. There is no ridge, fallback, or QuestionQ-dependent threshold.
Both methods share the same support, beta, routing and teacher. Each question
is captured once, and each layer/head's teacher is computed once for all eight
arm/method combinations. The stronger FP32 cutoff includes truncation benefits;
improved loss alone is not evidence that only arithmetic precision mattered.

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
python -m unittest discover -s tests -p test_query_content_position_svd.py -v
python -m unittest discover -s tests -p test_query_value_solver_audit.py -v
```

Then perform the real-model single-unit smoke:

```bash
python -u scripts/run_query_content_position_control.py --model-name /share/home/22551317/Models/Qwen3-4B --article-indices 0 --layers 12 --kv-heads 0 --output-dir outputs/query_content_position_smoke
```

Finally run the 48-unit pilot:

```bash
python -u scripts/run_query_content_position_control.py --model-name /share/home/22551317/Models/Qwen3-4B --output-dir outputs/query_content_position_qwen3_4b
```

For the SVD rerun, use these commands instead; no new GELS baseline is required.
First run one real-model unit with all four arms and both thresholds:

```bash
python -u scripts/run_query_content_position_control.py \
  --value-solver svd_fp64 \
  --article-indices 0 --layers 23 --kv-heads 2 \
  --output-dir logs/query_content_position_svd_smoke
```

Then run the complete experiment with the protocol defaults:

```bash
python -u scripts/run_query_content_position_control.py \
  --value-solver svd_fp64 \
  --output-dir logs/query_content_position_svd_qwen3_4b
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

SVD fit, evaluation, paired-effect and summary rows carry a `method` field.
Methods are aggregated separately: a missing arm or question excludes only
that method's unit. The other threshold can still contribute a complete pair.
The original seven CSV files are retained, and SVD adds:

- `spectrum.csv`: one scalar row per singular value per arm, with retention
  flags for both cutoffs and the corresponding fitting-routing hash. The shared
  spectrum is stored once, not duplicated per method.
- `question_records.csv`: per-question, arm and method SSE/energy, QuestionQ,
  routing and teacher hashes, and parameter hashes before/after evaluation.

SVD fit records also contain both effective ranks/condition numbers, the current
method's `r_tau`, `kappa_eff`, Value Frobenius norm and
`R_amp = ||V||_F^2 / (||Y_fit||_F^2 + 1e-12)`, plus hashes for full K/V, compact K,
selection Q, fitting Q, beta, routing and teacher. No tensor or numerical array
is persisted; spectra are individual scalar CSV rows.

The SVD manifest identifies the primary method, precision, cutoff formula and
`method_counts` with expected/actual fit/evaluation/pair counts and coverage.
`complete_paired_units` counts physical units complete under **both** methods;
`complete_paired_records` counts individual method pairs. A fully complete
default run therefore reports 48 and 96, respectively. This distinction matters
when one threshold has failures. Final logs print each method's completion
counts, failure count, and absolute paths to the results directory and manifest.

The interaction is `L_PF + L_RP - L_PP - L_RF`. A positive value means the joint
gain exceeds the two separate gains. RF being best alone does not establish
interaction. If the paired RF improvement over PP is not stable, report:
“当前固定-support、正文配对设置未复现待解释现象；不据此排除 content 或 position。”

Routing rank deficiencies are diagnostic and do not trigger an alternate solver
or drop a finite result. In SVD mode the stated cutoff determines the solve;
the diagnostic itself does not change it. Inspect flagged units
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
SVD tests additionally cover parity with the audit solver, one beta/SVD per arm,
FP64-sensitive cancellation, method-specific failure retention, and independent
question accumulation, pairing and head medians. Tiny CPU and GPU tests exercise
all four arms and both thresholds, including a deliberately missing question.
The real Qwen3-4B model path is on the user's server and is unavailable on the
development machine; neither the real-model SVD smoke nor the full SVD pilot has
been executed locally. Run the SVD commands above on the server to obtain those
experimental results.
