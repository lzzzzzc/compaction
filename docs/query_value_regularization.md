# Q × Value-Regularization Robustness

This feasibility experiment asks whether Value regularization preserves the
same-source proxy fit while improving transfer to real QuALITY QuestionQ.
It is a Value-only intervention: Support and beta are fitted once for each
`(article, layer, KV head, Q source)` and then frozen across all solvers.

## Formal protocol

- Model: `/share/home/22551317/Models/Qwen3-4B` (BF16 capture).
- QuALITY: article indices `0,1,2`, verified as `52845,30029,62139`.
- Layers `12,23`; all 8 KV heads; budget 128; seed 0.
- Sources: PrefillQ, RepeatQ, and QuestionQ; exactly 2048 query rows per KV
  head and source. QuestionQ uses every real question/options prompt, no answer
  tokens and no assistant generation prefix, followed by deterministic sampling
  without replacement. Insufficient QuestionQ coverage is a recorded failure.
- Support and beta use the existing FP32 staged AM-OMP independently for each
  source. No Value solver can change either object.
- After freezing Support/beta, Q, K, V, beta and attention bias are moved to CPU
  FP64. Compact routing and FullKV teachers are recomputed in FP64; fitting and
  evaluation stay FP64.

Each of 144 frozen designs performs one economy SVD and emits nine Value
solutions: one full FP64 pseudoinverse LS solution, four TSVD solutions, and
four ridge solutions. For `rho in {1e-8,1e-6,1e-4,1e-2}`, TSVD keeps
`sigma > rho*sigma_max`, while ridge uses `lambda=(rho*sigma_max)^2` through
the equivalent SVD filter. Thus the conceptual 432 solver-family cells expand
to 1296 recorded solutions.

## Run

```bash
python -u scripts/run_query_value_regularization.py \
  --model-name /share/home/22551317/Models/Qwen3-4B \
  --article-indices 0,1,2 \
  --layers 12,23 \
  --kv-heads all \
  --budget 128 \
  --fit-query-count 2048 \
  --seed 0 \
  --relative-scales 1e-8,1e-6,1e-4,1e-2 \
  --output-dir outputs/query_value_regularization_qwen3_4b
```

The output directory must be empty. The experiment writes only CSV/JSON scalar
artifacts; no query, cache, singular-vector, or Value tensor is serialized.

## Losses and decision rule

Both losses are relative output SSE:

`L(Q,V) = ||A(Q)V-Y(Q)||_F^2 / (||Y(Q)||_F^2 + 1e-12)`.

`L_proxy` uses the source's fitting Q. `L_future` always uses the common
QuestionQ pool. QuestionQ-to-QuestionQ intentionally uses the identical pool
as an in-sample oracle/numerical control.

Heads are aggregated by median inside each article/layer, yielding six cells per
source. A single shared `(solver family, rho)` must make at least four of six PF
cells and four of six RP cells satisfy `L_proxy_reg/L_proxy_LS <= 1.01` and
`1-L_future_reg/L_future_LS >= 0.05`. At that same setting, QQ must pass fewer
than four cells and its median future gain must be less than half the smaller
PF/RP median gain.

The manifest reports one of:

- `hypothesis_supported_in_screen`
- `hypothesis_not_supported_reassess_q_conditioning`
- `numerically_invalid`
- `incomplete`

Failures and modified-z outliers are retained and separately recorded. Full-LS
proxy-optimality violations, mismatched frozen-input hashes, QQ fit/future
mismatches, or solver closure failures invalidate mechanism attribution.
