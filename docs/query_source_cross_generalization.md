# Q-source cross-generalization

This feasibility experiment fits complete AM caches independently with PrefillQ,
RepeatQ, and QuestionQ, then evaluates every frozen cache on held-out queries from
all three sources. It distinguishes source specialization from universal QuestionQ
transfer without changing the existing query-source or Value-regularization runs.

```bash
python -u scripts/run_query_source_cross_generalization.py \
  --model-name /share/home/22551317/Models/Qwen3-4B \
  --article-indices 0,1,2 \
  --layers 12,23 \
  --kv-heads all \
  --budget 128 \
  --fit-query-count 2048 \
  --test-query-count 512 \
  --seed 0 \
  --output-dir outputs/query_source_cross_generalization_qwen3_4b
```

PrefillQ and RepeatQ use a 4608-row master pool split into 4096 fit candidates
and 512 held-out tests. QuestionQ captures every real question/options prompt,
uses no answer or assistant-generation tokens, and samples 2048 fit plus 512 test
rows without replacement. Support/beta use the established FP32 AM-OMP path;
Value fitting and all losses use CPU FP64 Full-SVD least squares.
The default run contains 48 physical units, 144 independent fits, and 432
frozen cross-source evaluations.

The run writes only scalar CSV/JSON artifacts. `cell_summary.csv` first aggregates
the eight KV heads within each article/layer and then reports one of
`source_specialization_supported`, `questionq_universally_dominant`,
`mixed_cross_generalization_pattern`, or `incomplete`.
