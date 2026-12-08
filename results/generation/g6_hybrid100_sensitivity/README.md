# G6.10 Hybrid-100 sensitivity analysis

## Experiment provenance

- Run ID: G6-C08-RET04-win-batool-v1
- Dataset: answer_tune
- Paired questions: 200
- Generator configuration: C08
- Model: google/flan-t5-base
- Prompt: RAG_P6
- Decoding: greedy
- Context budget: 200 words
- Machine: win-batool-personal
- Backend: CPU, four threads
- Seed: 20261124

## Results

| Metric | Hybrid-50 (RET05) | Hybrid-100 (RET04) |
|---|---:|---:|
| Exact Match | 65.00% | 62.50% |
| Mean F1 | 73.14% | 69.31% |
| Containment | 71.00% | 68.50% |
| Annotated evidence coverage | 82.00% | 75.50% |

Hybrid-50 minus Hybrid-100:

- Mean F1 difference: +3.83 percentage points
- Paired bootstrap 95% CI: [-2.04, +9.67] percentage points
- Paired permutation p-value: 0.20458
- Exact McNemar p-value: 0.54238

## Interpretation and scope

This is an exploratory comparison of tuned retrieval
configurations, not an isolated chunk-size ablation.
RET04 and RET05 differ in chunk size and BM25 k1.

The F1 difference was not statistically significant.

Under D28, Hybrid-100 is excluded from the final five
systems and is not evaluated on test or own.

The original run artifacts are preserved without
modification. The three checksums in the original
Sensitivity_Final_Report.json were verified before copying.
