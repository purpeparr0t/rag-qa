# Final evaluation tables

System IDs: S01 closed-book; S02 BM25; S03 dense; S04 hybrid RAG_P1; S05 hybrid RAG_P6. All use Flan-T5-base and greedy decoding. Contextual systems use 200 words, 50-word chunks and up to 10 passages.

## Answer quality and generation latency

| Dataset   | System   |   N |   EM (%) |   F1 (%) |   Containment (%) |   Mean generation (s) |
|:----------|:---------|----:|---------:|---------:|------------------:|----------------------:|
| test      | S01      | 500 |    2.600 |   10.374 |             4.000 |                 0.306 |
| test      | S02      | 500 |   61.200 |   68.282 |            66.000 |                 0.681 |
| test      | S03      | 500 |   55.200 |   61.490 |            60.400 |                 0.953 |
| test      | S04      | 500 |   65.000 |   72.098 |            70.200 |                 1.493 |
| test      | S05      | 500 |   65.200 |   71.334 |            69.800 |                 1.413 |
| own       | S01      |  51 |    0.000 |    5.302 |             0.000 |                 0.300 |
| own       | S02      |  51 |   62.745 |   70.642 |            70.588 |                 0.751 |
| own       | S03      |  51 |   68.627 |   75.229 |            72.549 |                 0.780 |
| own       | S04      |  51 |   68.627 |   77.308 |            76.471 |                 0.748 |
| own       | S05      |  51 |   68.627 |   76.001 |            74.510 |                 0.889 |

## Paired comparisons

Differences and nominal intervals in percentage points; Holm correction separately by metric and dataset.

| dataset   | system_a   | system_b   |   f1_difference |   f1_ci_lower |   f1_ci_upper |   f1_p_holm |   em_p_holm |
|:----------|:-----------|:-----------|----------------:|--------------:|--------------:|------------:|------------:|
| test      | S05        | S01        |         60.96   |        56.9   |       64.91   |   0.0005999 |   2.265e-90 |
| test      | S04        | S01        |         61.72   |        57.7   |       65.64   |   0.0005999 |   3.752e-90 |
| test      | S04        | S02        |          3.816  |         1.064 |        6.596  |   0.0128    |   0.03781   |
| test      | S02        | S03        |          6.792  |         2.482 |       11.18   |   0.006599  |   0.03781   |
| test      | S04        | S03        |         10.61   |         6.94  |       14.43   |   0.0005999 |   5.783e-06 |
| test      | S05        | S04        |         -0.7634 |        -2.202 |        0.6672 |   0.2981    |   1         |
| own       | S05        | S01        |         70.7    |        59.21  |       81.68   |   0.0005999 |   3.492e-10 |
| own       | S04        | S01        |         72.01   |        60.59  |       82.65   |   0.0005999 |   3.492e-10 |
| own       | S04        | S02        |          6.667  |        -5.098 |       18.43   |   1         |   1         |
| own       | S02        | S03        |         -4.587  |       -17.45  |        7.91   |   1         |   1         |
| own       | S04        | S03        |          2.08   |        -5.766 |       10.46   |   1         |   1         |
| own       | S05        | S04        |         -1.307  |        -5.882 |        1.961  |   1         |   1         |

## Evidence and abstention proxies

Rates conditional on annotated evidence availability; not verified hallucination or semantic sufficiency. Closed-book excluded.

| dataset   | system_id   |   retrieval_coverage |   final_evidence_coverage |   unsupported_answer_rate |   appropriate_abstention_rate |   false_abstention_rate |
|:----------|:------------|---------------------:|--------------------------:|--------------------------:|------------------------------:|------------------------:|
| test      | S02         |                82.00 |                     76.20 |                     99.16 |                          0.84 |                    0.00 |
| test      | S03         |                78.40 |                     66.40 |                     99.40 |                          0.00 |                    0.00 |
| test      | S04         |                88.20 |                     80.80 |                    100.00 |                          0.00 |                    0.00 |
| test      | S05         |                88.20 |                     80.80 |                     80.21 |                         19.79 |                    1.98 |
| own       | S02         |                90.20 |                     78.43 |                    100.00 |                          0.00 |                    0.00 |
| own       | S03         |                84.31 |                     80.39 |                    100.00 |                          0.00 |                    0.00 |
| own       | S04         |                96.08 |                     84.31 |                    100.00 |                          0.00 |                    0.00 |
| own       | S05         |                96.08 |                     84.31 |                     87.50 |                         12.50 |                    0.00 |