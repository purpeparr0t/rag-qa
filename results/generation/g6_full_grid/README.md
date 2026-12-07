# G6 Full-Grid Generator Optimization

## Experiment

- Dataset: SQuAD v1.1
- Question set: answer_tune
- Questions: 200
- Generator configurations: 12
- Total predictions: 2,400
- Generator: google/flan-t5-base
- Retrieval configuration: RET05 (Hybrid50)
- Machine: win-batool-personal
- Backend: CPU
- CPU threads: 4
- Seed: 20261124

## Main findings

C02 achieved the highest mean F1 (0.737697).

C08 was selected using the predefined selection
protocol with a mean F1 tolerance of 0.02 and
secondary selection criteria.

C08 achieved:

- Mean F1: 0.731406
- Exact Match: 0.650
- Mean generation latency: 0.729422 seconds
- Prompt: RAG_P6
- Context budget: 200 words
- Decoding: Greedy

## Interpretation

These are development-set optimization results,
not final held-out test results.

The statistical comparisons are exploratory.
Nonsignificant differences do not establish
statistical equivalence.

The unsupported-answer measure is a proxy based
on annotated evidence availability, not a verified
hallucination rate.

## Provenance

Experiment code commit:
d9fb5d6c4604f691d11638acd61ef43135147aa2

Freeze fingerprint:
5e9516446abfa7a4a74a80177b7686adc42c7b683d06adde65ed2b718acd1c53

The held-out test was not evaluated during G6.

## File integrity

- `Full_Grid_Predictions.csv`: `0526ab1d21fb6a20b21a88b1bd9c59e42d4c36a452a9257d75d26717dc845fa6`
- `Full_Grid_Summary.csv`: `69a102b50dfe3706f19a923d9905d6ac90add7110dbc6118e0127bb479c65289`
- `Full_Grid_Report.json`: `920900ed88e6e15497a269de64093aa6020dab3fd1275f41867f0c401d6cbac2`
- `Final_Selection.json`: `acaf3cd44c68c74e09360b970b5e9f4e9c6a14c4fb8ca261e34f69da160a25cd`
- `Paired_Comparisons.csv`: `d8b23d6429301b719ca05fb7041d56dc8e3233b90f98052eb5dbfc1298896c5c`
