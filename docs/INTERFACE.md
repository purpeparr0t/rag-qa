# Interface and data contract (schema v1, agreed 24–26 Nov)

Both tracks code against `ragqa/interface.py` and `ragqa/schema.py`. A change to either
needs both members' agreement and a bump of `SCHEMA_VERSION`.

## Functions

| Function | Owner | Returns |
|---|---|---|
| `Retriever.retrieve(query: str, k: int)` | Track R | `list[Passage]`, best first |
| `Generator.answer(question: str, passages: list[Passage])` | Track G | `str` (short answer) |
| `build_context(passages, budget_words)` | shared | `(kept_passages, truncated: bool)` |

`Passage = {passage_id: str, text: str, score: float}`. `passage_id` equals `Chunk.chunk_id`.
Closed-book = `answer(question, [])`.

## Files

| File | Record | Written by |
|---|---|---|
| `data/processed/questions.jsonl` | `Question` | R |
| `data/processed/chunks_N{50,100,150}.jsonl` | `Chunk` | R |
| `data/splits/{retrieval_tune,answer_tune,test}.txt` | one qid per line | R (seed in config.py) |
| `results/<exp>/<run_id>.retrieval.jsonl` | `RetrievalRecord` | R |
| `results/<exp>/<run_id>.predictions.jsonl` | `PredictionRecord` | G |
| `results/<exp>/<run_id>.meta.jsonl` | `RunMeta` (one line) | whoever runs it |

## Key field rules

- `Question.answer_starts` are character offsets in the **merged** article (paragraphs joined with `"\n\n"`), recomputed from the paragraph offset + SQuAD `answer_start`. Assert `doc[s:s+len(a)] == a` for every answer at load time.
- `Chunk.covers_qids`: qid is listed if at least one of its gold spans lies fully within `[start_char, end_char)`.
- `RetrievalRecord.hit_rank`: 1-based rank of the first chunk whose `covers_qids` contains the qid; `None` = miss. `lenient_hit_rank` uses normalised string match (secondary).
- `chunk_id = f"{doc_id}::{chunk_size}::{index}"`.
- `PredictionRecord.prompt_id` keys into the prompts appendix (e.g. `rag_v1`, `cb_v1`).
