"""Shared data contract between Track R and Track G.

Every record that crosses the boundary between tracks, or is written to disk,
is one of the types below. JSONL files hold one record per line.
See docs/INTERFACE.md for the field-by-field description.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, TypedDict

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# The cross-track interface value: what retrieve() returns, what answer() takes
# --------------------------------------------------------------------------
class Passage(TypedDict):
    passage_id: str   # == Chunk.chunk_id
    text: str
    score: float      # higher is better; scale depends on retriever


# --------------------------------------------------------------------------
# Corpus side (Track R writes, everyone reads)
# --------------------------------------------------------------------------
@dataclass
class Question:
    qid: str                    # SQuAD question id, or "own-###"
    question: str
    answers: list[str]          # all accepted answers (SQuAD dev has several)
    answer_starts: list[int]    # char offsets in the MERGED document, same order as answers
    doc_id: str                 # article title (SQuAD) or own-corpus doc id
    source: str = "squad"       # "squad" | "own"


@dataclass
class Chunk:
    chunk_id: str               # f"{doc_id}::{chunk_size}::{index}"
    doc_id: str
    chunk_size: int             # N words requested
    text: str
    start_char: int             # offsets in the merged document
    end_char: int
    n_words: int
    covers_qids: list[str] = field(default_factory=list)  # qids with >=1 gold span fully inside


# --------------------------------------------------------------------------
# Run outputs
# --------------------------------------------------------------------------
@dataclass
class RetrievalRecord:
    run_id: str
    qid: str
    retriever: str              # "bm25" | "dense" | "hybrid"
    chunk_size: int
    k: int
    passage_ids: list[str]      # ranked, best first
    scores: list[float]
    hit_rank: int | None        # 1-based rank of first span-covering chunk, None if miss
    lenient_hit_rank: int | None = None  # string-match hit (secondary measure)


@dataclass
class PredictionRecord:
    run_id: str
    qid: str
    system: str                 # e.g. "closed_book", "rag_bm25", "rag_hybrid"
    generator: str              # HF model id or ollama tag
    prompt_id: str              # key into prompts appendix
    context_words: int          # budget used (0 for closed-book)
    context_truncated: bool
    passage_ids: list[str]      # what was actually given to the generator
    prediction: str
    latency_s: float


@dataclass
class RunMeta:
    run_id: str
    created_utc: str
    machine: str                # e.g. "win-i7-1355U" | "mac-m2"
    backend: str                # e.g. "torch-cpu", "torch-mps", "ollama-q4"
    question_set: str           # "retrieval_tune" | "answer_tune" | "test" | "own"
    config: dict
    versions: dict
    seed: int
    schema_version: int = SCHEMA_VERSION


# --------------------------------------------------------------------------
# JSONL helpers
# --------------------------------------------------------------------------
def to_dict(rec) -> dict:
    return asdict(rec) if hasattr(rec, "__dataclass_fields__") else dict(rec)


def write_jsonl(path: str | Path, records: Iterable) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(to_dict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path, cls=None) -> Iterator:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                yield cls(**d) if cls else d
