"""SQuAD v1.1 loading, document merge with answer offsets, fixed splits, and chunking.

Track R (retrieval and data). Proposal v3, sections 4 and 5.1. Records follow schema v1
(ragqa/schema.py): Question and Chunk.

Pipeline:
    raw SQuAD JSON (train + dev)
      -> documents: one per article, paragraphs joined with PARA_SEP; doc_id = article title
      -> questions: dev questions only, gold answer offsets re-based to the merged document
      -> splits: retrieval-tune / answer-tune / test, fixed with SEED, saved as ID lists
      -> chunks: N-word windows with 20% overlap; covers_qids lists the questions whose gold
                 answer span lies fully inside the chunk (span-based hit, proposal section 7)

Documents are not a schema type (they never cross the track boundary); they are plain
dicts {doc_id, title, squad_split, text}.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import Chunk, Question

PARA_SEP = "\n\n"
_WORD = re.compile(r"\S+")

# Split sizes (proposal section 4)
N_RETRIEVAL_TUNE = 1000
N_ANSWER_TUNE = 200
N_TEST = 500


# ---------------------------------------------------------------------------
# Loading and merging
# ---------------------------------------------------------------------------

def load_squad(path: str | Path) -> list[dict]:
    """Return the list of articles from a SQuAD v1.1 JSON file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["data"]


def build_documents_and_questions(
    articles_by_source: dict[str, list[dict]],
    question_sources: Iterable[str] = ("dev",),
) -> tuple[list[dict], list[Question], dict]:
    """Merge each article's paragraphs into one document and re-base answer offsets.

    articles_by_source: e.g. {"train": [...], "dev": [...]}
    question_sources: which SQuAD files contribute evaluation questions (proposal: dev only).

    Returns (documents, questions, stats).
    Raises ValueError if article titles are not unique or any re-based answer does not
    match the document text.
    """
    question_sources = set(question_sources)
    documents: list[dict] = []
    questions: list[Question] = []
    stats = {"articles": {}, "paragraphs": {}, "questions": {}, "answers_checked": 0}
    seen_titles: set[str] = set()

    for source, articles in articles_by_source.items():
        n_par = n_q = 0
        for article in articles:
            doc_id = article["title"]
            if doc_id in seen_titles:
                raise ValueError(f"duplicate article title: {doc_id!r}")
            seen_titles.add(doc_id)
            parts, offset = [], 0
            for p_idx, para in enumerate(article["paragraphs"]):
                if p_idx > 0:
                    parts.append(PARA_SEP)
                    offset += len(PARA_SEP)
                ctx = para["context"]
                parts.append(ctx)
                n_par += 1
                if source in question_sources:
                    for qa in para["qas"]:
                        questions.append(Question(
                            qid=qa["id"],
                            question=qa["question"],
                            answers=[a["text"] for a in qa["answers"]],
                            answer_starts=[offset + a["answer_start"] for a in qa["answers"]],
                            doc_id=doc_id,
                            source="squad",
                        ))
                        n_q += 1
                offset += len(ctx)
            documents.append({
                "doc_id": doc_id,
                "title": article["title"],
                "squad_split": source,
                "text": "".join(parts),
            })
        stats["articles"][source] = len(articles)
        stats["paragraphs"][source] = n_par
        if source in question_sources:
            stats["questions"][source] = n_q

    # Verify every re-based span against the merged text.
    doc_text = {d["doc_id"]: d["text"] for d in documents}
    bad = []
    for q in questions:
        t = doc_text[q.doc_id]
        for ans, s in zip(q.answers, q.answer_starts):
            stats["answers_checked"] += 1
            if t[s:s + len(ans)] != ans:
                bad.append((q.qid, ans, t[s:s + len(ans)]))
    if bad:
        raise ValueError(f"{len(bad)} answer spans do not match after merge, e.g. {bad[:3]}")

    stats["documents"] = len(documents)
    return documents, questions, stats


def gold_spans(q: Question) -> list[tuple[int, int]]:
    """(start, end) character spans of all accepted answers, end exclusive."""
    return [(s, s + len(a)) for a, s in zip(q.answers, q.answer_starts)]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def make_splits(
    qids: list[str],
    seed: int,
    sizes: tuple[int, int, int] = (N_RETRIEVAL_TUNE, N_ANSWER_TUNE, N_TEST),
) -> dict[str, list[str]]:
    """Three disjoint question-ID lists drawn with a fixed seed.

    The input is sorted first, so the result depends only on the set of IDs and the seed,
    not on file order.
    """
    if sum(sizes) > len(qids):
        raise ValueError(f"need {sum(sizes)} questions, have {len(qids)}")
    pool = sorted(set(qids))
    if len(pool) != len(qids):
        raise ValueError("duplicate question IDs")
    random.Random(seed).shuffle(pool)
    a, b, c = sizes
    return {
        "retrieval_tune": pool[:a],
        "answer_tune": pool[a:a + b],
        "test": pool[a + b:a + b + c],
    }


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkConfig:
    words: int            # N, window size in words
    overlap: float = 0.2  # fraction of N shared with the next window

    @property
    def stride(self) -> int:
        return max(1, self.words - round(self.words * self.overlap))


def chunk_document(doc: dict, cfg: ChunkConfig) -> list[Chunk]:
    """Cut one document into word windows; chunk text is the exact source slice.

    start_char/end_char are offsets into the merged document (end exclusive).
    The final window is always included so the tail of the document is covered.
    """
    text = doc["text"]
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    if not words:
        return []
    starts = list(range(0, max(1, len(words) - cfg.words + 1), cfg.stride))
    last = max(0, len(words) - cfg.words)
    if starts[-1] != last:
        starts.append(last)
    chunks = []
    for i, w0 in enumerate(starts):
        w1 = min(w0 + cfg.words, len(words))
        cs, ce = words[w0][0], words[w1 - 1][1]
        chunks.append(Chunk(
            chunk_id=f"{doc['doc_id']}::{cfg.words}::{i}",
            doc_id=doc["doc_id"],
            chunk_size=cfg.words,
            text=text[cs:ce],
            start_char=cs,
            end_char=ce,
            n_words=w1 - w0,
        ))
    return chunks


def attach_gold_coverage(chunks: list[Chunk], questions: list[Question]) -> None:
    """Fill covers_qids: questions with at least one gold span fully inside the chunk.

    This is the strict hit definition (proposal section 7). Modifies chunks in place.
    """
    by_doc: dict[str, list[tuple[str, list[tuple[int, int]]]]] = {}
    for q in questions:
        by_doc.setdefault(q.doc_id, []).append((q.qid, gold_spans(q)))
    for ch in chunks:
        ch.covers_qids = [
            qid for qid, spans in by_doc.get(ch.doc_id, [])
            if any(ch.start_char <= s and e <= ch.end_char for s, e in spans)
        ]


def chunk_corpus(documents: list[dict], questions: list[Question], cfg: ChunkConfig) -> tuple[list[Chunk], dict]:
    """Chunk every document and attach gold coverage. Returns (chunks, stats).

    stats include the share of questions whose answer is covered by no chunk at all,
    which is the ceiling on Recall@k for this chunk size.
    """
    chunks = [c for d in documents for c in chunk_document(d, cfg)]
    attach_gold_coverage(chunks, questions)
    covered = {qid for c in chunks for qid in c.covers_qids}
    n_q = len(questions)
    stats = {
        "chunk_words": cfg.words,
        "overlap": cfg.overlap,
        "stride": cfg.stride,
        "n_chunks": len(chunks),
        "mean_words": round(sum(c.n_words for c in chunks) / max(1, len(chunks)), 1),
        "questions_uncoverable": n_q - len(covered),
        "uncoverable_rate": round((n_q - len(covered)) / max(1, n_q), 4),
    }
    return chunks, stats


# ---------------------------------------------------------------------------
# Split-file helpers (JSONL helpers live in schema.py)
# ---------------------------------------------------------------------------

def write_ids(ids: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")


def read_ids(path: str | Path) -> list[str]:
    return [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
