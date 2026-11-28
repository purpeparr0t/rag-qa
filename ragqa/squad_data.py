"""SQuAD v1.1 loading, document merge with answer offsets, fixed splits, and chunking.

Track R (retrieval and data). Proposal v3, sections 4 and 5.1.

Pipeline:
    raw SQuAD JSON (train + dev)
      -> documents: one per article, paragraphs joined with PARA_SEP
      -> questions: dev questions only, gold answers re-based to document offsets
      -> splits: retrieval-tune / answer-tune / test, fixed with SEED, saved as ID lists
      -> chunks: N-word windows with 20% overlap; each chunk lists the question IDs
                 whose gold answer span it fully covers (span-based hit, proposal section 7)

Everything is plain dicts so the output can be written as JSONL and read by either track.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


def _doc_id(source: str, idx: int) -> str:
    return f"{source}-{idx:04d}"


def build_documents_and_questions(
    articles_by_source: dict[str, list[dict]],
    question_sources: Iterable[str] = ("dev",),
) -> tuple[list[dict], list[dict], dict]:
    """Merge each article's paragraphs into one document and re-base answer offsets.

    articles_by_source: e.g. {"train": [...], "dev": [...]}
    question_sources: which sources contribute evaluation questions (proposal: dev only).

    Returns (documents, questions, stats).
      document: {doc_id, title, source, text}
      question: {qid, question, doc_id, answers: [{text, start, end}]}
        start/end are character offsets into the document text (end exclusive).
    Raises ValueError if any re-based answer does not match the document text.
    """
    question_sources = set(question_sources)
    documents, questions = [], []
    stats = {"articles": {}, "paragraphs": {}, "questions": {}, "answers_checked": 0}

    for source, articles in articles_by_source.items():
        n_par = 0
        for a_idx, article in enumerate(articles):
            doc_id = _doc_id(source, a_idx)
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
                        answers = []
                        for ans in qa["answers"]:
                            s = offset + ans["answer_start"]
                            e = s + len(ans["text"])
                            answers.append({"text": ans["text"], "start": s, "end": e})
                        questions.append({
                            "qid": qa["id"],
                            "question": qa["question"],
                            "doc_id": doc_id,
                            "answers": answers,
                        })
                offset += len(ctx)
            text = "".join(parts)
            documents.append({
                "doc_id": doc_id,
                "title": article["title"],
                "source": source,
                "text": text,
            })
        stats["articles"][source] = len(articles)
        stats["paragraphs"][source] = n_par

    # Verify every re-based span against the merged text.
    doc_text = {d["doc_id"]: d["text"] for d in documents}
    bad = []
    for q in questions:
        t = doc_text[q["doc_id"]]
        for a in q["answers"]:
            stats["answers_checked"] += 1
            if t[a["start"]:a["end"]] != a["text"]:
                bad.append((q["qid"], a["text"], t[a["start"]:a["end"]]))
    if bad:
        raise ValueError(f"{len(bad)} answer spans do not match after merge, e.g. {bad[:3]}")

    for src in question_sources:
        stats["questions"][src] = sum(
            1 for q in questions if q["doc_id"].startswith(src + "-"))
    stats["documents"] = len(documents)
    return documents, questions, stats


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


def chunk_document(doc: dict, cfg: ChunkConfig) -> list[dict]:
    """Cut one document into word windows; chunk text is the exact source slice.

    chunk: {chunk_id, doc_id, title, start, end, n_words, text}
    start/end are character offsets into the document (end exclusive).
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
        chunks.append({
            "chunk_id": f"{doc['doc_id']}-n{cfg.words}-{i:04d}",
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "start": cs,
            "end": ce,
            "n_words": w1 - w0,
            "text": text[cs:ce],
        })
    return chunks


def attach_gold_coverage(chunks: list[dict], questions: list[dict]) -> None:
    """Add `covers`: question IDs with at least one gold span fully inside the chunk.

    This is the strict hit definition (proposal section 7). Modifies chunks in place.
    """
    by_doc: dict[str, list[dict]] = {}
    for q in questions:
        by_doc.setdefault(q["doc_id"], []).append(q)
    for ch in chunks:
        covers = []
        for q in by_doc.get(ch["doc_id"], []):
            if any(ch["start"] <= a["start"] and a["end"] <= ch["end"] for a in q["answers"]):
                covers.append(q["qid"])
        ch["covers"] = covers


def chunk_corpus(documents: list[dict], questions: list[dict], cfg: ChunkConfig) -> tuple[list[dict], dict]:
    """Chunk every document and attach gold coverage. Returns (chunks, stats).

    stats include the share of questions whose answer is covered by no chunk at all,
    which is the ceiling on Recall@k for this chunk size.
    """
    chunks = [c for d in documents for c in chunk_document(d, cfg)]
    attach_gold_coverage(chunks, questions)
    covered = {qid for c in chunks for qid in c["covers"]}
    n_q = len(questions)
    stats = {
        "chunk_words": cfg.words,
        "overlap": cfg.overlap,
        "stride": cfg.stride,
        "n_chunks": len(chunks),
        "mean_words": round(sum(c["n_words"] for c in chunks) / max(1, len(chunks)), 1),
        "questions_uncoverable": n_q - len(covered),
        "uncoverable_rate": round((n_q - len(covered)) / max(1, n_q), 4),
    }
    return chunks, stats


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_ids(ids: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")


def read_ids(path: str | Path) -> list[str]:
    return [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
