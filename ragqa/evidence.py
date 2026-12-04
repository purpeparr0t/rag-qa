"""Evidence coverage: does a gold answer span survive the context word budget?

A question is covered at a budget if, after `interface.build_context` keeps the ranked
passages in order and cuts the last one, at least one gold answer span lies fully inside the
text that is kept. This is span-based, like the strict retrieval hit (proposal section 7), so
for untruncated chunks it agrees with `Chunk.covers_qids`.

Coverage needs no generation, so it can be measured on retrieval_tune (1,000 questions).
The 512-token prompt limit is not applied here: it depends on Track G's prompt templates.
"""

from __future__ import annotations

import re

from .interface import build_context

_WORD = re.compile(r"\S+")


def kept_end_char(chunk: dict, n_words: int) -> int:
    """Document offset just after the n_words-th word of the chunk (whitespace words)."""
    if n_words <= 0:
        return chunk["start_char"]
    end = None
    for i, m in enumerate(_WORD.finditer(chunk["text"])):
        end = m.end()
        if i + 1 == n_words:
            break
    return chunk["start_char"] + (end if end is not None else 0)


def gold_spans(question) -> list[tuple[int, int]]:
    """(start, end) document offsets of every accepted answer."""
    return [(s, s + len(a)) for a, s in zip(question.answers, question.answer_starts)]


def context_coverage(question, passage_ids: list[str], chunks: dict[str, dict],
                     budget_words: int) -> dict:
    """Coverage of one question at one budget.

    Returns covered (bool), n_passages (passages in the context, partial ones included),
    truncated (build_context flag), dup_share (share of kept characters that repeat text
    already in the context, i.e. overlap between neighbouring chunks of one document) and
    span_check (None, or False if an untruncated chunk disagrees with covers_qids).
    """
    passages = [{"passage_id": pid, "text": chunks[pid]["text"], "score": 0.0}
                for pid in passage_ids]
    kept, truncated = build_context(passages, budget_words)
    spans = gold_spans(question)
    covered, span_check = False, None
    intervals: dict[str, list[tuple[int, int]]] = {}
    total = 0
    for p in kept:
        c = chunks[p["passage_id"]]
        n_kept = len(p["text"].split())
        full = n_kept == len(c["text"].split())
        start = c["start_char"]
        end = c["end_char"] if full else kept_end_char(c, n_kept)
        inside = c["doc_id"] == question.doc_id and any(start <= s and e <= end
                                                         for s, e in spans)
        if full and inside != (question.qid in c.get("covers_qids", [])):
            span_check = False
        covered = covered or inside
        intervals.setdefault(c["doc_id"], []).append((start, end))
        total += end - start
    union = sum(_union_length(iv) for iv in intervals.values())
    return {"covered": covered, "n_passages": len(kept), "truncated": truncated,
            "dup_share": (1 - union / total) if total else 0.0, "span_check": span_check}


def _union_length(intervals: list[tuple[int, int]]) -> int:
    length, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                length += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        length += cur_e - cur_s
    return length


def paired_bootstrap(a: list[bool], b: list[bool], n_boot: int, seed: int):
    """Mean of a - b (as a share) with a 95% percentile interval, resampling questions."""
    import numpy as np

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
