"""Retrieval metrics (proposal section 7): Recall@k, MRR and nDCG@10, plus the lenient hit.

Kept separate from metrics.py (answer metrics, Track G) so each track owns its file.

Relevance is binary and span-based: a chunk is relevant to a question if its covers_qids
contains that question (at least one gold answer span lies fully inside the chunk).
Several chunks can be relevant to one question (overlapping windows, several accepted
answers), which nDCG accounts for; Recall@k and MRR use only the first relevant rank.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from .metrics import normalize_answer
from .schema import Chunk

RECALL_KS = (1, 3, 5, 10)
NDCG_K = 10


def relevant_map(chunks: Iterable[Chunk | dict]) -> dict[str, set[str]]:
    """qid -> set of chunk_ids that fully cover one of its gold spans."""
    rel: dict[str, set[str]] = {}
    for ch in chunks:
        cid = ch.chunk_id if isinstance(ch, Chunk) else ch["chunk_id"]
        qids = ch.covers_qids if isinstance(ch, Chunk) else ch["covers_qids"]
        for q in qids:
            rel.setdefault(q, set()).add(cid)
    return rel


def first_hit_rank(passage_ids: list[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant passage, or None."""
    for r, pid in enumerate(passage_ids, start=1):
        if pid in relevant:
            return r
    return None


def lenient_hit_rank(passage_texts: list[str], answers: list[str]) -> int | None:
    """1-based rank of the first passage containing any normalised accepted answer.

    Secondary measure only: short answers ("1990", "two") can match in the wrong chunk.
    """
    golds = [g for g in (normalize_answer(a) for a in answers) if g]
    for r, text in enumerate(passage_texts, start=1):
        t = f" {normalize_answer(text)} "
        if any(f" {g} " in t for g in golds):
            return r
    return None


def ndcg_at_k(passage_ids: list[str], relevant: set[str], k: int = NDCG_K) -> float:
    """Binary-relevance nDCG@k; ideal ranking puts min(|relevant|, k) hits first."""
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1)
              for r, pid in enumerate(passage_ids[:k], start=1) if pid in relevant)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def per_question(passage_ids: list[str], relevant: set[str]) -> dict[str, float]:
    """All retrieval metrics for one question (values in [0, 1])."""
    hit = first_hit_rank(passage_ids, relevant)
    row = {f"recall@{k}": float(hit is not None and hit <= k) for k in RECALL_KS}
    row["mrr"] = 1.0 / hit if hit else 0.0
    row[f"ndcg@{NDCG_K}"] = ndcg_at_k(passage_ids, relevant)
    return row


def aggregate(rows: list[Mapping[str, float]]) -> dict[str, float]:
    """Mean of each metric over questions."""
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
