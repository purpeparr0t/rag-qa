"""Hybrid retriever: Reciprocal Rank Fusion of BM25 and dense rankings (proposal section 5.2).

Implements the Retriever protocol in ragqa/interface.py: retrieve(query, k) -> list[Passage].

RRF (Cormack, Clarke and Buettcher, 2009):

    score(d) = sum over rankings r of 1 / (rrf_k + rank_r(d))      (rank is 1-based)

A chunk missing from a ranking gets nothing from it. Only ranks are used, so the different
score scales of BM25 and cosine similarity do not matter and no score normalisation is needed.

Design:
- Each base retriever returns its top `depth` candidates (default 100); fusion runs over the
  union. depth must be well above the final k (10) so that a chunk ranked, say, 15th by one
  retriever and 2nd by the other can still be fused. The value is recorded in every run.
- rrf_k is tuned on the retrieval-tune set (default 60, the value in Cormack et al.). Small
  rrf_k lets the top ranks of each list dominate; large rrf_k flattens the weights so chunks
  found by both retrievers rise.
- Unweighted: both rankings count equally (no extra parameter to tune).
- Ties (common: rank 1 in BM25 only vs rank 1 in dense only) are broken by the best single
  rank, then by ranking order (BM25 first), then by chunk id, so results are deterministic.
- candidate_lists() and fuse() are public so the rrf_k sweep can retrieve once per question
  and re-fuse for every rrf_k without querying the base retrievers again.
"""

from __future__ import annotations

from typing import Sequence

from ..interface import Retriever
from ..schema import Passage

DEFAULT_RRF_K = 60
DEFAULT_DEPTH = 100


def rrf_fuse(rankings: Sequence[Sequence[str]], rrf_k: float) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first) into [(id, rrf_score), ...], best first."""
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")
    score: dict[str, float] = {}
    best: dict[str, tuple[int, int]] = {}  # id -> (best rank, index of the ranking it is in)
    for li, ranking in enumerate(rankings):
        seen: set[str] = set()
        for rank, pid in enumerate(ranking, start=1):
            if pid in seen:  # a ranking should not repeat ids; count the first only
                continue
            seen.add(pid)
            score[pid] = score.get(pid, 0.0) + 1.0 / (rrf_k + rank)
            if pid not in best or (rank, li) < best[pid]:
                best[pid] = (rank, li)
    order = sorted(score, key=lambda p: (-score[p], best[p][0], best[p][1], p))
    return [(p, score[p]) for p in order]


class HybridRetriever:
    """RRF over a list of base retrievers (here BM25 and dense).

    >>> h = HybridRetriever([bm25, dense], rrf_k=60, depth=100)
    >>> h.retrieve("Who founded Cairo?", 10)
    """

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: float = DEFAULT_RRF_K,
                 depth: int = DEFAULT_DEPTH):
        if len(retrievers) < 2:
            raise ValueError("need at least two retrievers to fuse")
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.retrievers = list(retrievers)
        self.depth = int(depth)
        self.set_rrf_k(rrf_k)

    @property
    def name(self) -> str:
        parts = "+".join(r.name for r in self.retrievers)
        return f"hybrid_rrf(k={self.rrf_k:g},depth={self.depth};{parts})"

    def set_rrf_k(self, rrf_k: float) -> None:
        if rrf_k < 0:
            raise ValueError("rrf_k must be >= 0")
        self.rrf_k = float(rrf_k)

    def candidate_lists(self, query: str) -> list[list[Passage]]:
        """Top-`depth` passages from each base retriever, in retriever order."""
        return [r.retrieve(query, self.depth) for r in self.retrievers]

    def fuse(self, lists: Sequence[Sequence[Passage]], k: int,
             rrf_k: float | None = None) -> list[Passage]:
        """Fuse pre-retrieved candidate lists; returns the top k, RRF score descending."""
        texts: dict[str, str] = {}
        for lst in lists:
            for p in lst:
                texts.setdefault(p["passage_id"], p["text"])
        fused = rrf_fuse([[p["passage_id"] for p in lst] for lst in lists],
                         self.rrf_k if rrf_k is None else rrf_k)
        return [Passage(passage_id=pid, text=texts[pid], score=s) for pid, s in fused[:max(k, 0)]]

    def retrieve(self, query: str, k: int) -> list[Passage]:
        if k <= 0:
            return []
        return self.fuse(self.candidate_lists(query), k)
