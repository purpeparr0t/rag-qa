"""BM25 retriever (Robertson and Zaragoza, 2009) over schema-v1 chunks.

Implements the Retriever protocol in ragqa/interface.py: retrieve(query, k) -> list[Passage].

Design:
- Own NumPy inverted index instead of rank-bm25: rank-bm25 loops over every document in
  Python for each query term, which is slow at ~60k chunks and has to be rebuilt to change
  k1 and b. Here term frequencies are indexed once; k1 and b are applied at query time, so
  the retrieval-tune sweep over (k1, b) needs no re-indexing.
- IDF is the non-negative Lucene/Pyserini form: log(1 + (N - df + 0.5) / (df + 0.5)).
- Tokeniser: lowercase, Unicode word characters (\\w+), English stop words removed,
  no stemming. State this in the report's method section.
- Ties are broken by index order (stable sort), so results are deterministic.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import numpy as np

from ..schema import Chunk, Passage

DEFAULT_K1 = 0.9   # Pyserini's BM25 defaults; tuned on the retrieval-tune set
DEFAULT_B = 0.4

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Small closed-class list (articles, pronouns, auxiliaries, prepositions, wh-words).
STOP_WORDS = frozenset("""
a an the and or but if then than so of to in on at by for with from into onto over under
about as is are was were be been being am do does did done have has had having
i me my we our you your he him his she her it its they them their this that these those
what which who whom whose when where why how there here
not no nor can could would should will shall may might must also just only very too
s t up out off again further once all any both each few more most other some such own same
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS]


class BM25Retriever:
    """BM25 over a fixed list of chunks.

    >>> r = BM25Retriever(chunks)            # index once
    >>> r.retrieve("Who founded Cairo?", 10)  # list[Passage], best first
    >>> r.set_params(k1=1.2, b=0.75)         # retune without re-indexing
    """

    def __init__(self, chunks: Iterable[Chunk | dict], k1: float = DEFAULT_K1, b: float = DEFAULT_B):
        self.ids: list[str] = []
        self.texts: list[str] = []
        postings: dict[str, tuple[list[int], list[int]]] = {}
        lengths: list[int] = []
        for i, ch in enumerate(chunks):
            cid = ch.chunk_id if isinstance(ch, Chunk) else ch["chunk_id"]
            text = ch.text if isinstance(ch, Chunk) else ch["text"]
            self.ids.append(cid)
            self.texts.append(text)
            toks = tokenize(text)
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                docs, tfs = postings.setdefault(term, ([], []))
                docs.append(i)
                tfs.append(tf)
        if not self.ids:
            raise ValueError("no chunks to index")
        self.n_docs = len(self.ids)
        self.doc_len = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) or 1.0
        self.postings = {
            t: (np.asarray(d, dtype=np.int32), np.asarray(f, dtype=np.float32))
            for t, (d, f) in postings.items()
        }
        df = {t: len(d) for t, (d, _) in self.postings.items()}
        self.idf = {t: float(np.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))) for t, n in df.items()}
        self.set_params(k1, b)

    @property
    def name(self) -> str:
        return f"bm25(k1={self.k1:g},b={self.b:g})"

    def set_params(self, k1: float, b: float) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("need k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = float(k1), float(b)
        # Per-document length normalisation term, recomputed only when k1 or b change.
        self._norm = (self.k1 * (1.0 - self.b + self.b * self.doc_len / self.avgdl)).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (zeros where no term matches)."""
        out = np.zeros(self.n_docs, dtype=np.float32)
        for term, qtf in Counter(tokenize(query)).items():
            post = self.postings.get(term)
            if post is None:
                continue
            docs, tf = post
            # Repeated query terms count once per occurrence, as in standard BM25 sums.
            out[docs] += qtf * self.idf[term] * tf * (self.k1 + 1.0) / (tf + self._norm[docs])
        return out

    def retrieve(self, query: str, k: int) -> list[Passage]:
        s = self.scores(query)
        k = min(k, self.n_docs)
        if k <= 0:
            return []
        top = np.argsort(-s, kind="stable")[:k]  # score descending, ties by index ascending
        return [Passage(passage_id=self.ids[i], text=self.texts[i], score=float(s[i]))
                for i in top if s[i] > 0]
