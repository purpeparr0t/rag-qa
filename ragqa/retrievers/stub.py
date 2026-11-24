"""Stand-in retriever so Track G can build and test generation before
Track R's real retrievers exist. Scores by plain word overlap. Not for results."""

from __future__ import annotations

import re

from ..schema import Passage

_tok = re.compile(r"\w+")


def _words(s: str) -> set[str]:
    return {w.lower() for w in _tok.findall(s)}


class StubRetriever:
    name = "stub"

    def __init__(self, passages: dict[str, str]):
        self.passages = passages  # passage_id -> text

    def retrieve(self, query: str, k: int) -> list[Passage]:
        q = _words(query)
        scored = [
            Passage(passage_id=pid, text=t, score=float(len(q & _words(t))))
            for pid, t in self.passages.items()
        ]
        scored.sort(key=lambda p: (-p["score"], p["passage_id"]))
        return scored[:k]
