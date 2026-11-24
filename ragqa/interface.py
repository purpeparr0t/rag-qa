"""The two functions the tracks agree on.

    retrieve(query, k) -> list[Passage]          (Track R implements)
    answer(question, passages) -> str            (Track G implements)

Closed-book is simply answer(question, []). Nothing else crosses the boundary.
The context budget is applied here, once, so both tracks truncate identically.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .schema import Passage


@runtime_checkable
class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[Passage]:
        """Return up to k passages, best first, scores descending."""
        ...


@runtime_checkable
class Generator(Protocol):
    name: str

    def answer(self, question: str, passages: list[Passage]) -> str:
        """Return a short answer string. Empty passages = closed-book."""
        ...


def build_context(passages: list[Passage], budget_words: int) -> tuple[list[Passage], bool]:
    """Keep passages in rank order until the word budget is used.

    The last passage is cut mid-way if needed. Returns (kept_passages, truncated),
    where truncated is True if any retrieved text was dropped. Log `truncated`
    for every question (proposal section 5, item 5).
    """
    kept: list[Passage] = []
    used = 0
    truncated = False
    for p in passages:
        words = p["text"].split()
        room = budget_words - used
        if room <= 0:
            truncated = True
            break
        if len(words) > room:
            kept.append({**p, "text": " ".join(words[:room])})
            truncated = True
            break
        kept.append(p)
        used += len(words)
    return kept, truncated
