"""Stand-in generator so Track R can run end-to-end before Flan-T5 is wired in.
Returns the first few words of the top passage. Not for results."""

from __future__ import annotations

from ..schema import Passage


class StubGenerator:
    name = "stub"

    def __init__(self, n_words: int = 3):
        self.n_words = n_words

    def answer(self, question: str, passages: list[Passage]) -> str:
        if not passages:
            return "unknown"
        return " ".join(passages[0]["text"].split()[: self.n_words])
