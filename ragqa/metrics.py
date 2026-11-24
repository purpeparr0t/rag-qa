"""Answer metrics with official SQuAD v1.1 normalisation.

Mirrors the logic of the official evaluate-v1.1.py script: lowercase, remove
punctuation, remove articles (a, an, the), collapse whitespace; score against
every accepted answer and keep the best. Still to be checked by hand on real
outputs in the 1-7 Dec milestone.
"""

from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction: str, gold: str) -> float:
    p = normalize_answer(prediction).split()
    g = normalize_answer(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(p)
    recall = same / len(g)
    return 2 * precision * recall / (precision + recall)


def contains(prediction: str, gold: str) -> float:
    """Answer-containment: normalised gold appears inside normalised prediction."""
    g = normalize_answer(gold)
    return float(bool(g) and f" {g} " in f" {normalize_answer(prediction)} ")


def best_over(metric, prediction: str, golds: list[str]) -> float:
    return max(metric(prediction, g) for g in golds)


def score(prediction: str, golds: list[str]) -> dict[str, float]:
    return {
        "em": best_over(exact_match, prediction, golds),
        "f1": best_over(f1, prediction, golds),
        "contains": best_over(contains, prediction, golds),
    }
