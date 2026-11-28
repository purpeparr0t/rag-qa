"""Tests for the BM25 retriever: protocol, ranking, and agreement with a brute-force formula."""

import math
from collections import Counter

import pytest

from ragqa.interface import Retriever
from ragqa.retrievers.bm25 import BM25Retriever, tokenize

CHUNKS = [
    {"chunk_id": "a::5::0", "text": "Cairo is the capital of Egypt."},
    {"chunk_id": "a::5::1", "text": "The Nile flows north through Egypt and Sudan."},
    {"chunk_id": "b::5::0", "text": "Manama is the capital of Bahrain, an island country."},
    {"chunk_id": "b::5::1", "text": "Bahrain Bahrain Bahrain pearls and the Gulf."},
]


def brute_bm25(query, texts, k1, b):
    docs = [tokenize(t) for t in texts]
    n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
    out = []
    for d in docs:
        tf, s = Counter(d), 0.0
        for term, qtf in Counter(tokenize(query)).items():
            df = sum(term in x for x in docs)
            if df == 0 or tf[term] == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            s += qtf * idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return out


def test_satisfies_retriever_protocol():
    r = BM25Retriever(CHUNKS)
    assert isinstance(r, Retriever)
    assert r.name.startswith("bm25")


@pytest.mark.parametrize("k1,b", [(0.9, 0.4), (1.2, 0.75), (2.0, 0.0), (0.0, 1.0)])
def test_scores_match_reference_formula(k1, b):
    r = BM25Retriever(CHUNKS, k1=k1, b=b)
    for q in ["capital of Bahrain", "Egypt Nile", "Bahrain pearls Bahrain"]:
        ref = brute_bm25(q, [c["text"] for c in CHUNKS], k1, b)
        got = r.scores(q).tolist()
        assert got == pytest.approx(ref, rel=1e-5, abs=1e-6)


def test_set_params_equals_fresh_index():
    r = BM25Retriever(CHUNKS)
    r.set_params(1.5, 0.75)
    fresh = BM25Retriever(CHUNKS, k1=1.5, b=0.75)
    assert r.scores("capital of Egypt").tolist() == pytest.approx(fresh.scores("capital of Egypt").tolist())


def test_retrieve_ranks_and_returns_passages():
    r = BM25Retriever(CHUNKS)
    ps = r.retrieve("What is the capital of Bahrain?", 3)
    assert ps[0]["passage_id"] == "b::5::0"
    assert set(ps[0]) == {"passage_id", "text", "score"}
    assert [p["score"] for p in ps] == sorted((p["score"] for p in ps), reverse=True)
    assert len(ps) <= 3


def test_no_matching_terms_returns_empty():
    assert BM25Retriever(CHUNKS).retrieve("zzz qqq", 5) == []


def test_stop_words_and_case_ignored():
    assert tokenize("What IS the Capital?") == ["capital"]
