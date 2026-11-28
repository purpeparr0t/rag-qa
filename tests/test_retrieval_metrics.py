"""Retrieval metrics checked against hand-computed values."""

import math

import pytest

from ragqa.retrieval_metrics import (
    aggregate, first_hit_rank, lenient_hit_rank, ndcg_at_k, per_question, relevant_map,
)


def test_relevant_map_from_chunks():
    chunks = [{"chunk_id": "c1", "covers_qids": ["q1"]},
              {"chunk_id": "c2", "covers_qids": ["q1", "q2"]},
              {"chunk_id": "c3", "covers_qids": []}]
    assert relevant_map(chunks) == {"q1": {"c1", "c2"}, "q2": {"c2"}}


def test_first_hit_and_recall_mrr():
    row = per_question(["x", "y", "c2", "z"], {"c2"})
    assert first_hit_rank(["x", "y", "c2"], {"c2"}) == 3
    assert row["recall@1"] == 0 and row["recall@3"] == 1 and row["recall@10"] == 1
    assert row["mrr"] == pytest.approx(1 / 3)


def test_miss_scores_zero():
    row = per_question(["x", "y"], {"c9"})
    assert all(v == 0 for v in row.values())


def test_ndcg_hand_computed():
    # relevant at ranks 1 and 3, two relevant in total
    got = ndcg_at_k(["a", "x", "b"], {"a", "b"})
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert got == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b"], {"a", "b"}) == pytest.approx(1.0)


def test_lenient_uses_squad_normalisation_and_word_boundaries():
    texts = ["Founded in 19900 AD.", "It was founded in 969, by the Fatimids."]
    assert lenient_hit_rank(texts, ["969"]) == 2          # not a substring of 19900-style tokens
    assert lenient_hit_rank(texts, ["The Fatimids"]) == 2  # articles and case ignored
    assert lenient_hit_rank(texts, ["Mamluks"]) is None


def test_aggregate_means():
    assert aggregate([{"mrr": 1.0}, {"mrr": 0.0}]) == {"mrr": 0.5}
