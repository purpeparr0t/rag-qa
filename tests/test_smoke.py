"""Smoke tests: fast, no downloads. Real tests are added per track as code lands."""

import sys

import numpy as np


def test_python_version():
    assert sys.version_info[:2] == (3, 14)


def test_faiss_search_returns_self():
    import faiss

    rng = np.random.default_rng(20261124)
    vecs = rng.random((50, 16), dtype=np.float32)
    index = faiss.IndexFlatL2(16)
    index.add(vecs)
    _, ids = index.search(vecs[:3], 1)
    assert ids[:, 0].tolist() == [0, 1, 2]


def test_bm25_ranks_matching_doc_first():
    from rank_bm25 import BM25Okapi

    corpus = [["the", "cat", "sat"], ["a", "dog", "ran"], ["birds", "fly"], ["fish", "swim"]]
    scores = BM25Okapi(corpus).get_scores(["dog"])
    assert int(scores.argmax()) == 1


def test_torch_matmul():
    import torch

    x = torch.ones(2, 2)
    assert float((x @ x).sum()) == 8.0
