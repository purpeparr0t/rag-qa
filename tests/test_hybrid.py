"""Tests for the hybrid (RRF) retriever and the hybrid paths of scripts/run_retrieval.py.

The dense side uses the hashing FakeEncoder from test_dense.py, so no model is needed. The
script test replaces torch / sentence_transformers with stand-ins, so it runs anywhere faiss
is installed.
"""

import csv
import json
import sys
import types

import pytest

pytest.importorskip("faiss")

from ragqa.interface import Retriever  # noqa: E402
from ragqa.retrievers.bm25 import BM25Retriever  # noqa: E402
from ragqa.retrievers.dense import DenseRetriever  # noqa: E402
from ragqa.retrievers.hybrid import HybridRetriever, rrf_fuse  # noqa: E402

from test_dense import CHUNKS, FakeEncoder  # noqa: E402


# ---------------------------------------------------------------- rrf_fuse (pure maths)

def test_rrf_scores_match_formula():
    fused = dict(rrf_fuse([["a", "b", "c"], ["c", "a"]], rrf_k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_order_and_agreement_wins():
    # "x" is 2nd in both lists; "a" and "b" are 1st in one list only.
    out = [p for p, _ in rrf_fuse([["a", "x"], ["b", "x"]], rrf_k=60)]
    assert out[0] == "x"  # 2/62 > 1/61
    # With rrf_k = 0 the top ranks dominate: 1/1 > 1/2 + 1/2? equal -> tie-break by best rank.
    out0 = [p for p, _ in rrf_fuse([["a", "x"], ["b", "x"]], rrf_k=0)]
    assert out0 == ["a", "b", "x"]


def test_rrf_tie_break_is_deterministic():
    # a and b tie (both rank 1 in one list); best rank equal -> earlier list (BM25) first.
    assert [p for p, _ in rrf_fuse([["a"], ["b"]], 60)] == ["a", "b"]
    assert [p for p, _ in rrf_fuse([["b"], ["a"]], 60)] == ["b", "a"]
    # same best rank and same list index can't happen for two ids; final key is the id.


def test_rrf_edge_cases():
    assert rrf_fuse([[], []], 60) == []
    assert [p for p, _ in rrf_fuse([["a", "b"], []], 60)] == ["a", "b"]
    assert dict(rrf_fuse([["a", "a"], []], 60))["a"] == pytest.approx(1 / 61)  # repeat ignored
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], -1)


# ---------------------------------------------------------------- HybridRetriever

@pytest.fixture()
def hybrid():
    bm25 = BM25Retriever(CHUNKS)
    dense = DenseRetriever.from_chunks(CHUNKS, FakeEncoder())
    return HybridRetriever([bm25, dense], rrf_k=60, depth=10), bm25, dense


def test_protocol_and_output_shape(hybrid):
    h, _, _ = hybrid
    assert isinstance(h, Retriever)
    assert h.name.startswith("hybrid_rrf(k=60,depth=10;bm25")
    ps = h.retrieve("capital of Bahrain", 3)
    assert len(ps) == 3 and set(ps[0]) == {"passage_id", "text", "score"}
    assert ps[0]["passage_id"] == "b::5::0"
    assert [p["score"] for p in ps] == sorted((p["score"] for p in ps), reverse=True)
    texts = {c["chunk_id"]: c["text"] for c in CHUNKS}
    assert all(p["text"] == texts[p["passage_id"]] for p in ps)
    assert h.retrieve("capital", 0) == []


def test_retrieve_equals_manual_fusion(hybrid):
    h, bm25, dense = hybrid
    q = "Egypt Nile capital"
    expected = rrf_fuse([[p["passage_id"] for p in bm25.retrieve(q, 10)],
                         [p["passage_id"] for p in dense.retrieve(q, 10)]], 60)
    got = h.retrieve(q, 4)
    assert [p["passage_id"] for p in got] == [p for p, _ in expected[:4]]
    assert [p["score"] for p in got] == pytest.approx([s for _, s in expected[:4]])


def test_fuse_with_other_rrf_k_matches_set_rrf_k(hybrid):
    h, _, _ = hybrid
    q = "pearl diving Bahrain economy"
    cands = h.candidate_lists(q)
    via_fuse = h.fuse(cands, 4, rrf_k=5)
    h.set_rrf_k(5)
    assert via_fuse == h.retrieve(q, 4)


def test_constructor_checks():
    bm25 = BM25Retriever(CHUNKS)
    with pytest.raises(ValueError):
        HybridRetriever([bm25])
    with pytest.raises(ValueError):
        HybridRetriever([bm25, bm25], depth=0)
    with pytest.raises(ValueError):
        HybridRetriever([bm25, bm25], rrf_k=-1)


# ---------------------------------------------------------------- run_retrieval.py, hybrid

def _tiny_dataset(root):
    """A 12-chunk corpus, 4 questions, one chunk size (5), all in the retrieval_tune split."""
    processed, splits = root / "processed", root / "splits"
    processed.mkdir()
    splits.mkdir()
    facts = [("cairo", "Cairo is the capital city of Egypt"),
             ("nile", "The Nile river flows north through Egypt"),
             ("manama", "Manama is the capital city of Bahrain"),
             ("pearl", "Pearl diving shaped the early Bahrain economy")]
    filler = ["Sand dunes cover much of the desert", "Dates grow on tall palm trees",
              "Traders crossed the sea by dhow"]
    questions, chunks = [], []
    for i, (qid, text) in enumerate(facts):
        questions.append({"qid": qid, "question": f"What about {text.split()[0]}?",
                          "answers": [text.split()[0]], "answer_starts": [0],
                          "doc_id": qid, "source": "squad"})
        chunks.append({"chunk_id": f"{qid}::5::0", "doc_id": qid, "chunk_size": 5, "text": text,
                       "start_char": 0, "end_char": len(text), "n_words": len(text.split()),
                       "covers_qids": [qid]})
        for j, f in enumerate(filler):
            chunks.append({"chunk_id": f"{qid}::5::{j + 1}", "doc_id": qid, "chunk_size": 5,
                           "text": f, "start_char": 0, "end_char": len(f),
                           "n_words": len(f.split()), "covers_qids": []})
    with open(processed / "questions_dev.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(q) + "\n" for q in questions)
    with open(processed / "chunks_n5.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(c) + "\n" for c in chunks)
    (splits / "retrieval_tune.txt").write_text("\n".join(q["qid"] for q in questions),
                                               encoding="utf-8")
    return processed, splits


@pytest.fixture()
def script(monkeypatch, tmp_path):
    """Import run_retrieval with stand-in torch / sentence_transformers and the fake encoder."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    fake_torch = types.SimpleNamespace(__version__="fake", get_num_threads=lambda: 1)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(__version__="fake"))
    import ragqa.retrievers.dense as dense_mod

    class Enc(FakeEncoder):
        def __init__(self, model, device="cpu", batch_size=64):
            super().__init__()
            self.model_id = model

        def encode(self, texts, show_progress=False):
            return super().encode(texts)

    monkeypatch.setattr(dense_mod, "SentenceTransformerEncoder", Enc)
    import run_retrieval

    processed, splits = _tiny_dataset(tmp_path)
    out = tmp_path / "out"

    def run(*extra):
        argv = ["run_retrieval.py", "--retriever", "hybrid", "--chunk-size", "5",
                "--machine", "test", "--processed", str(processed), "--splits", str(splits),
                "--out", str(out), "--k1", "0.9", "--b", "0.4", *extra]
        monkeypatch.setattr(sys, "argv", argv)
        return run_retrieval.main()

    return run, out


def test_script_hybrid_sweep_writes_csv(script, capsys):
    run, out = script
    assert run("--sweep", "--rrf-grid", "1", "60") == 0
    printed = capsys.readouterr().out
    assert "bm25 alone" in printed and "dense alone" in printed and "best by mrr" in printed
    (path,) = out.glob("hybrid_sweep_retrieval_tune_test_*.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [float(r["rrf_k"]) for r in rows] == [1.0, 60.0]
    assert all(r["k1"] == "0.9" and r["b"] == "0.4" and r["depth"] == "100" for r in rows)
    assert all(0.0 <= float(r["mrr"]) <= 1.0 for r in rows)


def test_script_hybrid_single_run_records(script):
    run, out = script
    assert run("--rrf-k", "30") == 0
    (meta_path,) = out.glob("*_hybrid_n5_retrieval_tune_test.meta.json")
    summary = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = summary["meta"]["config"]
    assert cfg["retriever"] == "hybrid" and cfg["rrf_k"] == 30.0 and cfg["candidate_depth"] == 100
    assert cfg["bm25"] == {"k1": 0.9, "b": 0.4, "source": "flags",
                           "tokenizer": "lower+\\w+ minus stop words, no stemming"}
    assert cfg["dense"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"
    records = [json.loads(l) for l in open(meta_path.with_name(
        meta_path.name.replace(".meta.json", ".jsonl")), encoding="utf-8")]
    assert len(records) == 4 and all(r["retriever"] == "hybrid" for r in records)
    assert all(len(r["passage_ids"]) == 10 for r in records)


def test_hybrid_uses_tuned_bm25_by_default():
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from run_retrieval import bm25_params

    ns = types.SimpleNamespace(retriever="hybrid", k1=None, b=None)
    assert bm25_params(ns, 100) == (0.4, 1.0, "tuned (D18)")
    ns.k1 = 1.2
    assert bm25_params(ns, 50) == (1.2, 1.0, "flags")  # b still from the tuned table
    ns = types.SimpleNamespace(retriever="bm25", k1=None, b=None)
    assert bm25_params(ns, 100) == (0.9, 0.4, "defaults")  # plain BM25 unchanged
    with pytest.raises(SystemExit):
        bm25_params(types.SimpleNamespace(retriever="hybrid", k1=None, b=None), 75)
