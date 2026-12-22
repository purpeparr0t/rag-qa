"""Tests for the LangChain wrapper (ragqa/lc_pipeline.py), the tuned-retriever loader and ask.py.

The wrapper must give exactly what the project's own code gives: same chunks, same order,
same scores, same context, same answer. Dense uses the FakeEncoder from test_dense.py.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("langchain_core")
pytest.importorskip("langchain_community")

from langchain_core.retrievers import BaseRetriever  # noqa: E402

from ragqa.generators import StubGenerator  # noqa: E402
from ragqa.interface import build_context  # noqa: E402
from ragqa.lc_pipeline import (  # noqa: E402
    EncoderEmbeddings, ProjectRetriever, VectorStoreScoredRetriever, build_rag_chain,
    doc_to_passage, faiss_vectorstore, langchain_retriever,
)
from ragqa.retrievers.bm25 import BM25Retriever  # noqa: E402
from ragqa.retrievers.dense import DenseRetriever  # noqa: E402
from ragqa.retrievers.hybrid import HybridRetriever  # noqa: E402

from test_dense import CHUNKS, FakeEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ["capital of Bahrain", "Egypt Nile", "pearl diving economy", "zzz unknown words"]


@pytest.fixture()
def retrievers():
    bm25 = BM25Retriever(CHUNKS)
    dense = DenseRetriever.from_chunks(CHUNKS, FakeEncoder())
    return {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense], rrf_k=1)}


def _same(lc_docs, passages):
    got = [doc_to_passage(d) for d in lc_docs]
    assert [p["passage_id"] for p in got] == [p["passage_id"] for p in passages]
    assert [p["text"] for p in got] == [p["text"] for p in passages]
    assert [p["score"] for p in got] == pytest.approx([p["score"] for p in passages], abs=1e-6)
    assert [d.metadata["rank"] for d in lc_docs] == list(range(1, len(passages) + 1))


@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
def test_langchain_retriever_matches_project_retriever(retrievers, kind):
    r = retrievers[kind]
    lc = langchain_retriever(r, k=3)
    assert isinstance(lc, BaseRetriever)
    assert isinstance(lc, VectorStoreScoredRetriever if kind == "dense" else ProjectRetriever)
    for q in QUERIES:
        _same(lc.invoke(q), r.retrieve(q, 3))


def test_faiss_store_shares_the_dense_index(retrievers):
    dense = retrievers["dense"]
    store = faiss_vectorstore(dense)
    assert store.index is dense.index  # no copy, no re-encoding
    assert store.index.ntotal == len(CHUNKS)
    hits = store.similarity_search_with_score("capital of Egypt", k=2)
    assert [d.metadata["passage_id"] for d, _ in hits] == \
        [p["passage_id"] for p in dense.retrieve("capital of Egypt", 2)]


def test_encoder_embeddings_adapter():
    emb = EncoderEmbeddings(FakeEncoder())
    docs = emb.embed_documents(["a b", "c"])
    assert len(docs) == 2 and len(docs[0]) == 64 and isinstance(docs[0][0], float)
    assert emb.embed_query("a b") == pytest.approx(docs[0])


@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
def test_chain_equals_direct_pipeline(retrievers, kind):
    r, gen = retrievers[kind], StubGenerator()
    chain = build_rag_chain(langchain_retriever(r, k=3), gen, budget_words=12)
    for q in QUERIES:
        out = chain.invoke({"question": q})
        retrieved = r.retrieve(q, 3)
        ctx, trunc = build_context(retrieved, 12)
        assert out["question"] == q and out["closed_book"] is False
        assert [p["passage_id"] for p in out["retrieved"]] == [p["passage_id"] for p in retrieved]
        assert out["context"] == [{**p, "score": pytest.approx(p["score"], abs=1e-6)} for p in ctx]
        assert out["truncated"] == trunc
        assert out["answer"] == gen.answer(q, ctx)
    assert chain.invoke("capital of Bahrain")["answer"] == \
        chain.invoke({"question": "capital of Bahrain"})["answer"]  # plain string input


def test_chain_closed_book_skips_retrieval(retrievers):
    calls = []

    class Spy:
        name = "spy"

        def answer(self, question, passages):
            calls.append(passages)
            return "x"

    chain = build_rag_chain(langchain_retriever(retrievers["hybrid"], k=3), Spy())
    out = chain.invoke({"question": "capital of Bahrain", "closed_book": True})
    assert out["retrieved"] == [] and out["context"] == [] and out["truncated"] is False
    assert calls == [[]]  # answer(question, []) = closed-book, as in the interface


def test_chain_passes_prompt_only_when_set(retrievers):
    seen = []

    class Interactive:
        name = "interactive-spy"

        def generate_interactive(self, question, passages, *, closed_book, budget_words,
                                 **kw):
            seen.append(kw.get("prompt_id", "<default>"))
            return {"answer": "x", "context": [], "truncated": False, "generation_info": None}

    lc = langchain_retriever(retrievers["hybrid"], k=3)
    build_rag_chain(lc, Interactive(), budget_words=200).invoke("capital of Bahrain")
    build_rag_chain(lc, Interactive(), budget_words=200, prompt_id="RAG_P1").invoke(
        "capital of Bahrain")
    assert seen == ["<default>", "RAG_P1"]


# ------------------------------------------------------------------ loader and CLI

def _write_chunks(tmp_path, n=100):
    rows = [{**c, "doc_id": c["chunk_id"].split("::")[0], "chunk_size": n, "start_char": 0,
             "end_char": len(c["text"]), "n_words": len(c["text"].split()), "covers_qids": []}
            for c in CHUNKS]
    (tmp_path / f"chunks_n{n}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_retriever_uses_tuned_settings(tmp_path):
    from ragqa import config
    from ragqa.retrievers.load import load_retriever

    _write_chunks(tmp_path)
    bm25 = load_retriever("bm25", 100, tmp_path)
    assert (bm25.k1, bm25.b) == config.BM25_TUNED[100]
    hyb = load_retriever("hybrid", 100, tmp_path, encoder=FakeEncoder())
    assert hyb.rrf_k == config.RRF_K_TUNED == 1 and hyb.depth == config.RRF_DEPTH
    assert (hyb.retrievers[0].k1, hyb.retrievers[0].b) == config.BM25_TUNED[100]
    assert (tmp_path / "emb_n100_hash-64.npy").exists()  # dense vectors cached like run_retrieval
    with pytest.raises(FileNotFoundError):
        load_retriever("bm25", 50, tmp_path)
    with pytest.raises(ValueError):
        load_retriever("splade", 100, tmp_path)


def test_ask_cli_runs(tmp_path, monkeypatch, capsys):
    _write_chunks(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import ask

    monkeypatch.setattr(sys, "argv", ["ask.py", "--retriever", "bm25", "--chunk-size", "100", "--processed",
                                      str(tmp_path), "--budget", "12", "capital of Bahrain"])
    assert ask.main() == 0
    out = capsys.readouterr().out
    assert "b::5::0" in out and "answer: 'Manama is the'" in out and "in the context" in out


# ------------------------------------------------------------------ README rule

def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_evaluation_code_never_imports_langchain():
    allowed = {ROOT / "ragqa" / "lc_pipeline.py", ROOT / "scripts" / "ask.py",
               ROOT / "scripts" / "demo.py"}  # demo and CLI only
    files = [p for p in (ROOT / "ragqa").rglob("*.py")] + list((ROOT / "scripts").glob("*.py"))
    offenders = [str(p.relative_to(ROOT)) for p in files if p not in allowed
                 and any(m.startswith("langchain") or m.endswith("lc_pipeline")
                         for m in _imports(p))]
    assert offenders == [], f"evaluation code imports LangChain: {offenders}"
