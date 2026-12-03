"""Tests for the own corpus: cleaning, answer location, validation, prepare_own.py, and
searching SQuAD + own together (dense from_parts, run_retrieval --split own, load_retriever)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ragqa.own_data import (
    OwnDataError, clean_text, load_documents, load_questions, locate_answers,
)

ROOT = Path(__file__).resolve().parents[1]
FILLER = " ".join(f"word{i}" for i in range(220))  # documents need >= 200 words

DOC_A = (f"Dilmun was an ancient trading civilisation.[3] It is generally identified with "
         f"Bahrain. Dilmun traded copper with Magan.[citation needed]\r\n\r\n\r\n{FILLER} "
         f"Later, Bahrain was ruled by others. The port of Qal'at al-Bahrain grew. {FILLER}")
DOC_B = f"Tylos was the Greek name used for the islands in the Hellenistic period. {FILLER}"


def _own_dir(tmp_path, questions, docs=None, sources=None):
    own = tmp_path / "own"
    (own / "docs").mkdir(parents=True)
    docs = docs if docs is not None else {"Dilmun": DOC_A, "Tylos": DOC_B}
    for d, t in docs.items():
        (own / "docs" / f"{d}.txt").write_text(t, encoding="utf-8")
    sources = sources if sources is not None else [
        f"{d},{d},https://en.wikipedia.org/wiki/{d},2026-12-03,CC BY-SA 4.0" for d in docs]
    (own / "sources.csv").write_text("doc_id,title,url,retrieved,licence\n"
                                     + "\n".join(sources) + "\n", encoding="utf-8-sig")
    (own / "questions.csv").write_text(
        "qid,doc_id,question,answer,alt_answers,context,written_by\n"
        + "\n".join(questions) + "\n", encoding="utf-8")
    return own


GOOD_QS = [
    "own-001,Dilmun,What did Dilmun trade with Magan?,copper,,,Y",
    'own-002,Dilmun,"Which island country, today, matches the old civilisation?",Bahrain,,'
    "generally identified with Bahrain,B",
    "own-003,Tylos,What Greek name did the islands have?,Tylos,Tylos was,,B",
]


# ------------------------------------------------------------------ pure functions

def test_clean_text():
    t = clean_text("A[1] b[citation needed]  c d[a].\r\n\r\n\r\n\r\nNext  line ")
    assert t == "A b c d.\n\nNext line"
    assert clean_text("Paris[12]") == "Paris"


def test_locate_answers():
    text = "Bahrain is an island. Manama is in Bahrain. Manama has a fort."
    assert locate_answers(text, "island", [])[0] == [text.index("island")]
    starts, problem = locate_answers(text, "Bahrain", [])
    assert starts == [] and "appears 2 times" in problem and "context" in problem
    starts, problem = locate_answers(text, "Bahrain", [], context="is in Bahrain")
    assert problem is None and starts == [text.index("is in Bahrain") + 6]
    assert "not found" in locate_answers(text, "Qatar", [])[1]
    # alt answer: the occurrence nearest the main answer
    starts, _ = locate_answers(text, "has a fort", ["Manama"])
    assert starts[1] == text.rindex("Manama")
    assert "found 0 times" in locate_answers(text, "fort", [], context="no such words")[1]


# ------------------------------------------------------------------ validation

def test_load_documents_and_questions(tmp_path):
    own = _own_dir(tmp_path, GOOD_QS)
    docs = load_documents(own, squad_titles={"Egypt"})
    assert [d["doc_id"] for d in docs] == ["Dilmun", "Tylos"]
    assert "[3]" not in docs[0]["text"] and "\r" not in docs[0]["text"]
    qs, stats = load_questions(own, docs)
    text = {d["doc_id"]: d["text"] for d in docs}
    for q in qs:
        assert q.source == "own"
        for a, s in zip(q.answers, q.answer_starts):
            assert text[q.doc_id][s:s + len(a)] == a
    q2 = next(q for q in qs if q.qid == "own-002")
    assert q2.answer_starts[0] == text["Dilmun"].index("identified with Bahrain") + 16
    assert next(q for q in qs if q.qid == "own-003").answers == ["Tylos", "Tylos was"]
    assert stats["per_document"] == {"Dilmun": 2, "Tylos": 1}
    assert stats["written_by"] == {"B": 2, "Y": 1}


def test_all_problems_reported_at_once(tmp_path):
    bad = [
        "own-001,Dilmun,What was traded?,Bahrain,,,Y",          # ambiguous (2 occurrences)
        "own-001,Dilmun,Duplicate id?,copper,,,Y",               # duplicate qid
        "q-3,Tylos,Bad id?,Tylos,,,B",                           # bad qid format
        "own-004,Nowhere,Unknown doc?,x,,,B",                    # unknown doc
        "own-005,Tylos,Missing answer?,Sparta,,,B",              # not in text
    ]
    with pytest.raises(OwnDataError) as e:
        load_questions(_own_dir(tmp_path, bad), load_documents(tmp_path / "own"))
    msg = "\n".join(e.value.problems)
    assert len(e.value.problems) == 5
    # "Bahrain" occurs 3 times: twice as a word, once inside "al-Bahrain" (plain substring).
    for s in ("line 2", "appears 3 times", "duplicate qid", "own-001", "Nowhere", "Sparta"):
        assert s in msg


def test_documents_checked_against_squad_and_sources(tmp_path):
    own = _own_dir(tmp_path, GOOD_QS, docs={"Dilmun": DOC_A, "Egypt": DOC_B, "Short": "too short"},
                   sources=["Dilmun,Dilmun,https://x,2026-12-03,CC BY-SA 4.0",
                            "Egypt,Egypt,https://x,2026-12-03,CC BY-SA 4.0",
                            "Short,Short,https://x,2026-12-03,",
                            "Ghost,Ghost,https://x,2026-12-03,CC BY-SA 4.0"])
    with pytest.raises(OwnDataError) as e:
        load_documents(own, squad_titles={"Egypt"})
    msg = "\n".join(e.value.problems)
    assert "SQuAD article" in msg and "Ghost" in msg and "only 2 words" in msg
    assert "empty licence" in msg


def test_non_utf8_csv_gives_excel_hint(tmp_path):
    own = _own_dir(tmp_path, GOOD_QS)
    (own / "questions.csv").write_bytes("qid,doc_id,question,answer\nown-001,Dilmun,caf\xe9?,copper\n"
                                        .encode("cp1252"))
    with pytest.raises(OwnDataError, match="CSV UTF-8"):
        load_questions(own, load_documents(own))


# ------------------------------------------------------------------ prepare_own.py

EGYPT = "Cairo is the capital of Egypt, which traded with Dilmun."


def _processed_with_squad(tmp_path):
    """Minimal SQuAD side: documents.jsonl (titles) and chunks_n{N}.jsonl."""
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "documents.jsonl").write_text(
        json.dumps({"doc_id": "Egypt", "title": "Egypt", "squad_split": "dev",
                    "text": "Cairo is the capital of Egypt."}) + "\n", encoding="utf-8")
    for n in (50, 100):
        (processed / f"chunks_n{n}.jsonl").write_text(json.dumps({
            "chunk_id": f"Egypt::{n}::0", "doc_id": "Egypt", "chunk_size": n,
            "text": EGYPT, "start_char": 0, "end_char": len(EGYPT),
            "n_words": len(EGYPT.split()), "covers_qids": []}) + "\n",
            encoding="utf-8")
    return processed


def _run_prepare(monkeypatch, own, processed, splits, *extra):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prepare_own

    monkeypatch.setattr(sys, "argv", ["prepare_own.py", "--own", str(own), "--out", str(processed),
                                      "--splits", str(splits), "--chunk-sizes", "50", "100",
                                      *extra])
    return prepare_own.main()


def test_prepare_own_writes_files(tmp_path, monkeypatch, capsys):
    own, processed = _own_dir(tmp_path, GOOD_QS), _processed_with_squad(tmp_path)
    splits = tmp_path / "splits"
    assert _run_prepare(monkeypatch, own, processed, splits, "--check") == 0
    assert not (processed / "questions_own.jsonl").exists()  # --check writes nothing
    assert _run_prepare(monkeypatch, own, processed, splits) == 0
    assert (splits / "own.txt").read_text(encoding="utf-8").split() == \
        ["own-001", "own-002", "own-003"]
    stats = json.loads((processed / "stats_own.json").read_text(encoding="utf-8"))
    assert stats["questions"] == 3 and stats["documents"] == 2
    chunks = [json.loads(l) for l in open(processed / "chunks_own_n50.jsonl", encoding="utf-8")]
    covered = {q for c in chunks for q in c["covers_qids"]}
    assert covered == {"own-001", "own-002", "own-003"}
    assert all(c["chunk_id"].split("::")[1] == "50" for c in chunks)
    assert "uncoverable questions 0" in capsys.readouterr().out


def test_prepare_own_needs_squad_and_reports_problems(tmp_path, monkeypatch, capsys):
    own = _own_dir(tmp_path, ["own-001,Dilmun,Where?,Atlantis,,,Y"])
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _run_prepare(monkeypatch, own, empty, tmp_path / "s") == 1
    assert "prepare_squad.py first" in capsys.readouterr().err
    assert _run_prepare(monkeypatch, own, _processed_with_squad(tmp_path), tmp_path / "s") == 1
    assert "Atlantis" in capsys.readouterr().err


# ------------------------------------------------------------------ search SQuAD + own

def test_dense_from_parts_equals_one_block(tmp_path):
    pytest.importorskip("faiss")
    from ragqa.retrievers.dense import DenseRetriever

    from test_dense import CHUNKS, FakeEncoder

    enc = FakeEncoder()
    whole = DenseRetriever.from_chunks(CHUNKS, enc)
    parts = DenseRetriever.from_parts([(CHUNKS[:3], "n5"), (CHUNKS[3:], "own_n5")], enc,
                                      cache_dir=tmp_path)
    assert parts.build_info["cache"] == "miss+miss"
    assert (tmp_path / "emb_n5_hash-64.npy").exists() and (tmp_path / "emb_own_n5_hash-64.npy").exists()
    for q in ("capital of Bahrain", "Nile Egypt", "pearl"):
        assert parts.retrieve(q, 4) == whole.retrieve(q, 4)
    calls = enc.calls
    again = DenseRetriever.from_parts([(CHUNKS[:3], "n5"), (CHUNKS[3:], "own_n5")], enc,
                                      cache_dir=tmp_path)
    assert again.build_info["cache"] == "hit+hit" and enc.calls == calls  # nothing re-encoded
    tr = again.build_info["truncation"]
    assert tr["n_texts"] == 4 and tr["n_truncated"] == 4 and tr["tokens_mean"] == 9.5
    with pytest.raises(ValueError, match="repeat"):
        DenseRetriever.from_parts([(CHUNKS, "a"), (CHUNKS[:1], "b")], enc)


@pytest.fixture()
def built(tmp_path, monkeypatch):
    own, processed = _own_dir(tmp_path, GOOD_QS), _processed_with_squad(tmp_path)
    splits = tmp_path / "splits"
    assert _run_prepare(monkeypatch, own, processed, splits) == 0
    return processed, splits


def test_run_retrieval_own_split(built, tmp_path, monkeypatch, capsys):
    pytest.importorskip("faiss")
    processed, splits = built
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_retrieval

    base = ["run_retrieval.py", "--retriever", "bm25", "--chunk-size", "50", "--split", "own",
            "--machine", "test", "--processed", str(processed), "--splits", str(splits),
            "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit):
        run_retrieval.main()  # held out: needs --allow-test
    assert "held out" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", base + ["--allow-test"])
    assert run_retrieval.main() == 0
    assert "(squad+own)" in capsys.readouterr().out
    (meta,) = (tmp_path / "out").glob("*_bm25_n50_own_test.meta.json")
    summary = json.loads(meta.read_text(encoding="utf-8"))
    assert summary["meta"]["config"]["collection"] == "squad+own"
    assert summary["meta"]["question_set"] == "own"
    recs = [json.loads(l) for l in open(meta.with_name(meta.name.replace(".meta.json", ".jsonl")),
                                        encoding="utf-8")]
    assert {r["qid"] for r in recs} == {"own-001", "own-002", "own-003"}
    assert any(pid.startswith("Egypt::") for r in recs for pid in r["passage_ids"])  # SQuAD searched too


def test_load_retriever_squad_plus_own(built):
    pytest.importorskip("faiss")
    from ragqa.retrievers.load import load_retriever

    from test_dense import FakeEncoder

    processed, _ = built
    squad_only = load_retriever("bm25", 50, processed)
    both = load_retriever("hybrid", 50, processed, encoder=FakeEncoder(), collection="squad+own")
    assert squad_only.n_docs == 1
    assert both.retrievers[0].n_docs > 1 and len(both.retrievers[1].ids) == both.retrievers[0].n_docs
    top = both.retrieve("Greek name for the islands Hellenistic", 1)[0]["passage_id"]
    assert top.startswith("Tylos::50::")
    assert (processed / "emb_own_n50_hash-64.npy").exists()
    with pytest.raises(ValueError):
        load_retriever("bm25", 50, processed, collection="own")
