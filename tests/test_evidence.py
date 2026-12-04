"""Tests for ragqa/evidence.py and scripts/evidence_coverage.py (synthetic data, no models)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ragqa.evidence import _union_length, context_coverage, kept_end_char, paired_bootstrap
from ragqa.schema import Question

ROOT = Path(__file__).resolve().parent.parent

# One document of 10 words; answer "w6 w7" sits at words 6-7.
DOC = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"


def off(word: int) -> int:
    return DOC.index(f"w{word}")


def chunk(cid, first, last, covers=()):
    s, e = off(first), off(last) + len(f"w{last}")
    return {"chunk_id": cid, "doc_id": "D", "text": DOC[s:e], "start_char": s, "end_char": e,
            "n_words": last - first + 1, "covers_qids": list(covers)}


CHUNKS = {c["chunk_id"]: c for c in [
    chunk("A", 0, 4),                 # no answer
    chunk("B", 3, 7, covers=["q1"]),  # answer at its end
    chunk("C", 6, 9, covers=["q1"]),  # answer at its start
]}
Q = Question(qid="q1", question="?", answers=["w6 w7"], answer_starts=[off(6)], doc_id="D")


def test_kept_end_char():
    c = CHUNKS["B"]
    assert DOC[c["start_char"]:kept_end_char(c, 2)] == "w3 w4"
    assert kept_end_char(c, 5) == c["end_char"]


def test_answer_cut_off_by_budget():
    # B first: budget 4 keeps "w3 w4 w5 w6", which cuts the answer -> not covered.
    assert context_coverage(Q, ["B"], CHUNKS, 4)["covered"] is False
    assert context_coverage(Q, ["B"], CHUNKS, 5)["covered"] is True


def test_answer_in_second_passage():
    r = context_coverage(Q, ["A", "C"], CHUNKS, 7)  # A (5 words) + 2 words of C
    assert r["covered"] is True and r["n_passages"] == 2 and r["truncated"] is True
    assert context_coverage(Q, ["A", "C"], CHUNKS, 6)["covered"] is False


def test_wrong_document_never_covers():
    other = {**CHUNKS["C"], "chunk_id": "X", "doc_id": "E", "covers_qids": []}
    assert context_coverage(Q, ["X"], {"X": other}, 100)["covered"] is False


def test_span_check_flags_disagreement():
    assert context_coverage(Q, ["B"], CHUNKS, 100)["span_check"] is None
    wrong = {"B": {**CHUNKS["B"], "covers_qids": []}}
    assert context_coverage(Q, ["B"], wrong, 100)["span_check"] is False


def test_duplicate_share_from_overlap():
    # A = words 0-4, B = words 3-7: words 3-4 repeated.
    r = context_coverage(Q, ["A", "B"], CHUNKS, 100)
    a, b = CHUNKS["A"], CHUNKS["B"]
    total = (a["end_char"] - a["start_char"]) + (b["end_char"] - b["start_char"])
    union = b["end_char"] - a["start_char"]
    assert r["dup_share"] == pytest.approx(1 - union / total)
    assert _union_length([(0, 5), (3, 8), (10, 12)]) == 10


def test_paired_bootstrap():
    d, lo, hi = paired_bootstrap([True] * 50 + [False] * 50, [False] * 100, 500, 1)
    assert d == pytest.approx(0.5) and lo < 0.5 < hi
    assert paired_bootstrap([True, False], [True, False], 100, 1) == (0.0, 0.0, 0.0)


def test_script_end_to_end(tmp_path):
    pytest.importorskip("numpy")
    proc, splits, runs = tmp_path / "processed", tmp_path / "splits", tmp_path / "runs"
    for p in (proc, splits, runs):
        p.mkdir()
    q = {"qid": "q1", "question": "?", "answers": ["w6 w7"], "answer_starts": [off(6)],
         "doc_id": "D", "source": "squad"}
    (proc / "questions_dev.jsonl").write_text(json.dumps(q) + "\n", encoding="utf-8")
    (splits / "retrieval_tune.txt").write_text("q1\n", encoding="utf-8")
    (proc / "chunks_n50.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in CHUNKS.values()), encoding="utf-8")
    for ret, ids in {"bm25": ["A", "C"], "hybrid": ["C", "A"]}.items():
        (runs / f"20261201T000000Z_{ret}_n50_retrieval_tune_x.jsonl").write_text(
            json.dumps({"qid": "q1", "passage_ids": ids}) + "\n", encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evidence_coverage.py"),
         "--retrievers", "bm25", "hybrid", "--chunk-sizes", "50", "--budgets", "4", "7",
         "--processed", str(proc), "--splits", str(splits), "--runs", str(runs),
         "--out", str(tmp_path), "--machine", "test"],
        capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    assert "agree with covers_qids" in res.stdout
    rows = list(csv.DictReader(next(tmp_path.glob("coverage_*.csv")).open(encoding="utf-8")))
    cov = {(r["retriever"], r["budget_words"]): float(r["coverage"]) for r in rows}
    # bm25: A then C -> needs 7 words; hybrid: C first -> 4 words are enough.
    assert cov == {("bm25", "4"): 0.0, ("bm25", "7"): 1.0,
                   ("hybrid", "4"): 1.0, ("hybrid", "7"): 1.0}


def test_script_refuses_test_split():
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "evidence_coverage.py"),
                          "--split", "test"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode != 0 and "held out" in res.stderr
