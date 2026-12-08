"""Tests for scripts/export_retrieval_cache.py and the held-out options of
scripts/evidence_coverage.py (synthetic data, no models)."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from ragqa.evaluation import canonical_hash  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "scripts" / "export_retrieval_cache.py"
COVERAGE = ROOT / "scripts" / "evidence_coverage.py"

# Document D: 12 words; answer to q1 = "w6 w7", answer to q2 = "w10 w11".
DOC = " ".join(f"w{i}" for i in range(12))


def off(word: int) -> int:
    return DOC.index(f"w{word} ") if word < 11 else DOC.index("w11")


def chunk(cid, first, last, covers=()):
    s = off(first)
    e = off(last) + len(f"w{last}")
    return {"chunk_id": cid, "doc_id": "D", "chunk_size": 50, "text": DOC[s:e],
            "start_char": s, "end_char": e, "n_words": last - first + 1,
            "covers_qids": list(covers)}


CHUNKS = [chunk(f"D::50::{i}", i, i + 1, covers=[q for q, (a, b) in
                                                  {"q1": (6, 7), "q2": (10, 11)}.items()
                                                  if i <= a and b <= i + 1])
          for i in range(11)]  # 11 two-word chunks, so every question has >= 10 candidates
QUESTIONS = [
    {"qid": "q1", "question": "?", "answers": ["w6 w7"], "answer_starts": [off(6)],
     "doc_id": "D", "source": "squad"},
    {"qid": "q2", "question": "?", "answers": ["w10 w11"], "answer_starts": [off(10)],
     "doc_id": "D", "source": "squad"},
]
RANKS = {  # first-ranked chunk per retriever and question; the rest fill up to 10
    "bm25": {"q1": 6, "q2": 0},
    "dense": {"q1": 0, "q2": 10},
    "hybrid": {"q1": 6, "q2": 10},
}


def ranking(first: int) -> list[str]:
    order = [first] + [i for i in range(11) if i != first]
    return [f"D::50::{i}" for i in order[:10]]


REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TUNED = {  # the settings run_retrieval.py records with the right flags (N = 50)
    "bm25": {"k1": 0.2, "b": 1.0},
    "dense": {"revision": REV},
    "hybrid": {"rrf_k": 1.0, "candidate_depth": 100, "bm25": {"k1": 0.2, "b": 1.0},
               "dense": {"revision": REV}},
}


def setup(tmp_path, split="answer_tune", runs_for=("bm25", "dense", "hybrid"), k=10,
          override=None):
    proc, splits, runs = tmp_path / "processed", tmp_path / "splits", tmp_path / "runs"
    for p in (proc, splits, runs):
        p.mkdir()
    (proc / "questions_dev.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8")
    (proc / "chunks_n50.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in CHUNKS), encoding="utf-8")
    (splits / f"{split}.txt").write_text("q1\nq2\n", encoding="utf-8")
    for ret in runs_for:
        run_id = f"20261207T000000Z_{ret}_n50_{split}_test"
        recs = [{"run_id": run_id, "qid": q, "retriever": ret, "chunk_size": 50, "k": k,
                 "passage_ids": ranking(first)[:k],
                 "scores": [round(1 / (r + 1), 4) for r in range(k)],
                 "hit_rank": None, "lenient_hit_rank": None}
                for q, first in RANKS[ret].items()]
        (runs / f"{run_id}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        meta = {"meta": {"run_id": run_id, "machine": "test", "created_utc": "x",
                         "config": {"retriever": ret, "collection": "squad",
                                    "chunk_size": 50, "depth": 10, **TUNED[ret],
                                    **((override or {}).get(ret, {}))},
                         "versions": {"git": "abc"}},
                "metrics": {"recall@10": 1.0, "mrr@10": 0.5}, "ms_per_question": 1.0}
        (runs / f"{run_id}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return proc, splits, runs


def run(script, *args, tmp_path):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True,
                          text=True, cwd=ROOT)


def export(tmp_path, split="answer_tune", *extra):
    proc, splits, runs = tmp_path / "processed", tmp_path / "splits", tmp_path / "runs"
    return run(EXPORT, "--split", split, "--processed", str(proc), "--splits", str(splits),
               "--runs", str(runs), "--out", str(tmp_path / "out"), *extra, tmp_path=tmp_path)


def test_export_writes_valid_caches(tmp_path):
    setup(tmp_path)
    res = export(tmp_path)
    assert res.returncode == 0, res.stderr
    out = tmp_path / "out"
    meta = json.loads((out / "answer_tune_retrieval_metadata.json").read_text(encoding="utf-8"))
    for key in ("BM25-50", "Dense-50", "RET05"):
        path = out / f"answer_tune_{key}_passages.json"
        cache = json.loads(path.read_text(encoding="utf-8"))
        # The checks of Track G's load_passages (run_final_evaluation.py)
        assert list(cache) == ["q1", "q2"]
        for passages in cache.values():
            assert len(passages) == 10
            assert len({p["passage_id"] for p in passages}) == 10
            for p in passages:
                assert set(p) == {"passage_id", "text", "score"}
                assert p["text"].strip() and math.isfinite(p["score"])
        # Text is the chunk text; hashes recorded match the file and its canonical JSON
        texts = {c["chunk_id"]: c["text"] for c in CHUNKS}
        assert all(p["text"] == texts[p["passage_id"]] for ps in cache.values() for p in ps)
        enc = json.dumps(cache, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
        rec = meta["outputs"][path.name]
        assert rec["canonical_sha256"] == hashlib.sha256(enc).hexdigest()
        assert rec["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert b"\r\n" not in path.read_bytes()
    # Coverage values are present and in [0, 1] (exact values: next test)
    metrics = json.loads((out / "answer_tune_retrieval_metrics.json").read_text(encoding="utf-8"))
    for key, m in metrics["systems"].items():
        assert 0.0 <= m["coverage@100w"] <= 1.0 and m["recall@10"] == 1.0
    # The retrieved-chunks file holds exactly the chunks used, with their annotations
    used = [json.loads(line) for line in
            (out / "answer_tune_chunks_n50_retrieved.jsonl").read_text(encoding="utf-8")
            .splitlines()]
    assert {c["chunk_id"] for c in used} == {c["chunk_id"] for c in CHUNKS}
    assert all("covers_qids" in c and c["chunk_size"] == 50 for c in used)
    assert meta["split_ids_sha256"] == canonical_hash(["q1", "q2"])


def test_coverage_reflects_rank_order(tmp_path):
    setup(tmp_path)
    assert export(tmp_path).returncode == 0
    m = json.loads((tmp_path / "out" / "answer_tune_retrieval_metrics.json")
                   .read_text(encoding="utf-8"))["systems"]
    # 2-word chunks: a top-10 context is 20 words, so at 100 w coverage is the share of
    # questions whose answer chunk is in the top 10. Only bm25 misses one: for q2 it ranks
    # chunks 0-9, and the answer is in chunk 10.
    assert m["BM25-50"]["coverage@100w"] == 0.5
    assert m["Dense-50"]["coverage@100w"] == 1.0
    assert m["RET05"]["coverage@100w"] == 1.0


def test_export_refuses_held_out_without_flag(tmp_path):
    setup(tmp_path, split="test")
    res = export(tmp_path, "test")
    assert res.returncode != 0 and "held out" in res.stderr
    assert export(tmp_path, "test", "--allow-test").returncode == 0


def test_export_keeps_short_rankings_unpadded(tmp_path):
    # BM25 returns only chunks sharing a term with the question: fewer than 10 is possible
    proc, splits, runs = setup(tmp_path)
    f = next(runs.glob("*_bm25_*.jsonl"))
    recs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    recs[1]["passage_ids"], recs[1]["scores"] = recs[1]["passage_ids"][:3], recs[1]["scores"][:3]
    recs[0]["passage_ids"], recs[0]["scores"] = [], []
    f.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    res = export(tmp_path)
    assert res.returncode == 0, res.stderr
    out = tmp_path / "out"
    cache = json.loads((out / "answer_tune_BM25-50_passages.json").read_text(encoding="utf-8"))
    assert [len(cache["q1"]), len(cache["q2"])] == [0, 3]
    meta = json.loads((out / "answer_tune_retrieval_metadata.json").read_text(encoding="utf-8"))
    assert meta["short_rankings"] == {"BM25-50": {"q1": 0, "q2": 3}}
    assert "not padded" in res.stdout


def test_export_rejects_runs_with_other_k(tmp_path):
    setup(tmp_path, k=9)  # recorded k = 9: not a top-10 run
    res = export(tmp_path)
    assert res.returncode != 0 and "not a top-10 retrieval" in (res.stderr + res.stdout)


def test_export_needs_all_three_runs(tmp_path):
    setup(tmp_path, runs_for=("bm25", "hybrid"))
    res = export(tmp_path)
    assert res.returncode != 0 and "no recorded dense" in (res.stderr + res.stdout)


def test_coverage_script_held_out_rules(tmp_path):
    proc, splits, runs = setup(tmp_path, split="test")
    base = ["--split", "test", "--chunk-sizes", "50", "--budgets", "100",
            "--processed", str(proc), "--splits", str(splits), "--runs", str(runs),
            "--out", str(tmp_path), "--machine", "test"]
    assert "held out" in run(COVERAGE, *base, tmp_path=tmp_path).stderr
    assert "never retrieved live" in run(COVERAGE, *base, "--allow-test", "--live",
                                         tmp_path=tmp_path).stderr
    res = run(COVERAGE, *base, "--allow-test", tmp_path=tmp_path)
    assert res.returncode == 0, res.stderr
    assert "agree with covers_qids" in res.stdout


def test_coverage_script_held_out_needs_recorded_run(tmp_path):
    proc, splits, runs = setup(tmp_path, split="test", runs_for=("bm25",))
    res = run(COVERAGE, "--split", "test", "--allow-test", "--retrievers", "dense",
              "--chunk-sizes", "50", "--budgets", "100", "--processed", str(proc),
              "--splits", str(splits), "--runs", str(runs), "--out", str(tmp_path),
              tmp_path=tmp_path)
    assert res.returncode != 0 and "no recorded test run" in (res.stderr + res.stdout)


def test_export_refuses_untuned_runs(tmp_path):
    # run_retrieval.py without --k1/--b records BM25 defaults; without --rrf-k, rrf_k = 60
    setup(tmp_path, override={"bm25": {"k1": 0.9, "b": 0.4}})
    res = export(tmp_path)
    assert res.returncode != 0 and "not the tuned settings" in (res.stderr + res.stdout)
    assert "k1=0.9" in (res.stderr + res.stdout)


def test_export_refuses_untuned_hybrid(tmp_path):
    setup(tmp_path, override={"hybrid": {"rrf_k": 60.0}})
    res = export(tmp_path)
    assert res.returncode != 0 and "rrf_k=60.0" in (res.stderr + res.stdout)
