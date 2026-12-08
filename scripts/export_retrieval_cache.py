"""Export recorded retrieval runs in the format of Track G's final-evaluation pipeline.

Reads the latest recorded top-10 run per retriever for one split and chunk size
(results/retrieval/<stamp>_{bm25,dense,hybrid}_n{N}_<split>_<machine>.jsonl, written by
scripts/run_retrieval.py) and writes, into --out (default results/retrieval/export/<split>/):

    <split>_BM25-50_passages.json     {qid: [{"passage_id", "text", "score"}, ... 10]}
    <split>_Dense-50_passages.json    (same; keys as in final_system_registry.json:
    <split>_RET05_passages.json        BM25-50, Dense-50, RET05 = Hybrid-50)
    <split>_chunks_n50_retrieved.jsonl  every chunk that appears in the three caches, full
                                        schema.Chunk records (covers_qids, offsets), sorted
    <split>_retrieval_metrics.json    Recall@k, MRR@10, nDCG@10, lenient recall (from the
                                        run meta) + evidence coverage at 100/200/300 words
    <split>_retrieval_metadata.json   run ids, configs, machine, git commit, source-file and
                                        output hashes (file sha256 and canonical JSON sha256)

Checks before writing: question IDs and order equal data/splits/<split>.txt, every run asked
for k = 10 and returned at most 10 distinct chunks per question with finite scores, every chunk exists in the chunk
files, the three runs share one chunk size and collection, and each run used the tuned
settings recorded in config.py (BM25 k1/b per N from D18, RRF k = 1 and depth 100 from
D21, MiniLM revision from D20). run_retrieval.py falls back to BM25 defaults (k1 0.9,
b 0.4) and rrf_k 60 when the flags are omitted, so a run made without them is refused. Files are written with "\n"
line endings, so their bytes (and hashes) are the same on Windows and macOS.

Short rankings: BM25 returns only chunks that share a term with the question, so a question
whose content words are rare or misspelt gets fewer than 10 chunks (3 of the 200 answer_tune
questions at N = 50, one of them none). They are exported as retrieved, never padded with
zero-score chunks, and listed under "short_rankings" in the metadata. Track G's loader
(run_final_evaluation.load_passages) currently requires exactly 10; how to treat them is a
freeze decision (D28).

The held-out sets (test, own) need --allow-test, as in run_retrieval.py. Test the export on
answer_tune first:

    python scripts/run_retrieval.py --retriever bm25 --k1 0.2 --b 1.0 --split answer_tune --chunk-size 50
    python scripts/run_retrieval.py --retriever dense --split answer_tune --chunk-size 50
    python scripts/run_retrieval.py --retriever hybrid --rrf-k 1 --split answer_tune --chunk-size 50
    python scripts/export_retrieval_cache.py --split answer_tune
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragqa.config import BM25_TUNED, RRF_DEPTH, RRF_K_TUNED  # noqa: E402
from ragqa.evidence import context_coverage  # noqa: E402
from ragqa.final_datasets import split_ids_hash  # noqa: E402
from ragqa.schema import Question, read_jsonl  # noqa: E402
from ragqa.squad_data import read_ids  # noqa: E402

HELD_OUT = ("test", "own")
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # D20
DEPTH = 10
BUDGETS = (100, 200, 300)
# Retriever in run_retrieval.py -> configuration key in final_system_registry.json
KEYS = {"bm25": "BM25-{n}", "dense": "Dense-{n}", "hybrid": "RET05"}


def canonical_hash(value) -> str:
    """Same definition as ragqa.evaluation.canonical_hash (Track G)."""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def latest_run(runs: Path, retriever: str, n: int, split: str) -> Path:
    files = sorted(f for f in runs.glob(f"*_{retriever}_n{n}_{split}_*.jsonl")
                   if not f.name.endswith("_perq.jsonl"))
    if not files:
        raise SystemExit(f"no recorded {retriever} N={n} run for {split} in {runs}; run "
                         f"run_retrieval.py --retriever {retriever} --split {split} first")
    return files[-1]


def check_run(records: list[dict], qids: list[str], chunks: dict, name: str) -> dict:
    """Validate one run; return {qid: n_passages} for questions with fewer than DEPTH."""
    got = [r["qid"] for r in records]
    if got != qids:
        missing, extra = set(qids) - set(got), set(got) - set(qids)
        raise SystemExit(f"{name}: questions differ from the split "
                         f"(missing {len(missing)}, extra {len(extra)}, order differs: "
                         f"{not missing and not extra})")
    short = {}
    for r in records:
        ids, scores = r["passage_ids"], r["scores"]
        if r.get("k") != DEPTH or len(ids) > DEPTH or len(scores) != len(ids):
            raise SystemExit(f"{name}: {r['qid']} was not a top-{DEPTH} retrieval")
        if len(ids) < DEPTH:
            short[r["qid"]] = len(ids)
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{name}: {r['qid']} has duplicate passages")
        if not all(isinstance(s, (int, float)) and not isinstance(s, bool)
                   and math.isfinite(s) for s in scores):
            raise SystemExit(f"{name}: {r['qid']} has a non-finite score")
        unknown = [p for p in ids if p not in chunks]
        if unknown:
            raise SystemExit(f"{name}: {r['qid']} ranks unknown chunk {unknown[0]}")
    return short


def config_problems(ret: str, config: dict, n: int) -> list[str]:
    """Differences between a run's recorded config and the tuned settings (empty = OK)."""
    k1, b = BM25_TUNED[n]
    want = {"chunk_size": n, "depth": DEPTH}
    if ret == "bm25":
        want |= {"k1": k1, "b": b}
    elif ret == "dense":
        want |= {"revision": MINILM_REVISION}
    else:
        want |= {"rrf_k": RRF_K_TUNED, "candidate_depth": RRF_DEPTH}
    got = dict(config)
    if ret == "hybrid":
        inner = config.get("bm25", {}), config.get("dense", {})
        got |= {"bm25.k1": inner[0].get("k1"), "bm25.b": inner[0].get("b"),
                "dense.revision": inner[1].get("revision")}
        want |= {"bm25.k1": k1, "bm25.b": b, "dense.revision": MINILM_REVISION}
    return [f"{k}={got.get(k)!r} (expected {v!r})" for k, v in want.items()
            if got.get(k) != v]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent.parent).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True,
                    choices=["retrieval_tune", "answer_tune", "test", "own"])
    ap.add_argument("--chunk-size", type=int, default=50)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--runs", default="results/retrieval")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.split in HELD_OUT and not args.allow_test:
        ap.error(f"{args.split} is held out; pass --allow-test (only after the freeze)")

    n, split = args.chunk_size, args.split
    processed, runs = Path(args.processed), Path(args.runs)
    out = Path(args.out) if args.out else runs / "export" / split
    out.mkdir(parents=True, exist_ok=True)

    qfile = "questions_own.jsonl" if split == "own" else "questions_dev.jsonl"
    split_file = Path(args.splits) / f"{split}.txt"
    qids = read_ids(split_file)
    qs = {q.qid: q for q in read_jsonl(processed / qfile, Question)}
    questions = [qs[i] for i in qids]
    chunk_files = [processed / f"chunks_n{n}.jsonl"]
    if split == "own":
        chunk_files.append(processed / f"chunks_own_n{n}.jsonl")
    chunks = {}
    for f in chunk_files:
        chunks.update((c["chunk_id"], c) for c in read_jsonl(f))
    print(f"split={split} ({len(qids)} q)  N={n}  chunks={len(chunks)} "
          f"({'squad+own' if split == 'own' else 'squad'})")

    caches, metrics, sources, used, shorts = {}, {}, {}, set(), {}
    collections, sizes = set(), set()
    for ret, key_fmt in KEYS.items():
        key = key_fmt.format(n=n)
        run_file = latest_run(runs, ret, n, split)
        records = list(read_jsonl(run_file))
        short = check_run(records, qids, chunks, run_file.name)
        if short:
            shorts[key] = short
        meta_file = run_file.with_suffix(".meta.json")
        if not meta_file.exists():
            raise SystemExit(f"{run_file.name}: no {meta_file.name}, so its settings are unknown")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        config = meta.get("meta", {}).get("config", {})
        problems = config_problems(ret, config, n)
        if problems:
            raise SystemExit(f"{run_file.name}: not the tuned settings: " + "; ".join(problems))
        collections.add(config.get("collection"))
        sizes.add(config.get("chunk_size", n))
        caches[key] = {r["qid"]: [{"passage_id": pid, "text": chunks[pid]["text"],
                                   "score": float(s)}
                                  for pid, s in zip(r["passage_ids"], r["scores"])]
                       for r in records}
        used.update(pid for r in records for pid in r["passage_ids"])
        cov = {}
        for b in BUDGETS:
            res = [context_coverage(q, [p["passage_id"] for p in caches[key][q.qid]],
                                    chunks, b)
                   for q in questions]
            if any(r["span_check"] is False for r in res):
                raise SystemExit(f"{key}: chunk spans disagree with covers_qids at {b} w")
            cov[f"coverage@{b}w"] = round(sum(r["covered"] for r in res) / len(res), 4)
        metrics[key] = {"retriever": ret, "run_id": meta.get("meta", {}).get("run_id",
                                                                             run_file.stem),
                        **{k: round(v, 4) for k, v in meta.get("metrics", {}).items()},
                        **cov, "ms_per_question": meta.get("ms_per_question")}
        sources[key] = {"run_file": run_file.name, "run_sha256": file_sha256(run_file),
                        "meta_file": meta_file.name,
                        "machine": meta.get("meta", {}).get("machine"),
                        "created_utc": meta.get("meta", {}).get("created_utc"),
                        "git_at_run": meta.get("meta", {}).get("versions", {}).get("git"),
                        "config": config}
        print(f"  {key:9s} {run_file.name}  R@10={metrics[key].get('recall@10', float('nan')):.3f}"
              f"  coverage 100/200/300 w = "
              + " / ".join(f"{cov[f'coverage@{b}w']:.3f}" for b in BUDGETS))
    if len(collections - {None}) > 1 or len(sizes) > 1:
        raise SystemExit(f"runs disagree on collection {collections} or chunk size {sizes}")

    outputs = {}
    for key, cache in caches.items():
        path = out / f"{split}_{key}_passages.json"
        write_text(path, json.dumps(cache, ensure_ascii=False, indent=1) + "\n")
        outputs[path.name] = {"sha256": file_sha256(path), "canonical_sha256": canonical_hash(cache)}
    chunk_path = out / f"{split}_chunks_n{n}_retrieved.jsonl"
    write_text(chunk_path, "".join(json.dumps(chunks[c], ensure_ascii=False) + "\n"
                                   for c in sorted(used)))
    outputs[chunk_path.name] = {"sha256": file_sha256(chunk_path), "chunks": len(used)}
    metrics_path = out / f"{split}_retrieval_metrics.json"
    write_text(metrics_path, json.dumps({"split": split, "questions": len(qids),
                                         "chunk_size": n, "budgets_words": list(BUDGETS),
                                         "systems": metrics}, indent=2) + "\n")
    outputs[metrics_path.name] = {"sha256": file_sha256(metrics_path)}
    metadata = {
        "split": split, "questions": len(qids), "chunk_size": n, "top_k": DEPTH,
        "collection": next(iter(collections - {None}), None),
        "split_file": split_file.name,
        # same hash as Track G's registry and freeze builder (ragqa.final_datasets, D29)
        "split_ids_sha256": split_ids_hash(split_file),
        "chunk_files": {f.name: file_sha256(f) for f in chunk_files},
        "exported_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "git_at_export": git_commit(),
        "short_rankings": shorts,
        "sources": sources, "outputs": outputs,
    }
    write_text(out / f"{split}_retrieval_metadata.json", json.dumps(metadata, indent=2) + "\n")
    for key, short in shorts.items():
        print(f"NOTE {key}: {len(short)} question(s) with fewer than {DEPTH} passages "
              f"(as retrieved, not padded): " + ", ".join(f"{q}={k}" for q, k in short.items()))
    print(f"{len(used)} distinct chunks; wrote {len(outputs) + 1} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
