"""Run and evaluate retrieval (no generation). Proposal section 6, retrieval-only experiments.

Single run (writes RetrievalRecords + RunMeta, prints metrics):
    python scripts/run_retrieval.py --retriever bm25 --chunk-size 100

Sweep BM25 k1 x b for each chunk size on the retrieval-tune set (metrics only, CSV):
    python scripts/run_retrieval.py --retriever bm25 --sweep --chunk-size 50 100 150

Inputs: data/processed/{questions_dev,chunks_n{N}}.jsonl (from prepare_squad.py) and
data/splits/<split>.txt. The test split is refused unless --allow-test is given: only the
pre-registered list in the decision log may be run on it, once.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ragqa.config import SEED  # noqa: E402
from ragqa.retrieval_metrics import (  # noqa: E402
    RECALL_KS, aggregate, first_hit_rank, lenient_hit_rank, per_question, relevant_map,
)
from ragqa.retrievers.bm25 import DEFAULT_B, DEFAULT_K1, BM25Retriever  # noqa: E402
from ragqa.schema import Question, RetrievalRecord, RunMeta, read_jsonl, write_jsonl  # noqa: E402
from ragqa.squad_data import read_ids  # noqa: E402

K1_GRID = (0.6, 0.9, 1.2, 1.5, 2.0)
B_GRID = (0.2, 0.4, 0.6, 0.75, 0.9)
DEPTH = 10  # retrieved per question; Recall@10, MRR@10 and nDCG@10 need 10


def guess_machine() -> str:
    if sys.platform == "darwin":
        return "mac-m2"
    if sys.platform.startswith("win"):
        return f"win-{platform.node().lower()}"
    return f"{sys.platform}-{platform.node().lower()}"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load(processed: Path, splits: Path, split: str, n: int):
    qs = {q.qid: q for q in read_jsonl(processed / "questions_dev.jsonl", Question)}
    ids = read_ids(splits / f"{split}.txt")
    questions = [qs[i] for i in ids]
    chunks = list(read_jsonl(processed / f"chunks_n{n}.jsonl"))
    return questions, chunks


def evaluate(retriever, questions, rel):
    rows, t0 = [], time.perf_counter()
    for q in questions:
        pids = [p["passage_id"] for p in retriever.retrieve(q.question, DEPTH)]
        rows.append(per_question(pids, rel.get(q.qid, set())))
    ms = 1000 * (time.perf_counter() - t0) / max(1, len(questions))
    return aggregate(rows), ms


def fmt(m: dict) -> str:
    keys = [f"recall@{k}" for k in RECALL_KS] + ["mrr", "ndcg@10"]
    return "  ".join(f"{k}={m[k]:.3f}" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", choices=["bm25"], default="bm25")
    ap.add_argument("--chunk-size", type=int, nargs="+", default=[100])
    ap.add_argument("--split", default="retrieval_tune",
                    choices=["retrieval_tune", "answer_tune", "test"])
    ap.add_argument("--k1", type=float, default=DEFAULT_K1)
    ap.add_argument("--b", type=float, default=DEFAULT_B)
    ap.add_argument("--sweep", action="store_true", help="grid over k1 x b, metrics only")
    ap.add_argument("--select", default="mrr", help="metric used to pick the best sweep cell")
    ap.add_argument("--k1-grid", type=float, nargs="+", default=list(K1_GRID))
    ap.add_argument("--b-grid", type=float, nargs="+", default=list(B_GRID))
    ap.add_argument("--machine", default=guess_machine())
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/retrieval")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        ap.error("the test split is locked; run only the pre-registered list, with --allow-test")
    if args.sweep and args.split != "retrieval_tune":
        ap.error("sweeps run on the retrieval_tune split only")

    processed, splits, out = Path(args.processed), Path(args.splits), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "git": git_commit()}
    print(f"machine={args.machine}  split={args.split}  git={versions['git']}")

    sweep_rows = []
    for n in args.chunk_size:
        questions, chunks = load(processed, splits, args.split, n)
        rel = relevant_map(chunks)
        t0 = time.perf_counter()
        bm25 = BM25Retriever(chunks, k1=args.k1, b=args.b)
        print(f"\nN={n}: {len(chunks)} chunks, {len(questions)} questions, "
              f"index built in {time.perf_counter() - t0:.1f}s")

        if args.sweep:
            best = None
            for k1, b in itertools.product(args.k1_grid, args.b_grid):
                bm25.set_params(k1, b)
                m, ms = evaluate(bm25, questions, rel)
                sweep_rows.append({"machine": args.machine, "chunk_size": n, "k1": k1, "b": b,
                                   **{k: round(v, 4) for k, v in m.items()}, "ms_per_q": round(ms, 1)})
                if best is None or m[args.select] > best[2][args.select]:
                    best = (k1, b, m)
            k1, b, m = best
            edge = [name for name, v, grid in (("k1", k1, args.k1_grid), ("b", b, args.b_grid))
                    if v in (min(grid), max(grid))]
            print(f"  best by {args.select}: k1={k1} b={b}  {fmt(m)}")
            if edge:
                print(f"  note: best {', '.join(edge)} on the grid edge; consider extending the grid")
            bm25.set_params(DEFAULT_K1, DEFAULT_B)
            m0, _ = evaluate(bm25, questions, rel)
            print(f"  defaults k1={DEFAULT_K1} b={DEFAULT_B}:  {fmt(m0)}")
            continue

        # Single recorded run.
        run_id = f"{stamp}_{args.retriever}_n{n}_{args.split}_{args.machine}"
        records, rows, t0 = [], [], time.perf_counter()
        for q in questions:
            ps = bm25.retrieve(q.question, DEPTH)
            pids = [p["passage_id"] for p in ps]
            relevant = rel.get(q.qid, set())
            records.append(RetrievalRecord(
                run_id=run_id, qid=q.qid, retriever=args.retriever, chunk_size=n, k=DEPTH,
                passage_ids=pids, scores=[round(p["score"], 4) for p in ps],
                hit_rank=first_hit_rank(pids, relevant),
                lenient_hit_rank=lenient_hit_rank([p["text"] for p in ps], q.answers),
            ))
            rows.append(per_question(pids, relevant))
        ms = 1000 * (time.perf_counter() - t0) / max(1, len(questions))
        m = aggregate(rows)
        lenient = {f"lenient_recall@{k}": float(np.mean(
            [r.lenient_hit_rank is not None and r.lenient_hit_rank <= k for r in records]))
            for k in RECALL_KS}
        write_jsonl(out / f"{run_id}.jsonl", records)
        meta = RunMeta(
            run_id=run_id, created_utc=stamp, machine=args.machine, backend="numpy-cpu",
            question_set=args.split,
            config={"retriever": args.retriever, "chunk_size": n, "k1": bm25.k1, "b": bm25.b,
                    "depth": DEPTH, "tokenizer": "lower+\\w+ minus stop words, no stemming"},
            versions=versions, seed=SEED,
        )
        summary = {"meta": meta.__dict__, "metrics": {**m, **lenient}, "ms_per_question": ms}
        (out / f"{run_id}.meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  {fmt(m)}")
        print("  lenient " + "  ".join(f"{k.split('_', 1)[1]}={v:.3f}" for k, v in lenient.items()))
        print(f"  {ms:.1f} ms/question -> {out / run_id}.jsonl")

    if sweep_rows:
        path = out / f"bm25_sweep_{args.split}_{args.machine}_{stamp}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
            w.writeheader()
            w.writerows(sweep_rows)
        print(f"\nsweep table: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
