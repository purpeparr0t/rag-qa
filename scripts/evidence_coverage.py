"""Evidence coverage at the context budgets, for every retriever x chunk size.

For each of the 9 settings (bm25 / dense / hybrid x N = 50 / 100 / 150) and each budget
(100 / 200 / 300 words), the share of questions whose gold answer span is still inside the
context after interface.build_context. No generation, so it runs on retrieval_tune.

Rankings: the latest saved run results/retrieval/*_{retriever}_n{N}_{split}_*.jsonl (top 10,
tuned settings: D18, D20, D21). If no saved run exists for the split (e.g. answer_tune), the
retriever is built with retrievers.load.load_retriever and run live (dense needs the cached
embeddings in data/processed/).

    python scripts/evidence_coverage.py --machine win-i7-1355U
    python scripts/evidence_coverage.py --split answer_tune --machine win-i7-1355U

Held-out sets (test, own) need --allow-test and are read from the recorded
`run_retrieval.py --allow-test` runs only (never retrieved live), so coverage is computed on
exactly the rankings the generator receives. For own, questions come from
questions_own.jsonl and chunks from chunks_n{N}.jsonl + chunks_own_n{N}.jsonl (SQuAD + own).

    python scripts/evidence_coverage.py --split test --allow-test --chunk-sizes 50 --machine win-i7-1355U

Outputs in results/retrieval/: coverage_<split>_<machine>_<stamp>.csv (one row per setting
and budget) and ..._perq.jsonl (per-question flags, for later bootstraps).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragqa.config import CONTEXT_BUDGETS_SWEEP, SEED  # noqa: E402
from ragqa.evidence import context_coverage, paired_bootstrap  # noqa: E402
from ragqa.schema import Question, read_jsonl  # noqa: E402
from ragqa.squad_data import read_ids  # noqa: E402

RETRIEVERS = ("bm25", "dense", "hybrid")
SIZES = (50, 100, 150)
DEPTH = 10
REFERENCE = ("hybrid", 100)  # Batool's RET04
HELD_OUT = ("test", "own")


def guess_machine() -> str:
    if sys.platform == "darwin":
        return "mac-m2"
    if sys.platform.startswith("win"):
        return f"win-{platform.node().lower()}"
    return f"{sys.platform}-{platform.node().lower()}"


def saved_rankings(runs: Path, retriever: str, n: int, split: str) -> tuple[dict, str] | None:
    files = sorted(runs.glob(f"*_{retriever}_n{n}_{split}_*.jsonl"))
    files = [f for f in files if not f.name.endswith("_perq.jsonl")]
    if not files:
        return None
    f = files[-1]
    return {r["qid"]: r["passage_ids"] for r in read_jsonl(f)}, f.name


def live_rankings(retriever: str, n: int, questions, processed: Path) -> tuple[dict, str]:
    from ragqa.retrievers.load import load_retriever

    r = load_retriever(retriever, n, processed=processed)
    return ({q.qid: [p["passage_id"] for p in r.retrieve(q.question, DEPTH)]
             for q in questions}, "live")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="retrieval_tune")
    ap.add_argument("--budgets", type=int, nargs="+", default=list(CONTEXT_BUDGETS_SWEEP))
    ap.add_argument("--retrievers", nargs="+", default=list(RETRIEVERS))
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--live", action="store_true", help="always retrieve live, ignore saved runs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--machine", default=guess_machine())
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--runs", default="results/retrieval")
    ap.add_argument("--out", default="results/retrieval")
    ap.add_argument("--allow-test", action="store_true",
                    help="allow the held-out sets (test, own); saved runs only")
    args = ap.parse_args()
    held_out = args.split in HELD_OUT
    if held_out and not args.allow_test:
        ap.error(f"{args.split} is held out; pass --allow-test (only after the freeze)")
    if held_out and args.live:
        ap.error("held-out sets are never retrieved live; use the recorded --allow-test runs")

    processed, runs, out = Path(args.processed), Path(args.runs), Path(args.out)
    qfile = "questions_own.jsonl" if args.split == "own" else "questions_dev.jsonl"
    qs = {q.qid: q for q in read_jsonl(processed / qfile, Question)}
    questions = [qs[i] for i in read_ids(Path(args.splits) / f"{args.split}.txt")]
    print(f"split={args.split} ({len(questions)} q)  machine={args.machine}  "
          f"budgets={args.budgets}")

    rows, perq, flags, bad = [], [], {}, 0
    for n in args.chunk_sizes:
        chunks = {c["chunk_id"]: c for c in read_jsonl(processed / f"chunks_n{n}.jsonl")}
        if args.split == "own":
            chunks.update((c["chunk_id"], c)
                          for c in read_jsonl(processed / f"chunks_own_n{n}.jsonl"))
        for ret in args.retrievers:
            got = None if args.live else saved_rankings(runs, ret, n, args.split)
            if got is None and held_out:
                raise SystemExit(f"{ret} N={n}: no recorded {args.split} run in {runs}; "
                                 f"run run_retrieval.py --split {args.split} --allow-test first")
            t0 = time.perf_counter()
            ranks, source = got or live_rankings(ret, n, questions, processed)
            missing = [q.qid for q in questions if q.qid not in ranks]
            if missing:
                raise SystemExit(f"{ret} N={n}: {len(missing)} questions missing in {source}")
            for budget in args.budgets:
                res = [context_coverage(q, ranks[q.qid][:DEPTH], chunks, budget)
                       for q in questions]
                bad += sum(r["span_check"] is False for r in res)
                cov = [r["covered"] for r in res]
                flags[(ret, n, budget)] = cov
                m = len(res)
                rows.append({
                    "machine": args.machine, "split": args.split, "retriever": ret,
                    "chunk_size": n, "budget_words": budget,
                    "coverage": round(sum(cov) / m, 4),
                    "mean_passages": round(sum(r["n_passages"] for r in res) / m, 2),
                    "truncated_share": round(sum(r["truncated"] for r in res) / m, 4),
                    "dup_share": round(sum(r["dup_share"] for r in res) / m, 4),
                    "rankings": source,
                })
                perq += [{"qid": q.qid, "retriever": ret, "chunk_size": n,
                          "budget_words": budget, "covered": r["covered"]}
                         for q, r in zip(questions, res)]
            print(f"  {ret:6s} N={n:3d}  {source}  ({time.perf_counter() - t0:.1f} s)")

    if bad:
        print(f"WARNING: {bad} untruncated chunks disagree with covers_qids (check the data)")
    else:
        print("check: untruncated chunks agree with covers_qids")

    # Table: coverage per setting and budget, best per budget marked with *
    print(f"\nEvidence coverage, {args.split}, span-based (share of questions)")
    print(f"{'setting':14s}" + "".join(f"{b:>9d}w" for b in args.budgets) + "   dup@max")
    best = {b: max(r["coverage"] for r in rows if r["budget_words"] == b) for b in args.budgets}
    for n in args.chunk_sizes:
        for ret in args.retrievers:
            cells = [next(r for r in rows if (r["retriever"], r["chunk_size"],
                                              r["budget_words"]) == (ret, n, b))
                     for b in args.budgets]
            print(f"{ret + '-' + str(n):14s}" + "".join(
                f"{c['coverage']:9.3f}{'*' if c['coverage'] == best[c['budget_words']] else ' '}"
                for c in cells) + f"   {cells[-1]['dup_share']:.3f}")

    ref = REFERENCE
    if all((*ref, b) in flags for b in args.budgets):
        print(f"\nDifference vs {ref[0]}-{ref[1]} (RET04), points, 95% paired bootstrap "
              f"({args.n_boot} resamples, seed {SEED})")
        for b in args.budgets:
            others = sorted(((k, sum(v) / len(v)) for k, v in flags.items()
                             if k[2] == b and k[:2] != ref), key=lambda x: -x[1])[:3]
            for (ret, n, _), _cov in others:
                d, lo, hi = paired_bootstrap(flags[(ret, n, b)], flags[(*ref, b)],
                                             args.n_boot, SEED)
                print(f"  {b}w  {ret}-{n}: {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"coverage_{args.split}_{args.machine}_{stamp}"
    with open(f"{base}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(f"{base}_perq.jsonl", "w", encoding="utf-8") as f:
        for r in perq:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {base}.csv and {base.name}_perq.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
