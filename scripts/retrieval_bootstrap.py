"""Paired bootstrap for the retriever comparisons (decision log D21, proposal section 7).

Reads the saved RetrievalRecord runs (top 10, tuned settings) for bm25 / dense / hybrid at each
chunk size and compares retrievers question by question on R@1, R@3, R@5, R@10 and MRR@10,
using each record's hit_rank (span-based). For R@k it also gives an exact McNemar p-value.
No retrieval and no data files are needed, so it gives the same numbers on any machine.

    python scripts/retrieval_bootstrap.py
    python scripts/retrieval_bootstrap.py --n-boot 10000 --split retrieval_tune

Output: results/retrieval/bootstrap_<split>_<stamp>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragqa.config import SEED  # noqa: E402
from ragqa.evidence import paired_bootstrap  # noqa: E402
from ragqa.schema import read_jsonl  # noqa: E402

PAIRS = (("hybrid", "bm25"), ("bm25", "dense"), ("hybrid", "dense"))
METRICS = ("R@1", "R@3", "R@5", "R@10", "MRR@10")


def per_question(hit_rank: int | None) -> dict[str, float]:
    r = hit_rank if hit_rank is not None and hit_rank <= 10 else None
    m = {f"R@{k}": float(r is not None and r <= k) for k in (1, 3, 5, 10)}
    m["MRR@10"] = 1.0 / r if r else 0.0
    return m


def mcnemar_exact(a: list[float], b: list[float]) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    n10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
    n01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_run(runs: Path, retriever: str, n: int, split: str) -> dict[str, dict]:
    files = sorted(f for f in runs.glob(f"*_{retriever}_n{n}_{split}_*.jsonl")
                   if not f.name.endswith("_perq.jsonl"))
    if not files:
        raise SystemExit(f"no saved run for {retriever} N={n} on {split} in {runs}")
    return {r["qid"]: per_question(r["hit_rank"]) for r in read_jsonl(files[-1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="retrieval_tune")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[50, 100, 150])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--runs", default="results/retrieval")
    ap.add_argument("--out", default="results/retrieval")
    args = ap.parse_args()
    runs = Path(args.runs)

    rows = []
    print(f"split={args.split}  paired bootstrap {args.n_boot} resamples, seed {SEED}; "
          "differences in points (MRR x 100)")
    for n in args.chunk_sizes:
        data = {r: load_run(runs, r, n, args.split) for r in ("bm25", "dense", "hybrid")}
        qids = sorted(data["bm25"])
        if any(sorted(d) != qids for d in data.values()):
            raise SystemExit(f"N={n}: runs do not cover the same questions")
        means = {r: {m: sum(data[r][q][m] for q in qids) / len(qids) for m in METRICS}
                 for r in data}
        print(f"\nN={n} ({len(qids)} q)   " + "   ".join(
            f"{r}: MRR {means[r]['MRR@10']:.3f} R@10 {means[r]['R@10']:.3f}" for r in data))
        for a, b in PAIRS:
            cells = []
            for m in METRICS:
                xa = [data[a][q][m] for q in qids]
                xb = [data[b][q][m] for q in qids]
                d, lo, hi = paired_bootstrap(xa, xb, args.n_boot, SEED)
                p = mcnemar_exact(xa, xb) if m != "MRR@10" else None
                sig = lo > 0 or hi < 0
                rows.append({"split": args.split, "chunk_size": n, "a": a, "b": b, "metric": m,
                             "mean_a": round(means[a][m], 4), "mean_b": round(means[b][m], 4),
                             "diff": round(d, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                             "ci_excludes_0": sig,
                             "mcnemar_p": None if p is None else round(p, 5)})
                cells.append(f"{m} {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                             f"{'*' if sig else ' '}")
            print(f"  {a:6s} - {b:6s}: " + "  ".join(cells))
    print("\n* = 95% interval excludes 0")

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) / f"bootstrap_{args.split}_{stamp}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
