"""Build data/demo_questions.json: a few sample questions per article for the demo's topic tags.

    python scripts/build_demo_questions.py --raw data/raw

For each SQuAD article, keeps up to 6 short questions with short answers, taken from the train
file and from dev questions outside the held-out test split. Own-document tags use the own
questions (data/own/questions.csv); evaluation is finished, so showing them in the demo does not
affect any result. Output keys are display titles (underscores as spaces, URL escapes decoded).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PER_ARTICLE = 6
MAX_Q_CHARS = 80
MAX_ANSWER_WORDS = 4


def pretty(doc_id: str) -> str:
    return unquote(doc_id).replace("_", " ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "demo_questions.json"))
    args = ap.parse_args()

    held_out = set((ROOT / "data" / "splits" / "test.txt").read_text().split())
    rng = random.Random(20261124)
    out: dict[str, list[str]] = {}
    for name in ("train-v1.1.json", "dev-v1.1.json"):
        data = json.loads((Path(args.raw) / name).read_text(encoding="utf-8"))["data"]
        for art in data:
            pool, fallback = [], []
            for para in art["paragraphs"]:
                for qa in para["qas"]:
                    q = " ".join(qa["question"].split())
                    short = all(len(a["text"].split()) <= MAX_ANSWER_WORDS for a in qa["answers"])
                    if qa["id"] in held_out:
                        continue
                    fallback.append(q)
                    if short and len(q) <= MAX_Q_CHARS and q.endswith("?"):
                        pool.append(q)
            if not pool:  # a few articles have only long questions or answers
                pool = sorted(fallback, key=len)[:PER_ARTICLE]
            rng.shuffle(pool)
            out[pretty(art["title"])] = sorted(set(pool[:PER_ARTICLE]), key=pool.index)
    own_csv = ROOT / "data" / "own" / "questions.csv"
    titles = {r["doc_id"]: r["title"] for r in csv.DictReader(
        open(ROOT / "data" / "own" / "sources.csv", encoding="utf-8"))}
    with open(own_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(titles.get(r["doc_id"], pretty(r["doc_id"])), []).append(r["question"])
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    empty = [t for t, qs in out.items() if not qs]
    print(f"{len(out)} articles, {sum(map(len, out.values()))} questions -> {args.out}"
          + (f"; no question for {empty}" if empty else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
