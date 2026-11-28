"""Build documents, dev questions, fixed splits and chunk files from SQuAD v1.1.

Usage (from the repo root, inside .venv):
    python scripts/prepare_squad.py --raw data/raw --out data/processed --chunk-sizes 50 100 150

Expects data/raw/train-v1.1.json and data/raw/dev-v1.1.json.
Writes:
    data/processed/documents.jsonl
    data/processed/questions_dev.jsonl
    data/processed/chunks_n{N}.jsonl            one per chunk size
    data/processed/stats.json                   counts to quote in the report
    data/splits/{retrieval_tune,answer_tune,test}.txt   question IDs (commit these)

If split files already exist they are checked against a fresh draw and never overwritten,
so the test set cannot drift. Pass --force-splits only before any tuning has started.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragqa.config import SEED  # noqa: E402
from ragqa.schema import write_jsonl  # noqa: E402
from ragqa.squad_data import (  # noqa: E402
    ChunkConfig, build_documents_and_questions, chunk_corpus, load_squad,
    make_splits, read_ids, write_ids,
)

MAX_CHUNK_WORDS = 150  # proposal section 5.2: MiniLM truncates near 256 word-pieces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[50, 100, 150])
    ap.add_argument("--force-splits", action="store_true")
    args = ap.parse_args()

    too_big = [n for n in args.chunk_sizes if n > MAX_CHUNK_WORDS]
    if too_big:
        ap.error(f"chunk sizes above {MAX_CHUNK_WORDS} words are out of scope: {too_big}")

    raw, out, sp = Path(args.raw), Path(args.out), Path(args.splits)
    articles = {
        "train": load_squad(raw / "train-v1.1.json"),
        "dev": load_squad(raw / "dev-v1.1.json"),
    }
    docs, questions, stats = build_documents_and_questions(articles, question_sources=("dev",))
    write_jsonl(out / "documents.jsonl", docs)
    write_jsonl(out / "questions_dev.jsonl", questions)
    print(f"documents: {stats['documents']}  paragraphs: {stats['paragraphs']}  "
          f"dev questions: {stats['questions']['dev']}  "
          f"answer spans verified: {stats['answers_checked']}")

    # Splits: draw, then compare with saved files if present.
    splits = make_splits([q.qid for q in questions], SEED)
    names = ("retrieval_tune", "answer_tune", "test")
    existing = all((sp / f"{n}.txt").exists() for n in names)
    if existing and not args.force_splits:
        for n in names:
            if read_ids(sp / f"{n}.txt") != splits[n]:
                print(f"ERROR: saved {n}.txt differs from a fresh draw with SEED={SEED}. "
                      "Not overwriting. Investigate before continuing.", file=sys.stderr)
                return 1
        print("splits: saved files match a fresh draw")
    else:
        for n in names:
            write_ids(splits[n], sp / f"{n}.txt")
        print(f"splits written to {sp}/ (SEED={SEED})")
    stats["splits"] = {n: len(splits[n]) for n in names}
    stats["seed"] = SEED

    stats["chunking"] = []
    for n in args.chunk_sizes:
        chunks, cst = chunk_corpus(docs, questions, ChunkConfig(words=n))
        write_jsonl(out / f"chunks_n{n}.jsonl", chunks)
        stats["chunking"].append(cst)
        print(f"N={n:>3}: {cst['n_chunks']} chunks, mean {cst['mean_words']} words, "
              f"uncoverable questions {cst['questions_uncoverable']} ({cst['uncoverable_rate']:.2%})")

    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"stats: {out / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
