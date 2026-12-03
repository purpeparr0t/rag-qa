"""Build own-corpus documents, questions and chunk files (proposal section 4; see ragqa/own_data.py).

Usage (from the repo root, inside .venv, after prepare_squad.py):
    python scripts/prepare_own.py                  # check and build
    python scripts/prepare_own.py --check          # check only, write nothing

Reads data/own/{docs/*.txt, sources.csv, questions.csv} and data/processed/documents.jsonl
(for the SQuAD titles). Writes:
    data/processed/documents_own.jsonl, questions_own.jsonl, chunks_own_n{N}.jsonl
    data/processed/stats_own.json       counts to quote in the report (committed)
    data/splits/own.txt                 all own question IDs (committed; held-out set)

Every problem in the input is listed at once, with the CSV line, so it can be fixed in one pass.
The own questions are a held-out set like test: retrieval and answer runs on them need
--allow-test and must be on the pre-registered list.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragqa.config import CHUNK_OVERLAP, CHUNK_SIZES_WORDS  # noqa: E402
from ragqa.own_data import OwnDataError, load_documents, load_questions  # noqa: E402
from ragqa.schema import read_jsonl, write_jsonl  # noqa: E402
from ragqa.squad_data import ChunkConfig, chunk_corpus, write_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="data/own")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=list(CHUNK_SIZES_WORDS))
    ap.add_argument("--check", action="store_true", help="validate only, write nothing")
    args = ap.parse_args()
    own, out, sp = Path(args.own), Path(args.out), Path(args.splits)

    squad_docs = out / "documents.jsonl"
    if not squad_docs.exists():
        print(f"ERROR: {squad_docs} not found; run scripts/prepare_squad.py first "
              "(needed to check that own topics are not SQuAD articles)", file=sys.stderr)
        return 1
    squad_titles = {d["doc_id"] for d in read_jsonl(squad_docs)}

    try:
        docs = load_documents(own, squad_titles)
        questions, qstats = load_questions(own, docs)
    except OwnDataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"documents: {len(docs)} ({sum(len(d['text'].split()) for d in docs)} words)  "
          f"questions: {qstats['questions']}  accepted answers verified: {qstats['answers']}")
    for d in docs:
        print(f"  {d['doc_id']:<30} {len(d['text'].split()):>6} words  "
              f"{qstats['per_document'][d['doc_id']]:>3} questions")
    print(f"  written by: {qstats['written_by']}")

    stats = {"documents": len(docs), "words": {d["doc_id"]: len(d["text"].split()) for d in docs},
             "sources": [{k: d[k] for k in ("doc_id", "title", "url", "retrieved", "licence")}
                         for d in docs],
             **qstats, "searched_with": "SQuAD v1.1 train+dev (490 articles)", "chunking": []}
    chunk_sets = {}
    for n in args.chunk_sizes:
        chunks, cst = chunk_corpus(docs, questions, ChunkConfig(words=n, overlap=CHUNK_OVERLAP))
        chunk_sets[n] = chunks
        stats["chunking"].append(cst)
        print(f"N={n:>3}: {cst['n_chunks']} own chunks, uncoverable questions "
              f"{cst['questions_uncoverable']} ({cst['uncoverable_rate']:.2%})")

    if args.check:
        print("check only: nothing written")
        return 0
    write_jsonl(out / "documents_own.jsonl", docs)
    write_jsonl(out / "questions_own.jsonl", questions)
    for n, chunks in chunk_sets.items():
        write_jsonl(out / f"chunks_own_n{n}.jsonl", chunks)
    write_ids([q.qid for q in questions], sp / "own.txt")
    (out / "stats_own.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    print(f"wrote {out}/*_own*.jsonl, {out / 'stats_own.json'}, {sp / 'own.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
