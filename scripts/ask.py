"""Ask the RAG pipeline a question through the LangChain chain (demo / sanity check, not evaluation).

    python scripts/ask.py "What is the capital of Bahrain?"
    python scripts/ask.py --retriever bm25 --chunk-size 150 "Who designed the Eiffel Tower?"
    python scripts/ask.py --closed-book "When was SQuAD released?"
    python scripts/ask.py --with-own "..."     # also search the own-corpus documents
    python scripts/ask.py                      # interactive: one question per line, empty to quit

Shows the top-k chunks with scores (marking those that fit the context budget) and the answer.
Retrievers use their tuned settings (D18 BM25, D21 RRF k = 1); dense/hybrid reuse the cached
chunk vectors in data/processed. Generator: --generator stub (first words of the top chunk,
until Track G's Flan-T5 is in the repo) or flan-t5 (ragqa/generators/flan_t5.py, Track G).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragqa import config  # noqa: E402
from ragqa.retrievers.load import KINDS, load_retriever  # noqa: E402


def make_generator(name: str):
    if name == "stub":
        from ragqa.generators import StubGenerator

        return StubGenerator()
    try:
        from ragqa.generators.interactive import InteractiveFlanT5Generator
    except ImportError as e:
        raise SystemExit(f"--generator flan-t5 needs ragqa/generators/flan_t5.py (Track G): {e}")
    return InteractiveFlanT5Generator()


def show(out: dict, elapsed: float, width: int = 110) -> None:
    in_ctx = {p["passage_id"] for p in out["context"]}
    if out["closed_book"]:
        print("  (closed-book: no retrieval)")
    for r, p in enumerate(out["retrieved"], start=1):
        mark = "*" if p["passage_id"] in in_ctx else " "
        text = " ".join(p["text"].split())
        text = text if len(text) <= width else text[: width - 3] + "..."
        print(f"  {mark}{r:>2}  {p['score']:8.4f}  {p['passage_id']}\n        {text}")
    if out["retrieved"]:
        print(f"  * = in the context ({len(out['context'])} chunks"
              f"{', last one cut' if out['truncated'] else ''})")
    print(f"\n  answer: {out['answer']!r}   ({elapsed:.2f} s)\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--retriever", choices=KINDS, default="hybrid")
    # defaults = final system S05 (D28): N 50, top 10, 200-word budget
    ap.add_argument("--chunk-size", type=int, default=50, choices=config.CHUNK_SIZES_WORDS)
    ap.add_argument("--k", type=int, default=10, help="chunks retrieved and shown")
    ap.add_argument("--budget", type=int, default=200, help="context budget in words")
    ap.add_argument("--generator", choices=["stub", "flan-t5"], default="stub")
    ap.add_argument("--closed-book", action="store_true")
    ap.add_argument("--with-own", action="store_true",
                    help="search SQuAD plus the own-corpus documents (after prepare_own.py)")
    ap.add_argument("--processed", default=str(config.DATA_PROCESSED))
    args = ap.parse_args()

    from ragqa.lc_pipeline import build_rag_chain, langchain_retriever

    t0 = time.perf_counter()
    collection = "squad+own" if args.with_own else "squad"
    retriever = load_retriever(args.retriever, args.chunk_size, args.processed,
                               collection=collection)
    chain = build_rag_chain(langchain_retriever(retriever, k=args.k),
                            make_generator(args.generator), budget_words=args.budget)
    print(f"{retriever.name} over {collection}, N={args.chunk_size}, k={args.k}, budget={args.budget} words, "
          f"generator={args.generator}  (ready in {time.perf_counter() - t0:.1f} s)\n")

    def ask(q: str) -> None:
        t = time.perf_counter()
        out = chain.invoke({"question": q, "closed_book": args.closed_book})
        print(f"Q: {q}")
        show(out, time.perf_counter() - t)

    if args.question:
        ask(" ".join(args.question))
        return 0
    while True:
        try:
            q = input("question> ").strip()
        except EOFError:
            break
        if not q:
            break
        ask(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
