"""Live demo: a small Gradio app over the real pipeline (proposal section 11).

    python scripts/demo.py                       # opens http://127.0.0.1:7860 in the browser
    python scripts/demo.py --generator flan-t5   # once Track G's flan_t5.py is in the repo

Shows the question, the top-k chunks with scores (marking those that fit the context budget),
the answer, and closed-book vs RAG side by side. Every answer goes through the same LangChain
chain as scripts/ask.py (ragqa/lc_pipeline.py), with the tuned retrievers (D18, D21). Runs
locally only (no public share link). Example questions come from retrieval_tune, never from
the held-out test or own sets.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragqa import config  # noqa: E402
from ragqa.retrievers.load import KINDS  # noqa: E402

MODES = ("RAG", "Closed-book", "Both")
TABLE_HEADERS = ["rank", "in context", "score", "chunk", "text"]


class Pipelines:
    """Builds and caches one LangChain chain per (retriever, N, collection, budget)."""

    def __init__(self, generator, processed=config.DATA_PROCESSED, retriever_factory=None,
                 encoder_factory=None):
        from ragqa.lc_pipeline import build_rag_chain, langchain_retriever
        from ragqa.retrievers.load import load_retriever

        self.generator = generator
        self.processed = processed
        self._build_chain, self._lc = build_rag_chain, langchain_retriever
        self._load = retriever_factory or load_retriever
        self._encoder_factory = encoder_factory
        self._encoder = None
        self._retrievers: dict = {}

    def encoder(self):
        if self._encoder is None:
            if self._encoder_factory is not None:
                self._encoder = self._encoder_factory()
            else:
                from ragqa.retrievers.dense import SentenceTransformerEncoder

                self._encoder = SentenceTransformerEncoder(config.EMBED_MODEL)
        return self._encoder

    def retriever(self, kind: str, n: int, collection: str):
        key = (kind, n, collection)
        if key not in self._retrievers:
            enc = self.encoder() if kind in ("dense", "hybrid") else None
            self._retrievers[key] = self._load(kind, n, self.processed, encoder=enc,
                                               collection=collection)
        return self._retrievers[key]

    def chain(self, kind: str, n: int, collection: str, k: int, budget: int):
        r = self.retriever(kind, n, collection)
        return self._build_chain(self._lc(r, k=k), self.generator, budget_words=budget), r


def own_available(processed=config.DATA_PROCESSED) -> bool:
    return all((Path(processed) / f"chunks_own_n{n}.jsonl").exists()
               for n in config.CHUNK_SIZES_WORDS)


def rows(out: dict, width: int = 300) -> list[list]:
    retained = {
        p["passage_id"]: p["text"]
        for p in out["context"]
    }
    table = []

    for r, p in enumerate(out["retrieved"], start=1):
        pid = p["passage_id"]
        original = " ".join(p["text"].split())

        if pid not in retained:
            status = ""
            text = original
        else:
            used = " ".join(retained[pid].split())
            status = "yes"
            text = used

            if used != original:
                text = "[Partial context] " + used

        table.append([
            r,
            status,
            round(p["score"], 4),
            pid,
            text if len(text) <= width
            else text[:width - 3] + "..."
        ])

    return table


def answer_question(pipes: Pipelines, question: str, kind: str, n: int, k: int, budget: int,
                    mode: str, with_own: bool) -> tuple[str, list[list]]:
    """Run one demo query. Returns (markdown answer panel, chunk table rows)."""
    question = (question or "").strip()
    if not question:
        return "Type a question.", []
    collection = "squad+own" if with_own else "squad"
    chain, retriever = pipes.chain(kind, int(n), collection, int(k), int(budget))
    lines, table = [], []
    if mode in ("RAG", "Both"):
        t = time.perf_counter()
        out = chain.invoke({"question": question})
        dt = time.perf_counter() - t
        table = rows(out)
        lines.append(f"### RAG answer: **{out['answer']}**")

        actual_words = sum(
            len(p["text"].split())
            for p in out["context"]
        )

        info = out.get("generation_info")

        lines.append(
            f"{len(out['context'])} of "
            f"{len(out['retrieved'])} chunks retained; "
            f"{actual_words}/{budget} context words; "
            f"{dt:.2f} s"
        )

        if info is not None:
            lines.append(
                f"Model input: {info['input_tokens']}/512 tokens"
            )

            lines.append(
                f"Prompt: {info['prompt_id']}"
            )

            reasons = []

            if info["word_truncated"]:
                reasons.append("word budget")

            if info["token_truncated"]:
                reasons.append("token limit")

            lines.append(
                "Context truncation: "
                + (", ".join(reasons) if reasons else "none")
            )

        elif out["truncated"]:
            lines.append("Context truncation: word budget")

        if out["context"]:
            from html import escape

            retained_text = "\\n\\n".join(
                p["text"] for p in out["context"]
            )

            lines.append(
                "#### Actual retained context"
            )

            lines.append(
                "<pre>"
                + escape(retained_text)
                + "</pre>"
            )

    if mode in ("Closed-book", "Both"):
        t = time.perf_counter()
        cb = chain.invoke({"question": question, "closed_book": True})
        lines.append(f"### Closed-book answer: **{cb['answer']}**")
        lines.append(f"no retrieval · {time.perf_counter() - t:.2f} s")
    lines.append(f"\n<sub>{retriever.name} · collection {collection} · N = {n} words · "
                 f"generator {pipes.generator.name}</sub>")
    return "\n\n".join(lines), table


def example_questions(processed=config.DATA_PROCESSED, splits=config.DATA_SPLITS,
                      n: int = 5) -> list[str]:
    """First few retrieval_tune questions (never test or own)."""
    try:
        from ragqa.schema import Question, read_jsonl
        from ragqa.squad_data import read_ids

        ids = read_ids(Path(splits) / "retrieval_tune.txt")[:n]
        qs = {q.qid: q.question for q in read_jsonl(Path(processed) / "questions_dev.jsonl",
                                                     Question)}
        return [qs[i] for i in ids if i in qs]
    except FileNotFoundError:
        return []


def build_app(pipes: Pipelines, examples: list[str], has_own: bool):
    import gradio as gr

    with gr.Blocks(title="RAG QA demo") as app:
        gr.Markdown("## Retrieval-augmented question answering\n"
                    "SQuAD v1.1 (490 Wikipedia articles)"
                    + (" + own corpus" if has_own else "")
                    + " · BM25, dense (MiniLM + FAISS) and hybrid (RRF) retrieval · "
                    "LangChain chain")
        with gr.Row():
            with gr.Column(scale=3):
                question = gr.Textbox(label="Question", lines=2, autofocus=True)
                with gr.Row():
                    ask = gr.Button("Ask", variant="primary")
                    mode = gr.Radio(list(MODES), value="Both", label="Mode")
            with gr.Column(scale=2):
                kind = gr.Radio(list(KINDS), value="hybrid", label="Retriever")
                n = gr.Radio([str(x) for x in config.CHUNK_SIZES_WORDS], value="100",
                             label="Chunk size N (words)")
                with gr.Row():
                    k = gr.Slider(1, 10, value=5, step=1, label="Chunks shown (k)")
                    budget = gr.Slider(100, 300, value=config.CONTEXT_BUDGET_WORDS, step=100,
                                       label="Context budget (words)")
                with_own = gr.Checkbox(value=False, label="Also search the own corpus",
                                       interactive=has_own,
                                       info=None if has_own else "run prepare_own.py first")
        answer = gr.Markdown()
        table = gr.Dataframe(headers=TABLE_HEADERS, datatype=["number", "str", "number", "str",
                                                               "str"],
                             label="Retrieved chunks (retained text for included chunks)", wrap=True, interactive=False)
        if examples:
            gr.Examples(examples=[[q] for q in examples], inputs=[question],
                        label="Examples (from the retrieval-tuning set)")
        inputs = [question, kind, n, k, budget, mode, with_own]

        def run(q, kind_, n_, k_, budget_, mode_, own_):
            return answer_question(pipes, q, kind_, int(n_), int(k_), int(budget_), mode_, own_)

        ask.click(run, inputs, [answer, table])
        question.submit(run, inputs, [answer, table])
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generator", choices=["stub", "flan-t5"], default="stub")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--processed", default=str(config.DATA_PROCESSED))
    args = ap.parse_args()

    from ask import make_generator

    pipes = Pipelines(make_generator(args.generator), processed=args.processed)
    t = time.perf_counter()
    pipes.retriever("hybrid", 100, "squad")  # warm up the default so the first click is fast
    print(f"default pipeline ready in {time.perf_counter() - t:.1f} s; other settings load on "
          "first use (dense/hybrid reuse the cached vectors)")
    app = build_app(pipes, example_questions(args.processed), own_available(args.processed))
    app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
               share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
