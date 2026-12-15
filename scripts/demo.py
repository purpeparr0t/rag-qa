"""Live demo: a small Gradio app over the real pipeline (proposal section 11).

    python scripts/demo.py                       # opens http://127.0.0.1:7860 in the browser
    python scripts/demo.py --generator flan-t5   # once Track G's flan_t5.py is in the repo

Shows the question, the top-k chunks with scores (marking those that fit the context budget),
the answer, and closed-book vs RAG side by side. Every answer goes through the same LangChain
chain as scripts/ask.py (ragqa/lc_pipeline.py), with the tuned retrievers (D18, D21). Runs
locally only (no public share link).

Defaults match the frozen final system S05 (D28): hybrid RRF (k_RRF 1), N = 50 words, top 10
chunks, 200-word context budget, prompt RAG_P6, greedy. Switching the prompt to RAG_P1 gives
S04, so the abstention prompt can be shown on the same retrieved chunks.

The curated examples come from the answer-tuning set (never the held-out test or own sets);
docs/DEMO_SCRIPT.md lists what each one shows.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragqa import config  # noqa: E402
from ragqa.retrievers.load import KINDS  # noqa: E402

MODES = ("RAG", "Closed-book", "Both")  # answer_question() modes (CLI-style output)
PROMPTS = {"P6 \u00b7 final (S05)": "RAG_P6", "P1 \u00b7 baseline (S04)": "RAG_P1"}
DEFAULT_N, DEFAULT_K, DEFAULT_BUDGET = 50, 10, 200

# Answer-tuning questions chosen from the C08/C02 tuning predictions (results/generation/
# g6_full_grid), with a short label for the example buttons. See docs/DEMO_SCRIPT.md for the
# expected behaviour of each. The last one is not in the collection at all.
DEMO_EXAMPLES = [
    ("Retrieval helps",
     "What coach left the Broncos after the season prior to Super Bowl 50?"),
    ("Abstain or guess",
     "Where did the Broncos practice for the Super Bowl?"),
    ("Ignores the evidence",
     "How many Doctor Who episodes have been shown, in total?"),
    ("Wrong pick, right passage",
     "What enemy of Doctor Who is also a Time Lord?"),
    ("Model already knows",
     "In what country can most of the Amazon rainforest be found?"),
    ("Our documents help",
     "What is the capital of Bahrain?"),
]
DEMO_QUESTIONS = [q for _, q in DEMO_EXAMPLES[:5]]  # the five from the answer-tuning set

UI_MODES = ("Compare all three", "RAG only", "Closed-book only")
MODE_LABELS = {"Compare all three": "All three", "RAG only": "RAG only",
               "Closed-book only": "Closed-book only"}
ABSTAIN = {"unknown", "unanswerable", "no answer", "not provided", "not given"}

CSS = """
/* One type scale: 26 title, 22 answers, 17 question, 15 body, 13 small */
.gradio-container {font-size: 15px; max-width: 1280px !important; margin: 0 auto;}
#title h1 {font-size: 26px; margin: 0 0 2px;}
#title p {font-size: 13px; opacity: .7; margin: 0;}
#q input, #q textarea {font-size: 17px; padding: 12px 14px;}
#ask {font-size: 17px; min-height: 52px;}
#examples {gap: 8px;}
#examples button {font-size: 13px; white-space: nowrap; overflow: hidden;
                  text-overflow: ellipsis; min-height: 34px;}
#cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px;
        margin: 4px 0 0;}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px 16px;
       background: var(--block-background-fill);}
.card.final {border: 2px solid #ea580c;}
.card .t {font-size: 15px; font-weight: 600;}
.card .s {font-size: 13px; opacity: .65; margin-bottom: 10px;}
.card .a {font-size: 22px; font-weight: 700; line-height: 1.3; word-break: break-word;}
.card .a.abst {font-style: italic; opacity: .7;}
.card .m {font-size: 13px; opacity: .65; margin-top: 10px;}
.tag {display: inline-block; font-size: 11px; font-weight: 600; padding: 1px 8px;
      border-radius: 10px; background: #ea580c; color: #fff; margin-left: 6px;
      vertical-align: middle;}
#chunks, #chunks * {font-family: var(--font) !important;}
#chunks td, #chunks th, #chunks td *, #chunks th * {font-size: 13px !important;}
#cards-wrap {padding: 0 !important; border: none !important; background: none !important;}
#topics .hint {font-size: 13px; opacity: .75; margin: 2px 0 6px;}
#topics .overview {font-size: 13px; font-weight: 600; margin: 0 0 8px;}
#topics .scroll {max-height: 380px; overflow-y: auto; padding: 4px 8px 8px;
                 border: 1px solid var(--border-color-primary); border-radius: 8px;}
#topics .grp {margin-top: 10px;}
#topics .gname {font-size: 14px; font-weight: 600; margin-bottom: 4px;}
#topics .gnote {font-size: 12px; font-weight: 400; opacity: .6; margin-left: 4px;}
#topics .chip {display: inline-block; font-size: 12px; padding: 2px 9px; margin: 2px 3px 2px 0;
               border-radius: 12px; background: var(--background-fill-secondary);
               border: 1px solid var(--border-color-primary); cursor: pointer;}
#topics .chip:hover {border-color: #ea580c; color: #ea580c;}
.hidden-ctl {display: none !important;}
#examples button.ex-active {background: #fff1e6 !important; border: 1px solid #ea580c !important;
                            color: #c2410c !important; font-weight: 600;}
.src-title {font-size: 13px; font-weight: 600; opacity: .7; margin: 16px 0 6px;
            text-transform: uppercase; letter-spacing: .04em;}
#sources {display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px;}
.src {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 10px 12px;
      background: var(--block-background-fill); font-size: 13px; line-height: 1.5;}
.src.has {border-color: #16a34a;}
.src-h {font-weight: 600; font-size: 13px; margin-bottom: 4px;}
.src-h .num {display: inline-block; min-width: 18px; height: 18px; line-height: 18px;
             text-align: center; border-radius: 9px; background: var(--background-fill-secondary);
             border: 1px solid var(--border-color-primary); font-size: 11px; margin-right: 6px;}
.src-hit {font-size: 11px; font-weight: 600; color: #fff; background: #16a34a; padding: 1px 7px;
          border-radius: 9px; margin-left: 6px;}
.src-b {opacity: .85;}
.src-b mark {background: #fde68a; color: inherit; padding: 0 2px; border-radius: 3px;}
.src-m {font-size: 11px; opacity: .55; margin-top: 6px;}
#settings, #settings * {font-size: 14px !important;}
#settings .col-title {font-size: 12px !important; font-weight: 600; text-transform: uppercase;
                      letter-spacing: .04em; opacity: .6; margin: 2px 0 6px;}
#settings label span {font-size: 13px !important;}
#settings fieldset, #settings .block {padding: 8px 10px !important;}
#chunks th, #chunks th * {font-weight: 600 !important;}
.label-wrap span, button.label-wrap {font-size: 15px !important;}
"""

TABLE_HEADERS = ["rank", "used", "score", "chunk", "text"]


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

    def chain(self, kind: str, n: int, collection: str, k: int, budget: int,
              prompt: str | None = None):
        r = self.retriever(kind, n, collection)
        return self._build_chain(self._lc(r, k=k), self.generator, budget_words=budget,
                                 prompt_id=prompt), r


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
                    mode: str, with_own: bool, prompt: str = "RAG_P6") -> tuple[str, list[list]]:
    """Run one demo query. Returns (markdown answer panel, chunk table rows)."""
    question = (question or "").strip()
    if not question:
        return "Type a question.", []
    collection = "squad+own" if with_own else "squad"
    chain, retriever = pipes.chain(kind, int(n), collection, int(k), int(budget), prompt)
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
                 f"top {k} · budget {budget} words · prompt {prompt} · "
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


def _card(title: str, sub: str, answer: str, meta: str, final: bool = False) -> str:
    from html import escape

    abst = answer.strip().strip(".").lower() in ABSTAIN
    tag = '<span class="tag">abstained</span>' if abst else ""
    return (f'<div class="card{" final" if final else ""}"><div class="t">{escape(title)}{tag}'
            f'</div><div class="s">{escape(sub)}</div>'
            f'<div class="a{" abst" if abst else ""}">{escape(answer)}</div>'
            f'<div class="m">{escape(meta)}</div></div>')


def _doc_name(passage_id: str) -> str:
    return _pretty(passage_id.split("::")[0])


def find_answer(answer: str, context: list) -> tuple[int, int, int] | None:
    """First used chunk that contains the answer word for word (case-insensitive).

    Returns (chunk index, start, end) in the chunk's whitespace-normalised text, or None.
    A plain string match, so it can miss paraphrases and hit a different mention.
    """
    a = " ".join((answer or "").split()).strip(" .")
    if not a or a.lower() in ABSTAIN:
        return None
    for i, p in enumerate(context):
        text = " ".join(p["text"].split())
        j = text.lower().find(a.lower())
        if j >= 0:
            return i, j, j + len(a)
    return None


def _snippet(text: str, span: tuple[int, int] | None, width: int = 240) -> str:
    from html import escape

    text = " ".join(text.split())
    if span is None:
        cut = text[:width]
        return escape(cut) + ("\u2026" if len(text) > width else "")
    s, e = span
    lo = max(0, s - (width - (e - s)) // 2)
    hi = min(len(text), lo + width)
    lo = max(0, hi - width)
    return (("\u2026" if lo else "") + escape(text[lo:s]) + "<mark>" + escape(text[s:e])
            + "</mark>" + escape(text[e:hi]) + ("\u2026" if hi < len(text) else ""))


def sources_html(out: dict, answer: str) -> str:
    """Perplexity-style source cards for the chunks the model used, answer highlighted."""
    from html import escape

    ctx = out["context"]
    if not ctx:
        return ""
    hit = find_answer(answer, ctx)
    rank = {p["passage_id"]: r for r, p in enumerate(out["retrieved"], start=1)}
    cards = []
    for i, p in enumerate(ctx):
        span = (hit[1], hit[2]) if hit and hit[0] == i else None
        badge = '<span class="src-hit">answer found here</span>' if span else ""
        cards.append(f'<div class="src{" has" if span else ""}"><div class="src-h">'
                     f'<span class="num">{i + 1}</span>{escape(_doc_name(p["passage_id"]))}'
                     f'{badge}</div><div class="src-b">{_snippet(p["text"], span)}</div>'
                     f'<div class="src-m">rank {rank.get(p["passage_id"], "?")} of '
                     f'{len(out["retrieved"])}</div></div>')
    return ('<div class="src-title">Sources the final system read</div>'
            '<div id="sources">' + "".join(cards) + "</div>")


def compare(pipes: Pipelines, question: str, kind: str, n: int, k: int, budget: int,
            mode: str, with_own: bool, prompt: str = "RAG_P6") -> tuple[str, str, list[list]]:
    """UI run: answer cards (HTML), details (markdown) and the chunk table.

    "Compare all three" runs closed-book, S04 (RAG_P1) and S05 (RAG_P6) on the same retrieved
    chunks; "RAG only" runs the selected prompt; "Closed-book only" runs CB_P5.
    """
    from html import escape

    question = (question or "").strip()
    if not question:
        return '<div class="card"><div class="s">Type a question.</div></div>', "", []
    collection = "squad+own" if with_own else "squad"
    if mode == "Compare all three":
        prompts = ["RAG_P1", "RAG_P6"]
    elif mode == "RAG only":
        prompts = [prompt]
    else:
        prompts = []
    cards, shown, retriever = [], None, None
    if mode in ("Compare all three", "Closed-book only"):
        chain, retriever = pipes.chain(kind, int(n), collection, int(k), int(budget), None)
        t = time.perf_counter()
        cb = chain.invoke({"question": question, "closed_book": True})
        cards.append(_card("Closed-book", "Flan-T5 alone, no retrieval", cb["answer"],
                           f"{time.perf_counter() - t:.1f} s"))
    for pr in prompts:
        chain, retriever = pipes.chain(kind, int(n), collection, int(k), int(budget), pr)
        t = time.perf_counter()
        out = chain.invoke({"question": question})
        dt = time.perf_counter() - t
        final = pr == "RAG_P6"
        title = "RAG \u00b7 S05 final (P6)" if final else "RAG \u00b7 S04 baseline (P1)"
        sub = "May answer \u2018unknown\u2019" if final else "Always gives an answer"
        used = len(out["context"])
        hit = find_answer(out["answer"], out["context"])
        if out["answer"].strip(" .").lower() in ABSTAIN:
            where = "declined to answer"
        elif hit:
            where = f"found in source {hit[0] + 1}"
        else:
            where = "not found word for word in the sources"
        cards.append(_card(title, sub, out["answer"],
                           f"{where} \u00b7 {used} of {len(out['retrieved'])} chunks used "
                           f"\u00b7 {dt:.1f} s", final=final))
        if shown is None or final:
            shown = out
    html = '<div id="cards">' + "".join(cards) + "</div>"
    if shown is not None:
        html += sources_html(shown, shown["answer"])
    details, table = [], []
    if shown is not None:
        table = rows(shown)
        for r in table:
            r[1] = "\u2713" if r[1] == "yes" else ""
            r[2] = round(r[2], 3)
        words = sum(len(p["text"].split()) for p in shown["context"])
        info = shown.get("generation_info")
        details.append(f"**Context:** {len(shown['context'])} of {len(shown['retrieved'])} "
                       f"chunks, {words}/{budget} words")
        if info is not None:
            reasons = [x for x, f in (("word budget", info["word_truncated"]),
                                      ("token limit", info["token_truncated"])) if f]
            details.append(f"**Model input:** {info['input_tokens']}/512 tokens \u00b7 "
                           f"truncation: {', '.join(reasons) if reasons else 'none'}")
        if shown["context"]:
            text = "\n\n".join(p["text"] for p in shown["context"])
            details.append("**Text the model saw**\n\n<pre style='white-space:pre-wrap'>"
                           + escape(text) + "</pre>")
    if retriever is not None:
        details.append(f"<sub>{retriever.name} \u00b7 collection {collection} \u00b7 N = {n} "
                       f"words \u00b7 top {k} \u00b7 budget {budget} words \u00b7 generator "
                       f"{pipes.generator.name}</sub>")
    return html, "\n\n".join(details), table


TOPIC_GROUPS_FILE = config.ROOT / "data" / "topic_groups.json"
DEMO_QUESTIONS_FILE = config.ROOT / "data" / "demo_questions.json"  # build_demo_questions.py
PICK_SEP = "\u241f"

# Clicking a topic tag writes its title into a hidden textbox and presses a hidden button.
JS = """
() => {
  // Always light mode, whatever the browser or Windows theme says (projector-friendly).
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.href);
    return;
  }
  document.addEventListener('click', (e) => {
    const chip = e.target.closest('.chip[data-t]');
    if (!chip) return;
    const box = document.querySelector('#pick-title textarea, #pick-title input');
    const go = document.querySelector('#pick-go');
    if (!box || !go) return;
    const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(box), 'value').set;
    set.call(box, chip.dataset.t + '\\u241f' + Date.now());
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => go.click(), 60);
    window.scrollTo({top: 0, behavior: 'smooth'});
  });
}
"""


def load_demo_questions(path=None) -> dict:
    import json

    path = Path(path or DEMO_QUESTIONS_FILE)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pick_question(raw: str, questions: dict, counter: dict) -> tuple[str, str]:
    """Next sample question for the clicked tag. Returns (title, question); cycles per title."""
    title = (raw or "").split(PICK_SEP)[0].strip()
    qs = questions.get(title) or []
    i = counter.get(title, 0)
    counter[title] = i + 1
    return title, (qs[i % len(qs)] if qs else f"What is {title}?")


def _pretty(doc_id: str) -> str:
    from urllib.parse import unquote

    return unquote(doc_id).replace("_", " ")


def topic_titles(processed=config.DATA_PROCESSED, n: int = DEFAULT_N) -> tuple[dict, list]:
    """Searchable articles grouped by theme, and the own-document titles.

    SQuAD titles come from the chunk file; data/topic_groups.json assigns each to a theme.
    Titles missing from the file go to "Other".
    """
    import csv
    import json

    squad = set()
    path = Path(processed) / f"chunks_n{n}.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                squad.add(_pretty(json.loads(line)["doc_id"]))
    own = []
    sources = config.ROOT / "data" / "own" / "sources.csv"
    if sources.exists():
        with open(sources, encoding="utf-8") as f:
            own = [r["title"] for r in csv.DictReader(f)]
    squad -= {t.replace("_", " ") for t in own} | {_pretty(t) for t in own}
    groups: dict = {}
    if TOPIC_GROUPS_FILE.exists():
        groups = json.loads(TOPIC_GROUPS_FILE.read_text(encoding="utf-8"))
    out, placed = {}, set()
    for g, titles in groups.items():
        keep = [t for t in titles if t in squad]
        if keep:
            out[g] = keep
            placed.update(keep)
    other = sorted(squad - placed, key=str.lower)
    if other:
        out["Other"] = other
    return out, own


SHORT_THEMES = {"Music, film, TV and games": "music and film", "Science and medicine": "science",
                "Technology and computing": "technology", "History and politics": "history",
                "Religion and philosophy": "religion", "Language and culture": "languages",
                "Education, society and economy": "education", "Places": "places",
                "Sport": "sport"}


def topics_label(groups: dict, own: list) -> str:
    total = sum(len(v) for v in groups.values())
    themes = [SHORT_THEMES.get(g, g.lower()) for g in groups if g != "Other"]
    extra = f" + {len(own)} own" if own else ""
    return (f"What can I ask about?  {', '.join(themes)}  "
            f"\u00b7  {total} articles{extra}")


def topics_html(groups: dict, own: list) -> str:
    from html import escape

    def chips(titles):
        return "".join(f'<span class="chip" data-t="{escape(t, quote=True)}" '
                       f'title="Click for a sample question">{escape(t)}</span>'
                       for t in titles)

    parts = ['<p class="hint"><b>Click any tag</b> to ask a sample question about that article '
             "(click again for another one), or type your own question above. Short factual "
             "questions work best (a name, date, number or place). Questions on other topics "
             "still retrieve the closest text, which shows the system's limits.</p>"]
    overview = [f"{escape(g)} ({len(v)})" for g, v in groups.items()]
    if own:
        overview.insert(0, f"Our own documents ({len(own)})")
    parts.append('<p class="overview">' + " \u00b7 ".join(overview) + "</p>")
    parts.append('<div class="scroll">')
    if own:
        parts.append('<div class="grp"><div class="gname">Our own documents '
                     '<span class="gnote">tick \u2018Also search our own documents\u2019 in '
                     "Settings</span></div>" + chips(own) + "</div>")
    for g, titles in groups.items():
        parts.append(f'<div class="grp"><div class="gname">{escape(g)} '
                     f'<span class="gnote">{len(titles)}</span></div>{chips(titles)}</div>')
    parts.append("</div>")
    return "".join(parts)


def build_app(pipes: Pipelines, examples: list, has_own: bool, topics=None):
    import gradio as gr

    examples = [e if isinstance(e, tuple) else (e, e) for e in examples]
    squad_titles, own_titles = topics if topics is not None else topic_titles(pipes.processed)
    sample_questions = load_demo_questions()
    with gr.Blocks(title="RAG QA demo") as app:
        gr.Markdown("# Retrieval-augmented question answering\n"
                    "SQuAD v1.1 (490 Wikipedia articles)"
                    + (" + own corpus" if has_own else "")
                    + " \u00b7 hybrid retrieval (BM25 + MiniLM/FAISS, RRF) \u00b7 "
                    "Flan-T5-base \u00b7 LangChain", elem_id="title")
        with gr.Row(equal_height=True):
            question = gr.Textbox(show_label=False, lines=1, max_lines=1, autofocus=True,
                                  placeholder="Type a question and press Enter", scale=6,
                                  elem_id="q", container=False)
            ask = gr.Button("Ask", variant="primary", scale=1, min_width=120, elem_id="ask")
        ex_buttons = []
        if examples:
            with gr.Row(elem_id="examples"):
                for label, q in examples:
                    ex_buttons.append((gr.Button(label, size="sm", elem_classes=["ex"]), q))
        with gr.Accordion(topics_label(squad_titles, own_titles), open=False, elem_id="topics"):
            gr.HTML(topics_html(squad_titles, own_titles), padding=False)
        cards = gr.HTML(padding=False, elem_id="cards-wrap")
        with gr.Accordion("All retrieved chunks (table)", open=False):
            table = gr.Dataframe(headers=TABLE_HEADERS,
                                 datatype=["number", "str", "number", "str", "str"],
                                 show_label=False, wrap=True, interactive=False,
                                 column_widths=["6%", "8%", "8%", "18%", "60%"],
                                 max_height=420, elem_id="chunks")
        with gr.Accordion("Details: the exact text the model saw", open=False):
            details = gr.Markdown()
        with gr.Accordion("Settings \u00b7 defaults are the final system S05", open=False,
                          elem_id="settings"):
            with gr.Row(equal_height=False):
                with gr.Column(min_width=260):
                    mode = gr.Radio([(MODE_LABELS[m], m) for m in UI_MODES], value=UI_MODES[0],
                                    label="Answers")
                    prompt = gr.Radio(list(PROMPTS), value=next(iter(PROMPTS)),
                                      label="Prompt", interactive=False,
                                      info="Used when Answers is \u2018RAG only\u2019")
                with gr.Column(min_width=260):
                    kind = gr.Radio(list(KINDS), value="hybrid", label="Retriever")
                    n = gr.Radio([str(x) for x in config.CHUNK_SIZES_WORDS],
                                 value=str(DEFAULT_N), label="Chunk size (words)")
                    with_own = gr.Checkbox(value=has_own, label="Also search our own documents",
                                           interactive=has_own,
                                           info=None if has_own else "run prepare_own.py first")
                with gr.Column(min_width=260):
                    k = gr.Slider(1, 10, value=DEFAULT_K, step=1, label="Chunks retrieved (k)")
                    budget = gr.Slider(100, 300, value=DEFAULT_BUDGET, step=100,
                                       label="Context budget (words)")
            mode.change(lambda m: gr.update(interactive=m == "RAG only"), mode, prompt)
        pick_title = gr.Textbox(elem_id="pick-title", elem_classes="hidden-ctl",
                                show_label=False, container=False)
        pick_go = gr.Button("pick", elem_id="pick-go", elem_classes="hidden-ctl")
        counter = gr.State({})
        own_set = set(own_titles)
        inputs = [question, kind, n, k, budget, mode, with_own, prompt]
        outputs = [cards, details, table]

        def run(q, kind_, n_, k_, budget_, mode_, own_, prompt_):
            return compare(pipes, q, kind_, int(n_), int(k_), int(budget_), mode_, own_,
                           PROMPTS.get(prompt_, prompt_))

        btns = [b for b, _ in ex_buttons]

        def clear():
            return [gr.update(elem_classes=["ex"]) for _ in btns]

        ask.click(clear, None, btns).then(run, inputs, outputs)
        question.submit(clear, None, btns).then(run, inputs, outputs)

        def pick(raw, own_on, seen):
            title, q = pick_question(raw, sample_questions, seen)
            return q, bool(own_on or (has_own and title in own_set)), seen

        pick_go.click(pick, [pick_title, with_own, counter], [question, with_own, counter]).then(
            clear, None, btns).then(run, inputs, outputs)
        for i, (btn, q) in enumerate(ex_buttons):
            def choose(q=q, i=i):
                return [q] + [gr.update(elem_classes=["ex", "ex-active"] if j == i else ["ex"])
                              for j in range(len(btns))]

            btn.click(choose, None, [question] + btns).then(run, inputs, outputs)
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
    pipes.retriever("hybrid", DEFAULT_N, "squad")  # warm up the default so the first click is fast
    print(f"default pipeline ready in {time.perf_counter() - t:.1f} s; other settings load on "
          "first use (dense/hybrid reuse the cached vectors)")
    app = build_app(pipes, DEMO_EXAMPLES, own_available(args.processed))
    app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
               share=False, css=CSS, js=JS, footer_links=[])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
