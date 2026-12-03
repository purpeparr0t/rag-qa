"""Own corpus (proposal section 4): public documents + hand-written questions, added to SQuAD.

Track R. Input, all committed under data/own/:
    data/own/docs/<doc_id>.txt     one plain-text document each (UTF-8), e.g. a Wikipedia page
    data/own/sources.csv           doc_id,title,url,retrieved,licence
    data/own/questions.csv         qid,doc_id,question,answer,alt_answers,context,written_by

Questions CSV columns:
    qid           own-001, own-002, ...
    doc_id        file name of the document without .txt
    question      in your own words, written before any system output is seen
    answer        copied exactly from the document (case and punctuation as in the text)
    alt_answers   optional; other acceptable answers separated by " | " (also copied exactly)
    context       optional; a few words copied exactly from the document around the answer.
                  Needed only when the answer text appears more than once in the document;
                  the script says which questions need it.
    written_by    optional; initials of the author (Y / B), for the failure analysis

Processing (same rules as SQuAD, section 4 and D13):
- Document text is cleaned the same way for documents and answers: line endings -> "\\n",
  Wikipedia citation markers such as [12], [a] or [citation needed] removed, runs of spaces
  collapsed, three or more newlines reduced to two.
- Every accepted answer gets a character offset in the cleaned document, verified by slicing
  (the script fails on any mismatch). Alternative answers take the occurrence closest to the
  main answer.
- Chunking uses squad_data.chunk_document with the same ChunkConfig, so own chunks are cut
  exactly like SQuAD chunks; covers_qids is the same strict span-based hit.
- Own documents are searched TOGETHER with the 490 SQuAD articles (decision 3 Dec): the
  retriever indexes chunks_n{N}.jsonl + chunks_own_n{N}.jsonl. The SQuAD chunk files and
  their cached embeddings are not changed, so no SQuAD result moves.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .schema import Question

DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
QID = re.compile(r"^own-\d{3}$")
_CITATION = re.compile(r"\[(?:\d+|[a-z]|citation needed|note \d+|nb \d+)\]", re.IGNORECASE)
_SPACES = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n{3,}")

QUESTION_COLUMNS = ("qid", "doc_id", "question", "answer", "alt_answers", "context", "written_by")
SOURCE_COLUMNS = ("doc_id", "title", "url", "retrieved", "licence")


class OwnDataError(ValueError):
    """Raised with a list of every problem found, so all can be fixed in one pass."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s):\n  " + "\n  ".join(problems))


def clean_text(text: str) -> str:
    """Normalise a document or an answer the same way (see module docstring)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("﻿", "")
    text = _CITATION.sub("", text)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def read_csv(path: str | Path, required: tuple[str, ...]) -> list[dict]:
    """Read a UTF-8 CSV (with or without BOM, as Excel's "CSV UTF-8" saves it)."""
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise OwnDataError([f"{path.name}: not UTF-8 ({e}); in Excel use Save As > "
                            "'CSV UTF-8 (Comma delimited)'"]) from e
    rows = list(csv.DictReader(raw.splitlines()))
    if not rows:
        raise OwnDataError([f"{path.name}: no rows"])
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise OwnDataError([f"{path.name}: missing column(s) {missing}; "
                            f"expected {list(required)}"])
    return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in rows]


def load_documents(own_dir: str | Path, squad_titles: set[str] = frozenset()) -> list[dict]:
    """Documents from data/own/docs/*.txt with titles from sources.csv.

    Returns dicts {doc_id, title, squad_split: "own", text, url, retrieved, licence}, sorted by
    doc_id. Fails if a doc_id collides with a SQuAD article title or sources.csv disagrees
    with the files.
    """
    own_dir = Path(own_dir)
    sources = {r["doc_id"]: r for r in read_csv(own_dir / "sources.csv", SOURCE_COLUMNS)}
    files = {p.stem: p for p in sorted((own_dir / "docs").glob("*.txt"))}
    problems = []
    for d in sorted(set(files) - set(sources)):
        problems.append(f"docs/{d}.txt has no row in sources.csv")
    for d in sorted(set(sources) - set(files)):
        problems.append(f"sources.csv lists {d!r} but docs/{d}.txt does not exist")
    docs = []
    for doc_id in sorted(set(files) & set(sources)):
        src = sources[doc_id]
        if not DOC_ID.match(doc_id):
            problems.append(f"{doc_id!r}: doc_id may use only letters, digits, _ and -")
        if doc_id in squad_titles or src["title"] in squad_titles:
            problems.append(f"{doc_id!r}: the same title is a SQuAD article; choose a topic "
                            "outside SQuAD")
        for col in ("title", "url", "licence"):
            if not src.get(col):
                problems.append(f"sources.csv {doc_id!r}: empty {col}")
        text = clean_text(files[doc_id].read_text(encoding="utf-8-sig"))
        if len(text.split()) < 200:
            problems.append(f"docs/{doc_id}.txt: only {len(text.split())} words after cleaning")
        docs.append({"doc_id": doc_id, "title": src.get("title", doc_id), "squad_split": "own",
                     "text": text, "url": src.get("url", ""),
                     "retrieved": src.get("retrieved", ""), "licence": src.get("licence", "")})
    if problems:
        raise OwnDataError(problems)
    return docs


def _all_starts(text: str, sub: str) -> list[int]:
    out, i = [], text.find(sub)
    while i >= 0:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def locate_answers(text: str, answer: str, alts: list[str], context: str = "") -> tuple[list[int], str | None]:
    """Character offsets for [answer, *alts] in text, or (partial, problem message)."""
    if context:
        ctx_starts = _all_starts(text, context)
        if len(ctx_starts) != 1:
            return [], (f"context {context!r} found {len(ctx_starts)} times in the document "
                        "(must be exactly once, copied exactly)")
        c0 = ctx_starts[0]
        inside = _all_starts(context, answer)
        if len(inside) != 1:
            return [], (f"answer {answer!r} appears {len(inside)} times inside the context "
                        "(must be exactly once)")
        main = c0 + inside[0]
    else:
        hits = _all_starts(text, answer)
        if not hits:
            return [], f"answer {answer!r} not found in the document (copy it exactly)"
        if len(hits) > 1:
            return [], (f"answer {answer!r} appears {len(hits)} times in the document; add a "
                        "'context' (a few exact words around the right one)")
        main = hits[0]
    starts = [main]
    for alt in alts:
        hits = _all_starts(text, alt)
        if not hits:
            return starts, f"alt answer {alt!r} not found in the document (copy it exactly)"
        starts.append(min(hits, key=lambda s: (abs(s - main), s)))
    return starts, None


def load_questions(own_dir: str | Path, documents: list[dict]) -> tuple[list[Question], dict]:
    """Questions from data/own/questions.csv with verified answer offsets. Returns (qs, stats)."""
    rows = read_csv(Path(own_dir) / "questions.csv", QUESTION_COLUMNS[:4])
    text = {d["doc_id"]: d["text"] for d in documents}
    problems, questions, seen = [], [], set()
    authors: dict[str, int] = {}
    for line, r in enumerate(rows, start=2):  # header is line 1
        where = f"questions.csv line {line} ({r.get('qid') or 'no qid'})"
        qid, doc_id = r["qid"], r["doc_id"]
        if not QID.match(qid):
            problems.append(f"{where}: qid must look like own-001")
        if qid in seen:
            problems.append(f"{where}: duplicate qid")
        seen.add(qid)
        if doc_id not in text:
            problems.append(f"{where}: unknown doc_id {doc_id!r}")
            continue
        if not r["question"] or not r["answer"]:
            problems.append(f"{where}: question and answer are required")
            continue
        answer = clean_text(r["answer"])
        alts = [clean_text(a) for a in r.get("alt_answers", "").split("|") if a.strip()]
        alts = [a for a in dict.fromkeys(alts) if a != answer]
        starts, problem = locate_answers(text[doc_id], answer, alts,
                                         clean_text(r.get("context", "")))
        if problem:
            problems.append(f"{where}: {problem}")
            continue
        answers = [answer, *alts]
        assert all(text[doc_id][s:s + len(a)] == a for a, s in zip(answers, starts))
        questions.append(Question(qid=qid, question=r["question"], answers=answers,
                                  answer_starts=starts, doc_id=doc_id, source="own"))
        who = r.get("written_by", "") or "?"
        authors[who] = authors.get(who, 0) + 1
    if problems:
        raise OwnDataError(problems)
    questions.sort(key=lambda q: q.qid)
    per_doc = {d["doc_id"]: sum(q.doc_id == d["doc_id"] for q in questions) for d in documents}
    stats = {"questions": len(questions), "answers": sum(len(q.answers) for q in questions),
             "per_document": per_doc, "written_by": dict(sorted(authors.items()))}
    return questions, stats
