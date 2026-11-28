"""Tests for ragqa.squad_data on a tiny SQuAD-format fixture (no download needed)."""

from ragqa.squad_data import (
    ChunkConfig, build_documents_and_questions, chunk_corpus, chunk_document, make_splits,
)


def _para(context, qas):
    return {"context": context, "qas": [
        {"id": qid, "question": q, "answers": [
            {"text": t, "answer_start": context.index(t)} for t in ans]}
        for qid, q, ans in qas]}


def _fixture():
    dev = [{"title": "Alpha", "paragraphs": [
        _para("The river Nile flows north through Egypt.", [
            ("q1", "Which way does the Nile flow?", ["north"]),
        ]),
        _para("Cairo is the capital of Egypt and was founded in 969.", [
            ("q2", "When was Cairo founded?", ["969", "in 969"]),
            ("q3", "What is the capital of Egypt?", ["Cairo"]),
        ]),
    ]}, {"title": "Beta", "paragraphs": [
        _para("Manama is the capital of Bahrain.", [("q4", "Capital of Bahrain?", ["Manama"])]),
    ]}]
    train = [{"title": "Gamma", "paragraphs": [
        _para("Train text that is searchable only.", [("t1", "unused?", ["searchable"])]),
    ]}]
    return {"train": train, "dev": dev}


def test_merge_rebases_offsets_and_uses_dev_only():
    docs, qs, stats = build_documents_and_questions(_fixture())
    assert stats["documents"] == 3
    assert {q["qid"] for q in qs} == {"q1", "q2", "q3", "q4"}  # train questions excluded
    text = {d["doc_id"]: d["text"] for d in docs}
    for q in qs:
        for a in q["answers"]:
            assert text[q["doc_id"]][a["start"]:a["end"]] == a["text"]
    q2 = next(q for q in qs if q["qid"] == "q2")
    assert len(q2["answers"]) == 2  # all accepted answers kept


def test_splits_disjoint_deterministic_order_independent():
    ids = [f"id{i}" for i in range(2000)]
    a = make_splits(ids, seed=20261124)
    b = make_splits(list(reversed(ids)), seed=20261124)
    assert a == b
    assert [len(a[k]) for k in ("retrieval_tune", "answer_tune", "test")] == [1000, 200, 500]
    s = [set(v) for v in a.values()]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2])
    assert make_splits(ids, seed=1) != a


def test_chunks_are_exact_slices_with_overlap_and_tail():
    doc = {"doc_id": "d", "title": "T", "text": " ".join(f"w{i}" for i in range(23))}
    chunks = chunk_document(doc, ChunkConfig(words=10))  # stride 8
    assert [c["n_words"] for c in chunks] == [10, 10, 10]
    for c in chunks:
        assert doc["text"][c["start"]:c["end"]] == c["text"]
    assert chunks[0]["text"].split()[-2:] == chunks[1]["text"].split()[:2]  # 20% overlap
    assert chunks[-1]["text"].endswith("w22")  # tail covered


def test_short_document_is_one_chunk():
    doc = {"doc_id": "d", "title": "T", "text": "only three words"}
    chunks = chunk_document(doc, ChunkConfig(words=50))
    assert len(chunks) == 1 and chunks[0]["text"] == "only three words"


def test_gold_coverage_is_span_based():
    docs, qs, _ = build_documents_and_questions(_fixture())
    chunks, st = chunk_corpus(docs, qs, ChunkConfig(words=5))
    for c in chunks:
        for qid in c["covers"]:
            q = next(q for q in qs if q["qid"] == qid)
            assert any(c["start"] <= a["start"] and a["end"] <= c["end"] for a in q["answers"])
    # "Egypt" appears in the q1 chunk, but q3's answer is "Cairo": no string-match leakage.
    q1_chunks = [c for c in chunks if "q1" in c["covers"]]
    assert q1_chunks and all("q3" not in c["covers"] or "Cairo" in c["text"] for c in q1_chunks)
    assert st["questions_uncoverable"] == 0
