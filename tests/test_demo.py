"""Tests for the Gradio demo (scripts/demo.py) with a tiny corpus and the hashing FakeEncoder."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("langchain_core")
pytest.importorskip("langchain_community")

from ragqa.generators import StubGenerator  # noqa: E402

from test_dense import CHUNKS, FakeEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def demo(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import demo as demo_mod

    for n in (50, 100, 150):
        rows = [{**c, "chunk_id": c["chunk_id"].replace("::5::", f"::{n}::"),
                 "doc_id": c["chunk_id"].split("::")[0], "chunk_size": n, "start_char": 0,
                 "end_char": len(c["text"]), "n_words": len(c["text"].split()),
                 "covers_qids": []} for c in CHUNKS]
        (tmp_path / f"chunks_n{n}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    encoders = []

    def make_encoder():
        encoders.append(FakeEncoder())
        return encoders[-1]

    pipes = demo_mod.Pipelines(StubGenerator(), processed=tmp_path, encoder_factory=make_encoder)
    return demo_mod, pipes, tmp_path, encoders


def test_answer_both_modes(demo):
    demo_mod, pipes, _, _ = demo
    md, table = demo_mod.answer_question(pipes, "capital of Bahrain", "hybrid", 100, 3, 12,
                                         "Both", False)
    assert "RAG answer: **Manama is the**" in md
    assert "Closed-book answer: **unknown**" in md
    assert "collection squad" in md and "N = 100" in md
    assert [r[0] for r in table] == [1, 2, 3]
    assert table[0][3] == "b::100::0" and table[0][1] == "yes"
    assert any(r[1] == "" for r in table)  # 12-word budget: not every chunk fits


def test_modes_and_empty_question(demo):
    demo_mod, pipes, _, _ = demo
    md, table = demo_mod.answer_question(pipes, "capital of Bahrain", "bm25", 50, 2, 300,
                                         "Closed-book", False)
    assert "Closed-book" in md and "RAG answer" not in md and table == []
    md, table = demo_mod.answer_question(pipes, "  ", "bm25", 50, 2, 300, "RAG", False)
    assert md == "Type a question." and table == []


def test_retrievers_and_encoder_are_cached(demo):
    demo_mod, pipes, _, encoders = demo
    for kind in ("dense", "hybrid", "dense"):
        demo_mod.answer_question(pipes, "Nile Egypt", kind, 150, 3, 300, "RAG", False)
    assert len(encoders) == 1  # one MiniLM shared by dense and hybrid
    assert set(pipes._retrievers) == {("dense", 150, "squad"), ("hybrid", 150, "squad")}


def test_examples_come_from_retrieval_tune_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import demo as demo_mod

    proc, splits = tmp_path / "p", tmp_path / "s"
    proc.mkdir()
    splits.mkdir()
    qs = [{"qid": f"q{i}", "question": f"Question {i}?", "answers": ["x"], "answer_starts": [0],
           "doc_id": "d", "source": "squad"} for i in range(4)]
    (proc / "questions_dev.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs),
                                              encoding="utf-8")
    (splits / "retrieval_tune.txt").write_text("q2\nq0\n", encoding="utf-8")
    (splits / "test.txt").write_text("q1\nq3\n", encoding="utf-8")
    assert demo_mod.example_questions(proc, splits) == ["Question 2?", "Question 0?"]
    assert demo_mod.example_questions(tmp_path / "missing", splits) == []
    assert demo_mod.own_available(proc) is False


def test_app_builds(demo):
    pytest.importorskip("gradio")
    demo_mod, pipes, _, _ = demo
    app = demo_mod.build_app(pipes, ["What is the capital of Bahrain?"], has_own=False)
    assert app is not None and app.title == "RAG QA demo"


def test_defaults_match_final_system(demo):
    demo_mod, pipes, _, _ = demo
    assert (demo_mod.DEFAULT_N, demo_mod.DEFAULT_K, demo_mod.DEFAULT_BUDGET) == (50, 10, 200)
    assert list(demo_mod.PROMPTS.values()) == ["RAG_P6", "RAG_P1"]
    assert len(demo_mod.DEMO_QUESTIONS) == 5


def test_prompt_shown_in_footer(demo):
    demo_mod, pipes, _, _ = demo
    md, _ = demo_mod.answer_question(pipes, "capital of Bahrain", "hybrid", 50, 3, 12, "RAG",
                                     False, "RAG_P1")
    assert "prompt RAG_P1" in md and "top 3" in md


def test_compare_all_three(demo):
    demo_mod, pipes, _, _ = demo
    html, details, table = demo_mod.compare(pipes, "capital of Bahrain", "hybrid", 50, 3, 12,
                                            "Compare all three", False)
    assert html.count('class="card') == 3 and html.count('card final') == 1
    assert "Closed-book" in html and "S04 baseline (P1)" in html and "S05 final (P6)" in html
    assert 'class="tag">abstained' in html  # stub closed-book answers "unknown"
    assert table and any(r[1] == "✓" for r in table)
    assert "Text the model saw" in details and "N = 50" in details


def test_compare_single_modes(demo):
    demo_mod, pipes, _, _ = demo
    html, _, table = demo_mod.compare(pipes, "capital of Bahrain", "bm25", 50, 2, 300,
                                      "Closed-book only", False)
    assert html.count('class="card') == 1 and table == []
    html, _, table = demo_mod.compare(pipes, "capital of Bahrain", "bm25", 50, 2, 300,
                                      "RAG only", False, "RAG_P1")
    assert html.count('class="card') == 1 and "S04" in html and len(table) == 2
    html, details, table = demo_mod.compare(pipes, " ", "bm25", 50, 2, 300, "RAG only", False)
    assert "Type a question" in html and table == []


def test_examples_have_labels(demo):
    demo_mod, pipes, _, _ = demo
    assert len(demo_mod.DEMO_EXAMPLES) == 6
    assert all(isinstance(lbl, str) and q.endswith("?") for lbl, q in demo_mod.DEMO_EXAMPLES)
    pytest.importorskip("gradio")
    assert demo_mod.build_app(pipes, demo_mod.DEMO_EXAMPLES, has_own=False) is not None


def test_topic_list(demo):
    demo_mod, pipes, tmp_path, _ = demo
    groups, own = demo_mod.topic_titles(tmp_path, 50)
    assert groups and all(groups.values())  # fixture doc ids land in "Other"
    assert "Dilmun Burial Mounds" in own and len(own) == 5
    label = demo_mod.topics_label({"Sport": ["Super Bowl 50"], "Places": ["Paris", "Bern"]}, ["X"])
    assert label == "What can I ask about?  sport, places  \u00b7  3 articles + 1 own"
    html = demo_mod.topics_html({"Sport": ["Super Bowl 50"]}, ["Qal'at al-Bahrain"])
    assert "Super Bowl 50" in html and "Qal&#x27;at al-Bahrain" in html and "Sport (1)" in html


def test_topic_groups_file_covers_squad():
    import json

    from ragqa import config

    groups = json.loads((config.ROOT / "data" / "topic_groups.json").read_text(encoding="utf-8"))
    titles = [t for v in groups.values() for t in v]
    assert len(titles) == len(set(titles)) == 490
    assert "Super Bowl 50" in groups["Sport"] and "Doctor Who" in titles


def test_pick_question_cycles(demo):
    demo_mod, _, _, _ = demo
    qs = {"Doctor Who": ["Q1?", "Q2?"]}
    seen = {}
    picks = [demo_mod.pick_question("Doctor Who" + demo_mod.PICK_SEP + str(i), qs, seen)[1]
             for i in range(3)]
    assert picks == ["Q1?", "Q2?", "Q1?"]
    assert demo_mod.pick_question("Unknown topic", qs, seen) == ("Unknown topic",
                                                                "What is Unknown topic?")


def test_demo_questions_file_covers_topics():
    import json

    from ragqa import config

    qs = json.loads((config.ROOT / "data" / "demo_questions.json").read_text(encoding="utf-8"))
    groups = json.loads((config.ROOT / "data" / "topic_groups.json").read_text(encoding="utf-8"))
    titles = {t for v in groups.values() for t in v}
    assert titles <= set(qs) and all(qs[t] for t in titles)
    assert qs["Dilmun Burial Mounds"]  # own documents use the own questions


def test_find_answer_and_sources(demo):
    demo_mod, _, _, _ = demo
    ctx = [{"passage_id": "Paris::50::1", "text": "Rome is old."},
           {"passage_id": "Super_Bowl_50::50::2", "text": "The  Denver Broncos won Super Bowl 50."}]
    assert demo_mod.find_answer("denver broncos", ctx) == (1, 4, 18)
    assert demo_mod.find_answer("unknown", ctx) is None
    assert demo_mod.find_answer("Panthers", ctx) is None
    out = {"context": ctx, "retrieved": ctx}
    html = demo_mod.sources_html(out, "Denver Broncos")
    assert html.count('<div class="src"') + html.count('<div class="src has"') == 2 and "<mark>Denver Broncos</mark>" in html
    assert "answer found here" in html and "Super Bowl 50" in html


def test_compare_shows_sources(demo):
    demo_mod, pipes, _, _ = demo
    html, _, _ = demo_mod.compare(pipes, "capital of Bahrain", "hybrid", 50, 3, 300,
                                  "Compare all three", False)
    assert "Sources the final system read" in html and "found in source 1" in html
