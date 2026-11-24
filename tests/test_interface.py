from ragqa.generators import StubGenerator
from ragqa.interface import Generator, Retriever, build_context
from ragqa.retrievers import StubRetriever
from ragqa.schema import Chunk, PredictionRecord, read_jsonl, write_jsonl


def _p(pid, n):
    return {"passage_id": pid, "text": " ".join(["w"] * n), "score": 1.0}


def test_stubs_satisfy_protocols():
    assert isinstance(StubRetriever({}), Retriever)
    assert isinstance(StubGenerator(), Generator)


def test_retrieve_contract():
    r = StubRetriever({"a": "red apple", "b": "green apple tree", "c": "car"})
    out = r.retrieve("green apple", k=2)
    assert [p["passage_id"] for p in out] == ["b", "a"]
    assert set(out[0]) == {"passage_id", "text", "score"}
    assert out[0]["score"] >= out[1]["score"]


def test_closed_book_is_empty_passages():
    assert StubGenerator().answer("q?", []) == "unknown"


def test_build_context_budget():
    kept, trunc = build_context([_p("a", 100), _p("b", 100)], 300)
    assert len(kept) == 2 and not trunc
    kept, trunc = build_context([_p("a", 100), _p("b", 100), _p("c", 150)], 300)
    assert trunc and sum(len(p["text"].split()) for p in kept) == 300
    assert kept[-1]["passage_id"] == "c"


def test_jsonl_roundtrip(tmp_path):
    c = Chunk("Doc::100::0", "Doc", 100, "text", 0, 4, 1, ["q1"])
    write_jsonl(tmp_path / "c.jsonl", [c])
    assert list(read_jsonl(tmp_path / "c.jsonl", Chunk)) == [c]
    rec = PredictionRecord("r", "q", "closed_book", "stub", "cb_v1", 0, False, [], "x", 0.1)
    write_jsonl(tmp_path / "p.jsonl", [rec])
    assert next(read_jsonl(tmp_path / "p.jsonl", PredictionRecord)) == rec
