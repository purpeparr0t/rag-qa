"""Tests for the interactive generator adapter."""

import pytest

from ragqa.generators import interactive
from ragqa.generators.flan_t5 import GeneratorConfig
from ragqa.interface import build_context


class FakeGenerator:

    def __init__(self, config=None):
        self.config = config or GeneratorConfig()
        self._model = None
        self._tokenizer = None
        self.model_loading_info = {}
        self.last_generation_info = {}
        self.load_count = 0

    def _ensure_loaded(self):
        if self._model is None:
            self._model = object()
            self._tokenizer = object()
            self.load_count += 1

    def answer(self, question, passages):
        cfg = self.config

        assert self._model is not None

        context, truncated = build_context(
            passages,
            cfg.context_budget_words
        )

        words = sum(
            len(p["text"].split())
            for p in context
        )

        self.last_generation_info = {
            "actual_context_words": words,
            "passage_ids": [
                p["passage_id"] for p in context
            ],
            "context_truncated": truncated,
            "prompt_id": cfg.prompt_id,
            "generation_mode": cfg.generation_mode,
            "configured_budget_words":
                cfg.context_budget_words,
        }

        return "Test answer"


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(
        interactive,
        "FlanT5Generator",
        FakeGenerator
    )

    return interactive.InteractiveFlanT5Generator()


@pytest.fixture
def passages():
    return [
        {
            "passage_id": "p1",
            "text": " ".join(["alpha"] * 150),
            "score": 1.0
        },
        {
            "passage_id": "p2",
            "text": " ".join(["beta"] * 200),
            "score": 0.8
        }
    ]


def test_lazy_initialization(adapter):
    assert adapter._base._model is None


@pytest.mark.parametrize("budget", [100, 200, 300])
def test_context_budgets(adapter, passages, budget):
    result = adapter.generate_interactive(
        "Test question?",
        passages,
        budget_words=budget
    )

    info = result["generation_info"]

    assert info["actual_context_words"] == budget
    assert info["configured_budget_words"] == budget
    assert info["prompt_id"] == "RAG_P6"  # final system S05 (C08)
    assert result["truncated"] is True

    assert sum(
        len(p["text"].split())
        for p in result["context"]
    ) == budget


def test_defaults_are_the_final_system():
    assert interactive.FINAL_PROMPT == "RAG_P6"
    assert interactive.FINAL_BUDGET_WORDS == 200
    assert interactive.DEMO_PROMPTS == ("RAG_P6", "RAG_P1")


def test_default_budget_is_200(adapter, passages):
    info = adapter.generate_interactive("Test question?", passages)["generation_info"]
    assert info["configured_budget_words"] == 200 and info["prompt_id"] == "RAG_P6"


def test_baseline_prompt_selectable(adapter, passages):
    info = adapter.generate_interactive(
        "Test question?", passages, budget_words=200, prompt_id="RAG_P1"
    )["generation_info"]
    assert info["prompt_id"] == "RAG_P1"


def test_invalid_prompt(adapter, passages):
    with pytest.raises(ValueError):
        adapter.generate_interactive(
            "Test question?", passages, prompt_id="RAG_P2"
        )


def test_closed_book(adapter):
    result = adapter.generate_interactive(
        "Test question?",
        [],
        closed_book=True
    )

    info = result["generation_info"]

    assert info["prompt_id"] == "CB_P5"
    assert info["configured_budget_words"] == 0
    assert result["context"] == []
    assert result["truncated"] is False


def test_empty_retrieval(adapter):
    result = adapter.generate_interactive(
        "Test question?",
        [],
        closed_book=False
    )

    assert result["answer"] == "No passages retrieved."
    assert result["generation_info"] is None
    assert adapter._base._model is None


def test_invalid_budget(adapter, passages):
    with pytest.raises(ValueError):
        adapter.generate_interactive(
            "Test question?",
            passages,
            budget_words=150
        )


def test_closed_book_rejects_passages(adapter, passages):
    with pytest.raises(ValueError):
        adapter.generate_interactive(
            "Test question?",
            passages,
            closed_book=True
        )


def test_model_reuse(adapter, passages):
    adapter.generate_interactive(
        "Question one?",
        passages,
        budget_words=100
    )

    model = adapter._base._model

    adapter.generate_interactive(
        "Question two?",
        [],
        closed_book=True
    )

    adapter.generate_interactive(
        "Question three?",
        passages,
        budget_words=300
    )

    assert adapter._base._model is model
    assert adapter._base.load_count == 1


def test_interface_closed_book(adapter):
    assert adapter.answer(
        "Test question?", []
    ) == "Test answer"


def test_interface_contextual(adapter, passages):
    assert adapter.answer(
        "Test question?", passages
    ) == "Test answer"
