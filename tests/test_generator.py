"""Offline unit and integration tests for Track G.

No model downloads or actual inference are required.
"""

from copy import deepcopy

import json
import pytest

from ragqa.interface import Generator

from ragqa.generators.flan_t5 import (
    GeneratorConfig,
    FlanT5Generator
)

from ragqa.generators.prompts import (
    get_prompt,
    build_prompt,
    verify_prompt_integrity
)

from ragqa.generators.context import (
    prepare_context,
    prepare_model_input,
    count_input_tokens
)


QUESTION = "What is the capital of France?"


def passage(pid, text, score=0.9):

    return {
        "passage_id": pid,
        "text": text,
        "score": score
    }


class MockTokenizer:
    """Deterministic tokenizer for offline tests.

    Ordinary words count as one token.
    Heavy words count as twelve tokens.
    One special token is added.
    """

    def __call__(self, text, **kwargs):

        assert kwargs.get("truncation") is False
        assert kwargs.get("add_special_tokens") is True

        n_tokens = sum(
            12 if word.startswith("heavy_") else 1
            for word in text.split()
        ) + 1

        return {
            "input_ids": [1] * n_tokens
        }


@pytest.fixture
def tokenizer():

    return MockTokenizer()


@pytest.fixture
def passages():

    return [
        passage(
            "P1",
            "Paris is the capital of France."
        )
    ]


@pytest.fixture
def mock_backend(monkeypatch, tokenizer):

    state = {
        "prediction": " Paris ",
        "calls": 0,
        "loads": 0
    }

    def mock_load(self):

        if self.is_loaded:
            return

        state["loads"] += 1

        self._tokenizer = tokenizer
        self._model = object()

    def mock_generate(self, prompt):

        state["calls"] += 1

        return {
            "prediction": state["prediction"],
            "latency_s": 0.1,

            "input_tokens": count_input_tokens(
                tokenizer, prompt
            ),

            "output_sequence_tokens": 3,
            "input_truncated": False,

            "model_id": self.config.model_id,
            "model_revision": self.config.model_revision,

            "model_configuration": (
                self.config.model_configuration
            ),

            "prompt_id": self.config.prompt_id,

            "decoding_strategy": (
                self.config.decoding_strategy
            ),

            "num_beams": self.config.num_beams,
            "device": self.config.device
        }

    monkeypatch.setattr(
        FlanT5Generator,
        "_ensure_loaded",
        mock_load
    )

    monkeypatch.setattr(
        FlanT5Generator,
        "_generate_text",
        mock_generate
    )

    return state


# --------------------------------------------------
# A. Configuration and interface
# --------------------------------------------------

def test_generator_protocol():

    generator = FlanT5Generator()

    assert isinstance(generator, Generator)


def test_lazy_initialization():

    generator = FlanT5Generator()

    assert not generator.is_loaded
    assert generator.last_generation_info is None


def test_default_configuration():

    config = GeneratorConfig()

    assert config.model_id == "google/flan-t5-base"
    assert config.max_input_tokens == 512
    assert config.max_new_tokens == 32
    assert config.seed == 20261124
    assert not config.do_sample


@pytest.mark.parametrize(
    "budget", [0, 50, 400]
)
def test_invalid_context_budget(budget):

    with pytest.raises(ValueError):

        GeneratorConfig(
            context_budget_words=budget
        )


def test_beam_configuration():

    config = GeneratorConfig(
        prompt_id="RAG_P6",
        decoding_strategy="Beam_5",
        num_beams=5
    )

    kwargs = FlanT5Generator(
        config
    )._generation_kwargs()

    assert kwargs["num_beams"] == 5
    assert kwargs["length_penalty"] == 1.0
    assert kwargs["early_stopping"] is False
    assert kwargs["do_sample"] is False


def test_invalid_beam_prompt():

    with pytest.raises(ValueError):

        GeneratorConfig(
            prompt_id="RAG_P1",
            decoding_strategy="Beam_5",
            num_beams=5
        )


# --------------------------------------------------
# B. Prompt registry
# --------------------------------------------------

@pytest.mark.parametrize(
    "prompt_id",
    ["CB_P5", "RAG_P1", "RAG_P2", "RAG_P6"]
)
def test_prompt_registry(prompt_id):

    spec = get_prompt(prompt_id)

    assert spec.prompt_id == prompt_id

    import hashlib

    assert hashlib.sha256(
        spec.template.encode("utf-8")
    ).hexdigest() == spec.template_sha256


@pytest.mark.parametrize(
    "prompt_id",
    ["RAG_P1", "RAG_P2", "RAG_P6"]
)
def test_contextual_prompt(prompt_id):

    context = "Paris is in France."

    prompt = build_prompt(
        prompt_id, QUESTION, context
    )

    assert QUESTION in prompt
    assert context in prompt


def test_closed_book_prompt():

    prompt = build_prompt(
        "CB_P5", QUESTION
    )

    assert QUESTION in prompt


def test_unknown_prompt():

    with pytest.raises(ValueError):

        get_prompt("INVALID")


# --------------------------------------------------
# C. Word and token budgets
# --------------------------------------------------

@pytest.mark.parametrize(
    "budget", [100, 200, 300]
)
def test_word_budget(budget):

    passages = [
        passage("P1", "word " * 400)
    ]

    prepared = prepare_context(
        passages, budget
    )

    assert prepared.actual_context_words == budget
    assert prepared.word_truncated
    assert prepared.passage_ids == ["P1"]


def test_ranked_passage_prefix():

    passages = [
        passage("FIRST", "alpha " * 60, 0.9),
        passage("SECOND", "beta " * 60, 0.8),
        passage("THIRD", "gamma " * 60, 0.7)
    ]

    original = deepcopy(passages)

    prepared = prepare_context(
        passages, 100
    )

    assert prepared.passage_ids == [
        "FIRST", "SECOND"
    ]

    assert len(
        prepared.passages[1]["text"].split()
    ) == 40

    assert passages == original


def test_token_overflow(tokenizer):

    prepared = prepare_model_input(
        QUESTION,
        [passage("P1", "heavy_word " * 400)],
        "RAG_P6",
        300,
        tokenizer
    )

    assert prepared.initial_input_tokens > 512
    assert prepared.input_tokens <= 512

    assert prepared.word_truncated
    assert prepared.token_truncated

    assert prepared.actual_context_words < 300


def test_no_unnecessary_truncation(
    tokenizer, passages
):

    prepared = prepare_model_input(
        QUESTION,
        passages,
        "RAG_P1",
        100,
        tokenizer
    )

    assert not prepared.context_truncated
    assert prepared.token_count_calls == 1


def test_closed_book_context(tokenizer):

    prepared = prepare_model_input(
        QUESTION,
        [],
        "CB_P5",
        0,
        tokenizer
    )

    assert prepared.actual_context_words == 0
    assert prepared.passage_ids == []
    assert not prepared.context_truncated


# --------------------------------------------------
# D. Public answer integration
# --------------------------------------------------

def test_contextual_answer(
    mock_backend, passages
):

    generator = FlanT5Generator()

    answer = generator.answer(
        QUESTION, passages
    )

    assert answer == "Paris"
    assert mock_backend["calls"] == 1

    info = generator.last_generation_info

    assert info["prediction"] == answer
    assert info["raw_prediction"] == " Paris "
    assert info["passage_ids"] == ["P1"]
    assert info["actual_context_words"] == 6
    assert info["context_words"] == 300

    json.dumps(info)


def test_closed_book_answer(mock_backend):

    generator = FlanT5Generator(
        GeneratorConfig(
            generation_mode="Closed-book",
            prompt_id="CB_P5",
            context_budget_words=0
        )
    )

    assert generator.answer(
        QUESTION, []
    ) == "Paris"

    info = generator.last_generation_info

    assert info["generation_mode"] == "Closed-book"
    assert info["context_words"] == 0
    assert info["passage_ids"] == []


@pytest.mark.parametrize(
    "raw,expected",
    [
        (" Paris ", "Paris"),
        ("Unknown" + chr(10), "Unknown"),
        ("london", "london"),
        ("The answer is Paris.", "The answer is Paris."),
        ("", ""),
        ("   ", ""),
        ("New  York", "New  York")
    ]
)
def test_output_cleaning(
    mock_backend, passages, raw, expected
):

    mock_backend["prediction"] = raw

    generator = FlanT5Generator()

    assert generator.answer(
        QUESTION, passages
    ) == expected

    assert (
        generator.last_generation_info[
            "empty_prediction"
        ] == (expected == "")
    )


def test_model_reuse(
    mock_backend, passages
):

    generator = FlanT5Generator()

    generator.answer(QUESTION, passages)
    generator.answer(QUESTION, passages)

    assert mock_backend["loads"] == 1
    assert mock_backend["calls"] == 2

    assert generator.last_generation_info[
        "model_loaded_before_call"
    ]


def test_empty_context_rejected(
    mock_backend
):

    generator = FlanT5Generator()

    with pytest.raises(ValueError):

        generator.answer(QUESTION, [])

    assert generator.last_generation_info is None
    assert mock_backend["calls"] == 0


def test_failure_clears_metadata(
    mock_backend, passages, monkeypatch
):

    generator = FlanT5Generator()

    generator.answer(QUESTION, passages)

    assert generator.last_generation_info is not None

    def fail(self, prompt):

        raise RuntimeError("Mock inference failure")

    monkeypatch.setattr(
        FlanT5Generator,
        "_generate_text",
        fail
    )

    with pytest.raises(RuntimeError):

        generator.answer(QUESTION, passages)

    assert generator.last_generation_info is None


def test_input_passages_unchanged(
    mock_backend, passages
):

    original = deepcopy(passages)

    generator = FlanT5Generator()

    generator.answer(QUESTION, passages)

    assert passages == original
