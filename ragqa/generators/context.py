"""Context preparation for the FLAN-T5 generator.

Uses the shared ranked-passage word-budget helper.
Token-budget enforcement is implemented separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..schema import Passage
from ..interface import build_context
from ..config import CONTEXT_BUDGETS_SWEEP


CONTEXT_SEPARATOR = "\n\n"


@dataclass
class PreparedContext:
    """Context and metadata after word-budget enforcement."""

    passages: list[Passage]
    context: str
    configured_budget_words: int
    original_context_words: int
    actual_context_words: int
    word_truncated: bool

    @property
    def passage_ids(self) -> list[str]:

        return [
            p["passage_id"]
            for p in self.passages
        ]


def count_context_words(
    passages: list[Passage]
) -> int:
    """Count whitespace-separated words."""

    return sum(
        len(p["text"].split())
        for p in passages
    )


def validate_passages(
    passages: list[Passage]
) -> None:
    """Validate retrieved passage structure."""

    if not isinstance(passages, list):
        raise TypeError("passages must be a list")

    for index, passage in enumerate(passages):

        if not isinstance(passage, dict):
            raise TypeError(
                f"Passage {index} must be a dictionary"
            )

        required = {
            "passage_id", "text", "score"
        }

        if not required.issubset(passage):
            raise ValueError(
                f"Passage {index} has missing fields"
            )

        passage_id = passage["passage_id"]
        text = passage["text"]
        score = passage["score"]

        if not isinstance(passage_id, str):
            raise TypeError(
                "passage_id must be a string"
            )

        if not passage_id.strip():
            raise ValueError(
                "passage_id must not be empty"
            )

        if not isinstance(text, str):
            raise TypeError(
                "Passage text must be a string"
            )

        if not text.strip():
            raise ValueError(
                "Passage text must not be empty"
            )

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
        ):
            raise TypeError(
                "Passage score must be numeric"
            )

        if not isfinite(score):
            raise ValueError(
                "Passage score must be finite"
            )


def prepare_context(
    passages: list[Passage],
    budget_words: int
) -> PreparedContext:
    """Prepare ranked contextual input.

    Applies the configured word budget without
    modifying the original retrieved passages.

    An empty passage list produces empty context.
    Generation-mode selection is handled separately.
    """

    if type(budget_words) is not int:
        raise TypeError(
            "budget_words must be an integer"
        )

    if budget_words not in CONTEXT_BUDGETS_SWEEP:
        raise ValueError(
            f"Unsupported context budget: {budget_words}"
        )

    validate_passages(passages)

    original_words = count_context_words(
        passages
    )

    retained, truncated = build_context(
        passages,
        budget_words
    )

    # Avoid sharing mutable dictionaries with retriever.
    retained = [
        dict(p)
        for p in retained
    ]

    context = CONTEXT_SEPARATOR.join(
        p["text"]
        for p in retained
    )

    actual_words = count_context_words(
        retained
    )

    if actual_words > budget_words:
        raise RuntimeError(
            "Context exceeds configured word budget"
        )

    return PreparedContext(
        passages=retained,
        context=context,
        configured_budget_words=budget_words,
        original_context_words=original_words,
        actual_context_words=actual_words,
        word_truncated=truncated
    )


# ==================================================
# Model input preparation and token-budget enforcement
# ==================================================

from .prompts import build_prompt, get_prompt
from typing import Any


@dataclass
class PreparedModelInput:
    """Final prompt and context preparation metadata."""

    prompt_id: str
    prompt: str
    passages: list[Passage]
    context: str

    configured_budget_words: int
    original_context_words: int
    word_budget_context_words: int
    actual_context_words: int

    initial_input_tokens: int
    input_tokens: int
    max_input_tokens: int

    word_truncated: bool
    token_truncated: bool

    token_count_calls: int
    preparation_latency_s: float

    @property
    def passage_ids(self) -> list[str]:

        return [
            p["passage_id"]
            for p in self.passages
        ]

    @property
    def context_truncated(self) -> bool:

        return (
            self.word_truncated
            or self.token_truncated
        )

    @property
    def removed_context_words(self) -> int:

        return (
            self.original_context_words
            - self.actual_context_words
        )


def count_input_tokens(
    tokenizer: Any,
    prompt: str
) -> int:
    """Count complete input tokens without truncation."""

    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")

    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    encoded = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    return len(encoded["input_ids"])


def prepare_model_input(
    question: str,
    passages: list[Passage],
    prompt_id: str,
    budget_words: int,
    tokenizer: Any,
    max_input_tokens: int = 512,
    *, allow_empty_context: bool = False
) -> PreparedModelInput:
    """Prepare model input without silently truncating
    questions or prompt instructions.

    Contextual overflow is resolved by reducing the
    ranked context prefix one word at a time.
    """

    from time import perf_counter

    started = perf_counter()

    if not isinstance(question, str):
        raise TypeError("question must be a string")

    if not question.strip():
        raise ValueError("question must not be empty")

    if type(max_input_tokens) is not int:
        raise TypeError(
            "max_input_tokens must be an integer"
        )

    if max_input_tokens != 512:
        raise ValueError(
            "Configured input limit must be 512"
        )

    if type(budget_words) is not int:
        raise TypeError(
            "budget_words must be an integer"
        )

    validate_passages(passages)

    spec = get_prompt(prompt_id)

    # ----------------------------------------------
    # Closed-book input
    # ----------------------------------------------

    if spec.generation_mode == "Closed-book":

        if passages:
            raise ValueError(
                "Closed-book input requires no passages"
            )

        if budget_words != 0:
            raise ValueError(
                "Closed-book input requires zero word budget"
            )

        prompt = build_prompt(
            prompt_id,
            question
        )

        n_tokens = count_input_tokens(
            tokenizer,
            prompt
        )

        if n_tokens > max_input_tokens:
            raise ValueError(
                "Closed-book prompt exceeds token limit"
            )

        return PreparedModelInput(
            prompt_id=prompt_id,
            prompt=prompt,
            passages=[],
            context="",
            configured_budget_words=0,
            original_context_words=0,
            word_budget_context_words=0,
            actual_context_words=0,
            initial_input_tokens=n_tokens,
            input_tokens=n_tokens,
            max_input_tokens=max_input_tokens,
            word_truncated=False,
            token_truncated=False,
            token_count_calls=1,
            preparation_latency_s=(
                perf_counter() - started
            )
        )

    # ----------------------------------------------
    # Contextual input
    # ----------------------------------------------

    if spec.generation_mode != "Contextual":
        raise ValueError(
            "Unsupported generation mode"
        )

    prepared = prepare_context(
        passages,
        budget_words
    )

    if not prepared.context.strip() and not (allow_empty_context and not passages):
        raise ValueError(
            "Contextual input requires nonempty context"
        )

    retained = [
        dict(p)
        for p in prepared.passages
    ]

    context = prepared.context

    prompt = build_prompt(
        prompt_id,
        question,
        context,
        allow_empty_context=allow_empty_context
    )

    initial_tokens = count_input_tokens(
        tokenizer,
        prompt
    )

    current_tokens = initial_tokens
    calls = 1

    current_words = (
        prepared.actual_context_words
    )

    # ----------------------------------------------
    # Deterministic ranked-prefix reduction
    # ----------------------------------------------

    while current_tokens > max_input_tokens:

        current_words -= 1

        if current_words <= 0:
            raise ValueError(
                "No nonempty context fits the token limit"
            )

        retained, _ = build_context(
            prepared.passages,
            current_words
        )

        retained = [
            dict(p)
            for p in retained
        ]

        context = CONTEXT_SEPARATOR.join(
            p["text"]
            for p in retained
        )

        prompt = build_prompt(
            prompt_id,
            question,
            context
        )

        current_tokens = count_input_tokens(
            tokenizer,
            prompt
        )

        calls += 1

    actual_words = count_context_words(
        retained
    )

    token_truncated = (
        actual_words
        < prepared.actual_context_words
    )

    return PreparedModelInput(
        prompt_id=prompt_id,
        prompt=prompt,
        passages=retained,
        context=context,

        configured_budget_words=budget_words,

        original_context_words=(
            prepared.original_context_words
        ),

        word_budget_context_words=(
            prepared.actual_context_words
        ),

        actual_context_words=actual_words,

        initial_input_tokens=initial_tokens,
        input_tokens=current_tokens,
        max_input_tokens=max_input_tokens,

        word_truncated=prepared.word_truncated,
        token_truncated=token_truncated,

        token_count_calls=calls,

        preparation_latency_s=(
            perf_counter() - started
        )
    )
