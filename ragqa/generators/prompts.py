"""Centralized prompt registry for the FLAN-T5 generator.

Templates recovered from the verified G2.6 candidate
configuration registry.

These are candidate prompts, not a final selected
generator configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
import hashlib


@dataclass(frozen=True)
class PromptSpec:
    """Immutable definition of a candidate prompt."""

    prompt_id: str
    generation_mode: str
    template: str
    template_sha256: str


_PROMPT_DATA = {'CB_P5': {'generation_mode': 'Closed-book',
           'template': 'Give a concise and factually correct answer. Question: '
                       '{question} Answer:',
           'template_sha256': '42f98c478ff1bcccb928e63cc980b55f0c7fe54a9b60ac8ef16f7f8d52e223fa'},
 'RAG_P1': {'generation_mode': 'Contextual',
            'template': 'Answer the question from the context. Context: {context} '
                        'Question: {question}',
            'template_sha256': '5f837fb0267b63aa737cecf004a151ee8a2d68d1d107458f45e744ad99234ce0'},
 'RAG_P2': {'generation_mode': 'Contextual',
            'template': 'Context: {context}\nQuestion: {question}\nAnswer:',
            'template_sha256': 'bbd48cf6f1b9f61f3a97668b3d01fd6bcfbd2153a319a84c9231d15c20f045c1'},
 'RAG_P6': {'generation_mode': 'Contextual',
            'template': 'Answer the question using only the context. If the answer is '
                        "not provided in the context, respond with 'Unknown'. Return a "
                        'short answer. Context: {context}\n'
                        'Question: {question}\n'
                        'Answer:',
            'template_sha256': 'ae9d0bd82fc516a3167b755b2513705f6cd731755f48c51a62c9d0eaf493f8b9'}}

PROMPT_REGISTRY: Mapping[str, PromptSpec] = MappingProxyType({
    prompt_id: PromptSpec(
        prompt_id=prompt_id,
        generation_mode=entry["generation_mode"],
        template=entry["template"],
        template_sha256=entry["template_sha256"]
    )
    for prompt_id, entry in _PROMPT_DATA.items()
})

del _PROMPT_DATA


def get_prompt(prompt_id: str) -> PromptSpec:
    """Return a registered prompt or reject an unknown ID."""

    if prompt_id not in PROMPT_REGISTRY:
        raise ValueError(
            f"Unknown prompt ID: {prompt_id}"
        )

    return PROMPT_REGISTRY[prompt_id]


def verify_prompt_integrity() -> bool:
    """Verify the SHA-256 checksum of every template."""

    return all(
        hashlib.sha256(
            spec.template.encode("utf-8")
        ).hexdigest() == spec.template_sha256
        for spec in PROMPT_REGISTRY.values()
    )


def build_prompt(
    prompt_id: str,
    question: str,
    context: str = "",
    *, allow_empty_context: bool = False
) -> str:
    """Construct a prompt using an exact registered template.

    Closed-book prompts require an empty context.
    Contextual prompts require a nonempty context.

    Input text is preserved without normalization,
    truncation, or automatic whitespace correction.
    """

    if not isinstance(prompt_id, str):
        raise TypeError("prompt_id must be a string")

    if not isinstance(question, str):
        raise TypeError("question must be a string")

    if not isinstance(context, str):
        raise TypeError("context must be a string")

    if not question.strip():
        raise ValueError("question must not be empty")

    spec = get_prompt(prompt_id)

    if spec.generation_mode == "Closed-book":

        if context != "":
            raise ValueError(
                "Closed-book prompts require empty context"
            )

        return spec.template.format(
            question=question
        )

    if spec.generation_mode == "Contextual":

        if not context.strip() and not (allow_empty_context and context == ""):
            raise ValueError(
                "Contextual prompts require nonempty context"
            )

        return spec.template.format(
            question=question,
            context=context
        )

    raise ValueError(
        f"Unsupported generation mode: "
        f"{spec.generation_mode}"
    )
