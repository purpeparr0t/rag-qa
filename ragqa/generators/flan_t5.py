"""FLAN-T5 generator for the ITCIS714 RAG QA project.

Track G implementation.
Compatible with shared interface and schema version 1.

Development stage: G3.2.3
Configuration and initialization.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..schema import Passage
from ..config import (
    SEED,
    GEN_MODEL,
    GEN_MODEL_FALLBACK,
    CONTEXT_BUDGETS_SWEEP,
)


# Generator-specific development settings
MODEL_REVISION = (
    "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
)

MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 32

CLOSED_BOOK_PROMPT = "CB_P5"

CONTEXTUAL_PROMPTS = (
    "RAG_P1",
    "RAG_P2",
    "RAG_P6",
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Immutable configuration for one generator candidate."""

    model_id: str = GEN_MODEL
    model_revision: str | None = MODEL_REVISION
    model_configuration: str = "Original"

    generation_mode: str = "Contextual"
    prompt_id: str = "RAG_P1"

    decoding_strategy: str = "Greedy"
    num_beams: int = 1

    context_budget_words: int = 300

    max_input_tokens: int = MAX_INPUT_TOKENS
    max_new_tokens: int = MAX_NEW_TOKENS

    do_sample: bool = False
    num_return_sequences: int = 1

    seed: int = SEED
    device: str = "cpu"

    def __post_init__(self):

        if self.model_id not in (
            GEN_MODEL,
            GEN_MODEL_FALLBACK
        ):
            raise ValueError("Unsupported generator model.")

        if (
            self.model_id == GEN_MODEL
            and self.model_revision != MODEL_REVISION
        ):
            raise ValueError(
                "Primary model revision must match G2."
            )

        if (
            self.model_id == GEN_MODEL_FALLBACK
            and (
                not self.model_revision
                or self.model_revision == MODEL_REVISION
            )
        ):
            raise ValueError(
                "Fallback requires its own verified revision."
            )

        if self.model_configuration != "Original":
            raise ValueError(
                "Unsupported model configuration."
            )

        if self.generation_mode not in (
            "Closed-book",
            "Contextual"
        ):
            raise ValueError("Invalid generation mode.")

        if self.generation_mode == "Closed-book":

            if self.prompt_id != CLOSED_BOOK_PROMPT:
                raise ValueError(
                    "Invalid closed-book prompt."
                )

            if self.context_budget_words != 0:
                raise ValueError(
                    "Closed-book context budget must be zero."
                )

            if self.decoding_strategy != "Greedy":
                raise ValueError(
                    "Closed-book requires greedy decoding."
                )

        else:

            if self.prompt_id not in CONTEXTUAL_PROMPTS:
                raise ValueError(
                    "Invalid contextual prompt."
                )

            if (
                self.context_budget_words
                not in CONTEXT_BUDGETS_SWEEP
            ):
                raise ValueError(
                    "Unsupported context budget."
                )

        expected_beams = {
            "Greedy": 1,
            "Beam_5": 5
        }

        if self.decoding_strategy not in expected_beams:
            raise ValueError(
                "Unsupported decoding strategy."
            )

        if (
            self.num_beams
            != expected_beams[self.decoding_strategy]
        ):
            raise ValueError(
                "Decoding strategy and beam count disagree."
            )

        if (
            self.decoding_strategy == "Beam_5"
            and self.prompt_id != "RAG_P6"
        ):
            raise ValueError(
                "Beam_5 is retained only for RAG_P6."
            )

        if self.max_input_tokens != MAX_INPUT_TOKENS:
            raise ValueError(
                "Input token limit must be 512."
            )

        if self.max_new_tokens != MAX_NEW_TOKENS:
            raise ValueError(
                "Output token limit must be 32."
            )

        if self.do_sample:
            raise ValueError(
                "Sampling is disabled for this experiment."
            )

        if self.num_return_sequences != 1:
            raise ValueError(
                "Exactly one answer is required."
            )

        if self.seed != SEED:
            raise ValueError(
                "Seed must match the project configuration."
            )

        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("Unsupported device.")


class FlanT5Generator:
    """FLAN-T5 implementation of the Generator protocol."""

    def __init__(
        self,
        config: GeneratorConfig | None = None
    ):

        self.config = (
            config
            if config is not None
            else GeneratorConfig()
        )

        self.name = self.config.model_id

        # Lazy model initialization
        self._model = None
        self._tokenizer = None

        # Metadata from the latest successful generation
        self.last_generation_info = None
        self.model_loading_info = None
        self.allow_empty_context = False

    @property
    def is_loaded(self) -> bool:
        """Whether model and tokenizer are available."""

        return (
            self._model is not None
            and self._tokenizer is not None
        )


    def _validate_device(self):
        """Validate the configured inference device."""

        import torch

        device = self.config.device

        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested but is unavailable."
                )

        if device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError(
                    "MPS was requested but is unavailable."
                )

        return torch.device(device)

    def _ensure_loaded(self) -> None:
        """Load the pinned model and tokenizer once.

        Loading failures are propagated to the caller.
        No automatic model fallback is performed.
        """

        if self.is_loaded:
            return

        import time

        from transformers import (
            AutoTokenizer,
            AutoModelForSeq2SeqLM,
        )

        device = self._validate_device()

        started = time.perf_counter()

        # Keep objects local until loading succeeds
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
        )

        model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
            use_safetensors=True,
        )

        model = model.to(device)
        model.eval()

        loading_latency = (
            time.perf_counter() - started
        )

        loading_info = {
            "model_id": self.config.model_id,
            "requested_revision": (
                self.config.model_revision
            ),
            "resolved_model_revision": getattr(
                model.config,
                "_commit_hash",
                None,
            ),
            "model_configuration": (
                self.config.model_configuration
            ),
            "model_class": type(model).__name__,
            "tokenizer_class": type(tokenizer).__name__,
            "device": str(device),
            "model_loading_latency_s": loading_latency,
            "parameter_count": sum(
                p.numel()
                for p in model.parameters()
            ),
            "model_training_mode": model.training,
            "tie_word_embeddings": getattr(
                model.config,
                "tie_word_embeddings",
                None,
            ),
        }

        # Publish state only after successful loading
        self._tokenizer = tokenizer
        self._model = model
        self.model_loading_info = loading_info


    def _generation_kwargs(self) -> dict:
        """Return deterministic decoding parameters."""

        kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "num_beams": self.config.num_beams,
            "do_sample": self.config.do_sample,
            "num_return_sequences": (
                self.config.num_return_sequences
            ),
        }

        if self.config.num_beams > 1:

            kwargs.update({
                "length_penalty": 1.0,
                "early_stopping": False,
            })

        return kwargs

    def _synchronize_device(self) -> None:
        """Synchronize accelerator operations for timing."""

        import torch

        if self.config.device == "cuda":
            torch.cuda.synchronize()

        elif self.config.device == "mps":
            torch.mps.synchronize()

    def _generate_text(self, prompt: str) -> dict:
        """Generate one answer from a prepared prompt.

        This method does not construct prompts or
        apply context budgets.

        Latency includes model generation and decoding,
        but excludes model loading and tokenization.
        """

        import time
        import torch

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        # Load model only when required
        self._ensure_loaded()

        tokenizer = self._tokenizer
        model = self._model

        # Tokenize without automatic truncation
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=True,
        )

        input_tokens = int(
            inputs["input_ids"].shape[-1]
        )

        if input_tokens > self.config.max_input_tokens:

            raise ValueError(
                f"Prompt contains {input_tokens} tokens; "
                f"maximum is "
                f"{self.config.max_input_tokens}."
            )

        # Move model inputs to the configured device
        inputs = {
            key: value.to(self.config.device)
            for key, value in inputs.items()
        }

        generation_kwargs = self._generation_kwargs()

        # Synchronize before starting latency measurement
        self._synchronize_device()

        started = time.perf_counter()

        with torch.inference_mode():

            output_ids = model.generate(
                **inputs,
                **generation_kwargs,
            )

        prediction = tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
        )

        self._synchronize_device()

        latency_s = time.perf_counter() - started

        output_sequence_tokens = int(
            output_ids[0].shape[-1]
        )

        return {
            "prediction": prediction,
            "latency_s": latency_s,
            "input_tokens": input_tokens,
            "output_sequence_tokens": (
                output_sequence_tokens
            ),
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
            "device": self.config.device,
        }

    def answer(
        self,
        question: str,
        passages: list[Passage]
    ) -> str:
        """Generate one answer and record run metadata.

        The configured experimental mode is preserved.
        Metadata is published only after successful
        generation. This instance is intended for
        sequential, not concurrent, inference.
        """

        from time import perf_counter

        from .context import (
            prepare_model_input,
            validate_passages
        )

        # Prevent stale metadata after failed calls.
        self.last_generation_info = None

        started = perf_counter()

        if not isinstance(question, str):
            raise TypeError(
                "Question must be a string."
            )

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        validate_passages(passages)

        mode = self.config.generation_mode

        if mode == "Closed-book" and passages:
            raise ValueError(
                "Closed-book generation requires "
                "an empty passage list."
            )

        if mode == "Contextual" and not passages and not self.allow_empty_context:
            raise ValueError(
                "Contextual generation requires "
                "retrieved passages."
            )

        # Load model and tokenizer only when needed.
        previously_loaded = self.is_loaded

        loading_started = perf_counter()

        self._ensure_loaded()

        loading_call_latency_s = (
            perf_counter() - loading_started
        )

        # Prepare the complete model input.
        prepared = prepare_model_input(
            question=question,
            passages=passages,
            prompt_id=self.config.prompt_id,
            budget_words=(
                self.config.context_budget_words
            ),
            tokenizer=self._tokenizer,
            max_input_tokens=(
                self.config.max_input_tokens
            ),
            allow_empty_context=self.allow_empty_context
        )

        # Generate without automatic input truncation.
        generated = self._generate_text(
            prepared.prompt
        )

        if generated["input_tokens"] != (
            prepared.input_tokens
        ):
            raise RuntimeError(
                "Prepared and generated token "
                "counts disagree."
            )

        raw_prediction = generated["prediction"]

        if not isinstance(raw_prediction, str):
            raise TypeError(
                "Generated prediction must be a string."
            )

        # Minimal cleaning preserves model behavior.
        prediction = raw_prediction.strip()

        metadata = {
            **generated,

            "generation_mode": mode,
            "seed": self.config.seed,

            "raw_prediction": raw_prediction,
            "prediction": prediction,

            "output_cleaning_changed": (
                prediction != raw_prediction
            ),

            "empty_prediction": (
                prediction == ""
            ),

            "context_words": (
                prepared.configured_budget_words
            ),

            "configured_budget_words": (
                prepared.configured_budget_words
            ),

            "original_context_words": (
                prepared.original_context_words
            ),

            "word_budget_context_words": (
                prepared.word_budget_context_words
            ),

            "actual_context_words": (
                prepared.actual_context_words
            ),

            "removed_context_words": (
                prepared.removed_context_words
            ),

            "passage_ids": prepared.passage_ids,

            "word_truncated": (
                prepared.word_truncated
            ),

            "token_truncated": (
                prepared.token_truncated
            ),

            "context_truncated": (
                prepared.context_truncated
            ),

            "initial_input_tokens": (
                prepared.initial_input_tokens
            ),

            "input_tokens": prepared.input_tokens,

            "max_input_tokens": (
                prepared.max_input_tokens
            ),

            "max_new_tokens": (
                self.config.max_new_tokens
            ),

            "token_count_calls": (
                prepared.token_count_calls
            ),

            "preparation_latency_s": (
                prepared.preparation_latency_s
            ),

            "model_loaded_before_call": (
                previously_loaded
            ),

            "model_loading_call_latency_s": (
                loading_call_latency_s
            ),

            "answer_latency_s": (
                perf_counter() - started
            )
        }

        # Publish metadata only after success.
        self.last_generation_info = metadata

        return prediction
