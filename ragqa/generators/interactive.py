"""Interactive FLAN-T5 adapter for the demo and CLI.

Formal experiments continue to use FlanT5Generator directly.
Defaults follow the frozen final system S05 (C08): RAG_P6, 200-word budget, greedy.
RAG_P1 stays selectable so the demo can show S04 next to S05.
"""

from dataclasses import replace
from threading import RLock

from .flan_t5 import FlanT5Generator, GeneratorConfig
from ..interface import build_context

FINAL_PROMPT = "RAG_P6"       # C08, frozen in D28
FINAL_BUDGET_WORDS = 200      # C08
DEMO_PROMPTS = ("RAG_P6", "RAG_P1")


class InteractiveFlanT5Generator:

    name = "interactive-flan-t5"

    def __init__(self):
        self._base = FlanT5Generator()
        self._lock = RLock()

    def generate_interactive(
        self,
        question,
        passages,
        *,
        closed_book=False,
        budget_words=FINAL_BUDGET_WORDS,
        prompt_id=FINAL_PROMPT
    ):
        with self._lock:

            if closed_book:
                if passages:
                    raise ValueError(
                        "Closed-book requires no passages."
                    )

                cfg = replace(
                    self._base.config,
                    generation_mode="Closed-book",
                    prompt_id="CB_P5",
                    context_budget_words=0
                )

            else:
                if budget_words not in (100, 200, 300):
                    raise ValueError(
                        "Unsupported context budget."
                    )

                if prompt_id not in DEMO_PROMPTS:
                    raise ValueError(
                        "Unsupported prompt for the demo."
                    )

                if not passages:
                    return {
                        "answer": "No passages retrieved.",
                        "context": [],
                        "truncated": False,
                        "generation_info": None
                    }

                cfg = replace(
                    self._base.config,
                    generation_mode="Contextual",
                    prompt_id=prompt_id,
                    context_budget_words=budget_words
                )

            self._base._ensure_loaded()

            generator = FlanT5Generator(cfg)

            # Reuse the loaded model and tokenizer.
            generator._model = self._base._model
            generator._tokenizer = self._base._tokenizer

            generator.model_loading_info = dict(
                self._base.model_loading_info
            )

            answer = generator.answer(
                question,
                passages
            )

            info = dict(generator.last_generation_info)

            if closed_book:
                context = []
            else:
                word_context, _ = build_context(
                    passages,
                    cfg.context_budget_words
                )

                context, _ = build_context(
                    word_context,
                    info["actual_context_words"]
                )

            context = [dict(p) for p in context]

            if sum(
                len(p["text"].split())
                for p in context
            ) != info["actual_context_words"]:
                raise RuntimeError(
                    "Context word-count mismatch."
                )

            if [
                p["passage_id"] for p in context
            ] != info["passage_ids"]:
                raise RuntimeError(
                    "Context reconstruction mismatch."
                )

            return {
                "answer": answer,
                "context": context,
                "truncated": info["context_truncated"],
                "generation_info": info
            }

    def answer(self, question, passages):
        result = self.generate_interactive(
            question,
            passages,
            closed_book=not passages
        )
        return result["answer"]
