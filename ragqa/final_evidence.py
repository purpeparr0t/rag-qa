"""Final evaluation evidence assessment using annotated answer spans."""

from ragqa.evidence import context_coverage
from ragqa.interface import build_context
from ragqa.evaluation import is_abstention


EVIDENCE_FIELDS = (
    "retrieval_coverage",
    "word_coverage",
    "evidence_available",
    "evidence_loss_category",
    "false_abstention_proxy",
    "appropriate_abstention_proxy",
    "unsupported_answer_proxy",
    "exact_match_without_annotated_evidence",
)


def assess_final_evidence(
    question,
    passages,
    chunks,
    metadata,
    prediction,
    em,
):
    '''Assess evidence from actual generation metadata.

    No model loading or generation is performed.
    Gold annotations are used only for evaluation.
    '''

    if not isinstance(prediction, str):
        raise TypeError("Prediction must be a string.")

    if em not in (0, 1):
        raise ValueError("EM must be binary.")

    if metadata["prediction"] != prediction:
        raise ValueError("Prediction metadata mismatch.")

    mode = metadata["generation_mode"]

    if mode == "Closed-book":

        if (
            passages
            or metadata["passage_ids"]
            or metadata["actual_context_words"] != 0
            or metadata["context_words"] != 0
        ):
            raise ValueError("Invalid closed-book context.")

        result = {
            field: None
            for field in EVIDENCE_FIELDS
        }

        result["evidence_loss_category"] = "not_applicable"

        return result

    if mode != "Contextual":
        raise ValueError("Unknown generation mode.")

    if not passages:
        if (metadata["passage_ids"] or metadata["context_words"] <= 0
            or any(metadata[k] != 0 for k in ("original_context_words", "word_budget_context_words", "actual_context_words"))
            or any(metadata[k] for k in ("word_truncated", "token_truncated", "context_truncated"))
            or not 0 < metadata["input_tokens"] <= 512):
            raise ValueError("Invalid empty contextual metadata.")
        abstention = is_abstention(prediction)
        return {
            "retrieval_coverage": 0, "word_coverage": 0, "evidence_available": 0,
            "evidence_loss_category": "retrieval_miss",
            "false_abstention_proxy": 0,
            "appropriate_abstention_proxy": int(abstention),
            "unsupported_answer_proxy": int(not abstention and bool(prediction.strip())),
            "exact_match_without_annotated_evidence": int(em == 1),
        }

    ids = [p["passage_id"] for p in passages]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate passage IDs.")

    # Verify that ranked passage text matches the
    # annotated chunk used for span assessment.

    for passage in passages:

        pid = passage["passage_id"]

        if pid not in chunks:
            raise ValueError(f"Unknown chunk: {pid}")

        chunk = chunks[pid]

        if chunk["text"] != passage["text"]:
            raise ValueError(f"Chunk text mismatch: {pid}")

        if chunk["end_char"] - chunk["start_char"] != len(
            chunk["text"]
        ):
            raise ValueError(f"Invalid chunk offsets: {pid}")

    total_words = sum(
        len(p["text"].split())
        for p in passages
    )

    budget = metadata["context_words"]

    word_words = metadata["word_budget_context_words"]

    final_words = metadata["actual_context_words"]

    if not (
        0 < final_words <= word_words <= budget
        and word_words <= total_words
    ):
        raise ValueError("Invalid context word counts.")

    if metadata["original_context_words"] != total_words:
        raise ValueError("Original context size mismatch.")

    word_kept, word_truncated = build_context(
        passages,
        budget,
    )

    expected_word_words = sum(
        len(p["text"].split())
        for p in word_kept
    )

    if expected_word_words != word_words:
        raise ValueError("Word-budget context mismatch.")

    final_kept, _ = build_context(
        word_kept,
        final_words,
    )

    actual_ids = [
        p["passage_id"]
        for p in final_kept
    ]

    if actual_ids != metadata["passage_ids"]:
        raise ValueError("Retained passage alignment mismatch.")

    if bool(metadata["word_truncated"]) != word_truncated:
        raise ValueError("Word truncation mismatch.")

    token_truncated = final_words < word_words

    if bool(metadata["token_truncated"]) != token_truncated:
        raise ValueError("Token truncation mismatch.")

    if bool(metadata["context_truncated"]) != (
        word_truncated or token_truncated
    ):
        raise ValueError("Context truncation mismatch.")

    if not 0 < metadata["input_tokens"] <= 512:
        raise ValueError("Invalid input token count.")

    # Reuse the existing strict span-based implementation.

    retrieval = context_coverage(
        question,
        ids,
        chunks,
        total_words,
    )

    word = context_coverage(
        question,
        ids,
        chunks,
        budget,
    )

    final = context_coverage(
        question,
        ids,
        chunks,
        final_words,
    )

    for result in (retrieval, word, final):

        if result["span_check"] is False:
            raise ValueError(
                "Annotated spans disagree with covers_qids."
            )

    r = bool(retrieval["covered"])
    w = bool(word["covered"])
    f = bool(final["covered"])

    if not int(f) <= int(w) <= int(r):
        raise ValueError("Non-monotonic evidence coverage.")

    if not r:
        category = "retrieval_miss"

    elif not w:
        category = "word_budget_loss"

    elif not f:
        category = "token_budget_loss"

    else:
        category = "evidence_retained"

    abstention = is_abstention(prediction)

    empty = not bool(prediction.strip())

    return {
        "retrieval_coverage": int(r),
        "word_coverage": int(w),
        "evidence_available": int(f),
        "evidence_loss_category": category,
        "false_abstention_proxy": int(f and abstention),
        "appropriate_abstention_proxy": int(
            not f and abstention
        ),
        "unsupported_answer_proxy": int(
            not f and not abstention and not empty
        ),
        "exact_match_without_annotated_evidence": int(
            not f and em == 1
        ),
    }
