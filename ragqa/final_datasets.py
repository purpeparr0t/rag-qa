"""Controlled dataset loading for final evaluation."""

from dataclasses import asdict
from pathlib import Path

from ragqa import config
from ragqa.schema import Question, read_jsonl
from ragqa.evaluation import (
    canonical_hash,
    file_hash,
    validate_question,
)

TEST_SPLIT_IDS_SHA256 = 'abb3ccf703984ac927b040c797df08b08e48125cb8fca8e8bff5d064fbaef84d'

def split_ids_hash(path):
    return canonical_hash([line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()])

FINAL_DATASETS = {
    "test": {
        "questions_file": "questions_dev.jsonl",
        "source": "squad",
        "expected_count": 500,
    },
    "own": {
        "questions_file": "questions_own.jsonl",
        "source": "own",
        "expected_count": None,
    },
}


def load_final_dataset(
    question_set,
    approved_dataset,
    *,
    authorized=False,
    processed_dir=None,
    splits_dir=None,
):
    """Load records matching an approved dataset manifest."""

    if authorized is not True:
        raise PermissionError(
            "Final dataset loading is not authorized."
        )

    if question_set not in FINAL_DATASETS:
        raise ValueError("Unsupported final dataset.")

    spec = FINAL_DATASETS[question_set]

    processed = Path(
        processed_dir or config.DATA_PROCESSED
    )

    splits = Path(
        splits_dir or config.DATA_SPLITS
    )

    split_path = splits / f"{question_set}.txt"

    question_path = (
        processed / spec["questions_file"]
    )

    if approved_dataset["question_set"] != question_set:
        raise ValueError("Dataset identity mismatch.")

    split_hash = split_ids_hash(split_path)

    if split_hash != approved_dataset["split_ids_sha256"]:
        raise ValueError("Split hash mismatch.")

    if (
        question_set == "test"
        and split_hash != TEST_SPLIT_IDS_SHA256
    ):
        raise ValueError(
            "Original test split has changed."
        )

    if (
        file_hash(question_path)
        != approved_dataset["questions_file_sha256"]
    ):
        raise ValueError("Question file hash mismatch.")

    qids = [
        line.strip()
        for line in split_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    expected_count = approved_dataset["n_questions"]

    if expected_count <= 0:
        raise ValueError("Invalid question count.")

    if len(qids) != expected_count:
        raise ValueError("Question count mismatch.")

    if len(set(qids)) != len(qids):
        raise ValueError("Duplicate split IDs.")

    if (
        spec["expected_count"] is not None
        and len(qids) != spec["expected_count"]
    ):
        raise ValueError("Unexpected dataset size.")

    if question_set == "test":

        for name in ("retrieval_tune", "answer_tune"):

            tuning_ids = set(
                (splits / f"{name}.txt")
                .read_text(encoding="utf-8")
                .split()
            )

            if tuning_ids.intersection(qids):
                raise ValueError(
                    f"Overlap with {name}."
                )

    selected_ids = set(qids)
    selected = {}

    for record in read_jsonl(question_path):

        if record["qid"] not in selected_ids:
            continue

        q = Question(**record)

        validate_question(q)

        if q.source != spec["source"]:
            raise ValueError("Question source mismatch.")

        if q.qid in selected:
            raise ValueError("Duplicate question record.")

        if len(q.answers) != len(q.answer_starts):
            raise ValueError("Answer offset mismatch.")

        selected[q.qid] = q

    if set(selected) != selected_ids:
        raise ValueError("Missing approved questions.")

    questions = [selected[qid] for qid in qids]

    return questions


def dataset_identity(questions):

    return canonical_hash(
        [asdict(q) for q in questions]
    )
