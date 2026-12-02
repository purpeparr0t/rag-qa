"""Automated tests for Track G evaluation and recovery."""

import json
import math
from dataclasses import replace

import pytest

from ragqa.evaluation import (
    load_answer_tune,
    evaluate_question,
    aggregate_results,
    run_evaluation,
    is_abstention,
    canonical_hash,
    validate_question,
)

from ragqa.generators.flan_t5 import GeneratorConfig

from ragqa.schema import (
    Question,
    PredictionRecord,
    RunMeta,
    read_jsonl,
)


class MockGenerator:

    def __init__(self, contextual=False):

        self.config = GeneratorConfig(
            generation_mode=(
                "Contextual" if contextual
                else "Closed-book"
            ),
            prompt_id=(
                "RAG_P1" if contextual
                else "CB_P5"
            ),
            context_budget_words=(
                100 if contextual else 0
            ),
        )

        self.name = self.config.model_id
        self.last_generation_info = None
        self.model_loading_info = {
            "mock": True
        }

        self.calls = 0
        self.fail_on_call = None
        self.override = {}

    def answer(self, question, passages):

        self.last_generation_info = None
        self.calls += 1

        if self.calls == self.fail_on_call:
            raise RuntimeError(
                "Simulated interruption"
            )

        predictions = {
            "Capital of France?": "Paris",
            "Capital of Bahrain?": "Manama city",
            "Capital of Japan?": "Unknown",
        }

        prediction = predictions.get(
            question, "Unknown"
        )

        words = sum(
            len(p["text"].split())
            for p in passages
        )

        self.last_generation_info = {
            "prediction": prediction,
            "raw_prediction": prediction,
            "generation_mode": (
                self.config.generation_mode
            ),
            "prompt_id": self.config.prompt_id,
            "context_words": (
                self.config.context_budget_words
            ),
            "actual_context_words": words,
            "passage_ids": [
                p["passage_id"] for p in passages
            ],
            "context_truncated": False,
            "word_truncated": False,
            "token_truncated": False,
            "input_tokens": 20,
            "latency_s": 0.25,
            "answer_latency_s": 0.30,
            "preparation_latency_s": 0.02,
            "model_loaded_before_call": (
                self.calls > 1
            ),
        }

        self.last_generation_info.update(
            self.override
        )

        return prediction


@pytest.fixture
def questions():

    return [
        Question(
            "S01", "Capital of France?",
            ["Paris"], [0], "synthetic-1"
        ),
        Question(
            "S02", "Capital of Bahrain?",
            ["Manama"], [0], "synthetic-2"
        ),
        Question(
            "S03", "Capital of Japan?",
            ["Tokyo"], [0], "synthetic-3"
        ),
    ]


def execute(
    tmp_path,
    questions,
    generator=None,
    run_id="mock",
    passages=None,
    resume=False,
    question_set="smoke",
):

    generator = (
        generator or MockGenerator()
    )

    return run_evaluation(
        generator=generator,
        questions=questions,
        passages_by_qid=passages or {},
        run_id=run_id,
        system=(
            "closed_book"
            if generator.config.generation_mode
            == "Closed-book"
            else "rag_mock"
        ),
        output_dir=tmp_path,
        question_set=question_set,
        resume=resume,
    )


# A. Metric integration

def test_exact_answer(questions):

    result = evaluate_question(
        MockGenerator(),
        questions[0], [],
        "single", "closed_book"
    )

    assert result["evaluation"]["em"] == 1
    assert result["evaluation"]["f1"] == 1
    assert result["evaluation"]["contains"] == 1


def test_partial_answer(questions):

    result = evaluate_question(
        MockGenerator(),
        questions[1], [],
        "single", "closed_book"
    )

    row = result["evaluation"]

    assert row["em"] == 0
    assert math.isclose(row["f1"], 2/3)
    assert row["contains"] == 1


def test_abstention_answer(questions):

    result = evaluate_question(
        MockGenerator(),
        questions[2], [],
        "single", "closed_book"
    )

    assert result["evaluation"]["abstention"]
    assert result["evaluation"]["em"] == 0


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Unknown", True),
        ("UNKNOWN!", True),
        ("I don't know", True),
        ("Paris", False),
        ("", False),
    ],
)
def test_abstention_normalization(
    answer, expected
):

    assert is_abstention(answer) == expected


def test_invalid_reference(questions):

    q = replace(questions[0], answers=[])

    with pytest.raises(ValueError):
        validate_question(q)


def test_empty_aggregation():

    with pytest.raises(ValueError):
        aggregate_results([])


# B. Metadata validation

@pytest.mark.parametrize(
    "override",
    [
        {"prediction": "Different"},
        {"prompt_id": "Invalid"},
        {"generation_mode": "Contextual"},
        {"context_words": 100},
        {"actual_context_words": 10},
        {"input_tokens": 513},
        {"input_tokens": 0},
        {"passage_ids": ["missing"]},
        {"latency_s": -1},
        {"latency_s": float("nan")},
    ],
)
def test_invalid_metadata(
    questions, override
):

    generator = MockGenerator()
    generator.override = override

    with pytest.raises(RuntimeError):

        evaluate_question(
            generator,
            questions[0], [],
            "single", "closed_book"
        )


# C. Output records

def test_aggregation(tmp_path, questions):

    summary = execute(tmp_path, questions)

    assert summary["n_questions"] == 3
    assert math.isclose(
        summary["mean_em"], 1/3
    )
    assert math.isclose(
        summary["mean_f1"], 5/9
    )
    assert math.isclose(
        summary["mean_contains"], 2/3
    )


def test_output_files(tmp_path, questions):

    execute(tmp_path, questions)

    suffixes = [
        ".predictions.jsonl",
        ".meta.jsonl",
        ".generation_details.jsonl",
        ".evaluation.csv",
        ".summary.json",
        ".checkpoint.json",
    ]

    assert all(
        (tmp_path / ("mock" + s)).is_file()
        for s in suffixes
    )


def test_prediction_roundtrip(
    tmp_path, questions
):

    execute(tmp_path, questions)

    records = list(read_jsonl(
        tmp_path / "mock.predictions.jsonl",
        PredictionRecord
    ))

    assert len(records) == 3

    assert [
        r.qid for r in records
    ] == [
        q.qid for q in questions
    ]


def test_runmeta_provenance(
    tmp_path, questions
):

    execute(tmp_path, questions)

    meta = list(read_jsonl(
        tmp_path / "mock.meta.jsonl",
        RunMeta
    ))[0]

    assert meta.schema_version == 1
    assert meta.config["source_hashes"]
    assert meta.config["environment"]["git_commit"]
    assert meta.config["model_loading_info"]["mock"]


# D. Checkpoint recovery

def test_resume(tmp_path, questions):

    generator = MockGenerator()
    generator.fail_on_call = 2

    with pytest.raises(RuntimeError):

        execute(
            tmp_path, questions,
            generator=generator
        )

    checkpoint = json.loads(
        (tmp_path / "mock.checkpoint.json")
        .read_text(encoding="utf-8")
    )

    assert len(checkpoint["results"]) == 1
    assert checkpoint["last_error"]["qid"] == "S02"

    resumed = MockGenerator()

    summary = execute(
        tmp_path, questions,
        generator=resumed,
        resume=True
    )

    assert resumed.calls == 2
    assert summary["n_questions"] == 3
    assert math.isclose(
        summary["mean_f1"], 5/9
    )


def test_resume_missing_checkpoint(
    tmp_path, questions
):

    with pytest.raises(FileNotFoundError):

        execute(
            tmp_path, questions,
            resume=True
        )


def test_duplicate_run_rejected(
    tmp_path, questions
):

    execute(tmp_path, questions)

    with pytest.raises(FileExistsError):
        execute(tmp_path, questions)


def test_changed_question_order(
    tmp_path, questions
):

    execute(tmp_path, questions)

    with pytest.raises(ValueError):

        execute(
            tmp_path,
            list(reversed(questions)),
            resume=True
        )


def test_corrupted_checkpoint_results(
    tmp_path, questions
):

    execute(tmp_path, questions)

    path = tmp_path / "mock.checkpoint.json"

    checkpoint = json.loads(
        path.read_text(encoding="utf-8")
    )

    checkpoint["results"][0][
        "evaluation"
    ]["f1"] = 0.25

    path.write_text(
        json.dumps(checkpoint),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="results integrity"
    ):

        execute(
            tmp_path, questions,
            resume=True
        )


def test_corrupted_checkpoint_identity(
    tmp_path, questions
):

    execute(tmp_path, questions)

    path = tmp_path / "mock.checkpoint.json"

    checkpoint = json.loads(
        path.read_text(encoding="utf-8")
    )

    checkpoint["identity"]["system"] = "changed"

    path.write_text(
        json.dumps(checkpoint),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="identity is corrupted"
    ):

        execute(
            tmp_path, questions,
            resume=True
        )


def test_inconsistent_checkpoint_score(
    tmp_path, questions
):

    execute(tmp_path, questions)

    path = tmp_path / "mock.checkpoint.json"

    checkpoint = json.loads(
        path.read_text(encoding="utf-8")
    )

    checkpoint["results"][0][
        "evaluation"
    ]["f1"] = 0.25

    checkpoint["results_sha256"] = (
        canonical_hash(checkpoint["results"])
    )

    path.write_text(
        json.dumps(checkpoint),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="score mismatch"
    ):

        execute(
            tmp_path, questions,
            resume=True
        )


# E. Dataset protection

def test_heldout_blocked(
    tmp_path, questions
):

    with pytest.raises(ValueError):

        execute(
            tmp_path, questions,
            question_set="test"
        )


def test_duplicate_questions(
    tmp_path, questions
):

    with pytest.raises(ValueError):

        execute(
            tmp_path,
            [questions[0], questions[0]]
        )


def test_question_outside_split(
    tmp_path, questions, monkeypatch
):

    monkeypatch.setattr(
        "ragqa.evaluation.load_answer_tune",
        lambda: [questions[0]]
    )

    with pytest.raises(
        ValueError,
        match="outside answer-tuning"
    ):

        execute(
            tmp_path,
            [questions[1]],
            question_set="answer_tune"
        )


def test_modified_question_content(
    tmp_path, questions, monkeypatch
):

    monkeypatch.setattr(
        "ragqa.evaluation.load_answer_tune",
        lambda: [questions[0]]
    )

    changed = replace(
        questions[0],
        question="Modified question"
    )

    with pytest.raises(
        ValueError,
        match="content differs"
    ):

        execute(
            tmp_path, [changed],
            question_set="answer_tune"
        )


# F. Contextual integration

def test_contextual_evaluation(
    tmp_path, questions
):

    passages = {
        "S01": [{
            "passage_id": "P01",
            "text": "Paris is the capital of France.",
            "score": 0.95,
        }]
    }

    summary = execute(
        tmp_path,
        [questions[0]],
        generator=MockGenerator(contextual=True),
        passages=passages
    )

    assert summary["mean_em"] == 1
    assert summary["mean_context_words"] == 6

    records = list(read_jsonl(
        tmp_path / "mock.predictions.jsonl",
        PredictionRecord
    ))

    assert records[0].passage_ids == ["P01"]
    assert records[0].context_words == 100


def test_contextual_empty_retrieval(
    tmp_path, questions
):

    with pytest.raises(ValueError):

        execute(
            tmp_path,
            [questions[0]],
            generator=MockGenerator(contextual=True),
            passages={"S01": []}
        )


def test_contextual_missing_mapping(
    tmp_path, questions
):

    with pytest.raises(ValueError):

        execute(
            tmp_path,
            questions,
            generator=MockGenerator(contextual=True)
        )


def test_closed_book_rejects_context(
    tmp_path, questions
):

    with pytest.raises(ValueError):

        execute(
            tmp_path,
            [questions[0]],
            passages={
                "S01": [{
                    "passage_id": "P01",
                    "text": "Paris",
                    "score": 1.0
                }]
            }
        )
