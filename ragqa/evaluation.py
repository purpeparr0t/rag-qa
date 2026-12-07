"""Track G: reusable answer-generation evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from ragqa import config
from ragqa.env import versions, machine_label
from ragqa.metrics import normalize_answer, score
from ragqa.schema import (
    Question,
    PredictionRecord,
    RunMeta,
    write_jsonl,
)

ABSTENTION_ANSWERS = frozenset(
    normalize_answer(answer)
    for answer in [
        "Unknown",
        "Unanswerable",
        "I don't know",
        "Cannot answer",
        "Not enough information",
        "Insufficient information",
        "Not provided in the context",
        "Not mentioned in the context",
    ]
)

ANSWER_TUNE_SHA256 = (
    "0154ceaf875160eb55629d187f6e086582"
    "163361802a86839798d5efa3e43e5e"
)


def canonical_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def file_hash(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            value,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(temporary, path)


def load_answer_tune(
    processed_dir=None,
    splits_dir=None,
):
    """Load only approved answer-tuning records."""

    processed_dir = Path(
        processed_dir or config.DATA_PROCESSED
    )

    splits_dir = Path(
        splits_dir or config.DATA_SPLITS
    )

    split_path = splits_dir / "answer_tune.txt"

    if file_hash(split_path) != ANSWER_TUNE_SHA256:
        raise ValueError(
            "Answer-tuning split integrity failure."
        )

    qids = [
        line.strip()
        for line in split_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if (
        len(qids) != config.N_ANSWER_TUNE
        or len(set(qids)) != len(qids)
    ):
        raise ValueError(
            "Invalid answer-tuning split."
        )

    selected_ids = set(qids)
    selected = {}

    with (
        processed_dir / "questions_dev.jsonl"
    ).open(encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["qid"] not in selected_ids:
                continue

            q = Question(**record)

            if q.qid in selected:
                raise ValueError(
                    f"Duplicate question: {q.qid}"
                )

            validate_question(q)
            selected[q.qid] = q

    if set(selected) != selected_ids:
        raise ValueError(
            "Missing answer-tuning records."
        )

    return [selected[qid] for qid in qids]


def validate_question(q):

    if not isinstance(q, Question):
        raise TypeError("Expected Question record.")

    if not isinstance(q.qid, str) or not q.qid.strip():
        raise ValueError("Invalid question ID.")

    if (
        not isinstance(q.question, str)
        or not q.question.strip()
    ):
        raise ValueError("Empty question.")

    if not isinstance(q.answers, list) or not q.answers:
        raise ValueError("Missing reference answers.")

    if any(
        not isinstance(a, str)
        or not normalize_answer(a)
        for a in q.answers
    ):
        raise ValueError("Invalid reference answer.")


def is_abstention(prediction):
    return (
        normalize_answer(prediction)
        in ABSTENTION_ANSWERS
    )


def evaluate_question(
    generator,
    question,
    passages,
    run_id,
    system,
):
    """Evaluate one question using prepared passages."""

    validate_question(question)

    if not isinstance(passages, list):
        raise TypeError("Passages must be a list.")

    started = perf_counter()

    prediction = generator.answer(
        question.question,
        passages,
    )

    evaluation_call_latency_s = (
        perf_counter() - started
    )

    if not isinstance(prediction, str):
        raise TypeError(
            "Generator must return a string."
        )

    metadata = generator.last_generation_info

    if not isinstance(metadata, dict):
        raise RuntimeError(
            "Missing generation metadata."
        )

    if metadata["prediction"] != prediction:
        raise RuntimeError(
            "Prediction and metadata disagree."
        )

    if (
        metadata["prompt_id"]
        != generator.config.prompt_id
    ):
        raise RuntimeError("Prompt ID mismatch.")

    if (
        metadata["generation_mode"]
        != generator.config.generation_mode
    ):
        raise RuntimeError("Generation mode mismatch.")

    if (
        metadata["context_words"]
        != generator.config.context_budget_words
    ):
        raise RuntimeError("Context budget mismatch.")

    if not (
        0 <= metadata["actual_context_words"]
        <= metadata["context_words"]
    ):
        raise RuntimeError("Invalid actual context size.")

    if not (
        0 < metadata["input_tokens"]
        <= generator.config.max_input_tokens
    ):
        raise RuntimeError("Input token limit exceeded.")

    supplied_ids = [
        p["passage_id"] for p in passages
    ]

    if any(
        pid not in supplied_ids
        for pid in metadata["passage_ids"]
    ):
        raise RuntimeError(
            "Unknown retained passage ID."
        )

    for field in (
        "latency_s",
        "answer_latency_s",
        "preparation_latency_s",
    ):
        value = metadata[field]

        if not math.isfinite(value) or value < 0:
            raise RuntimeError(
                f"Invalid latency: {field}"
            )

    scores = score(
        prediction,
        question.answers,
    )

    record = PredictionRecord(
        run_id=run_id,
        qid=question.qid,
        system=system,
        generator=generator.name,
        prompt_id=metadata["prompt_id"],
        context_words=metadata["context_words"],
        context_truncated=metadata["context_truncated"],
        passage_ids=list(metadata["passage_ids"]),
        prediction=prediction,
        latency_s=metadata["latency_s"],
    )

    evaluation = {
        "run_id": run_id,
        "qid": question.qid,
        "doc_id": question.doc_id,
        "system": system,
        "prompt_id": metadata["prompt_id"],
        "prediction": prediction,
        "gold_answers": list(question.answers),
        "em": scores["em"],
        "f1": scores["f1"],
        "contains": scores["contains"],
        "abstention": is_abstention(prediction),
        "empty_prediction": prediction == "",
        "generation_latency_s": metadata["latency_s"],
        "answer_latency_s": metadata["answer_latency_s"],
        "preparation_latency_s": metadata[
            "preparation_latency_s"
        ],
        "evaluation_call_latency_s": (
            evaluation_call_latency_s
        ),
        "context_budget_words": metadata["context_words"],
        "actual_context_words": metadata[
            "actual_context_words"
        ],
        "input_tokens": metadata["input_tokens"],
        "context_truncated": metadata[
            "context_truncated"
        ],
        "word_truncated": metadata["word_truncated"],
        "token_truncated": metadata["token_truncated"],
        "model_loaded_before_call": metadata[
            "model_loaded_before_call"
        ],
    }

    return {
        "prediction_record": asdict(record),
        "evaluation": evaluation,
        "generation_details": {
            **metadata,
            "run_id": run_id,
            "qid": question.qid,
            "system": system,
        },
    }


def aggregate_results(results):

    if not results:
        raise ValueError("No evaluation results.")

    rows = [
        item["evaluation"]
        for item in results
    ]

    warm_rows = [
        row for row in rows
        if row["model_loaded_before_call"]
    ]

    def mean(key, data=rows):
        return statistics.mean(
            row[key] for row in data
        )

    return {
        "n_questions": len(rows),
        "mean_em": mean("em"),
        "mean_f1": mean("f1"),
        "mean_contains": mean("contains"),
        "em_percent": 100 * mean("em"),
        "f1_percent": 100 * mean("f1"),
        "contains_percent": 100 * mean("contains"),
        "abstention_rate": mean("abstention"),
        "empty_prediction_rate": mean("empty_prediction"),
        "context_truncation_rate": mean(
            "context_truncated"
        ),
        "word_truncation_rate": mean("word_truncated"),
        "token_truncation_rate": mean("token_truncated"),
        "mean_context_words": mean("actual_context_words"),
        "mean_input_tokens": mean("input_tokens"),
        "mean_generation_latency_s": mean(
            "generation_latency_s"
        ),
        "median_generation_latency_s": statistics.median(
            row["generation_latency_s"]
            for row in rows
        ),
        "mean_answer_latency_s": mean(
            "answer_latency_s"
        ),
        "mean_preparation_latency_s": mean(
            "preparation_latency_s"
        ),
        "warm_model_questions": len(warm_rows),
        "mean_warm_generation_latency_s": (
            mean("generation_latency_s", warm_rows)
            if warm_rows else None
        ),
        "mean_warm_answer_latency_s": (
            mean("answer_latency_s", warm_rows)
            if warm_rows else None
        ),
    }


def run_evaluation(
    generator,
    questions,
    passages_by_qid,
    run_id,
    system,
    output_dir,
    question_set="answer_tune",
    resume=False,
    machine=None,
    experiment_config=None,
    final_freeze_path=None,
    final_approval_path=None,
):
    """Sequential evaluation with atomic checkpoints.

    Development and authorized final evaluation runner.
    Passages must be supplied before generation.
    """

    if question_set in ("test", "own"):

        if final_freeze_path is None or final_approval_path is None:
            raise ValueError(
                "Final evaluation requires an approved freeze."
            )

        from ragqa.final_authorization import (
            verify_final_authorization,
        )
        from ragqa.final_datasets import (
            load_final_dataset,
            dataset_identity,
        )

        authorization = verify_final_authorization(
            final_freeze_path,
            final_approval_path,
            question_set,
            system,
        )

        approved_system = authorization["system"]
        approved_dataset = authorization["dataset"]
        freeze = authorization["freeze"]

        if asdict(generator.config) != approved_system["generator_config"]:
            raise ValueError(
                "Generator configuration differs from freeze."
            )

        if machine != freeze["machine"]:
            raise ValueError("Machine mismatch.")

        if generator.config.device != freeze["backend"]:
            raise ValueError("Backend mismatch.")

        import torch

        if torch.get_num_threads() != freeze["cpu_threads"]:
            raise ValueError("CPU thread count mismatch.")

        expected_questions = load_final_dataset(
            question_set,
            approved_dataset,
            authorized=True,
        )

        if dataset_identity(questions) != dataset_identity(
            expected_questions
        ):
            raise ValueError(
                "Question records differ from approved dataset."
            )

        if canonical_hash(passages_by_qid) != (
            approved_system["passages_sha256"][question_set]
        ):
            raise ValueError(
                "Retrieval passages differ from approved inputs."
            )

        experiment_config = {
            **(experiment_config or {}),
            "final_evaluation": True,
            "freeze_fingerprint":
                authorization["freeze_fingerprint"],
            "approved_git_commit":
                authorization["git_commit"],
            "configuration_id": system,
            "question_set": question_set,
            "dataset_identity":
                dataset_identity(expected_questions),
            "retrieval_configuration":
                approved_system["retrieval_configuration"],
        }

    elif question_set not in ("smoke", "answer_tune"):
        raise ValueError(
            "Unsupported evaluation question set."
        )

    elif (
        final_freeze_path is not None
        or final_approval_path is not None
    ):
        raise ValueError(
            "Final authorization is not applicable "
            "to development evaluation."
        )

    if not questions:
        raise ValueError("Question list is empty.")

    if (
        not isinstance(run_id, str)
        or not run_id
        or any(
            c not in (
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789_-"
            )
            for c in run_id
        )
    ):
        raise ValueError("Invalid run ID.")

    for q in questions:
        validate_question(q)

    qids = [q.qid for q in questions]

    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate question IDs.")

    if question_set == "answer_tune":

        approved_questions = {
            q.qid: q for q in load_answer_tune()
        }

        for q in questions:

            if q.qid not in approved_questions:
                raise ValueError(
                    "Question outside answer-tuning split."
                )

            if asdict(q) != asdict(
                approved_questions[q.qid]
            ):
                raise ValueError(
                    "Question content differs from "
                    "approved dataset."
                )

    mode = generator.config.generation_mode
    allow_empty = (question_set in ("test", "own")
                   and approved_system["retrieval_configuration"] == "BM25-50")
    if hasattr(generator, "allow_empty_context"):
        generator.allow_empty_context = allow_empty

    if mode == "Closed-book":

        if passages_by_qid:
            raise ValueError(
                "Closed-book cannot receive passages."
            )

    elif mode == "Contextual":

        if set(passages_by_qid) != set(qids):
            raise ValueError(
                "Passage mapping does not match questions."
            )

        if not allow_empty and any(
            not passages_by_qid[qid]
            for qid in qids
        ):
            raise ValueError(
                "Empty retrieval policy requires "
                "team approval."
            )

    else:
        raise ValueError("Unsupported generation mode.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = output_dir / run_id

    checkpoint_path = Path(
        str(prefix) + ".checkpoint.json"
    )

    import random
    import numpy as np
    import torch

    random.seed(generator.config.seed)
    np.random.seed(generator.config.seed)
    torch.manual_seed(generator.config.seed)

    environment = {
        "machine": machine or machine_label(),
        "backend": f"torch-{generator.config.device}",
        "versions": versions(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": (
            torch.get_num_interop_threads()
        ),
    }

    import platform
    import subprocess

    source_paths = [
        "ragqa/evaluation.py",
        "ragqa/metrics.py",
        "ragqa/schema.py",
        "ragqa/interface.py",
        "ragqa/config.py",
        "ragqa/env.py",
        "ragqa/generators/flan_t5.py",
        "ragqa/generators/prompts.py",
        "ragqa/generators/context.py",
    ]

    source_hashes = {
        name: file_hash(config.ROOT / name)
        for name in source_paths
    }

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=config.ROOT,
        text=True,
    ).strip()

    environment["platform"] = platform.platform()
    environment["processor"] = platform.processor()
    environment["machine_architecture"] = (
        platform.machine()
    )
    environment["git_commit"] = git_commit

    identity = {
        "source_hashes": source_hashes,
        "run_id": run_id,
        "system": system,
        "question_set": question_set,
        "generator_config": asdict(generator.config),
        "experiment_config": experiment_config or {},
        "environment": environment,
        "question_ids": qids,
        "question_data_sha256": canonical_hash(
            [asdict(q) for q in questions]
        ),
        "passages_sha256": canonical_hash(
            passages_by_qid
        ),
        "evaluation_source_sha256": file_hash(__file__),
    }

    fingerprint = canonical_hash(identity)

    if checkpoint_path.exists():

        if not resume:
            raise FileExistsError(
                "Run already exists. Use resume=True."
            )

        checkpoint = json.loads(
            checkpoint_path.read_text(
                encoding="utf-8"
            )
        )

        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError(
                "Checkpoint configuration mismatch."
            )

        if canonical_hash(
            checkpoint["identity"]
        ) != fingerprint:
            raise ValueError(
                "Checkpoint identity is corrupted."
            )

        results = checkpoint["results"]

        if checkpoint.get(
            "results_sha256"
        ) != canonical_hash(results):
            raise ValueError(
                "Checkpoint results integrity failure."
            )

        if len(results) > len(questions):
            raise ValueError(
                "Checkpoint contains excess results."
            )

        for item, q in zip(results, questions):

            record = PredictionRecord(
                **item["prediction_record"]
            )

            row = item["evaluation"]
            details = item["generation_details"]

            if not (
                record.qid == row["qid"]
                == details["qid"] == q.qid
            ):
                raise ValueError(
                    "Checkpoint question mismatch."
                )

            if not (
                record.run_id == row["run_id"]
                == details["run_id"] == run_id
            ):
                raise ValueError(
                    "Checkpoint run mismatch."
                )

            if not (
                record.prediction == row["prediction"]
                == details["prediction"]
            ):
                raise ValueError(
                    "Checkpoint prediction mismatch."
                )

            expected_scores = score(
                record.prediction,
                q.answers,
            )

            if any(
                not math.isclose(
                    row[key],
                    expected_scores[key],
                    abs_tol=1e-12,
                )
                for key in expected_scores
            ):
                raise ValueError(
                    "Checkpoint score mismatch."
                )

        completed_ids = [
            item["evaluation"]["qid"]
            for item in results
        ]

        if completed_ids != qids[:len(results)]:
            raise ValueError(
                "Invalid checkpoint question order."
            )

    else:

        if resume:
            raise FileNotFoundError(
                "No checkpoint available."
            )

        results = []

        checkpoint = {
            "fingerprint": fingerprint,
            "identity": identity,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "running",
            "results": results,
            "results_sha256": canonical_hash(results),
        }

        atomic_json(checkpoint_path, checkpoint)

    checkpoint["status"] = "running"

    loading_history = checkpoint.setdefault(
        "model_loading_history", []
    )

    session_recorded = False

    total = len(questions)

    for q in questions[len(results):]:

        passages = (
            passages_by_qid.get(q.qid, [])
        )

        try:

            result = evaluate_question(
                generator=generator,
                question=q,
                passages=passages,
                run_id=run_id,
                system=system,
            )

            results.append(result)

            checkpoint["results"] = results
            checkpoint["results_sha256"] = (
                canonical_hash(results)
            )
            if not session_recorded:

                loading_info = getattr(
                    generator,
                    "model_loading_info",
                    None,
                )

                if loading_info is not None:

                    loading_history.append({
                        "recorded_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "first_completed_qid": q.qid,
                        "model_loading_info": loading_info,
                    })

                    session_recorded = True

            checkpoint["last_error"] = None

            atomic_json(
                checkpoint_path,
                checkpoint,
            )

        except Exception as exc:

            checkpoint["status"] = "failed"

            checkpoint["last_error"] = {
                "qid": q.qid,
                "type": type(exc).__name__,
                "message": str(exc),
            }

            atomic_json(
                checkpoint_path,
                checkpoint,
            )

            raise

        print(
            f"[{len(results)}/{total}] "
            f"{q.qid} | "
            f"EM={result['evaluation']['em']:.3f} | "
            f"F1={result['evaluation']['f1']:.3f}",
            flush=True,
        )

    summary = aggregate_results(results)

    meta = RunMeta(
        run_id=run_id,
        created_utc=checkpoint["created_utc"],
        machine=environment["machine"],
        backend=environment["backend"],
        question_set=question_set,
        config={
            **identity,
            "run_fingerprint": fingerprint,
            "model_loading_info": (
                loading_history[-1]["model_loading_info"]
                if loading_history else None
            ),
            "model_loading_history": loading_history,
        },
        versions=environment["versions"],
        seed=generator.config.seed,
    )

    write_jsonl(
        str(prefix) + ".predictions.jsonl",
        [
            item["prediction_record"]
            for item in results
        ],
    )

    write_jsonl(
        str(prefix) + ".meta.jsonl",
        [meta],
    )

    write_jsonl(
        str(prefix) + ".generation_details.jsonl",
        [
            item["generation_details"]
            for item in results
        ],
    )

    rows = [
        item["evaluation"]
        for item in results
    ]

    with Path(
        str(prefix) + ".evaluation.csv"
    ).open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()

        for row in rows:

            csv_row = dict(row)

            csv_row["gold_answers"] = json.dumps(
                row["gold_answers"],
                ensure_ascii=False,
            )

            writer.writerow(csv_row)

    atomic_json(
        str(prefix) + ".summary.json",
        summary,
    )

    checkpoint["status"] = "complete"

    atomic_json(
        checkpoint_path,
        checkpoint,
    )

    return summary
