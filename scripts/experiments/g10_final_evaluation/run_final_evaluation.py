"""Controlled execution of approved final QA experiments."""

import argparse
import json
import random
import uuid

from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch

from ragqa.evaluation import (
    run_evaluation,
    canonical_hash,
    atomic_json,
    file_hash,
)

from ragqa.final_authorization import (
    verify_final_authorization,
)

from ragqa.final_datasets import (
    load_final_dataset,
    dataset_identity,
)

from ragqa.generators.flan_t5 import GeneratorConfig

from ragqa.generators.shared_model import SharedModelPool


SEED = 20261124
THREADS = 4

MACHINE = "win-batool-personal"

SYSTEM_IDS = (
    "S01", "S02", "S03", "S04", "S05"
)

BASE = Path(
    r"C:\rag-migration\Local_Validation"
    r"\G10_Final_Evaluation"
)

FREEZE = BASE / "Experiment_Freeze.json"
APPROVAL = BASE / "Team_Approval.json"

OUT = BASE / "Formal_Experiment"


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def execution_order():

    systems = list(SYSTEM_IDS)

    random.Random(SEED).shuffle(systems)

    return systems


def configure_environment():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)


def load_passages(system, dataset, questions):

    import math

    qids = [q.qid for q in questions]

    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate question IDs.")

    if system["retrieval_configuration"] is None:

        mapping = {}

    else:

        cache = Path(
            system["passages_files"][dataset]
        )

        mapping = read_json(cache)

        if not isinstance(mapping, dict):
            raise ValueError("Invalid retrieval mapping.")

        if set(mapping) != set(qids):
            raise ValueError(
                "Retrieval cache question mismatch."
            )

        for qid, passages in mapping.items():

            if not isinstance(passages, list):
                raise ValueError(
                    f"Invalid passages: {qid}"
                )

            minimum = 0 if system["retrieval_configuration"] == "BM25-50" else 10
            if not minimum <= len(passages) <= 10:
                raise ValueError(f"Expected {minimum}–10 passages: {qid}")

            seen_ids = set()

            for passage in passages:

                if (
                    not isinstance(passage, dict)
                    or set(passage) != {
                        "passage_id", "text", "score"
                    }
                ):
                    raise ValueError(
                        f"Invalid passage schema: {qid}"
                    )

                pid = passage["passage_id"]
                text = passage["text"]
                score = passage["score"]

                if (
                    not isinstance(pid, str)
                    or not pid.strip()
                ):
                    raise ValueError(
                        f"Invalid passage ID: {qid}"
                    )

                if pid in seen_ids:
                    raise ValueError(
                        f"Duplicate passage ID: {qid}"
                    )

                seen_ids.add(pid)

                if (
                    not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ValueError(
                        f"Invalid passage text: {qid}"
                    )

                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                ):
                    raise ValueError(
                        f"Invalid passage score: {qid}"
                    )

    if canonical_hash(mapping) != (
        system["passages_sha256"][dataset]
    ):
        raise ValueError(
            "Retrieval mapping hash mismatch."
        )

    return mapping



def load_frozen_evidence_chunks(dataset, authorization):
    """Load and verify authorized annotated chunks."""

    from ragqa.schema import read_jsonl

    if dataset not in ("test", "own"):
        raise ValueError("Invalid evidence dataset.")

    chunk_path = Path(
        authorization["dataset"]["evidence_chunks_file"]
    ).resolve()

    frozen_hashes = authorization["freeze"][
        "frozen_file_hashes"
    ]

    key = str(chunk_path)

    if key not in frozen_hashes:
        raise ValueError("Evidence chunks are not frozen.")

    expected_hash = frozen_hashes[key]

    if file_hash(chunk_path) != expected_hash:
        raise ValueError("Evidence chunk hash mismatch.")

    chunks = {}

    for chunk in read_jsonl(chunk_path):

        required = {
            "chunk_id",
            "doc_id",
            "chunk_size",
            "text",
            "start_char",
            "end_char",
            "covers_qids",
        }

        if not required.issubset(chunk):
            raise ValueError("Incomplete chunk schema.")

        cid = chunk["chunk_id"]

        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Invalid chunk ID.")

        if cid in chunks:
            raise ValueError(f"Duplicate chunk ID: {cid}")

        if chunk["chunk_size"] != 50:
            raise ValueError(f"Unexpected chunk size: {cid}")

        if (
            not isinstance(chunk["doc_id"], str)
            or not chunk["doc_id"].strip()
        ):
            raise ValueError(f"Invalid document ID: {cid}")

        if (
            not isinstance(chunk["text"], str)
            or not chunk["text"].strip()
        ):
            raise ValueError(f"Invalid chunk text: {cid}")

        start = chunk["start_char"]
        end = chunk["end_char"]

        if not (
            type(start) is int
            and type(end) is int
            and 0 <= start < end
            and end - start == len(chunk["text"])
        ):
            raise ValueError(f"Invalid chunk offsets: {cid}")

        annotations = chunk["covers_qids"]

        if not isinstance(annotations, list):
            raise ValueError(f"Invalid annotations: {cid}")

        if any(
            not isinstance(qid, str) or not qid.strip()
            for qid in annotations
        ):
            raise ValueError(f"Invalid annotation ID: {cid}")

        if len(annotations) != len(set(annotations)):
            raise ValueError(f"Duplicate annotations: {cid}")

        chunks[cid] = chunk

    if not chunks:
        raise ValueError("Empty evidence chunk collection.")

    if file_hash(chunk_path) != expected_hash:
        raise ValueError("Chunk file changed during loading.")

    return chunks


def preflight(dataset):

    approved = {}

    # Verify every system before accessing
    # final question records.

    for sid in SYSTEM_IDS:

        approved[sid] = verify_final_authorization(
            FREEZE,
            APPROVAL,
            dataset,
            sid,
        )

    freeze = approved["S01"]["freeze"]

    if freeze["machine"] != MACHINE:

        raise ValueError("Machine mismatch.")

    if freeze["backend"] != "cpu":

        raise ValueError("Backend mismatch.")

    if freeze["cpu_threads"] != THREADS:

        raise ValueError("CPU thread mismatch.")

    if freeze["seed"] != SEED:

        raise ValueError("Seed mismatch.")

    if set(freeze["systems"]) != set(SYSTEM_IDS):

        raise ValueError("Unexpected final systems.")

    questions = load_final_dataset(
        dataset,
        approved["S01"]["dataset"],
        authorized=True,
    )

    expected_n = approved["S01"]["dataset"][
        "n_questions"
    ]

    if len(questions) != expected_n:

        raise ValueError("Question count mismatch.")

    chunks = load_frozen_evidence_chunks(
        dataset,
        approved["S01"],
    )

    prepared = {}

    for sid in SYSTEM_IDS:

        system = approved[sid]["system"]

        cfg = GeneratorConfig(
            **system["generator_config"]
        )

        passages = load_passages(
            system,
            dataset,
            questions,
        )

        # Validate passage identity and text before
        # any model generation starts.

        for qid, ranked in passages.items():

            for passage in ranked:

                pid = passage["passage_id"]

                if pid not in chunks:
                    raise ValueError(
                        f"Missing annotated chunk: {pid}"
                    )

                if chunks[pid]["text"] != passage["text"]:
                    raise ValueError(
                        f"Passage/chunk text mismatch: {pid}"
                    )

        prepared[sid] = {
            "config": cfg,
            "passages": passages,
            "authorization": approved[sid],
            "evidence_chunks": chunks,
        }

    # Hybrid baseline and optimized system must
    # receive identical ranked retrieval passages.

    if (
        prepared["S04"]["passages"]
        != prepared["S05"]["passages"]
    ):

        raise ValueError(
            "Hybrid baseline retrieval mismatch."
        )

    print("Final experiment preflight: PASS")

    return questions, prepared


def run_system(
    dataset,
    sid,
    questions,
    prepared,
    pool,
    session_id,
):

    cfg = prepared["config"]
    passages = prepared["passages"]

    authorization = verify_final_authorization(
        FREEZE,
        APPROVAL,
        dataset,
        sid,
    )

    if (
        authorization["freeze_fingerprint"]
        != prepared["authorization"][
            "freeze_fingerprint"
        ]
    ):

        raise ValueError(
            "Experiment freeze changed after preflight."
        )

    run_id = (
        f"G10-{dataset}-{sid}-win-batool-v1"
    )

    folder = OUT / dataset / sid

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = (
        folder / f"{run_id}.checkpoint.json"
    )

    saved_count = 0

    if checkpoint.exists():

        saved = read_json(checkpoint)

        if saved["results_sha256"] != canonical_hash(
            saved["results"]
        ):

            raise ValueError(
                "Checkpoint integrity failure."
            )

        saved_count = len(saved["results"])

        if saved_count > len(questions):

            raise ValueError(
                "Excess checkpoint predictions."
            )

    print(
        f"\n===== {dataset} | {sid} | "
        f"Saved {saved_count}/{len(questions)} =====",
        flush=True,
    )

    # A complete checkpoint does not require
    # another model load.

    if saved_count == len(questions):

        from ragqa.generators.flan_t5 import (
            FlanT5Generator
        )

        generator = FlanT5Generator(cfg)

    else:

        generator = pool.create_generator(cfg)

        warmup_passages = []

        if cfg.generation_mode == "Contextual":

            warmup_passages = [{
                "passage_id": "synthetic-warmup",
                "text": "The capital of France is Paris.",
                "score": 1.0,
            }]

        warmup = generator.answer(
            "What is the capital of France?",
            warmup_passages,
        )

        atomic_json(
            folder / f"Warmup_{session_id}.json",
            {
                "system_id": sid,
                "dataset": dataset,
                "prediction": warmup,
                "excluded_from_evaluation": True,
                "saved_predictions_before_run":
                    saved_count,
                "model_loading_info":
                    generator.model_loading_info,
            }
        )

    run_evaluation(
        generator=generator,
        questions=questions,
        passages_by_qid=passages,
        run_id=run_id,
        system=sid,
        output_dir=folder,
        question_set=dataset,
        resume=checkpoint.exists(),
        machine=MACHINE,
        experiment_config={
            "stage": "G10_FINAL",
            "warmup_excluded": True,
            "warmup_policy":
                "One synthetic warmup per unfinished run per session",
            "cpu_threads": THREADS,
        },
        final_freeze_path=FREEZE,
        final_approval_path=APPROVAL,
    )

    final = read_json(checkpoint)

    if final["status"] != "complete":

        raise RuntimeError(
            "Final checkpoint is incomplete."
        )

    if len(final["results"]) != len(questions):

        raise RuntimeError(
            "Final prediction count mismatch."
        )

    if final["results_sha256"] != canonical_hash(
        final["results"]
    ):

        raise RuntimeError(
            "Final checkpoint integrity failure."
        )

    expected_qids = [q.qid for q in questions]

    actual_qids = [
        item["evaluation"]["qid"]
        for item in final["results"]
    ]

    if actual_qids != expected_qids:

        raise RuntimeError(
            "Final question alignment failure."
        )

    from ragqa.final_evidence_exports import (
        export_system_evidence,
    )

    evidence_summary = export_system_evidence(
        questions=questions,
        passages_by_qid=passages,
        chunks=prepared["evidence_chunks"],
        checkpoint_path=checkpoint,
        output_dir=folder,
        system_id=sid,
        dataset=dataset,
    )

    if evidence_summary["status"] != "PASS":
        raise RuntimeError("Evidence assessment failed.")

    if evidence_summary["questions"] != len(questions):
        raise RuntimeError("Evidence count mismatch.")

    if evidence_summary["checkpoint_sha256"] != file_hash(
        checkpoint
    ):
        raise RuntimeError("Evidence checkpoint hash mismatch.")

    if evidence_summary["evidence_csv_sha256"] != file_hash(
        folder / "Evidence_Assessment.csv"
    ):
        raise RuntimeError("Evidence CSV hash mismatch.")

    summary_path = folder / f"{run_id}.summary.json"

    evaluation_path = (
        folder / f"{run_id}.evaluation.csv"
    )

    return {
        "system_id": sid,
        "dataset": dataset,
        "status": "PASS",
        "completed_predictions": len(actual_qids),
        "new_predictions_this_session":
            len(actual_qids) - saved_count,
        "checkpoint_sha256": file_hash(checkpoint),
        "evaluation_csv_sha256":
            file_hash(evaluation_path),
        "summary": read_json(summary_path),
        "evidence_summary": evidence_summary,
        "evidence_summary_sha256": file_hash(
            folder / "Evidence_Summary.json"
        ),
    }


def run_dataset(dataset):

    configure_environment()

    questions, prepared = preflight(dataset)


    from ragqa.final_exports import export_final_statistics

    protocol_path = (
        Path(__file__).resolve().parent
        / "final_comparison_protocol.json"
    )

    authorization = prepared["S01"]["authorization"]

    frozen = authorization["freeze"]

    frozen_hashes = frozen["frozen_file_hashes"]

    protocol_key = str(protocol_path.resolve())

    if protocol_key not in frozen_hashes:
        raise ValueError(
            "Statistical protocol is not frozen."
        )

    protocol_hash = frozen_hashes[protocol_key]

    if file_hash(protocol_path) != protocol_hash:
        raise ValueError(
            "Statistical protocol hash mismatch."
        )

    pool = SharedModelPool()

    session_id = uuid.uuid4().hex[:12]

    reports = []

    for sid in execution_order():

        report = run_system(
            dataset,
            sid,
            questions,
            prepared[sid],
            pool,
            session_id,
        )

        reports.append(report)

    total = sum(
        r["completed_predictions"]
        for r in reports
    )

    if total != len(questions) * len(SYSTEM_IDS):

        raise RuntimeError(
            "Dataset evaluation count mismatch."
        )


    evidence_summaries = {
        r["system_id"]: r["evidence_summary"]
        for r in reports
    }

    if set(evidence_summaries) != set(SYSTEM_IDS):
        raise RuntimeError("Missing system evidence results.")

    for sid in SYSTEM_IDS:

        summary = evidence_summaries[sid]

        if summary["questions"] != len(questions):
            raise RuntimeError("Evidence count mismatch.")

        if summary["status"] != "PASS":
            raise RuntimeError("Evidence export failure.")

        if summary["system_id"] != sid:
            raise RuntimeError("Evidence system mismatch.")

        if summary["dataset"] != dataset:
            raise RuntimeError("Evidence dataset mismatch.")

        if summary["evidence_applicable"] != (sid != "S01"):
            raise RuntimeError("Evidence applicability mismatch.")

    evidence_path = (
        OUT / dataset / "Dataset_Evidence_Summary.json"
    )

    atomic_json(
        evidence_path,
        {
            "dataset": dataset,
            "freeze_fingerprint": authorization[
                "freeze_fingerprint"
            ],
            "systems": evidence_summaries,
        },
    )

    statistics = export_final_statistics(
        dataset=dataset,
        expected_qids=[q.qid for q in questions],
        system_reports=reports,
        dataset_dir=OUT / dataset,
        protocol_path=protocol_path,
        expected_protocol_sha256=protocol_hash,
        freeze_fingerprint=authorization[
            "freeze_fingerprint"
        ],
    )

    report = {
        "status": "PASS",
        "dataset": dataset,
        "questions": len(questions),
        "systems": len(SYSTEM_IDS),
        "completed_predictions": total,
        "model_loads_this_session": pool.model_loads,
        "execution_order": execution_order(),
        "freeze_fingerprint":
            prepared["S01"]["authorization"][
                "freeze_fingerprint"
            ],
        "system_reports": reports,
        "statistical_analysis": statistics,
        "evidence_analysis": {
            "status": "PASS",
            "systems": len(evidence_summaries),
            "summary_sha256": file_hash(evidence_path),
        },
    }

    atomic_json(
        OUT / dataset / "Dataset_Final_Report.json",
        report,
    )

    print(json.dumps(report, indent=2))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["validate", "run"],
        required=True,
    )

    parser.add_argument(
        "--dataset",
        choices=["test", "own"],
    )

    args = parser.parse_args()

    if args.stage == "validate":

        print("Final controller import: PASS")
        print("Execution order:", execution_order())
        print("Registered systems:", len(SYSTEM_IDS))
        print("Model loaded: False")
        print("Held-out questions loaded: 0")
        print("New predictions: 0")
        print("G10.8.5.5 CONTROLLER VALIDATION: PASS")

        return

    if args.dataset is None:

        parser.error(
            "--dataset is required for execution"
        )

    run_dataset(args.dataset)


if __name__ == "__main__":

    main()
