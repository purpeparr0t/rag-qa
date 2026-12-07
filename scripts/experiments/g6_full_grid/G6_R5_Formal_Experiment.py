import argparse
import json
import random
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from G6_R5_Integrated_Runner import (
    ExperimentInputs,
    SharedModelPool,
    enrich_results,
    summarize_results,
    file_hash,
    read_json,
    ROOT,
    BASE,
    MANIFEST_PATH
)

from ragqa.evaluation import (
    run_evaluation,
    canonical_hash,
    atomic_json
)

SEED = 20261124
THREADS = 4

OUT = ROOT / "Formal_Experiment"
OUT.mkdir(parents=True, exist_ok=True)

FREEZE = OUT / "Experiment_Freeze.json"

APPROVAL = OUT / "Team_Approval.json"

WARMUP_POLICY = (
    "One synthetic warm-up per unfinished "
    "candidate per execution session; "
    "excluded from evaluation"
)

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def execution_order(ids):

    ids = sorted(ids)

    random.Random(SEED).shuffle(ids)

    return ids


PROTOCOL = Path(__file__).resolve().parent / "selection_protocol.json"

def build_freeze(inputs):
    protocol = read_json(PROTOCOL)
    assert protocol["primary_metric"] == "mean_f1"
    assert protocol["f1_tolerance"] == 0.02
    assert protocol["tolerance_inclusive"] is True
    assert protocol["bootstrap_resamples"] == 10000
    assert protocol["multiple_comparison_correction"] == "holm"
    assert protocol["statistical_tests_affect_selection"] is False
    assert protocol["held_out_test_allowed"] is False
    assert protocol["planned_predictions"] == 2400
    assert protocol["machine"] == "win-batool-personal"
    assert protocol["backend"] == "cpu"
    assert protocol["cpu_threads"] == THREADS
    paths = [Path(__file__).resolve(), Path(__file__).resolve().parent / "G6_R5_Integrated_Runner.py",
             MANIFEST_PATH, PROTOCOL, Path(inputs.manifest["registry_path"]),
             Path(__file__).resolve().parent / "analyze_results.py"]
    return {
        "seed": SEED, "cpu_threads": THREADS,
        "git_commit": inputs.manifest["git_commit"],
        "source_hashes": inputs.manifest["source_hashes"],
        "machine": "win-batool-personal",
        "backend": "cpu",
        "retrieval_configuration": inputs.manifest["retrieval_configuration"],
        "question_set": "answer_tune", "questions": 200,
        "predictions": 2400, "execution_order": execution_order(inputs.candidate_ids),
        "warmup_policy": WARMUP_POLICY,
        "latency_scope": "generation_and_decoding",
        "selection_deferred": True, "held_out_test_permitted": False,
        "frozen_file_hashes": {str(p.resolve()): file_hash(p) for p in paths}
    }


def freeze_experiment(inputs):

    current = build_freeze(inputs)

    fingerprint = canonical_hash(current)

    if FREEZE.exists():

        existing = read_json(FREEZE)

        assert existing["fingerprint"] == fingerprint
        assert existing["specification"] == current

        print("Existing experiment freeze: VERIFIED")

    else:

        atomic_json(FREEZE, {
            "created_utc": utc_now(),
            "fingerprint": fingerprint,
            "specification": current
        })

        print("Experiment freeze created: PASS")

    return fingerprint


def verify_approval(fingerprint):

    if not APPROVAL.exists():

        raise RuntimeError(
            "Formal execution blocked: "
            "team approval is missing."
        )

    approval = read_json(APPROVAL)

    assert approval["approved"] is True

    assert approval["freeze_fingerprint"] == fingerprint

    assert approval["retrieval_configuration"] == "RET05"

    assert approval["full_grid_approved"] is True

    assert approval["selection_protocol_approved"] is True

    assert approval["approved_by"]

    assert approval["approval_date"]

    print("Team approval validation: PASS")


def validate_evidence(inputs, details, cfg, qids):

    assert len(details) == len(qids)

    assert [d["qid"] for d in details] == qids

    for detail in details:

        expected = inputs.evidence[(
            detail["qid"],
            cfg.context_budget_words,
            cfg.prompt_id
        )]

        assert detail["passage_ids"] == json.loads(
            expected["retained_passage_ids"]
        )

        assert detail["input_tokens"] == int(
            expected["input_tokens"]
        )

        assert detail["actual_context_words"] == int(
            expected["actual_context_words"]
        )

        assert detail["input_tokens"] <= 512

    print(
        f"Evidence alignment: {len(details)}/{len(qids)} PASS"
    )


def run_candidate(
    inputs, pool, cid, stage,
    fingerprint, session_id
):

    cfg = inputs.generator_config(cid)

    questions = inputs.questions_for_stage(stage)

    qids = [q.qid for q in questions]

    passages = inputs.passages_for_questions(
        questions
    )

    run_id = f"G6-{stage}-{cid}-win-batool-v1"

    folder = OUT / stage / cid

    folder.mkdir(parents=True, exist_ok=True)

    checkpoint = folder / f"{run_id}.checkpoint.json"

    saved_count = 0

    if checkpoint.exists():

        saved = read_json(checkpoint)

        saved_count = len(saved["results"])

        assert saved_count <= len(questions)

    print(
        f"\n===== {stage} | {cid} | "
        f"Saved {saved_count}/{len(questions)} =====",
        flush=True
    )

    generator = pool.create_generator(cfg)

    if saved_count < len(questions):

        warmup = generator.answer(
            "What is the capital of France?",
            [{
                "passage_id": "synthetic-warmup",
                "text": "The capital of France is Paris.",
                "score": 1.0
            }]
        )

        atomic_json(
            folder / f"Warmup_{session_id}.json",
            {
                "session_id": session_id,
                "configuration_id": cid,
                "prediction": warmup,
                "excluded_from_evaluation": True,
                "saved_predictions_before_run": saved_count,
                "model_loading_info":
                    generator.model_loading_info
            }
        )

        print("Warm-up:", warmup)

    run_evaluation(
        generator=generator,
        questions=questions,
        passages_by_qid=passages,
        run_id=run_id,
        system="rag",
        output_dir=folder,
        question_set="answer_tune",
        resume=checkpoint.exists(),
        machine="win-batool-personal",
        experiment_config={
            "stage": stage,
            "configuration_id": cid,
            "retrieval_configuration": "RET05",
            "freeze_fingerprint": fingerprint,
            "git_commit": inputs.manifest["git_commit"],
            "selection_protocol_sha256": file_hash(PROTOCOL),
            "warmup_policy": WARMUP_POLICY,
            "warmup_excluded": True,
            "cpu_threads": THREADS,
            "retrieval_cache_sha256":
                inputs.manifest["retrieval_cache_sha256"]
        }
    )

    final = read_json(checkpoint)

    assert final["status"] == "complete"

    assert len(final["results"]) == len(questions)

    assert final["results_sha256"] == canonical_hash(
        final["results"]
    )

    details = [
        item["generation_details"]
        for item in final["results"]
    ]

    validate_evidence(
        inputs, details, cfg, qids
    )

    enriched = enrich_results(
        inputs=inputs,
        evaluation_path=(
            folder / f"{run_id}.evaluation.csv"
        ),
        cid=cid,
        output_path=(
            folder / f"{run_id}.evidence_evaluation.csv"
        ),
        expected_qids=qids
    )

    summary = summarize_results(
        enriched, cfg, cid
    )

    atomic_json(
        folder / "Evidence_Summary.json",
        summary
    )

    print(
        f"{cid}: EM={summary['mean_em']:.4f}, "
        f"F1={summary['mean_f1']:.4f}"
    )

    return summary


def run_full(inputs, fingerprint):
    verify_approval(fingerprint)
    pool = SharedModelPool()
    session_id = uuid.uuid4().hex[:12]
    summaries = []
    frames = []
    for cid in execution_order(inputs.candidate_ids):
        summary = run_candidate(inputs, pool, cid, "FULL", fingerprint, session_id)
        assert summary["n_questions"] == 200
        summaries.append(summary)
        path = OUT / "FULL" / cid / f"G6-FULL-{cid}-win-batool-v1.evidence_evaluation.csv"
        frame = pd.read_csv(path, keep_default_na=False)
        assert frame["qid"].tolist() == inputs.manifest["question_ids"]
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    assert len(all_rows) == 2400
    assert not all_rows.duplicated(["configuration_id", "qid"]).any()
    all_rows.to_csv(OUT / "Full_Grid_Predictions.csv", index=False)
    pd.DataFrame(summaries).sort_values("configuration_id").to_csv(OUT / "Full_Grid_Summary.csv", index=False)
    atomic_json(OUT / "Full_Grid_Report.json", {
        "status": "PASS", "predictions": 2400, "configurations": 12,
        "freeze_fingerprint": fingerprint,
        "git_commit": inputs.manifest["git_commit"],
        "manifest_sha256": file_hash(MANIFEST_PATH),
        "selection_protocol_sha256": file_hash(PROTOCOL),
        "final_configuration_selected": False,
        "held_out_test_evaluated": False, "model_loads_this_session": pool.model_loads,
        "prediction_csv_sha256": file_hash(OUT / "Full_Grid_Predictions.csv"),
        "summary_csv_sha256": file_hash(OUT / "Full_Grid_Summary.csv")})


def main():
    if not __debug__:
        raise RuntimeError("Do not run with Python optimization enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validate", "freeze", "FULL"], default="validate")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    inputs = ExperimentInputs()
    assert len(inputs.questions_for_stage("FULL")) == 200
    assert len(inputs.candidate_ids) == 12
    if args.stage == "validate":
        print("Execution order:", execution_order(inputs.candidate_ids))
        print("Planned predictions: 2400")
        print("Formal generation started: NO")
        print("Held-out test evaluated: NO")
        print("G6.5-R5.5 STATUS: PASS")
        return
    if args.stage == "freeze":
        print("Freeze fingerprint:", freeze_experiment(inputs))
        return
    if not FREEZE.exists():
        raise RuntimeError("Create and approve freeze first")
    fingerprint = freeze_experiment(inputs)
    verify_approval(fingerprint)
    run_full(inputs, fingerprint)


if __name__ == "__main__":
    main()
