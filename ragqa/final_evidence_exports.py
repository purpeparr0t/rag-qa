"""Export evidence assessment from completed evaluation checkpoints."""

import csv
import json
from pathlib import Path

from ragqa.evaluation import canonical_hash, file_hash, atomic_json
from ragqa.final_evidence import assess_final_evidence, EVIDENCE_FIELDS


def export_system_evidence(
    questions,
    passages_by_qid,
    chunks,
    checkpoint_path,
    output_dir,
    system_id,
    dataset,
):
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)

    checkpoint = json.loads(
        checkpoint_path.read_text(encoding="utf-8-sig")
    )

    if checkpoint["status"] != "complete":
        raise ValueError("Incomplete checkpoint.")

    results = checkpoint["results"]

    if canonical_hash(results) != checkpoint["results_sha256"]:
        raise ValueError("Checkpoint integrity failure.")

    qids = [q.qid for q in questions]

    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate question IDs.")

    if len(results) != len(questions):
        raise ValueError("Prediction count mismatch.")

    if [r["evaluation"]["qid"] for r in results] != qids:
        raise ValueError("Question alignment mismatch.")

    closed_book = system_id == "S01"

    if closed_book:
        if passages_by_qid:
            raise ValueError("Unexpected closed-book passages.")
    elif set(passages_by_qid) != set(qids):
        raise ValueError("Retrieval mapping mismatch.")

    rows = []

    for question, item in zip(questions, results):

        evaluation = item["evaluation"]
        metadata = item["generation_details"]
        record = item["prediction_record"]

        if not (
            evaluation["qid"]
            == metadata["qid"]
            == record["qid"]
            == question.qid
        ):
            raise ValueError("Question identity mismatch.")

        if not (
            evaluation["run_id"]
            == metadata["run_id"]
            == record["run_id"]
        ):
            raise ValueError("Run identity mismatch.")

        if not (
            evaluation["prediction"]
            == metadata["prediction"]
            == record["prediction"]
        ):
            raise ValueError("Prediction identity mismatch.")

        if evaluation["system"] != system_id:
            raise ValueError("System identity mismatch.")

        expected_mode = (
            "Closed-book" if closed_book else "Contextual"
        )

        if metadata["generation_mode"] != expected_mode:
            raise ValueError("Generation mode mismatch.")

        assessment = assess_final_evidence(
            question=question,
            passages=passages_by_qid.get(question.qid, []),
            chunks=chunks,
            metadata=metadata,
            prediction=evaluation["prediction"],
            em=evaluation["em"],
        )

        rows.append({
            "dataset": dataset,
            "system_id": system_id,
            "qid": question.qid,
            "doc_id": question.doc_id,
            "em": evaluation["em"],
            "f1": evaluation["f1"],
            **assessment,
        })

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    summary = {
        "dataset": dataset,
        "system_id": system_id,
        "questions": len(rows),
        "evidence_applicable": not closed_book,
    }

    if not closed_book:

        n = len(rows)

        present = [
            r for r in rows if r["evidence_available"] == 1
        ]

        absent = [
            r for r in rows if r["evidence_available"] == 0
        ]

        summary.update({
            "retrieval_coverage": rate(
                sum(r["retrieval_coverage"] for r in rows), n
            ),
            "word_coverage": rate(
                sum(r["word_coverage"] for r in rows), n
            ),
            "final_evidence_coverage": rate(len(present), n),
            "evidence_present": len(present),
            "evidence_absent": len(absent),
            "retrieval_misses": sum(
                r["evidence_loss_category"] == "retrieval_miss"
                for r in rows
            ),
            "word_budget_losses": sum(
                r["evidence_loss_category"] == "word_budget_loss"
                for r in rows
            ),
            "token_budget_losses": sum(
                r["evidence_loss_category"] == "token_budget_loss"
                for r in rows
            ),
            "unsupported_answer_rate": rate(
                sum(r["unsupported_answer_proxy"] for r in absent),
                len(absent),
            ),
            "appropriate_abstention_rate": rate(
                sum(r["appropriate_abstention_proxy"] for r in absent),
                len(absent),
            ),
            "false_abstention_rate": rate(
                sum(r["false_abstention_proxy"] for r in present),
                len(present),
            ),
            "mean_f1_evidence_present": rate(
                sum(r["f1"] for r in present), len(present)
            ),
            "mean_f1_evidence_absent": rate(
                sum(r["f1"] for r in absent), len(absent)
            ),
            "mean_em_evidence_present": rate(
                sum(r["em"] for r in present), len(present)
            ),
            "mean_em_evidence_absent": rate(
                sum(r["em"] for r in absent), len(absent)
            ),
        })

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "Evidence_Assessment.csv"

    temporary = csv_path.with_suffix(".csv.tmp")

    fields = [
        "dataset", "system_id", "qid", "doc_id",
        "em", "f1", *EVIDENCE_FIELDS,
    ]

    with temporary.open(
        "w", encoding="utf-8", newline=""
    ) as handle:

        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(csv_path)

    summary["checkpoint_sha256"] = file_hash(checkpoint_path)
    summary["evidence_csv_sha256"] = file_hash(csv_path)
    summary["status"] = "PASS"

    atomic_json(
        output_dir / "Evidence_Summary.json",
        summary,
    )

    return summary
