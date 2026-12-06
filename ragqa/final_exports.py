import json

from pathlib import Path

import pandas as pd
import numpy as np

from ragqa.evaluation import (
    file_hash,
    atomic_json,
)

from ragqa.final_statistics import analyze_dataset


SYSTEM_IDS = (
    "S01", "S02", "S03", "S04", "S05"
)


def export_final_statistics(
    dataset,
    expected_qids,
    system_reports,
    dataset_dir,
    protocol_path,
    expected_protocol_sha256,
    freeze_fingerprint,
):

    dataset_dir = Path(dataset_dir)
    protocol_path = Path(protocol_path)

    if file_hash(protocol_path) != (
        expected_protocol_sha256
    ):
        raise ValueError(
            "Statistical protocol hash mismatch."
        )

    protocol = json.loads(
        protocol_path.read_text(
            encoding="utf-8-sig"
        )
    )

    expected_qids = list(expected_qids)

    if (
        not expected_qids
        or len(expected_qids) != len(set(expected_qids))
    ):
        raise ValueError(
            "Invalid expected question IDs."
        )

    reports = {
        r["system_id"]: r
        for r in system_reports
    }

    if (
        len(system_reports) != 5
        or set(reports) != set(SYSTEM_IDS)
    ):
        raise ValueError(
            "Expected five unique system reports."
        )

    frames = []
    source_hashes = {}

    for sid in SYSTEM_IDS:

        report = reports[sid]

        if report["status"] != "PASS":
            raise ValueError(
                f"Incomplete system: {sid}"
            )

        if report["dataset"] != dataset:
            raise ValueError(
                f"Dataset mismatch: {sid}"
            )

        if report["completed_predictions"] != (
            len(expected_qids)
        ):
            raise ValueError(
                f"Prediction count mismatch: {sid}"
            )

        run_id = (
            f"G10-{dataset}-{sid}-win-batool-v1"
        )

        path = (
            dataset_dir / sid
            / f"{run_id}.evaluation.csv"
        )

        actual_hash = file_hash(path)

        if actual_hash != (
            report["evaluation_csv_sha256"]
        ):
            raise ValueError(
                f"Evaluation CSV hash mismatch: {sid}"
            )

        source_hashes[sid] = actual_hash

        frame = pd.read_csv(
            path,
            keep_default_na=False,
        )

        if frame["qid"].tolist() != expected_qids:
            raise ValueError(
                f"Question alignment mismatch: {sid}"
            )

        if not frame["system"].eq(sid).all():
            raise ValueError(
                f"System identity mismatch: {sid}"
            )

        if not frame["run_id"].eq(run_id).all():
            raise ValueError(
                f"Run identity mismatch: {sid}"
            )

        for metric in ("em", "f1", "contains"):

            expected = report["summary"][
                f"mean_{metric}"
            ]

            if not np.isclose(
                frame[metric].mean(),
                expected,
                atol=1e-10,
                rtol=0,
            ):
                raise ValueError(
                    f"Metric summary mismatch: {sid}"
                )

        frame["system_id"] = sid

        frames.append(frame)

    predictions = pd.concat(
        frames,
        ignore_index=True,
    )

    if len(predictions) != (
        5 * len(expected_qids)
    ):
        raise ValueError(
            "Consolidated prediction count mismatch."
        )

    if predictions.duplicated(
        ["system_id", "qid"]
    ).any():
        raise ValueError(
            "Duplicate system-question records."
        )

    summary, comparisons = analyze_dataset(
        predictions,
        expected_qids,
        protocol,
        dataset,
    )

    if len(summary) != 5 or len(comparisons) != 6:
        raise ValueError(
            "Statistical output count mismatch."
        )

    output_dir = dataset_dir / "Statistical_Analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "Final_Predictions.csv": predictions,
        "Final_System_Summary.csv": summary,
        "Final_Paired_Comparisons.csv": comparisons,
    }

    hashes = {}

    for name, frame in outputs.items():

        path = output_dir / name

        temporary = path.with_suffix(".csv.tmp")

        frame.to_csv(
            temporary,
            index=False,
        )

        temporary.replace(path)

        hashes[name] = file_hash(path)

    result = {
        "status": "PASS",
        "dataset": dataset,
        "n_questions": len(expected_qids),
        "systems": 5,
        "predictions": len(predictions),
        "paired_comparisons": 6,
        "freeze_fingerprint": freeze_fingerprint,
        "protocol_sha256": expected_protocol_sha256,
        "source_evaluation_hashes": source_hashes,
        "output_hashes": hashes,
        "new_predictions_generated": 0,
    }

    atomic_json(
        output_dir / "Statistical_Report.json",
        result,
    )

    return result
