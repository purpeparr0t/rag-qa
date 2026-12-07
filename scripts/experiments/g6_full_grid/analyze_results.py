"""Analyze the completed G6 full-grid experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ragqa.selection import select_configuration

from ragqa.statistical_analysis import (
    paired_bootstrap,
    paired_permutation_test,
    mcnemar_exact,
    holm_adjust,
    clustered_bootstrap,
)

EXPECTED_IDS = [f"C{i:02d}" for i in range(1, 13)]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(df, summaries, expected_qids):

    if len(df) != 2400:
        raise ValueError("Expected exactly 2400 predictions.")

    if len(expected_qids) != 200 or len(set(expected_qids)) != 200:
        raise ValueError("Invalid expected question IDs.")

    if sorted(df["configuration_id"].unique()) != EXPECTED_IDS:
        raise ValueError("Invalid configuration IDs.")

    if df.duplicated(["configuration_id", "qid"]).any():
        raise ValueError("Duplicate predictions.")

    if len(summaries) != 12:
        raise ValueError("Expected 12 configuration summaries.")

    if sorted(summaries["configuration_id"]) != EXPECTED_IDS:
        raise ValueError("Invalid summary configuration IDs.")

    groups = {}
    selection_rows = []

    for cid in EXPECTED_IDS:

        group = df[df["configuration_id"] == cid].copy()

        if len(group) != 200:
            raise ValueError(f"Incomplete configuration: {cid}")

        if set(group["qid"]) != set(expected_qids):
            raise ValueError(f"Question mismatch: {cid}")

        group = group.set_index("qid").loc[expected_qids]

        for col in ["f1", "em", "generation_latency_s"]:
            values = group[col].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(f"Invalid {col}: {cid}")

        if not group["f1"].between(0, 1).all():
            raise ValueError(f"Invalid F1: {cid}")

        if not group["em"].isin([0, 1]).all():
            raise ValueError(f"Invalid EM: {cid}")

        if not group["generation_latency_s"].ge(0).all():
            raise ValueError(f"Invalid latency: {cid}")

        groups[cid] = group

        summary = summaries[
            summaries["configuration_id"] == cid
        ].iloc[0].to_dict()

        for col in [
            "evidence_available",
            "unsupported_answer_proxy"
        ]:
            if not group[col].isin([0, 1]).all():
                raise ValueError(f"Invalid {col}: {cid}")

        absent = group[group["evidence_available"] == 0]

        unsupported = (
            float(absent["unsupported_answer_proxy"].mean())
            if len(absent) else None
        )

        calculated = {
            "mean_f1": float(group["f1"].mean()),
            "mean_em": float(group["em"].mean()),
            "mean_latency_s": float(
                group["generation_latency_s"].mean()
            ),
            "unsupported_answer_rate": unsupported,
        }

        for key, value in calculated.items():

            recorded = summary[key]

            if value is None:
                if not pd.isna(recorded):
                    raise ValueError(f"Summary mismatch: {cid} {key}")
            elif not np.isclose(
                value, float(recorded),
                rtol=0, atol=1e-10
            ):
                raise ValueError(f"Summary mismatch: {cid} {key}")

        summary.update(calculated)
        selection_rows.append(summary)

    leader = sorted(
        selection_rows,
        key=lambda r: (-r["mean_f1"], r["configuration_id"])
    )[0]["configuration_id"]

    reference = groups[leader]
    comparisons = []

    for cid in EXPECTED_IDS:

        if cid == leader:
            continue

        alternative = groups[cid]

        if not reference["doc_id"].equals(alternative["doc_id"]):
            raise ValueError(f"Document alignment failed: {cid}")

        a = reference["f1"].to_numpy()
        b = alternative["f1"].to_numpy()

        boot = paired_bootstrap(a, b)

        cluster = clustered_bootstrap(
            a, b, reference["doc_id"].tolist()
        )

        em = mcnemar_exact(
            reference["em"].to_numpy(),
            alternative["em"].to_numpy()
        )

        comparisons.append({
            "leader": leader,
            "alternative": cid,
            "f1_difference": boot["mean_difference"],
            "f1_ci_lower": boot["ci_lower"],
            "f1_ci_upper": boot["ci_upper"],
            "cluster_ci_lower": cluster["ci_lower"],
            "cluster_ci_upper": cluster["ci_upper"],
            "f1_p_value": paired_permutation_test(a, b),
            "em_difference": float(
                reference["em"].mean()
                - alternative["em"].mean()
            ),
            "em_p_value": em["p_value"],
            "leader_only_correct": em["leader_only_correct"],
            "alternative_only_correct": em[
                "alternative_only_correct"
            ],
        })

    results = pd.DataFrame(comparisons)

    results["f1_p_holm"] = holm_adjust(
        results["f1_p_value"].tolist()
    )

    results["em_p_holm"] = holm_adjust(
        results["em_p_value"].tolist()
    )

    results["f1_significant"] = results["f1_p_holm"] <= 0.05
    results["em_significant"] = results["em_p_holm"] <= 0.05

    selection = select_configuration(selection_rows)

    selection.update({
        "f1_leader": leader,
        "n_predictions": 2400,
        "n_configurations": 12,
        "n_questions": 200,
        "n_comparisons": 11,
        "statistical_tests_affect_selection": False,
        "interpretation": "Exploratory tuning-set comparisons",
    })

    return selection, results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)

    args = parser.parse_args()

    root = args.results_dir

    prediction_path = root / "Full_Grid_Predictions.csv"
    summary_path = root / "Full_Grid_Summary.csv"
    report_path = root / "Full_Grid_Report.json"

    report = json.loads(
        report_path.read_text(encoding="utf-8-sig")
    )

    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8-sig")
    )

    if manifest["question_set"] != "answer_tune":
        raise ValueError("Only answer_tune is permitted.")

    if file_hash(prediction_path) != report["prediction_csv_sha256"]:
        raise ValueError("Prediction file integrity failure.")

    if file_hash(summary_path) != report["summary_csv_sha256"]:
        raise ValueError("Summary file integrity failure.")

    df = pd.read_csv(prediction_path)
    summaries = pd.read_csv(summary_path)

    selection, comparisons = analyze(
        df, summaries, manifest["question_ids"]
    )

    output = root / "Statistical_Analysis"
    output.mkdir(exist_ok=True)

    comparisons.to_csv(
        output / "Paired_Comparisons.csv",
        index=False
    )

    selection["prediction_csv_sha256"] = file_hash(prediction_path)
    selection["summary_csv_sha256"] = file_hash(summary_path)
    selection["manifest_sha256"] = file_hash(args.manifest)

    (output / "Final_Selection.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print(json.dumps(selection, indent=2))
    print("G6.7 STATISTICAL ANALYSIS: PASS")


if __name__ == "__main__":
    main()
