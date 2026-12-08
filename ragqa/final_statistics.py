"""Predefined paired comparisons for final QA evaluation."""

import numpy as np
import pandas as pd

from ragqa.statistical_analysis import (
    paired_bootstrap,
    paired_permutation_test,
    mcnemar_exact,
    holm_adjust,
    clustered_bootstrap,
)

SYSTEM_IDS = [
    "S01", "S02", "S03", "S04", "S05"
]

EXPECTED_PAIRS = [
    ("S05", "S01"),
    ("S04", "S01"),
    ("S04", "S02"),
    ("S02", "S03"),
    ("S04", "S03"),
    ("S05", "S04"),
]


def analyze_dataset(
    predictions,
    expected_qids,
    protocol,
    dataset,
):

    if dataset not in ("test", "own", "synthetic"):
        raise ValueError("Invalid dataset.")

    expected_qids = list(expected_qids)

    n = len(expected_qids)

    if n == 0 or len(set(expected_qids)) != n:
        raise ValueError("Invalid expected question IDs.")

    if len(predictions) != n * 5:
        raise ValueError("Incorrect prediction count.")

    required_columns = {
        "system_id",
        "qid",
        "doc_id",
        "em",
        "f1",
        "contains",
        "generation_latency_s",
    }

    if not required_columns.issubset(
        predictions.columns
    ):
        raise ValueError("Missing prediction columns.")

    if set(predictions["system_id"]) != set(SYSTEM_IDS):
        raise ValueError("Unexpected system IDs.")

    if predictions.duplicated(
        ["system_id", "qid"]
    ).any():
        raise ValueError("Duplicate predictions.")

    pairs = [
        (c["system_a"], c["system_b"])
        for c in protocol["comparisons"]
    ]

    if pairs != EXPECTED_PAIRS:
        raise ValueError("Comparison protocol mismatch.")

    if protocol["holm_family_size"] != 6:
        raise ValueError("Invalid Holm family size.")

    if protocol["holm_families"] != (
        "separate_by_metric_and_dataset"
    ):
        raise ValueError("Invalid Holm family definition.")

    seed = protocol["seed"]

    n_boot = protocol["bootstrap_resamples"]

    n_perm = protocol["permutation_resamples"]

    alpha = protocol["alpha"]

    groups = {}

    summaries = []

    for sid in SYSTEM_IDS:

        group = predictions[
            predictions["system_id"] == sid
        ].copy()

        if set(group["qid"]) != set(expected_qids):
            raise ValueError(
                f"Question mismatch: {sid}"
            )

        group = group.set_index("qid").loc[
            expected_qids
        ]

        if group["doc_id"].isna().any():
            raise ValueError("Missing document IDs.")

        if group["doc_id"].astype(str).str.strip().eq("").any():
            raise ValueError("Empty document IDs.")

        for col in (
            "em", "f1", "contains",
            "generation_latency_s"
        ):

            group[col] = pd.to_numeric(
                group[col],
                errors="raise"
            )

            if not np.isfinite(group[col]).all():
                raise ValueError(
                    f"Nonfinite values: {sid} {col}"
                )

        if not group["f1"].between(0, 1).all():
            raise ValueError("Invalid F1.")

        if not group["em"].isin([0, 1]).all():
            raise ValueError("Invalid EM.")

        if not group["contains"].isin([0, 1]).all():
            raise ValueError("Invalid containment.")

        if not group["generation_latency_s"].ge(0).all():
            raise ValueError("Invalid latency.")

        groups[sid] = group

        summaries.append({
            "dataset": dataset,
            "system_id": sid,
            "n_questions": n,
            "n_documents": group["doc_id"].nunique(),
            "mean_em": float(group["em"].mean()),
            "mean_f1": float(group["f1"].mean()),
            "mean_contains": float(
                group["contains"].mean()
            ),
            "mean_generation_latency_s": float(
                group["generation_latency_s"].mean()
            ),
            "median_generation_latency_s": float(
                group["generation_latency_s"].median()
            ),
        })

    reference_docs = groups["S01"]["doc_id"]

    for sid in SYSTEM_IDS:

        if not reference_docs.equals(
            groups[sid]["doc_id"]
        ):
            raise ValueError(
                f"Document alignment mismatch: {sid}"
            )

    comparisons = []

    for comparison in protocol["comparisons"]:

        sid_a = comparison["system_a"]
        sid_b = comparison["system_b"]

        a = groups[sid_a]
        b = groups[sid_b]

        f1_a = a["f1"].to_numpy()
        f1_b = b["f1"].to_numpy()

        em_a = a["em"].to_numpy()
        em_b = b["em"].to_numpy()

        boot = paired_bootstrap(
            f1_a,
            f1_b,
            n_boot=n_boot,
            seed=seed,
        )

        em_boot = paired_bootstrap(
            em_a,
            em_b,
            n_boot=n_boot,
            seed=seed,
        )

        # D28: clustered sensitivity is restricted to test.
        cluster = None

        if dataset == "test":
            cluster = clustered_bootstrap(
                f1_a,
                f1_b,
                a["doc_id"].tolist(),
                n_boot=n_boot,
                seed=seed,
            )

        f1_p = paired_permutation_test(
            f1_a,
            f1_b,
            n_resamples=n_perm,
            seed=seed,
        )

        em_test = mcnemar_exact(
            em_a,
            em_b,
        )

        comparisons.append({

            "dataset": dataset,

            **comparison,

            "n_questions": n,

            "n_documents": a["doc_id"].nunique(),

            "mean_f1_a": float(f1_a.mean()),

            "mean_f1_b": float(f1_b.mean()),

            "f1_difference":
                boot["mean_difference"],

            "f1_ci_lower": boot["ci_lower"],

            "f1_ci_upper": boot["ci_upper"],

            "f1_cluster_ci_lower":
                cluster["ci_lower"] if cluster is not None else None,

            "f1_cluster_ci_upper":
                cluster["ci_upper"] if cluster is not None else None,

            "f1_p_value": f1_p,

            "mean_em_a": float(em_a.mean()),

            "mean_em_b": float(em_b.mean()),

            "em_difference": float(
                em_a.mean() - em_b.mean()
            ),

            "em_ci_lower": em_boot["ci_lower"],

            "em_ci_upper": em_boot["ci_upper"],

            "em_p_value": em_test["p_value"],

            "system_a_only_correct":
                em_test["leader_only_correct"],

            "system_b_only_correct":
                em_test["alternative_only_correct"],

            "mean_latency_a_s": float(
                a["generation_latency_s"].mean()
            ),

            "mean_latency_b_s": float(
                b["generation_latency_s"].mean()
            ),

            "latency_difference_s": float(
                a["generation_latency_s"].mean()
                - b["generation_latency_s"].mean()
            ),
        })

    results = pd.DataFrame(comparisons)

    results["f1_p_holm"] = holm_adjust(
        results["f1_p_value"].tolist()
    )

    results["em_p_holm"] = holm_adjust(
        results["em_p_value"].tolist()
    )

    results["f1_significant"] = (
        results["f1_p_holm"] <= alpha
    )

    results["em_significant"] = (
        results["em_p_holm"] <= alpha
    )

    return pd.DataFrame(summaries), results
