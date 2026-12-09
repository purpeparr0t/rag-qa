import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from ragqa.final_statistics import analyze_dataset
from ragqa.final_datasets import split_ids_hash


BASE = Path("scripts/experiments/g10_final_evaluation")


@pytest.fixture
def protocol():
    data = json.loads(
        (BASE / "final_comparison_protocol.json")
        .read_text(encoding="utf-8")
    )
    data["bootstrap_resamples"] = 100
    data["permutation_resamples"] = 100
    return data


@pytest.fixture
def predictions():
    rows = []

    for s in range(1, 6):
        for q in range(6):
            correct = int((s + q) % 3 != 0)

            rows.append({
                "system_id": f"S{s:02d}",
                "qid": f"synthetic-{q}",
                "doc_id": f"doc-{q // 2}",
                "em": correct,
                "f1": 1.0 if correct else 0.25,
                "contains": correct,
                "generation_latency_s": 0.5
            })

    return pd.DataFrame(rows)


def test_d28_registry_approved():
    registry = json.loads(
        (BASE / "final_system_registry.json")
        .read_text(encoding="utf-8")
    )

    assert registry["status"] == "FROZEN"
    assert registry["final_execution_permitted"] is False

    for flag in (
        "team_approved",
        "held_out_test_permitted",
        "custom_corpus_frozen",
        "joint_execution_approval_required"
    ):
        assert registry[flag] is True

    assert len(registry["systems"]) == 5
    assert registry["datasets"]["own"]["provisional"] is False


def test_d28_own_split_hash():
    registry = json.loads(
        (BASE / "final_system_registry.json")
        .read_text(encoding="utf-8")
    )

    assert split_ids_hash("data/splits/own.txt") == (
        registry["datasets"]["own"]["split_ids_sha256"]
    )


def test_d28_statistical_protocol(protocol):
    assert protocol["status"] == "FROZEN"
    assert protocol["team_approved"] is True
    assert protocol["sensitivity_analysis_datasets"] == ["test"]
    assert protocol["holm_family_size"] == 6
    assert len(protocol["comparisons"]) == 6
    assert protocol["holm_families"] == (
        "separate_by_metric_and_dataset"
    )
    assert protocol["post_test_tuning_permitted"] is False


@pytest.mark.parametrize("dataset", ["test", "own"])
def test_d28_clustered_bootstrap_scope(
    dataset, predictions, protocol
):
    qids = [f"synthetic-{q}" for q in range(6)]

    with patch(
        "ragqa.final_statistics.clustered_bootstrap",
        return_value={
            "ci_lower": -0.1,
            "ci_upper": 0.1
        }
    ) as mocked:

        summary, comparisons = analyze_dataset(
            predictions, qids, protocol, dataset
        )

        assert len(summary) == 5
        assert len(comparisons) == 6

        assert comparisons["f1_p_holm"].between(0, 1).all()
        assert comparisons["em_p_holm"].between(0, 1).all()

        columns = [
            "f1_cluster_ci_lower",
            "f1_cluster_ci_upper"
        ]

        if dataset == "test":
            assert mocked.call_count == 6
            assert comparisons[columns].notna().all().all()
        else:
            mocked.assert_not_called()
            assert comparisons[columns].isna().all().all()
