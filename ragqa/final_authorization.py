"""Authorization safeguards for final evaluation."""

import json
import subprocess
from pathlib import Path

from ragqa import config
from ragqa.evaluation import canonical_hash, file_hash


REQUIRED_SOURCES = frozenset({
    "requirements-lock-windows-batool.txt",
    "ragqa/config.py",
    "ragqa/env.py",
    "ragqa/evaluation.py",
    "ragqa/evidence.py",
    "ragqa/final_authorization.py",
    "ragqa/final_datasets.py",
    "ragqa/final_evidence.py",
    "ragqa/final_evidence_exports.py",
    "ragqa/final_exports.py",
    "ragqa/final_statistics.py",
    "ragqa/generators/context.py",
    "ragqa/generators/flan_t5.py",
    "ragqa/generators/prompts.py",
    "ragqa/generators/shared_model.py",
    "ragqa/interface.py",
    "ragqa/metrics.py",
    "ragqa/schema.py",
    "ragqa/statistical_analysis.py",
    "scripts/experiments/g10_final_evaluation/final_comparison_protocol.json",
    "scripts/experiments/g10_final_evaluation/final_system_registry.json",
    "scripts/experiments/g10_final_evaluation/run_final_evaluation.py",
})


def build_source_manifest():
    """Hash every mandatory final evaluation source."""

    return {
        name: file_hash(config.ROOT / name)
        for name in sorted(REQUIRED_SOURCES)
    }


def verify_final_authorization(
    freeze_path,
    approval_path,
    question_set,
    system_id,
):
    freeze_path = Path(freeze_path)
    approval_path = Path(approval_path)

    if not freeze_path.is_file():
        raise PermissionError(
            "Final experiment freeze is missing."
        )

    if not approval_path.is_file():
        raise PermissionError(
            "Team approval is missing."
        )

    freeze = json.loads(
        freeze_path.read_text(encoding="utf-8")
    )

    approval = json.loads(
        approval_path.read_text(encoding="utf-8")
    )

    fingerprint = canonical_hash(freeze)

    if approval.get("approved") is not True:
        raise PermissionError(
            "Final evaluation has not been approved."
        )

    if approval.get("freeze_fingerprint") != fingerprint:
        raise PermissionError(
            "Approval does not match the experiment freeze."
        )

    if set(approval.get("approved_by", [])) != {
        "Batool", "Yusra"
    }:
        raise PermissionError(
            "Both team members must approve."
        )

    if not approval.get("approval_date"):
        raise PermissionError(
            "Approval date is missing."
        )

    if freeze.get("held_out_test_permitted") is not True:
        raise PermissionError(
            "Held-out evaluation is not permitted."
        )

    if question_set not in ("test", "own"):
        raise ValueError(
            "Unsupported final question set."
        )

    if question_set not in freeze["datasets"]:
        raise PermissionError(
            "Dataset is not registered."
        )

    if system_id not in freeze["systems"]:
        raise PermissionError(
            "System is not registered."
        )

    if question_set not in freeze["systems"][system_id]["datasets"]:
        raise PermissionError(
            "System is not approved for this dataset."
        )

    current_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=config.ROOT,
        text=True,
    ).strip()

    if current_commit != freeze["git_commit"]:
        raise ValueError("Git commit mismatch.")

    tracked_changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=config.ROOT,
        text=True,
    ).strip()

    if tracked_changes:
        raise ValueError(
            "Tracked repository files have changed."
        )

    source_hashes = freeze["source_hashes"]

    required_sources = REQUIRED_SOURCES

    if not required_sources.issubset(source_hashes):
        raise ValueError(
            "Required source hashes are missing."
        )

    for name, expected_hash in source_hashes.items():

        path = config.ROOT / name

        if file_hash(path) != expected_hash:
            raise ValueError(
                f"Source integrity failure: {name}"
            )

    frozen_files = freeze["frozen_file_hashes"]

    if not frozen_files:
        raise ValueError(
            "Frozen input file hashes are missing."
        )

    for name, expected_hash in frozen_files.items():

        if file_hash(Path(name)) != expected_hash:
            raise ValueError(
                f"Frozen input integrity failure: {name}"
            )

    return {
        "freeze_fingerprint": fingerprint,
        "git_commit": current_commit,
        "dataset": freeze["datasets"][question_set],
        "system": freeze["systems"][system_id],
        "freeze": freeze,
    }
