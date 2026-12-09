"""Build the final experiment freeze without running inference."""

import argparse
import hashlib
import json
import subprocess

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

from ragqa import config

from ragqa.evaluation import (
    canonical_hash,
    file_hash,
    atomic_json,
)

from ragqa.final_authorization import (
    build_source_manifest,
)

from ragqa.final_datasets import (
    FINAL_DATASETS,
    TEST_SPLIT_IDS_SHA256,
    split_ids_hash,
)

from run_final_evaluation import (
    load_passages,
    load_frozen_evidence_chunks,
    GeneratorConfig,
    FREEZE,
    APPROVAL,
)

HERE = Path(__file__).resolve().parent

SYSTEMS = ("S01", "S02", "S03", "S04", "S05")

RETRIEVERS = {
    "S02": "BM25-50",
    "S03": "Dense-50",
    "S04": "RET05",
    "S05": "RET05",
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )



def lf_file_hash(path):
    """Portable SHA-256 with LF-normalized line endings."""
    data = Path(path).read_bytes()
    return hashlib.sha256(
        data.replace(b"\r\n", b"\n")
    ).hexdigest()


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=config.ROOT,
        text=True,
    ).strip()


def make_template():

    return {
        "custom_corpus_frozen": False,
        "holm_family_definition_confirmed": False,
        "retrieval_protocol_approved": False,
        "retrieval_authorization_reference": "",
        "datasets": {
            dataset: {
                "evidence_chunks_file": "",
                "retrieval_caches": {
                    "BM25-50": "",
                    "Dense-50": "",
                    "RET05": "",
                },
                "retrieval_metrics_file": "",
                "retrieval_metadata_file": "",
            }
            for dataset in ("test", "own")
        },
    }


def build_freeze(inputs):

    require(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=no",
        ),
        "Tracked repository files must be clean.",
    )

    commit = git("rev-parse", "HEAD")

    require(
        inputs["custom_corpus_frozen"] is True,
        "Custom corpus has not been frozen.",
    )

    require(
        inputs["holm_family_definition_confirmed"] is True,
        "Holm correction families are unconfirmed.",
    )

    require(
        inputs["retrieval_protocol_approved"] is True,
        "Retrieval protocol is unapproved.",
    )

    require(
        bool(inputs["retrieval_authorization_reference"].strip()),
        "Retrieval authorization reference is missing.",
    )

    registry_path = HERE / "final_system_registry.json"
    protocol_path = HERE / "final_comparison_protocol.json"

    registry = read_json(registry_path)
    protocol = read_json(protocol_path)

    require(
        registry.get("final_execution_permitted") is False,
        "Execution permission must remain false before joint approval.",
    )

    # D28 protocol approval is necessary but does not
    # replace the separate execution authorization.
    require(
        registry["status"] == "FROZEN"
        and protocol["status"] == "FROZEN",
        "D28 protocol has not been frozen.",
    )

    for flag in (
        "team_approved",
        "held_out_test_permitted",
        "custom_corpus_frozen",
    ):
        require(
            registry.get(flag) is True,
            f"Registry approval missing: {flag}",
        )

    require(
        protocol.get("team_approved") is True
        and protocol.get("held_out_test_permitted") is True,
        "Statistical protocol is unapproved.",
    )

    require(
        protocol.get("sensitivity_analysis_datasets") == ["test"],
        "D28 clustered bootstrap scope mismatch.",
    )

    require(
        registry["datasets"]["own"]["provisional"] is False,
        "Own corpus remains provisional.",
    )

    require(
        protocol["holm_families"]
        == "separate_by_metric_and_dataset",
        "Unexpected Holm correction definition.",
    )

    require(
        len(protocol["comparisons"]) == 6,
        "Expected six predefined comparisons.",
    )

    require(
        set(registry["systems"]) == set(SYSTEMS),
        "Unexpected system registry.",
    )

    frozen_files = {}

    def freeze_file(value):

        require(bool(value), "Required file path is missing.")

        path = Path(value).resolve()

        require(path.is_file(), f"Missing file: {path}")

        frozen_files[str(path)] = file_hash(path)

        return path

    freeze_file(registry_path)
    freeze_file(protocol_path)

    freeze_file(config.DATA_SPLITS / "retrieval_tune.txt")
    freeze_file(config.DATA_SPLITS / "answer_tune.txt")

    systems = deepcopy(registry["systems"])

    for sid, system in systems.items():

        GeneratorConfig(**system["generator_config"])

        system["passages_files"] = {}
        system["passages_sha256"] = {}

        require(
            system["retrieval_configuration"]
            == RETRIEVERS.get(sid),
            f"Unexpected retrieval configuration: {sid}",
        )

    datasets = {}
    portable_export_hashes = {}

    for dataset in ("test", "own"):

        spec = inputs["datasets"][dataset]

        split_path = freeze_file(
            config.DATA_SPLITS / f"{dataset}.txt"
        )

        question_path = freeze_file(
            config.DATA_PROCESSED
            / FINAL_DATASETS[dataset]["questions_file"]
        )

        # Read split IDs only, not question/answer records.

        qids = [
            line.strip()
            for line in split_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        require(
            len(qids) == len(set(qids)),
            f"Duplicate IDs: {dataset}",
        )

        require(
            len(qids)
            == registry["datasets"][dataset]["n_questions"],
            f"Unexpected question count: {dataset}",
        )

        require(
            split_ids_hash(split_path)
            == registry["datasets"][dataset]["split_ids_sha256"],
            f"Registered split hash mismatch: {dataset}",
        )

        if dataset == "test":

            require(
                split_ids_hash(split_path) == TEST_SPLIT_IDS_SHA256
                == registry["datasets"][dataset]["split_ids_sha256"],
                "Original held-out split has changed.",
            )

            for tuning in ("retrieval_tune", "answer_tune"):

                tuning_ids = set(
                    (
                        config.DATA_SPLITS / f"{tuning}.txt"
                    ).read_text(encoding="utf-8").split()
                )

                require(
                    not tuning_ids.intersection(qids),
                    f"Overlap with {tuning}",
                )

        chunks_path = freeze_file(
            spec["evidence_chunks_file"]
        )

        datasets[dataset] = {
            "question_set": dataset,
            "name": registry["datasets"][dataset]["name"],
            "n_questions": len(qids),
            "split_ids_sha256": split_ids_hash(split_path),
            "questions_file_sha256": file_hash(question_path),
            "evidence_chunks_file": str(chunks_path),
            "retrieval_metrics_file": str(
                freeze_file(spec["retrieval_metrics_file"])
            ),
            "retrieval_metadata_file": str(
                freeze_file(spec["retrieval_metadata_file"])
            ),
        }


        metadata_path = Path(
            datasets[dataset]["retrieval_metadata_file"]
        )
        metadata = read_json(metadata_path)

        require(
            metadata["split"] == dataset
            and metadata["questions"] == len(qids)
            and metadata["chunk_size"] == 50
            and metadata["top_k"] == 10,
            f"Export metadata mismatch: {dataset}",
        )

        require(
            metadata["split_ids_sha256"]
            == datasets[dataset]["split_ids_sha256"],
            f"Export split hash mismatch: {dataset}",
        )

        export_paths = [
            chunks_path,
            Path(datasets[dataset]["retrieval_metrics_file"]),
        ]

        export_paths.extend(
            Path(value).resolve()
            for value in spec["retrieval_caches"].values()
        )

        require(
            {p.name for p in export_paths}
            == set(metadata["outputs"]),
            f"Export file list mismatch: {dataset}",
        )

        portable = {}

        for export_path in export_paths:

            expected = metadata["outputs"][export_path.name]
            digest = lf_file_hash(export_path)

            require(
                digest == expected["sha256"],
                f"LF export hash mismatch: {export_path.name}",
            )

            entry = {"lf_sha256": digest}

            if export_path.name.endswith("_passages.json"):

                mapping = read_json(export_path)

                require(
                    list(mapping) == qids,
                    f"Export question order mismatch: {export_path.name}",
                )

                canonical = canonical_hash(mapping)

                require(
                    canonical == expected["canonical_sha256"],
                    f"Canonical hash mismatch: {export_path.name}",
                )

                entry["canonical_sha256"] = canonical

            portable[export_path.name] = entry

        portable_export_hashes[dataset] = {
            "split_ids_sha256": metadata["split_ids_sha256"],
            "metadata_lf_sha256": lf_file_hash(metadata_path),
            "files": portable,
        }

        chunks = load_frozen_evidence_chunks(
            dataset,
            {
                "dataset": datasets[dataset],
                "freeze": {
                    "frozen_file_hashes": frozen_files,
                },
            },
        )

        question_ids = [
            SimpleNamespace(qid=qid)
            for qid in qids
        ]

        for sid, system in systems.items():

            if sid == "S01":

                mapping = {}

            else:

                cache_path = freeze_file(
                    spec["retrieval_caches"][
                        RETRIEVERS[sid]
                    ]
                )

                mapping = read_json(cache_path)

                system["passages_files"][dataset] = str(
                    cache_path
                )

            system["passages_sha256"][dataset] = (
                canonical_hash(mapping)
            )

            validated = load_passages(
                system,
                dataset,
                question_ids,
            )

            for ranked in validated.values():

                for passage in ranked:

                    pid = passage["passage_id"]

                    require(
                        pid in chunks,
                        f"Missing annotated chunk: {pid}",
                    )

                    require(
                        chunks[pid]["text"] == passage["text"],
                        f"Passage text mismatch: {pid}",
                    )

        require(
            systems["S04"]["passages_sha256"][dataset]
            == systems["S05"]["passages_sha256"][dataset],
            "Hybrid cache mismatch.",
        )

        print(
            f"[PASS] {dataset}: {len(qids)} questions, "
            "five systems, three retrieval caches"
        )

    source_hashes = build_source_manifest()

    builder_path = Path(__file__).resolve()

    source_hashes[
        builder_path.relative_to(config.ROOT).as_posix()
    ] = file_hash(builder_path)

    for name, digest in frozen_files.items():

        require(
            file_hash(name) == digest,
            f"Input changed during freeze: {name}",
        )

    require(
        git("rev-parse", "HEAD") == commit,
        "Git commit changed during freeze.",
    )

    require(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=no",
        ),
        "Repository changed during freeze.",
    )

    return {
        "experiment": "G10_Final_Evaluation",
        "freeze_version": "1.0",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": commit,
        "machine": registry["machine"],
        "backend": registry["backend"],
        "cpu_threads": registry["cpu_threads"],
        "seed": registry["seed"],
        "datasets": datasets,
        "systems": systems,
        "retrieval_configurations":
            registry["retrieval_configurations"],
        "statistical_protocol": protocol,
        "source_hashes": source_hashes,
        "frozen_file_hashes": frozen_files,
        "portable_export_hashes": portable_export_hashes,
        "custom_corpus_frozen": True,
        "holm_family_definition_confirmed": True,
        "retrieval_authorization_reference":
            inputs["retrieval_authorization_reference"],
        "held_out_test_permitted": True,
        "post_test_tuning_permitted": False,
        "joint_approval_required": True,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        required=True,
        choices=["template", "build"],
    )

    parser.add_argument(
        "--inputs",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    if args.stage == "template":

        require(
            not args.inputs.exists(),
            "Input template already exists.",
        )

        atomic_json(
            args.inputs,
            make_template(),
        )

        print("Input template created:", args.inputs)

        return

    require(
        not FREEZE.exists(),
        "An experiment freeze already exists.",
    )

    require(
        not APPROVAL.exists(),
        "An approval file already exists.",
    )

    freeze = build_freeze(
        read_json(args.inputs)
    )

    fingerprint = canonical_hash(freeze)

    atomic_json(FREEZE, freeze)

    print("Freeze:", FREEZE)
    print("Freeze fingerprint:", fingerprint)
    print("Joint approval required: True")
    print("Team approval created: False")
    print("New predictions generated: 0")


if __name__ == "__main__":
    main()
