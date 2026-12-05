import csv
import json
import hashlib
import random
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ragqa.evaluation import (
    load_answer_tune,
    run_evaluation
)

from ragqa.generators.flan_t5 import (
    GeneratorConfig,
    FlanT5Generator
)

# ==================================================
# Paths and experiment settings
# ==================================================

BASE = Path(r"C:\rag-migration")

VALIDATION = BASE / "Local_Validation"

ROOT = VALIDATION / "G6_R6_Frozen_Full_Grid"

RESULTS = ROOT / "Runs"

RESULTS.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = (
    ROOT / "G6_R5_Preparation_Manifest.json"
)

SEED = 20261124

THREADS = 4

CONFIG_FIELDS = (
    "model_id",
    "model_revision",
    "model_configuration",
    "generation_mode",
    "prompt_id",
    "decoding_strategy",
    "num_beams",
    "context_budget_words",
    "max_input_tokens",
    "max_new_tokens",
    "do_sample",
    "num_return_sequences",
    "seed"
)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_jsonl(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def save_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ==================================================
# Load and validate all experiment inputs
# ==================================================

class ExperimentInputs:

    def __init__(self):

        self.manifest = read_json(
            MANIFEST_PATH
        )

        m = self.manifest

        assert m["status"] == "PASS"
        assert m["question_set"] == "answer_tune"
        assert m["planned_total_new_predictions"] == 2400
        assert m["retrieval_configuration"]["configuration_id"] == "RET05"
        assert m["held_out_test_evaluated"] is False
        assert m["registry_sha256"] == "d380f28e408807dc9d82a26cd61d5ba64430db74ac8c787c054106b45c2d99eb"
        assert m["retrieval_cache_sha256"] == "992881c53dd10d4d9ab9319b45c5f796bef188329540d9202245e35f745ffc3f"
        assert m["evidence_csv_sha256"] == "d00d5b32458417e33f0c694f843932c10dfa08ea8c35a913e2285ae9bda0215f"
        assert m["baseline_csv_sha256"] == "9425e7e84999e6e24a4a33b260c6773ca9dbd0c420dab0e6d75363d5884f4fa0"

        current_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True
        ).strip()

        assert current_commit == m["git_commit"]

        tracked_changes = subprocess.check_output(
            ["git", "status", "--porcelain",
             "--untracked-files=no"],
            text=True
        ).strip()

        assert not tracked_changes, tracked_changes

        for name, expected in (
            m["source_hashes"].items()
        ):

            assert file_hash(
                Path(name)
            ) == expected, name

        self.questions = load_answer_tune()

        self.qmap = {
            q.qid: q for q in self.questions
        }

        assert len(self.qmap) == 200

        registry_path = Path(
            m["registry_path"]
        )

        assert file_hash(
            registry_path
        ) == m["registry_sha256"]

        self.registry = {
            r["configuration_id"]: r
            for r in read_json(registry_path)
        }

        self.candidate_ids = m["candidate_ids"]

        assert len(self.candidate_ids) == 12

        retrieval_path = (
            VALIDATION /
            "G6_R3_Hybrid50_Retrieval" /
            "RET05_Ranked_Passages.jsonl"
        )

        assert file_hash(
            retrieval_path
        ) == m["retrieval_cache_sha256"]

        self.retrieval = {
            r["qid"]: r
            for r in read_jsonl(retrieval_path)
        }

        evidence_path = (
            VALIDATION /
            "G6_R4_Evidence_Coverage" /
            "Tables" /
            "RET05_Evidence_Details.csv"
        )

        assert file_hash(
            evidence_path
        ) == m["evidence_csv_sha256"]

        evidence = pd.read_csv(
            evidence_path
        )

        self.evidence = {
            (
                r["qid"],
                int(r["context_budget_words"]),
                r["prompt_id"]
            ): r
            for r in evidence.to_dict("records")
        }

        assert len(self.evidence) == 1800

        baseline_path = Path(
            "results/closed_book/"
            "G5-CB01-win-batool-v1.evaluation.csv"
        )

        assert file_hash(
            baseline_path
        ) == m["baseline_csv_sha256"]

        baseline = pd.read_csv(
            baseline_path,
            keep_default_na=False
        )

        self.baseline = {
            r["qid"]: r
            for r in baseline.to_dict("records")
        }

        assert [q.qid for q in self.questions] == m["question_ids"]
        self.splits = {"FULL": m["question_ids"]}
        assert set(self.evidence) == {(q.qid, b, p) for q in self.questions for b in (100, 200, 300) for p in ("RAG_P1", "RAG_P2", "RAG_P6")}

        assert set(self.retrieval) == set(
            self.qmap
        )

        assert set(self.baseline) == set(
            self.qmap
        )

        print("Experiment input validation: PASS")


    def generator_config(self, cid):

        assert cid in self.candidate_ids

        record = self.registry[cid]

        kwargs = {
            key: record[key]
            for key in CONFIG_FIELDS
        }

        kwargs["device"] = "cpu"

        return GeneratorConfig(**kwargs)


    def questions_for_stage(self, stage):

        return [
            self.qmap[qid]
            for qid in self.splits[stage]
        ]


    def passages_for_questions(self, questions):

        mapping = {}

        for q in questions:

            record = self.retrieval[q.qid]

            passages = [
                {
                    "passage_id": p["passage_id"],
                    "text": p["text"],
                    "score": float(p["score"])
                }
                for p in record["passages"]
            ]

            assert len(passages) == 10

            mapping[q.qid] = passages

        return mapping


# ==================================================
# Model reuse
# ==================================================

class SharedModelPool:

    def __init__(self):

        self.owner = None

        self.model_loads = 0


    def create_generator(self, cfg):

        generator = FlanT5Generator(cfg)

        if self.owner is None:

            generator._ensure_loaded()

            self.owner = generator

            self.model_loads += 1

        else:

            assert cfg.model_id == (
                self.owner.config.model_id
            )

            assert cfg.model_revision == (
                self.owner.config.model_revision
            )

            assert cfg.device == (
                self.owner.config.device
            )

            assert cfg.model_configuration == (
                self.owner.config.model_configuration
            )

            generator._model = self.owner._model

            generator._tokenizer = (
                self.owner._tokenizer
            )

            generator.model_loading_info = dict(
                self.owner.model_loading_info
            )

        assert generator._model is (
            self.owner._model
        )

        assert generator._tokenizer is (
            self.owner._tokenizer
        )

        assert not generator._model.training

        return generator


# ==================================================
# Evidence-aware result enrichment
# ==================================================

def enrich_results(
    inputs,
    evaluation_path,
    cid,
    output_path,
    expected_qids
):

    cfg = inputs.generator_config(cid)

    df = pd.read_csv(
        evaluation_path,
        keep_default_na=False
    )

    assert len(df) == len(expected_qids)

    assert df["qid"].tolist() == list(
        expected_qids
    )

    assert not df["qid"].duplicated().any()

    enriched = []

    for row in df.to_dict("records"):

        qid = row["qid"]

        evidence = inputs.evidence[
            (
                qid,
                cfg.context_budget_words,
                cfg.prompt_id
            )
        ]

        # Verify actual preparation against G6.4.

        assert int(
            row["input_tokens"]
        ) == int(
            evidence["input_tokens"]
        )

        assert int(
            row["actual_context_words"]
        ) == int(
            evidence["actual_context_words"]
        )

        available = bool(
            int(evidence["token_coverage"])
        )

        abstention = str(
            row["abstention"]
        ).lower() in (
            "true", "1", "1.0"
        )

        prediction = str(
            row["prediction"]
        ).strip()

        empty = not bool(prediction)

        retrieval_s = float(
            inputs.retrieval[qid][
                "retrieval_latency_s"
            ]
        )

        baseline = inputs.baseline[qid]

        row.update({

            "configuration_id": cid,

            "retrieval_configuration": "RET05",

            "decoding_strategy":
                cfg.decoding_strategy,

            "num_beams": cfg.num_beams,

            "retrieval_coverage": int(
                evidence["retrieval_coverage"]
            ),

            "word_coverage": int(
                evidence["word_coverage"]
            ),

            "evidence_loss_category": evidence["outcome"],
            "exact_match_without_annotated_evidence": int(not available and float(row["em"]) == 1),
            "evidence_available": int(
                available
            ),

            "false_abstention_proxy": int(
                available and abstention
            ),

            "appropriate_abstention_proxy": int(
                not available and abstention
            ),

            "unsupported_answer_proxy": int(
                not available
                and not abstention
                and not empty
            ),

            "cached_retrieval_latency_s":
                retrieval_s,

            "estimated_pipeline_latency_s":
                retrieval_s
                + float(row["answer_latency_s"]),

            "closed_book_em":
                float(baseline["em"]),

            "closed_book_f1":
                float(baseline["f1"]),

            "em_improvement":
                float(row["em"])
                - float(baseline["em"]),

            "f1_improvement":
                float(row["f1"])
                - float(baseline["f1"])

        })

        enriched.append(row)

    result = pd.DataFrame(enriched)

    result.to_csv(
        output_path,
        index=False
    )

    return result


# ==================================================
# Evidence-aware summary
# ==================================================

def summarize_results(df, cfg, cid):

    available = df[
        df["evidence_available"] == 1
    ]

    absent = df[
        df["evidence_available"] == 0
    ]

    def safe_mean(frame, column):

        if len(frame) == 0:
            return None

        return float(
            frame[column].mean()
        )

    return {

        "configuration_id": cid,

        "prompt_id": cfg.prompt_id,

        "decoding_strategy":
            cfg.decoding_strategy,

        "num_beams": cfg.num_beams,

        "context_budget_words":
            cfg.context_budget_words,

        "n_questions": len(df),

        "mean_em": float(
            df["em"].mean()
        ),

        "mean_f1": float(
            df["f1"].mean()
        ),

        "mean_contains": float(
            df["contains"].mean()
        ),

        "evidence_coverage": float(
            df["evidence_available"].mean()
        ),

        "evidence_present_questions":
            len(available),

        "evidence_absent_questions":
            len(absent),

        "evidence_present_em":
            safe_mean(available, "em"),

        "evidence_present_f1":
            safe_mean(available, "f1"),

        "evidence_absent_em":
            safe_mean(absent, "em"),

        "evidence_absent_f1":
            safe_mean(absent, "f1"),

        "unsupported_answer_rate":
            safe_mean(
                absent,
                "unsupported_answer_proxy"
            ),

        "false_abstention_rate":
            safe_mean(
                available,
                "false_abstention_proxy"
            ),

        "appropriate_abstention_rate":
            safe_mean(
                absent,
                "appropriate_abstention_proxy"
            ),

        "mean_latency_s": float(
            df["generation_latency_s"].mean()
        ),

        "mean_answer_latency_s": float(
            df["answer_latency_s"].mean()
        ),

        "mean_estimated_pipeline_latency_s":
            float(
                df[
                    "estimated_pipeline_latency_s"
                ].mean()
            ),

        "closed_book_mean_em": float(
            df["closed_book_em"].mean()
        ),

        "closed_book_mean_f1": float(
            df["closed_book_f1"].mean()
        ),

        "mean_em_improvement": float(
            df["em_improvement"].mean()
        ),

        "mean_f1_improvement": float(
            df["f1_improvement"].mean()
        )

    }


# ==================================================
# Configuration ranking
# ==================================================

def rank_configurations(summaries):

    groups = {}

    for row in summaries:

        key = (
            round(row["mean_f1"], 6),
            round(row["mean_em"], 6)
        )

        groups.setdefault(
            key, []
        ).append(row)

    ranked = []

    for key in sorted(
        groups,
        reverse=True
    ):

        group = groups[key]

        use_unsupported = all(
            r["unsupported_answer_rate"]
            is not None
            for r in group
        )

        def tie_break(r):

            unsupported = (
                round(
                    r["unsupported_answer_rate"],
                    6
                )
                if use_unsupported
                else 0
            )

            return (
                unsupported,
                round(
                    r["mean_latency_s"],
                    6
                ),
                r["context_budget_words"],
                r["num_beams"],
                r["configuration_id"]
            )

        ranked.extend(
            sorted(group, key=tie_break)
        )

    return [
        {
            "rank": i,
            **row
        }
        for i, row in enumerate(
            ranked, 1
        )
    ]


# ==================================================
# Formal evaluation function
# Defined now, but not executed yet.
# ==================================================

# ==================================================
# Validation-only execution
# ==================================================

def main():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.set_num_threads(THREADS)

    print("===== INTEGRATED RUNNER VALIDATION =====")

    inputs = ExperimentInputs()

    checks = []

    for cid in inputs.candidate_ids:

        cfg = inputs.generator_config(cid)

        # Construction must remain lazy.

        generator = FlanT5Generator(cfg)

        assert generator._model is None

        assert generator._tokenizer is None

        checks.append({
            "configuration_id": cid,
            "prompt_id": cfg.prompt_id,
            "decoding_strategy":
                cfg.decoding_strategy,
            "budget":
                cfg.context_budget_words,
            "lazy_initialization": True,
            "status": "PASS"
        })

        print(cid, "configuration: PASS")

    for stage in ("FULL",):

        questions = (
            inputs.questions_for_stage(stage)
        )

        mapping = (
            inputs.passages_for_questions(
                questions
            )
        )

        assert len(mapping) == len(questions)

        assert all(
            len(p) == 10
            for p in mapping.values()
        )

        print(
            stage,
            "questions:", len(questions),
            "passages:",
            sum(
                len(p)
                for p in mapping.values()
            )
        )

    # Test ranking with synthetic summaries.
    # These are not experimental results.

    synthetic = [

        {
            "configuration_id": "C01",
            "mean_f1": 0.60,
            "mean_em": 0.40,
            "unsupported_answer_rate": 0.20,
            "mean_latency_s": 0.50,
            "context_budget_words": 100,
            "num_beams": 1
        },

        {
            "configuration_id": "C02",
            "mean_f1": 0.65,
            "mean_em": 0.40,
            "unsupported_answer_rate": 0.30,
            "mean_latency_s": 0.60,
            "context_budget_words": 200,
            "num_beams": 1
        },

        {
            "configuration_id": "C03",
            "mean_f1": 0.65,
            "mean_em": 0.40,
            "unsupported_answer_rate": 0.10,
            "mean_latency_s": 0.80,
            "context_budget_words": 300,
            "num_beams": 1
        }

    ]

    ranked = rank_configurations(
        synthetic
    )

    assert [
        r["configuration_id"]
        for r in ranked
    ] == [
        "C03", "C02", "C01"
    ]

    print("Ranking logic: PASS")

    # Verify that undefined unsupported rates
    # disable that tie-break within a tie group.

    synthetic[1][
        "unsupported_answer_rate"
    ] = None

    ranked = rank_configurations(
        synthetic
    )

    assert ranked[0][
        "configuration_id"
    ] == "C02"

    print("Undefined-rate tie-break: PASS")

    report = {

        "stage": "G6.5-R5.4",

        "candidate_checks": checks,

        "validated_candidates": len(checks),

        "full_grid_questions": 200,

        "planned_predictions": 2400,

        "ranking_logic": "PASS",

        "undefined_rate_tie_break": "PASS",

        "model_reuse_implemented": True,

        "model_reuse_runtime_tested": False,

        "evidence_enrichment_implemented": True,

        "evidence_enrichment_runtime_tested": False,

        "checkpointing": "Reuse G4 implementation",

        "model_weights_loaded": False,

        "new_generation_predictions": 0,

        "held_out_test_evaluated": False,

        "formal_generation_authorized": False,

        "status": "PASS"

    }

    save_json(
        ROOT /
        "G6_R5_Runner_Validation.json",
        report
    )

    print("\n===== RUNNER VALIDATION REPORT =====")

    print(json.dumps(report, indent=2))

    print("\nG6.5-R5.4 STATUS: PASS")

if __name__ == "__main__":
    main()

