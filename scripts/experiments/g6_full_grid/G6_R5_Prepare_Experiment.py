import csv
import json
import hashlib
import subprocess
from pathlib import Path

from ragqa.evaluation import load_answer_tune
from ragqa.generators.flan_t5 import GeneratorConfig
from ragqa.generators.prompts import get_prompt

# ==================================================
# G6.5-R5.3
# Full-grid preparation
# ==================================================

SEED = 20261124

BASE = Path(r"C:\rag-migration")

VALIDATION = BASE / "Local_Validation"

OUT = VALIDATION / "G6_R6_Frozen_Full_Grid"

OUT.mkdir(parents=True, exist_ok=True)

RETRIEVAL_ROOT = (
    VALIDATION / "G6_R3_Hybrid50_Retrieval"
)

EVIDENCE_ROOT = (
    VALIDATION / "G6_R4_Evidence_Coverage"
)

REGISTRY_HASH = (
    "d380f28e408807dc9d82a26cd61d5ba64"
    "430db74ac8c787c054106b45c2d99eb"
)

RET05_HASH = (
    "992881c53dd10d4d9ab9319b45c5f796b"
    "ef188329540d9202245e35f745ffc3f"
)

EVIDENCE_ARCHIVE_HASH = (
    "8ec45b54765c100348cf940f9c4dc31dd"
    "94f8b15837695f5239f1847dfc3bf9a"
)

G5_ARCHIVE_HASH = (
    "68cd7d3ca173744683f512e377e95128e"
    "edb162ae477f4cbcfa52dcaf6945047"
)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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


def read_jsonl(path):

    with path.open(encoding="utf-8") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        text=True
    ).strip()


# ==================================================
# 1. Repository validation
# ==================================================

print("===== REPOSITORY VALIDATION =====")

branch = git("branch", "--show-current")
commit = git("rev-parse", "HEAD")

assert branch == "track-g-integration-v2"
assert commit == git(
    "rev-parse", "origin/track-g-integration-v2"
), "Local commit must match published branch"

tracked_changes = git(
    "status",
    "--porcelain",
    "--untracked-files=no"
)

assert not tracked_changes, tracked_changes

print("Branch:", branch)
print("Commit:", commit)
print("Tracked working tree: CLEAN")

source_paths = [
    "ragqa/config.py",
    "ragqa/evidence.py",
    "ragqa/env.py",
    "ragqa/schema.py",
    "ragqa/interface.py",
    "ragqa/metrics.py",
    "ragqa/evaluation.py",
    "ragqa/generators/flan_t5.py",
    "ragqa/generators/context.py",
    "ragqa/generators/prompts.py",
    "ragqa/selection.py",
    "ragqa/statistical_analysis.py",
    "tests/test_selection.py",
    "tests/test_statistical_analysis.py",
    "scripts/experiments/g6_full_grid/G6_R5_Prepare_Experiment.py",
    "scripts/experiments/g6_full_grid/G6_R5_Integrated_Runner.py",
    "scripts/experiments/g6_full_grid/G6_R5_Formal_Experiment.py",
    "scripts/experiments/g6_full_grid/G6_R5_Runtime_Recovery_Test.py",
    "scripts/experiments/g6_full_grid/analyze_results.py",
    "scripts/experiments/g6_full_grid/selection_protocol.json"
]

source_hashes = {}

for name in source_paths:

    path = Path(name)

    assert path.exists(), name
    git("ls-files", "--error-unmatch", name)

    source_hashes[name] = sha256_file(path)

print("Required source files: PASS")


# ==================================================
# 2. Locate original G2.6 registry
# ==================================================

print("\n===== G2.6 CONFIGURATION REGISTRY =====")

registry_matches = list(
    BASE.rglob(
        "G2_6_2_Candidate_Configurations.json"
    )
)

valid_registries = [
    p for p in registry_matches
    if sha256_file(p) == REGISTRY_HASH
]

if not valid_registries:

    raise FileNotFoundError(
        "Verified G2.6 registry not found. "
        "Do not recreate the registry manually."
    )

registry_path = valid_registries[0]

registry = json.loads(
    registry_path.read_text(
        encoding="utf-8-sig"
    )
)

assert len(registry) == 13

registry_map = {
    r["configuration_id"]: r
    for r in registry
}

assert len(registry_map) == 13

assert set(registry_map) == {
    "CB01",
    *[
        f"C{i:02d}"
        for i in range(1, 13)
    ]
}

candidates = [
    registry_map[f"C{i:02d}"]
    for i in range(1, 13)
]

config_fields = [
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
]

for candidate in candidates:

    kwargs = {
        key: candidate[key]
        for key in config_fields
    }

    kwargs["device"] = "cpu"

    cfg = GeneratorConfig(**kwargs)

    prompt = get_prompt(
        candidate["prompt_id"]
    )

    assert (
        prompt.template
        == candidate["prompt_template"]
    )

    assert (
        prompt.template_sha256
        == candidate["prompt_sha256"]
    )

    assert candidate["final_selection"] is False

    print(
        candidate["configuration_id"],
        cfg.prompt_id,
        cfg.decoding_strategy,
        cfg.context_budget_words,
        "PASS"
    )

print("Registry SHA256: PASS")
print("Candidate configurations: 12/12 PASS")


# ==================================================
# 3. Verify previous experiment archives
# ==================================================

print("\n===== ARCHIVE VALIDATION =====")

archive_checks = {
    "G5_Closed_Book_Baseline_Results.zip":
        G5_ARCHIVE_HASH,
    "G6_R4_Evidence_Coverage_Results.zip":
        EVIDENCE_ARCHIVE_HASH
}

for name, expected in archive_checks.items():

    path = VALIDATION / name

    assert path.exists(), str(path)

    assert sha256_file(path) == expected

    print(name, "SHA256: PASS")


# ==================================================
# 4. Load answer-tuning questions
# ==================================================

print("\n===== ANSWER-TUNING QUESTIONS =====")

questions = load_answer_tune()

assert len(questions) == 200

qmap = {
    q.qid: q for q in questions
}

assert len(qmap) == 200

print("Questions:", len(questions))
print("Unique IDs:", len(qmap))


# ==================================================
# 5. Validate RET05 ranked passages
# ==================================================

print("\n===== RET05 RETRIEVAL CACHE =====")

retrieval_path = (
    RETRIEVAL_ROOT /
    "RET05_Ranked_Passages.jsonl"
)

assert sha256_file(
    retrieval_path
) == RET05_HASH

retrieval_records = read_jsonl(
    retrieval_path
)

assert len(retrieval_records) == 200

assert [
    r["qid"] for r in retrieval_records
] == [
    q.qid for q in questions
]

retrieval_map = {
    r["qid"]: r
    for r in retrieval_records
}

for record in retrieval_records:

    assert record["configuration_id"] == "RET05"

    assert record["chunk_size"] == 50

    assert record["actual_k"] == 10

    assert len(record["passages"]) == 10

    assert record["question"] == (
        qmap[record["qid"]].question
    )

print("Retrieval records: 200/200")
print("Ranked passages: 2000")
print("Empty retrievals: 0")
print("Cache SHA256: PASS")


# ==================================================
# 6. Validate evidence coverage
# ==================================================

print("\n===== EVIDENCE COVERAGE VALIDATION =====")

evidence_path = (
    EVIDENCE_ROOT /
    "Tables" /
    "RET05_Evidence_Details.csv"
)

with evidence_path.open(
    encoding="utf-8",
    newline=""
) as f:

    evidence_rows = list(
        csv.DictReader(f)
    )

assert len(evidence_rows) == 1800

evidence_map = {}

for row in evidence_rows:

    key = (
        row["qid"],
        int(row["context_budget_words"]),
        row["prompt_id"]
    )

    assert key not in evidence_map

    evidence_map[key] = row

    assert row["configuration_id"] == "RET05"

    assert row["preparation_status"] == "prepared"

    assert int(
        float(row["input_tokens"])
    ) <= 512

for q in questions:

    for budget in (100, 200, 300):

        for prompt in (
            "RAG_P1",
            "RAG_P2",
            "RAG_P6"
        ):

            assert (
                q.qid,
                budget,
                prompt
            ) in evidence_map

print("Evidence records: 1800/1800")
print("All question/budget/prompt keys: PASS")


# ==================================================
# 7. Validate closed-book baseline
# ==================================================

print("\n===== G5 BASELINE VALIDATION =====")

baseline_path = Path(
    "results/closed_book/"
    "G5-CB01-win-batool-v1.evaluation.csv"
)

assert baseline_path.exists(), str(baseline_path)

with baseline_path.open(
    encoding="utf-8",
    newline=""
) as f:

    baseline_rows = list(
        csv.DictReader(f)
    )

assert len(baseline_rows) == 200

baseline_map = {
    r["qid"]: r
    for r in baseline_rows
}

assert len(baseline_map) == 200

assert set(baseline_map) == set(qmap)

baseline_em = sum(
    float(r["em"])
    for r in baseline_rows
) / 200

baseline_f1 = sum(
    float(r["f1"])
    for r in baseline_rows
) / 200

assert abs(
    baseline_em - 0.015
) < 1e-9

assert abs(
    baseline_f1 - 0.06630627558715795
) < 1e-9

print("Closed-book questions: 200/200")
print("EM:", baseline_em)
print("F1:", baseline_f1)
print("Baseline validation: PASS")


# Full-grid preparation: no generation or selection.
import zipfile
for archive_name, member, local in [
    ("G6_R4_Evidence_Coverage_Results.zip", "Tables/RET05_Evidence_Details.csv", evidence_path),
    ("G5_Closed_Book_Baseline_Results.zip", baseline_path.name, baseline_path),
]:
    with zipfile.ZipFile(VALIDATION / archive_name) as z:
        assert z.testzip() is None
        matches = [n for n in z.namelist() if n == member or n.endswith("/" + member)]
        assert len(matches) == 1, (archive_name, matches)
        assert z.read(matches[0]) == local.read_bytes(), archive_name
print("Archive-to-local CSV equality: PASS")
question_data = [{"qid": q.qid, "question": q.question, "answers": q.answers,
                  "answer_starts": q.answer_starts, "doc_id": q.doc_id} for q in questions]
question_hash = hashlib.sha256(json.dumps(question_data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
assert question_hash == "275053add15c1bfe2465a7623ed83e7c570922c6f0c72dfedfdb844b686a67ce"
for row in evidence_rows:
    assert int(row["chunk_size"]) == 50
    assert 0 <= int(row["token_coverage"]) <= int(row["word_coverage"]) <= int(row["retrieval_coverage"]) <= 1
    assert int(row["retrieval_coverage"]) == int(retrieval_map[row["qid"]]["hit_rank"] is not None)
    assert 0 < int(row["input_tokens"]) <= 512
    assert int(row["actual_context_words"]) <= int(row["context_budget_words"])
for budget, count in [(100,150),(200,164),(300,169)]:
    for prompt in ("RAG_P1","RAG_P2","RAG_P6"):
        assert sum(int(evidence_map[q.qid,budget,prompt]["token_coverage"]) for q in questions) == count
ids = [q.qid for q in questions]
manifest = {
    "stage": "G6.5-R5.3", "git_branch": branch, "git_commit": commit,
    "source_hashes": source_hashes, "seed": SEED, "question_set": "answer_tune",
    "question_ids": ids, "question_data_sha256": question_hash,
    "retrieval_configuration": {"configuration_id":"RET05", "retriever":"hybrid", "chunk_size":50,
        "chunk_overlap":0.2,"bm25_k1":0.2,"bm25_b":1.0,"rrf_k":1,"rrf_candidate_depth":100,"retrieval_depth":10},
    "registry_path": str(registry_path), "registry_sha256": REGISTRY_HASH,
    "candidate_ids": [r["configuration_id"] for r in candidates],
    "retrieval_cache_sha256": RET05_HASH, "evidence_csv_sha256": sha256_file(evidence_path),
    "baseline_csv_sha256": sha256_file(baseline_path), "archive_hashes": archive_checks,
    "planned_total_new_predictions":2400, "questions_per_candidate":200,
    "selection_protocol_status":"pending approval", "team_approval_confirmed":False,
    "formal_generation_authorized":False,"new_generation_predictions":0,
    "held_out_test_evaluated":False,"final_configuration_selected":False,"status":"PASS"
}
path = OUT / "G6_R5_Preparation_Manifest.json"
if path.exists():
    assert json.loads(path.read_text(encoding="utf-8")) == manifest, "Existing manifest differs; do not overwrite"
else:
    save_json(path, manifest)
print(json.dumps(manifest, indent=2))
print("Manifest SHA256:", sha256_file(path))
print("G6.5-R5.3 STATUS: PASS")
