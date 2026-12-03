"""Project-wide constants. Change values here, never inline in scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SPLITS = ROOT / "data" / "splits"
DATA_INDEX = ROOT / "data" / "index"
RESULTS = ROOT / "results"

SEED = 20261124  # fixed once; used for the tune/test split and bootstrap

# Question sets (all drawn from SQuAD v1.1 dev, disjoint)
N_RETRIEVAL_TUNE = 1000
N_ANSWER_TUNE = 200
N_TEST = 500

# Chunking
CHUNK_OVERLAP = 0.20
CHUNK_SIZES_WORDS = (50, 100, 150)  # cap ~150: MiniLM truncates at ~256 word-pieces

# Generation
CONTEXT_BUDGET_WORDS = 300  # Flan-T5 input limit is 512 tokens
CONTEXT_BUDGETS_SWEEP = (100, 200, 300)

# Models
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"
GEN_MODEL_FALLBACK = "google/flan-t5-small"

# Retrieval evaluation
RECALL_KS = (1, 3, 5, 10)
RRF_K_DEFAULT = 60
RRF_K_GRID = (5, 10, 20, 30, 60, 100, 200)  # hybrid sweep on retrieval_tune
RRF_DEPTH = 100  # candidates taken from each base retriever before fusion
RRF_K_TUNED = 1  # chosen on retrieval_tune for every N (decision log D21)

# BM25 (k1, b) per chunk size, chosen on retrieval_tune by MRR@10 (decision log D18).
# The hybrid retriever uses these; plain BM25 runs pass --k1 / --b explicitly.
BM25_TUNED = {50: (0.2, 1.0), 100: (0.4, 1.0), 150: (0.6, 1.0)}
