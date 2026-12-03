"""Build a tuned retriever for one chunk size from the processed files (demo, CLI, LangChain).

Evaluation scripts build their retrievers themselves (run_retrieval.py); this helper is for
anything that just needs "the hybrid at N=100 with its tuned settings".

Tuned settings: BM25 (k1, b) per N from config.BM25_TUNED (D18); RRF constant
config.RRF_K_TUNED (D21); dense = config.EMBED_MODEL with its cached chunk vectors (D20).
"""

from __future__ import annotations

from pathlib import Path

from .. import config
from ..schema import read_jsonl

KINDS = ("bm25", "dense", "hybrid")


def load_chunks(chunk_size: int, processed: str | Path = config.DATA_PROCESSED) -> list[dict]:
    path = Path(processed) / f"chunks_n{chunk_size}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_squad.py first")
    return list(read_jsonl(path))


def load_retriever(kind: str, chunk_size: int, processed: str | Path = config.DATA_PROCESSED,
                   encoder=None, chunks: list[dict] | None = None):
    """Return a Retriever ("bm25" | "dense" | "hybrid") with the tuned settings for chunk_size.

    encoder: a dense Encoder; default SentenceTransformerEncoder(config.EMBED_MODEL) on CPU.
    The dense retriever reuses data/processed/emb_n{N}_<model>.npy if it matches.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    chunks = chunks if chunks is not None else load_chunks(chunk_size, processed)

    bm25 = dense = None
    if kind in ("bm25", "hybrid"):
        from .bm25 import BM25Retriever

        if chunk_size not in config.BM25_TUNED:
            raise ValueError(f"no tuned BM25 settings for N={chunk_size} (config.BM25_TUNED)")
        k1, b = config.BM25_TUNED[chunk_size]
        bm25 = BM25Retriever(chunks, k1=k1, b=b)
    if kind in ("dense", "hybrid"):
        from .dense import DenseRetriever, SentenceTransformerEncoder

        encoder = encoder or SentenceTransformerEncoder(config.EMBED_MODEL)
        dense = DenseRetriever.from_chunks(chunks, encoder, cache_dir=processed,
                                           tag=f"n{chunk_size}")
    if kind == "bm25":
        return bm25
    if kind == "dense":
        return dense
    from .hybrid import HybridRetriever

    return HybridRetriever([bm25, dense], rrf_k=config.RRF_K_TUNED, depth=config.RRF_DEPTH)
