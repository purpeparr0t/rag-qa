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
COLLECTIONS = ("squad", "squad+own")


def load_chunks(chunk_size: int, processed: str | Path = config.DATA_PROCESSED,
                own: bool = False) -> list[dict]:
    """SQuAD chunks for chunk_size, or the own-corpus chunks if own=True."""
    name, script = (f"chunks_own_n{chunk_size}.jsonl", "prepare_own.py") if own else \
        (f"chunks_n{chunk_size}.jsonl", "prepare_squad.py")
    path = Path(processed) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/{script} first")
    return list(read_jsonl(path))


def load_retriever(kind: str, chunk_size: int, processed: str | Path = config.DATA_PROCESSED,
                   encoder=None, collection: str = "squad"):
    """Return a Retriever ("bm25" | "dense" | "hybrid") with the tuned settings for chunk_size.

    collection: "squad" (490 articles) or "squad+own" (plus the own-corpus documents).
    encoder: a dense Encoder; default SentenceTransformerEncoder(config.EMBED_MODEL) on CPU.
    The dense retriever reuses data/processed/emb_n{N}_<model>.npy (and emb_own_n{N}_... for
    the own chunks) if they match.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if collection not in COLLECTIONS:
        raise ValueError(f"collection must be one of {COLLECTIONS}")
    squad = load_chunks(chunk_size, processed)
    own = load_chunks(chunk_size, processed, own=True) if collection == "squad+own" else []
    chunks = squad + own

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
        if own:
            dense = DenseRetriever.from_parts([(squad, f"n{chunk_size}"),
                                               (own, f"own_n{chunk_size}")], encoder,
                                              cache_dir=processed)
        else:
            dense = DenseRetriever.from_chunks(squad, encoder, cache_dir=processed,
                                               tag=f"n{chunk_size}")
    if kind == "bm25":
        return bm25
    if kind == "dense":
        return dense
    from .hybrid import HybridRetriever

    return HybridRetriever([bm25, dense], rrf_k=config.RRF_K_TUNED, depth=config.RRF_DEPTH)
