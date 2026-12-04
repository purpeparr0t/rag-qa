"""Dense retriever: sentence embeddings + exact cosine search in FAISS (proposal section 5.2).

Implements the Retriever protocol in ragqa/interface.py: retrieve(query, k) -> list[Passage].

Design:
- Encoder: all-MiniLM-L6-v2 (Reimers and Gurevych, 2019) via sentence-transformers, on CPU by
  default. Embeddings are L2-normalised, so inner product = cosine similarity.
- Index: faiss.IndexFlatIP (exact, no approximation), as in the proposal.
- Chunk vectors are computed once per chunk size and cached as .npy next to the chunk files,
  with a .json sidecar holding the model id, model revision, a hash of the chunk ids and texts,
  and the token-truncation statistics. The cache is reused only if all of these match.
- Truncation: MiniLM reads at most max_seq_length word-pieces (256 for all-MiniLM-L6-v2,
  including [CLS] and [SEP]); the rest of a longer chunk is silently ignored. The share of
  chunks over the limit is recorded per chunk size (proposal section 5.2 and risk list).

macOS: faiss and torch each load libomp; run with the D11 settings
(KMP_DUPLICATE_LIB_OK=TRUE, OMP_NUM_THREADS=1) exported in .venv/bin/activate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from ..schema import Chunk, Passage

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder(Protocol):
    model_id: str
    revision: str
    max_seq_length: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised float32 vectors, shape (len(texts), dim)."""
        ...

    def token_lengths(self, texts: Sequence[str]) -> list[int]:
        """Word-piece count per text, including special tokens, before truncation."""
        ...


class SentenceTransformerEncoder:
    """Wraps a sentence-transformers model as an Encoder."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cpu", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # heavy import, keep local

        self.model_id = model
        self.device = device
        self.batch_size = batch_size
        # Use the locally cached snapshot when there is one (no Hugging Face Hub request, and
        # the revision cannot change under us); download only if the model is not cached.
        try:
            self._model = SentenceTransformer(model, device=device, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model, device=device)
        self.max_seq_length = int(self._model.max_seq_length)
        self.revision = _hub_revision(model)

    def encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        vecs = self._model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=show_progress)
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def token_lengths(self, texts: Sequence[str]) -> list[int]:
        tok = self._model.tokenizer
        out: list[int] = []
        for i in range(0, len(texts), 2048):
            enc = tok(list(texts[i:i + 2048]), add_special_tokens=True, truncation=False,
                      verbose=False)
            out.extend(len(ids) for ids in enc["input_ids"])
        return out


def _hub_revision(model: str) -> str:
    """Commit hash of the locally cached Hugging Face snapshot, or 'local'/'unknown'."""
    if Path(model).exists():
        return "local"
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model, local_files_only=True)).name
    except Exception:
        return "unknown"


def truncation_stats(encoder: Encoder, texts: Sequence[str]) -> dict:
    """How many texts exceed the encoder's input limit, and by how much."""
    lens = np.asarray(encoder.token_lengths(texts))
    limit = encoder.max_seq_length
    over = lens > limit
    return {
        "max_seq_length": limit,
        "n_texts": int(lens.size),
        "n_truncated": int(over.sum()),
        "truncation_rate": round(float(over.mean()) if lens.size else 0.0, 4),
        "tokens_mean": round(float(lens.mean()) if lens.size else 0.0, 1),
        "tokens_p95": int(np.percentile(lens, 95)) if lens.size else 0,
        "tokens_max": int(lens.max()) if lens.size else 0,
    }


def _content_hash(ids: Sequence[str], texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for i, t in zip(ids, texts):
        h.update(i.encode("utf-8"))
        h.update(b"\x00")
        h.update(t.encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def _slug(model_id: str) -> str:
    return Path(model_id).name.replace("/", "_")


class DenseRetriever:
    """Exact cosine search over pre-computed chunk vectors.

    >>> enc = SentenceTransformerEncoder()
    >>> r = DenseRetriever.from_chunks(chunks, enc, cache_dir="data/processed", tag="n100")
    >>> r.retrieve("Who founded Cairo?", 10)
    """

    def __init__(self, ids: list[str], texts: list[str], vectors: np.ndarray, encoder: Encoder,
                 build_info: dict | None = None):
        import faiss

        if len(ids) != len(texts) or len(ids) != vectors.shape[0]:
            raise ValueError("ids, texts and vectors must have the same length")
        if len(ids) == 0:
            raise ValueError("no chunks to index")
        self.ids, self.texts, self.encoder = ids, texts, encoder
        self.build_info = build_info or {}
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @property
    def name(self) -> str:
        return f"dense({_slug(self.encoder.model_id)})"

    @staticmethod
    def _part(chunks: Iterable[Chunk | dict], encoder: Encoder, cache_dir: str | Path | None,
              tag: str, show_progress: bool) -> tuple[list[str], list[str], np.ndarray, dict]:
        """ids, texts, vectors and build info for one cached block of chunks."""
        ids, texts = [], []
        for ch in chunks:
            ids.append(ch.chunk_id if isinstance(ch, Chunk) else ch["chunk_id"])
            texts.append(ch.text if isinstance(ch, Chunk) else ch["text"])
        digest = _content_hash(ids, texts)

        npy = meta_path = None
        if cache_dir is not None:
            base = Path(cache_dir) / f"emb_{tag}_{_slug(encoder.model_id)}" if tag else \
                Path(cache_dir) / f"emb_{_slug(encoder.model_id)}"
            npy, meta_path = base.with_suffix(".npy"), base.with_suffix(".json")
            if npy.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta.get("content_sha256") == digest and meta.get("model") == encoder.model_id
                        and meta.get("revision") == encoder.revision):
                    return ids, texts, np.load(npy), {**meta, "cache": "hit"}

        trunc = truncation_stats(encoder, texts)
        vecs = encoder.encode(texts, show_progress=show_progress) if show_progress \
            else encoder.encode(texts)
        info = {"model": encoder.model_id, "revision": encoder.revision, "n": len(ids),
                "dim": int(vecs.shape[1]), "content_sha256": digest, "truncation": trunc}
        if npy is not None:
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, vecs)
            meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return ids, texts, vecs, {**info, "cache": "miss"}

    @classmethod
    def from_chunks(cls, chunks: Iterable[Chunk | dict], encoder: Encoder,
                    cache_dir: str | Path | None = None, tag: str = "",
                    show_progress: bool = False) -> "DenseRetriever":
        ids, texts, vecs, info = cls._part(chunks, encoder, cache_dir, tag, show_progress)
        return cls(ids, texts, vecs, encoder, info)

    @classmethod
    def from_parts(cls, parts: Sequence[tuple[Iterable[Chunk | dict], str]], encoder: Encoder,
                   cache_dir: str | Path | None = None,
                   show_progress: bool = False) -> "DenseRetriever":
        """One index over several separately cached blocks, e.g. [(squad, "n100"),
        (own, "own_n100")]: adding the own corpus re-encodes only the own chunks.

        build_info["parts"] holds each block's info; build_info["truncation"] combines them
        (tokens_p95 is the largest block p95, labelled as such).
        """
        all_ids, all_texts, blocks, infos = [], [], [], []
        for chunks, tag in parts:
            ids, texts, vecs, info = cls._part(chunks, encoder, cache_dir, tag, show_progress)
            all_ids += ids
            all_texts += texts
            blocks.append(vecs)
            infos.append({**info, "tag": tag})
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("chunk ids repeat across parts")
        trs = [i["truncation"] for i in infos]
        n = sum(t["n_texts"] for t in trs)
        trunc = {
            "max_seq_length": trs[0]["max_seq_length"],
            "n_texts": n,
            "n_truncated": sum(t["n_truncated"] for t in trs),
            "truncation_rate": round(sum(t["n_truncated"] for t in trs) / max(1, n), 4),
            "tokens_mean": round(sum(t["tokens_mean"] * t["n_texts"] for t in trs) / max(1, n), 1),
            "tokens_p95": max(t["tokens_p95"] for t in trs),
            "tokens_p95_note": "max over parts",
            "tokens_max": max(t["tokens_max"] for t in trs),
        }
        cache = "+".join(i["cache"] for i in infos)
        return cls(all_ids, all_texts, np.concatenate(blocks), encoder,
                   {"parts": infos, "truncation": trunc, "cache": cache,
                    "model": encoder.model_id, "revision": encoder.revision})

    def retrieve(self, query: str, k: int) -> list[Passage]:
        k = min(k, len(self.ids))
        if k <= 0:
            return []
        q = self.encoder.encode([query])
        scores, idx = self.index.search(q, k)
        return [Passage(passage_id=self.ids[i], text=self.texts[i], score=float(s))
                for s, i in zip(scores[0], idx[0]) if i >= 0]
