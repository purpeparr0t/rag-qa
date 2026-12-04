"""Tests for the dense retriever.

- A fake hashing encoder checks ranking, the Retriever protocol, caching and truncation stats
  without any model.
- A tiny random-weight BERT built in a temp folder checks the real sentence-transformers path
  (encode, normalisation, token lengths) with no download.
- The real all-MiniLM-L6-v2 is used only if it is already in the local Hugging Face cache.
"""

import re
import zlib

import numpy as np
import pytest

pytest.importorskip("faiss")

from ragqa.interface import Retriever  # noqa: E402
from ragqa.retrievers.dense import DEFAULT_MODEL, DenseRetriever, truncation_stats  # noqa: E402

CHUNKS = [
    {"chunk_id": "a::5::0", "text": "Cairo is the capital of Egypt."},
    {"chunk_id": "a::5::1", "text": "The Nile flows north through Egypt and Sudan."},
    {"chunk_id": "b::5::0", "text": "Manama is the capital of Bahrain, an island country."},
    {"chunk_id": "b::5::1", "text": "Pearl diving shaped Bahrain's early economy."},
]


class FakeEncoder:
    """Bag-of-words hashed into 64 dims, L2-normalised. Counts calls to encode()."""

    model_id = "fake/hash-64"
    revision = "r1"
    max_seq_length = 6

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 64] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)

    def token_lengths(self, texts):
        return [len(re.findall(r"\w+", t)) + 2 for t in texts]  # + [CLS] [SEP]


def test_protocol_and_ranking():
    r = DenseRetriever.from_chunks(CHUNKS, FakeEncoder())
    assert isinstance(r, Retriever)
    ps = r.retrieve("capital of Bahrain", 3)
    assert ps[0]["passage_id"] == "b::5::0"
    assert set(ps[0]) == {"passage_id", "text", "score"}
    assert [p["score"] for p in ps] == sorted((p["score"] for p in ps), reverse=True)
    assert len(r.retrieve("anything", 99)) == len(CHUNKS)


def test_scores_are_cosine():
    enc = FakeEncoder()
    r = DenseRetriever.from_chunks(CHUNKS, enc)
    q = enc.encode(["Egypt Nile"])[0]
    v = enc.encode([CHUNKS[1]["text"]])[0]
    top = {p["passage_id"]: p["score"] for p in r.retrieve("Egypt Nile", 4)}
    assert top["a::5::1"] == pytest.approx(float(q @ v), abs=1e-5)


def test_truncation_stats():
    st = truncation_stats(FakeEncoder(), [c["text"] for c in CHUNKS])
    # word counts 6, 8, 9, 7 ("Bahrain's" = 2) -> token lengths 8, 10, 11, 9; limit 6
    assert st["n_truncated"] == 4 and st["truncation_rate"] == 1.0
    assert st["tokens_max"] == 11 and st["max_seq_length"] == 6 and st["tokens_mean"] == 9.5


def test_cache_hit_and_invalidation(tmp_path):
    enc = FakeEncoder()
    r1 = DenseRetriever.from_chunks(CHUNKS, enc, cache_dir=tmp_path, tag="n5")
    assert r1.build_info["cache"] == "miss" and enc.calls == 1
    assert (tmp_path / "emb_n5_hash-64.npy").exists()

    r2 = DenseRetriever.from_chunks(CHUNKS, enc, cache_dir=tmp_path, tag="n5")
    assert r2.build_info["cache"] == "hit" and enc.calls == 1  # no re-encoding
    assert r2.build_info["truncation"]["n_truncated"] == 4
    assert r2.retrieve("capital of Egypt", 2) == r1.retrieve("capital of Egypt", 2)

    changed = CHUNKS[:-1] + [{"chunk_id": "b::5::1", "text": "Different text now."}]
    r3 = DenseRetriever.from_chunks(changed, enc, cache_dir=tmp_path, tag="n5")
    assert r3.build_info["cache"] == "miss"  # content hash changed

    enc.revision = "r2"
    r4 = DenseRetriever.from_chunks(changed, enc, cache_dir=tmp_path, tag="n5")
    assert r4.build_info["cache"] == "miss"  # model revision changed


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """A 1-layer random BERT saved as a sentence-transformers model (no download)."""
    pytest.importorskip("sentence_transformers")
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list("abcdefghijklmnopqrstuvwxyz") \
        + ["##" + c for c in "abcdefghijklmnopqrstuvwxyz"]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d / "hf")
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32,
                         max_position_embeddings=64)).save_pretrained(d / "hf")
    st = SentenceTransformer(modules=[Transformer(str(d / "hf"), max_seq_length=12),
                                      Pooling(16)], device="cpu")
    st.save(str(d / "st"))
    return str(d / "st")


def test_sentence_transformer_encoder_real_path(tiny_model_dir):
    from ragqa.retrievers.dense import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(tiny_model_dir, device="cpu", batch_size=2)
    assert enc.max_seq_length == 12 and enc.revision == "local"
    v = enc.encode(["abc", "xyz zz", "q"])
    assert v.shape == (3, 16) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    lens = enc.token_lengths(["ab", "ab " * 30])
    assert lens[0] < 12 < lens[1]  # second text exceeds the limit -> counted as truncated
    r = DenseRetriever.from_chunks(CHUNKS, enc)
    assert len(r.retrieve("capital", 2)) == 2


def _minilm_cached():
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(DEFAULT_MODEL, local_files_only=True)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _minilm_cached(), reason="all-MiniLM-L6-v2 not in the local HF cache")
def test_real_minilm_ranks_sensibly():
    from ragqa.retrievers.dense import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(DEFAULT_MODEL, device="cpu")
    assert enc.max_seq_length == 256 and len(enc.revision) == 40
    r = DenseRetriever.from_chunks(CHUNKS, enc)
    assert r.retrieve("What is the capital city of Bahrain?", 1)[0]["passage_id"] == "b::5::0"
    assert r.retrieve("Which river runs through Egypt?", 1)[0]["passage_id"] == "a::5::1"
