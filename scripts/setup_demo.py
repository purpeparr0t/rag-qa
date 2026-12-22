"""One-time setup for the live demo on a fresh copy of the repository.

    python scripts/setup_demo.py

Needs internet once. Downloads SQuAD v1.1 and the two models (about 1.1 GB), builds the
50-word chunk files, and restores the chunk vectors shipped in data/demo_cache/, so the
61,546 SQuAD chunks do not have to be encoded again. Safe to run more than once.
Then start the demo with:  python scripts/demo.py --generator flan-t5
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ragqa import config  # noqa: E402

SOURCES = ("https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/",
           "https://rajpurkar.github.io/SQuAD-explorer/dataset/")
CACHE = ROOT / "data" / "demo_cache"
EMB = "emb_n50_all-MiniLM-L6-v2"


def download_squad(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("train-v1.1.json", "dev-v1.1.json"):
        dest = raw / name
        if dest.exists():
            continue
        error = None
        for base in SOURCES:
            try:
                print(f"downloading {name} ...", flush=True)
                tmp = dest.with_suffix(".part")
                urllib.request.urlretrieve(base + name, tmp)
                tmp.replace(dest)
                break
            except OSError as exc:
                error = exc
        else:
            sys.exit(f"Could not download {name}: {error}\n"
                     f"Download it in a browser from {SOURCES[1]}{name} and save it in {raw}")


def restore_vectors(processed: Path, cache: Path = CACHE) -> bool:
    """Join the shipped vector parts into the cache file the dense retriever expects."""
    parts = sorted(cache.glob(f"{EMB}.part*.npy"))
    if (processed / f"{EMB}.npy").exists() or not parts:
        return False
    np.save(processed / f"{EMB}.npy", np.concatenate([np.load(p) for p in parts]))
    (processed / f"{EMB}.json").write_text(
        (cache / f"{EMB}.json").read_text(encoding="utf-8"), encoding="utf-8")
    return True


def main() -> int:
    print("[1/4] SQuAD v1.1", flush=True)
    download_squad(config.DATA_RAW)

    print("[2/4] Documents and 50-word chunks", flush=True)
    for script in ("prepare_squad.py", "prepare_own.py"):
        # stats files are tracked in git and cover all chunk sizes, so keep them unchanged
        saved = {p: p.read_bytes() for p in config.DATA_PROCESSED.glob("stats*.json")}
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--chunk-sizes", "50"],
                       check=True, cwd=ROOT)
        for p, content in saved.items():
            p.write_bytes(content)
    restore_vectors(config.DATA_PROCESSED)

    print("[3/4] Models (first time: about 1.1 GB)", flush=True)
    from ask import make_generator
    from ragqa.retrievers.dense import SentenceTransformerEncoder
    from ragqa.retrievers.load import load_retriever

    encoder = SentenceTransformerEncoder(config.EMBED_MODEL)

    print("[4/4] Search index and a test question", flush=True)
    shipped = json.loads((CACHE / f"{EMB}.json").read_text(encoding="utf-8"))
    if shipped["revision"] != encoder.revision:
        print("The embedding model changed online, so all chunks are encoded again. "
              "This can take up to an hour.", flush=True)
    question = "What is the capital of Bahrain?"
    passages = load_retriever("hybrid", 50, encoder=encoder,
                              collection="squad+own").retrieve(question, 10)
    answer = make_generator("flan-t5").answer(question, passages)
    print(f"\nTest question: {question}\nAnswer: {getattr(answer, 'text', answer)}")
    print("\nSetup complete. Start the demo with:\n"
          "    python scripts/demo.py --generator flan-t5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
