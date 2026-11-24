"""Environment check for the RAG QA project.

Run from the repository root with the virtual environment active:

    python check_env.py            # fast checks, no downloads
    python check_env.py --models   # also downloads and runs the small models once

Exit code 0 = all checks passed, 1 = at least one failure.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

REQUIRED_PYTHON = (3, 14)
REQ_FILE = Path(__file__).resolve().parent / "requirements.txt"

# Import name differs from the pip name for some packages.
IMPORT_NAMES = {
    "faiss-cpu": "faiss",
    "sentence-transformers": "sentence_transformers",
    "rank-bm25": "rank_bm25",
    "rank_bm25": "rank_bm25",
    "scikit-learn": "sklearn",
    "langchain-core": "langchain_core",
    "langchain-community": "langchain_community",
    "pyyaml": "yaml",
    "python-dotenv": "dotenv",
}

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" - {detail}" if detail else ""))


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_python() -> None:
    v = sys.version_info
    ok = (v.major, v.minor) == REQUIRED_PYTHON
    check(
        "Python version",
        ok,
        f"{v.major}.{v.minor}.{v.micro} (need {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}.x)",
    )
    check("64-bit Python", sys.maxsize > 2**32, platform.architecture()[0])
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    check("Virtual environment active", in_venv, sys.prefix)


def check_long_paths() -> None:
    if sys.platform != "win32":
        return
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        )
        value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
        check("Windows long paths enabled", value == 1, f"LongPathsEnabled={value}")
    except OSError as exc:
        check("Windows long paths enabled", False, str(exc))


def parse_requirements() -> list[tuple[str, str | None]]:
    reqs: list[tuple[str, str | None]] = []
    for raw in REQ_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        line = line.split(";", 1)[0].strip()  # drop environment markers
        m = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(==\s*([^\s,]+))?", line)
        if m:
            reqs.append((m.group(1), m.group(3)))
    return reqs


def check_requirements() -> None:
    if not REQ_FILE.exists():
        check("requirements.txt found", False, f"not found at {REQ_FILE}")
        return
    reqs = parse_requirements()
    check("requirements.txt found", True, f"{len(reqs)} packages")
    for pip_name, pinned in reqs:
        try:
            installed = metadata.version(pip_name)
        except metadata.PackageNotFoundError:
            check(f"{pip_name} installed", False, "not installed")
            continue
        if pinned and installed != pinned:
            check(f"{pip_name} version", False, f"installed {installed}, pinned {pinned}")
            continue
        mod = IMPORT_NAMES.get(norm(pip_name), pip_name.replace("-", "_"))
        try:
            importlib.import_module(mod)
            check(f"{pip_name} {installed}", True, f"import {mod} ok")
        except Exception as exc:  # noqa: BLE001 - report any import failure
            check(f"{pip_name} {installed}", False, f"import {mod} failed: {exc}")


def smoke_tests() -> None:
    try:
        import numpy as np

        rng = np.random.default_rng(20261124)
        vecs = rng.random((100, 32), dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        check("numpy smoke test", False, str(exc))
        return
    check("numpy smoke test", True)

    try:
        import faiss

        index = faiss.IndexFlatIP(32)
        index.add(vecs)
        _, ids = index.search(vecs[:1], 1)
        check("FAISS index build and search", int(ids[0][0]) == 0)
    except Exception as exc:  # noqa: BLE001
        check("FAISS index build and search", False, str(exc))

    try:
        from rank_bm25 import BM25Okapi

        # Needs 3+ documents: with 2, a term in 1 of them gets IDF = log(1.5/1.5) = 0.
        corpus = [
            ["the", "cat", "sat"],
            ["a", "dog", "ran"],
            ["birds", "fly", "south"],
            ["fish", "swim", "deep"],
        ]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(["dog"])
        best = int(scores.argmax())
        check("BM25 scoring", best == 1, f"scores {[round(float(s), 3) for s in scores]}")
    except Exception as exc:  # noqa: BLE001
        check("BM25 scoring", False, str(exc))

    try:
        import torch

        x = torch.ones(2, 2)
        detail = f"torch {torch.__version__}"
        if sys.platform == "darwin":
            detail += f", mps available={torch.backends.mps.is_available()}"
        check("PyTorch tensor op", float((x @ x).sum()) == 8.0, detail)
    except Exception as exc:  # noqa: BLE001
        check("PyTorch tensor op", False, str(exc))


def model_tests() -> None:
    """Downloads the small models once (a few hundred MB) and runs one example each."""
    try:
        from sentence_transformers import SentenceTransformer

        enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = enc.encode(["hello world"])
        check("MiniLM embedding", emb.shape == (1, 384), f"shape {emb.shape}")
    except Exception as exc:  # noqa: BLE001
        check("MiniLM embedding", False, str(exc))

    try:
        # transformers 5 removed the "text2text-generation" pipeline, so call the
        # seq2seq model directly (the same pattern the project's generator should use).
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        name = "google/flan-t5-small"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name)
        prompt = (
            "Answer the question from the context. Context: Paris is the capital of "
            "France. Question: What is the capital of France?"
        )
        inputs = tok(prompt, return_tensors="pt")
        ids = model.generate(**inputs, max_new_tokens=8)
        out = tok.decode(ids[0], skip_special_tokens=True)
        check("Flan-T5-small generation", "paris" in out.lower(), repr(out))
    except Exception as exc:  # noqa: BLE001
        check("Flan-T5-small generation", False, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", action="store_true", help="also download and run small models")
    args = parser.parse_args()

    print(f"Machine: {platform.platform()} | {platform.machine()} | {platform.processor()}")
    print(f"Python:  {sys.executable}\n")

    check_python()
    check_long_paths()
    check_requirements()
    smoke_tests()
    if args.models:
        model_tests()

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed.")
    if failed:
        print("Failed:")
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return 1
    print("Environment OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
