"""Record machine, backend and library versions for every run (table headers)."""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys

TRACKED = [
    "numpy", "scipy", "pandas", "datasets", "rank-bm25", "faiss-cpu",
    "sentence-transformers", "torch", "transformers", "sentencepiece",
    "langchain-core", "langchain-community", "langchain-huggingface", "gradio",
]


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in TRACKED:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "MISSING"
    return out


def machine_label() -> str:
    sysname = platform.system().lower()
    tag = {"darwin": "mac", "windows": "win"}.get(sysname, sysname)
    return f"{tag}-{platform.machine().lower()}"


def torch_backend() -> str:
    try:
        import torch
    except ImportError:
        return "no-torch"
    if torch.cuda.is_available():
        return "torch-cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "torch-mps"
    return "torch-cpu"
