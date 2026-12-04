"""Tests for scripts/retrieval_bootstrap.py helpers."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "retrieval_bootstrap", Path(__file__).resolve().parent.parent / "scripts" / "retrieval_bootstrap.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def test_per_question():
    assert rb.per_question(1) == {"R@1": 1, "R@3": 1, "R@5": 1, "R@10": 1, "MRR@10": 1.0}
    m = rb.per_question(4)
    assert (m["R@3"], m["R@5"], m["MRR@10"]) == (0, 1, 0.25)
    assert rb.per_question(None)["MRR@10"] == 0 and rb.per_question(11)["R@10"] == 0


def test_mcnemar_exact():
    assert rb.mcnemar_exact([1, 1, 0], [1, 1, 0]) == 1.0          # no discordant pairs
    assert rb.mcnemar_exact([1] * 10, [0] * 10) == pytest.approx(2 / 2 ** 10)
    assert rb.mcnemar_exact([1, 0], [0, 1]) == 1.0                # balanced
