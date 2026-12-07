"""Tests for the approved configuration selection protocol."""

import pytest

from ragqa.selection import select_configuration


def candidate(
    cid,
    f1=0.80,
    em=0.70,
    unsupported=0.20,
    latency=1.0,
    budget=200,
    beams=1,
):
    return {
        "configuration_id": cid,
        "mean_f1": f1,
        "mean_em": em,
        "unsupported_answer_rate": unsupported,
        "mean_latency_s": latency,
        "context_budget_words": budget,
        "num_beams": beams,
    }


def test_single_candidate():
    result = select_configuration([candidate("C01")])
    assert result["selected_configuration"] == "C01"


@pytest.mark.parametrize(
    "f1,expected",
    [(0.781, True), (0.780, True), (0.779, False)],
)
def test_tolerance_boundary(f1, expected):
    rows = [
        candidate("C01", f1=0.80),
        candidate("C02", f1=f1),
    ]
    result = select_configuration(rows)
    assert ("C02" in result["eligible_configurations"]) == expected


def test_unsupported_rate_priority():
    rows = [
        candidate("C01", f1=0.80, unsupported=0.30),
        candidate("C02", f1=0.79, unsupported=0.10),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C02"


def test_em_priority():
    rows = [
        candidate("C01", em=0.65, latency=0.5),
        candidate("C02", em=0.75, latency=1.0),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C02"


def test_latency_priority():
    rows = [
        candidate("C01", latency=1.5, budget=100),
        candidate("C02", latency=0.8, budget=300),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C02"


def test_budget_priority():
    rows = [
        candidate("C01", budget=300),
        candidate("C02", budget=100),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C02"


def test_beam_priority():
    rows = [
        candidate("C01", beams=5),
        candidate("C02", beams=1),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C02"


def test_configuration_id_tie_break():
    rows = [candidate("C02"), candidate("C01")]
    assert select_configuration(rows)["selected_configuration"] == "C01"


def test_undefined_unsupported_rate():
    rows = [
        candidate("C01", unsupported=None, em=0.60),
        candidate("C02", unsupported=0.20, em=0.75),
    ]
    result = select_configuration(rows)
    assert result["unsupported_criterion_applied"] is False
    assert result["selected_configuration"] == "C02"


def test_outside_tolerance_cannot_win():
    rows = [
        candidate("C01", f1=0.80, unsupported=0.50),
        candidate("C02", f1=0.77, unsupported=0.00),
    ]
    assert select_configuration(rows)["selected_configuration"] == "C01"


def test_duplicate_configuration():
    with pytest.raises(ValueError):
        select_configuration([
            candidate("C01"),
            candidate("C01"),
        ])


def test_empty_input():
    with pytest.raises(ValueError):
        select_configuration([])


@pytest.mark.parametrize(
    "f1", [-0.1, 1.1, float("nan"), float("inf")]
)
def test_invalid_f1(f1):
    with pytest.raises(ValueError):
        select_configuration([candidate("C01", f1=f1)])


def test_invalid_latency():
    with pytest.raises(ValueError):
        select_configuration([candidate("C01", latency=-1)])


def test_invalid_unsupported_rate():
    with pytest.raises(ValueError):
        select_configuration([candidate("C01", unsupported=1.5)])


def test_order_independence():
    rows = [
        candidate("C01", f1=0.80, unsupported=0.30),
        candidate("C02", f1=0.79, unsupported=0.10),
        candidate("C03", f1=0.75, unsupported=0.00),
    ]
    assert select_configuration(rows) == select_configuration(
        list(reversed(rows))
    )
