"""Unit tests for paired statistical analysis."""

import pytest

from ragqa.statistical_analysis import (
    paired_bootstrap,
    paired_permutation_test,
    mcnemar_exact,
    holm_adjust,
    clustered_bootstrap,
    validate_pairs,
)


def test_bootstrap_identical_scores():
    a = [0.2, 0.5, 0.8, 1.0]
    result = paired_bootstrap(a, a)

    assert result["mean_difference"] == 0
    assert result["ci_lower"] == 0
    assert result["ci_upper"] == 0


def test_bootstrap_constant_difference():
    result = paired_bootstrap(
        [0.8, 0.8, 0.8],
        [0.5, 0.5, 0.5]
    )

    assert result["mean_difference"] == pytest.approx(0.3)
    assert result["ci_lower"] == pytest.approx(0.3)
    assert result["ci_upper"] == pytest.approx(0.3)


def test_bootstrap_reproducibility():
    a = [1.0, 0.8, 0.6, 0.5]
    b = [0.8, 0.6, 0.6, 0.4]

    assert paired_bootstrap(a, b) == paired_bootstrap(a, b)


def test_bootstrap_sample_count():
    result = paired_bootstrap([1, 0], [0, 1])

    assert result["n_resamples"] == 10000
    assert result["n_questions"] == 2


def test_permutation_identical_scores():
    assert paired_permutation_test(
        [1, 0, 1], [1, 0, 1]
    ) == 1.0


def test_permutation_strong_difference():
    p = paired_permutation_test(
        [1.0] * 20,
        [0.0] * 20
    )

    assert 0 < p < 0.01


def test_permutation_reproducibility():
    a = [1, 0.8, 0.5, 0.9]
    b = [0.5, 0.6, 0.5, 0.8]

    assert paired_permutation_test(a, b) == \
        paired_permutation_test(a, b)


def test_mcnemar_no_discordance():
    result = mcnemar_exact(
        [1, 1, 0], [1, 1, 0]
    )

    assert result["discordant_pairs"] == 0
    assert result["p_value"] == 1.0


def test_mcnemar_known_probability():
    result = mcnemar_exact(
        [1] * 10, [0] * 10
    )

    assert result["leader_only_correct"] == 10
    assert result["alternative_only_correct"] == 0
    assert result["p_value"] == pytest.approx(2 / 1024)


def test_mcnemar_balanced():
    result = mcnemar_exact(
        [1, 0], [0, 1]
    )

    assert result["p_value"] == 1.0


def test_mcnemar_nonbinary():
    with pytest.raises(ValueError):
        mcnemar_exact([0.5, 1], [0, 1])


def test_holm_known_values():
    assert holm_adjust(
        [0.01, 0.04, 0.03]
    ) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_eleven_comparisons():
    adjusted = holm_adjust([0.01] * 11)

    assert len(adjusted) == 11
    assert adjusted == pytest.approx([0.11] * 11)


def test_holm_upper_bound():
    assert holm_adjust(
        [0.8, 0.9, 1.0]
    ) == [1.0, 1.0, 1.0]


def test_holm_invalid_values():
    with pytest.raises(ValueError):
        holm_adjust([-0.01, 0.5])


def test_clustered_bootstrap_constant_difference():
    result = clustered_bootstrap(
        [0.8, 0.8, 0.8, 0.8],
        [0.5, 0.5, 0.5, 0.5],
        ["D1", "D1", "D2", "D2"]
    )

    assert result["mean_difference"] == pytest.approx(0.3)
    assert result["ci_lower"] == pytest.approx(0.3)
    assert result["ci_upper"] == pytest.approx(0.3)
    assert result["n_documents"] == 2


def test_clustered_bootstrap_reproducibility():
    a = [1, 0.8, 0.6, 0.9]
    b = [0.5, 0.6, 0.5, 0.8]
    docs = ["D1", "D1", "D2", "D3"]

    assert clustered_bootstrap(a, b, docs) == \
        clustered_bootstrap(a, b, docs)


def test_clustered_bootstrap_invalid_alignment():
    with pytest.raises(ValueError):
        clustered_bootstrap(
            [1, 0], [0, 1], ["D1"]
        )


def test_clustered_bootstrap_single_document():
    with pytest.raises(ValueError):
        clustered_bootstrap(
            [1, 0], [0, 1], ["D1", "D1"]
        )


@pytest.mark.parametrize(
    "a,b",
    [
        ([], []),
        ([1, 0], [1]),
        ([float("nan")], [0]),
        ([float("inf")], [0]),
        ([-0.1], [0]),
        ([1.1], [0]),
        ([[1, 0]], [[0, 1]]),
    ],
)
def test_invalid_paired_inputs(a, b):
    with pytest.raises(ValueError):
        validate_pairs(a, b)


def test_bootstrap_invalid_resamples():
    with pytest.raises(ValueError):
        paired_bootstrap([1], [0], n_boot=0)


def test_permutation_invalid_resamples():
    with pytest.raises(ValueError):
        paired_permutation_test(
            [1], [0], n_resamples=0
        )
