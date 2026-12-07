"""Paired statistical comparisons for generator evaluation."""

import math
import numpy as np

SEED = 20261124
N_RESAMPLES = 10000
ALPHA = 0.05


def validate_pairs(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Expected one-dimensional arrays.")

    if len(a) == 0 or len(a) != len(b):
        raise ValueError("Invalid paired sample sizes.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Non-finite scores.")

    if np.any((a < 0) | (a > 1)) or np.any((b < 0) | (b > 1)):
        raise ValueError("Scores must be between zero and one.")

    return a, b


def paired_bootstrap(
    a, b, n_boot=N_RESAMPLES, seed=SEED
):
    a, b = validate_pairs(a, b)

    if n_boot <= 0:
        raise ValueError("Invalid resample count.")

    d = a - b
    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0, len(d), size=(n_boot, len(d))
    )

    estimates = d[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])

    return {
        "mean_difference": float(d.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n_resamples": n_boot,
        "n_questions": len(d),
    }


def paired_permutation_test(
    a, b, n_resamples=N_RESAMPLES, seed=SEED
):
    a, b = validate_pairs(a, b)

    if n_resamples <= 0:
        raise ValueError("Invalid resample count.")

    d = a - b
    observed = abs(d.mean())

    if observed == 0:
        return 1.0

    rng = np.random.default_rng(seed)

    signs = rng.choice(
        [-1, 1], size=(n_resamples, len(d))
    )

    simulated = np.abs((signs * d).mean(axis=1))

    extreme = np.count_nonzero(
        simulated >= observed - 1e-12
    )

    return float(
        (extreme + 1) / (n_resamples + 1)
    )


def mcnemar_exact(a, b):
    a, b = validate_pairs(a, b)

    if not np.all(np.isin(a, [0, 1])):
        raise ValueError("EM scores must be binary.")

    if not np.all(np.isin(b, [0, 1])):
        raise ValueError("EM scores must be binary.")

    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))

    n = n10 + n01

    if n == 0:
        p_value = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        p_value = min(1.0, 2 * tail / (2 ** n))

    return {
        "leader_only_correct": n10,
        "alternative_only_correct": n01,
        "discordant_pairs": n,
        "p_value": float(p_value),
    }


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)

    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Invalid p-value array.")

    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite p-values.")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("P-values must be between zero and one.")

    order = np.argsort(p, kind="stable")
    m = len(p)

    adjusted = np.empty(m, dtype=float)
    previous = 0.0

    for rank, index in enumerate(order):
        value = (m - rank) * p[index]
        previous = max(previous, value)
        adjusted[index] = min(1.0, previous)

    return adjusted.tolist()


def clustered_bootstrap(
    a, b, doc_ids, n_boot=N_RESAMPLES, seed=SEED
):
    a, b = validate_pairs(a, b)

    if len(doc_ids) != len(a):
        raise ValueError("Document IDs do not align.")

    if any(not isinstance(x, str) or not x.strip() for x in doc_ids):
        raise ValueError("Invalid document ID.")

    if n_boot <= 0:
        raise ValueError("Invalid resample count.")

    d = a - b
    documents = sorted(set(doc_ids))

    if len(documents) < 2:
        raise ValueError("At least two documents required.")

    doc_ids = np.asarray(doc_ids)

    sums = np.array([
        d[doc_ids == doc].sum()
        for doc in documents
    ])

    counts = np.array([
        np.sum(doc_ids == doc)
        for doc in documents
    ])

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(documents),
        size=(n_boot, len(documents))
    )

    estimates = (
        sums[indices].sum(axis=1)
        / counts[indices].sum(axis=1)
    )

    lower, upper = np.quantile(
        estimates, [0.025, 0.975]
    )

    return {
        "mean_difference": float(d.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n_documents": len(documents),
        "n_questions": len(d),
        "n_resamples": n_boot,
    }
