"""Configuration selection using the approved F1 tolerance."""

from decimal import Decimal
import math

F1_TOLERANCE = Decimal("0.02")


def select_configuration(summaries):
    if not summaries:
        raise ValueError("No configuration summaries supplied.")

    ids = [r["configuration_id"] for r in summaries]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate configuration IDs.")

    for row in summaries:
        for key in ("mean_f1", "mean_em"):
            value = float(row[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key}: {value}")

        latency = float(row["mean_latency_s"])
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid latency.")

        rate = row["unsupported_answer_rate"]
        if rate is not None:
            if not math.isfinite(float(rate)) or not 0 <= float(rate) <= 1:
                raise ValueError("Invalid unsupported-answer rate.")

    best_f1 = max(
        Decimal(str(r["mean_f1"])) for r in summaries
    )

    eligible = [
        r for r in summaries
        if best_f1 - Decimal(str(r["mean_f1"]))
        <= F1_TOLERANCE
    ]

    use_unsupported = all(
        r["unsupported_answer_rate"] is not None
        for r in eligible
    )

    def selection_key(row):
        return (
            float(row["unsupported_answer_rate"])
            if use_unsupported else 0.0,
            -float(row["mean_em"]),
            float(row["mean_latency_s"]),
            int(row["context_budget_words"]),
            int(row["num_beams"]),
            row["configuration_id"],
        )

    ranked = sorted(eligible, key=selection_key)

    return {
        "selected_configuration": ranked[0]["configuration_id"],
        "best_mean_f1": float(best_f1),
        "f1_tolerance": float(F1_TOLERANCE),
        "eligible_configurations": [
            r["configuration_id"] for r in ranked
        ],
        "unsupported_criterion_applied": use_unsupported,
    }
