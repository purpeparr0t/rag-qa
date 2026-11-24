"""End-to-end smoke test of the contract with stubs only (no models, no data).

    python scripts/smoke_pipeline.py

Shows the loop every real run follows: retrieve -> build_context -> answer ->
write PredictionRecord JSONL -> score. Swap the stubs for real classes later;
nothing else in this file should need to change.
"""

import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragqa import config  # noqa: E402
from ragqa.env import machine_label, torch_backend, versions  # noqa: E402
from ragqa.generators import StubGenerator  # noqa: E402
from ragqa.interface import build_context  # noqa: E402
from ragqa.metrics import score  # noqa: E402
from ragqa.retrievers import StubRetriever  # noqa: E402
from ragqa.schema import PredictionRecord, RunMeta, read_jsonl, write_jsonl  # noqa: E402

PASSAGES = {
    "p1": "Manama is the capital and largest city of Bahrain.",
    "p2": "The Bahrain Fort was added to the UNESCO World Heritage list in 2005.",
    "p3": "Faiss is a library for efficient similarity search of dense vectors.",
}
QUESTIONS = [
    ("q1", "What is the capital of Bahrain?", ["Manama"]),
    ("q2", "Bahrain Fort became a World Heritage site in which year?", ["2005"]),
    ("q3", "What is Faiss a library for?", ["efficient similarity search", "similarity search"]),
]


def main() -> None:
    run_id = f"smoke-{uuid.uuid4().hex[:8]}"
    retriever, generator = StubRetriever(PASSAGES), StubGenerator()
    out_dir = config.RESULTS / "smoke"
    recs, scores = [], []
    for qid, q, golds in QUESTIONS:
        t0 = time.perf_counter()
        ctx, trunc = build_context(retriever.retrieve(q, k=2), budget_words=30)
        pred = generator.answer(q, ctx)
        recs.append(PredictionRecord(
            run_id=run_id, qid=qid, system=f"rag_{retriever.name}", generator=generator.name,
            prompt_id="none", context_words=30, context_truncated=trunc,
            passage_ids=[p["passage_id"] for p in ctx], prediction=pred,
            latency_s=round(time.perf_counter() - t0, 4)))
        scores.append(score(pred, golds))
        print(f"{qid}: {pred!r:40s} {scores[-1]}")

    write_jsonl(out_dir / f"{run_id}.predictions.jsonl", recs)
    meta = RunMeta(run_id=run_id, created_utc=datetime.now(timezone.utc).isoformat(),
                   machine=machine_label(), backend=torch_backend(), question_set="smoke",
                   config={"k": 2, "budget": 30}, versions=versions(), seed=config.SEED)
    write_jsonl(out_dir / f"{run_id}.meta.jsonl", [meta])
    assert len(list(read_jsonl(out_dir / f"{run_id}.predictions.jsonl", PredictionRecord))) == 3
    n = len(scores)
    print(f"EM {sum(s['em'] for s in scores)/n:.2f}  F1 {sum(s['f1'] for s in scores)/n:.2f}")
    print(f"wrote {out_dir}/{run_id}.*")


if __name__ == "__main__":
    main()
