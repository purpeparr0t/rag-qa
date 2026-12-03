# RAG QA — ITCIS714 project #3

Retrieval-augmented question answering on SQuAD v1.1 plus an own corpus:
BM25 / dense (FAISS) / hybrid (RRF) retrieval, Flan-T5 generation, EM/F1 evaluation.
Proposal: v3 (23 Nov 2026). Submission: 22 Dec 2026.

## Setup (both laptops, Python 3.14)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS: source .venv/bin/activate
pip install --upgrade pip
# Windows only, first (avoids the large CUDA build):
#   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/check_env.py            # every line must show a version
pip freeze > requirements-lock-win.txt # or -mac; commit it
python -m pytest -q
python scripts/smoke_pipeline.py       # stub end-to-end run
```

## Layout

```
ragqa/
  config.py        all constants (seed, set sizes, chunk sizes, budgets, model ids)
  schema.py        shared records + JSONL read/write  <- the data contract
  interface.py     Retriever / Generator protocols, build_context()
  metrics.py       SQuAD EM, F1, containment
  env.py           machine / backend / version capture for table headers
  retrievers/      Track R: bm25.py, dense.py, hybrid.py (RRF), load.py (tuned settings)
  lc_pipeline.py   LangChain wrapper (demo/CLI only; evaluation never imports it)
  generators/      Track G: stub.py now; flan_t5.py next
scripts/           prepare_squad.py, prepare_own.py, run_retrieval.py, ask.py (LangChain CLI),
                   demo.py (Gradio live demo), check_env.py, smoke_pipeline.py
data/splits/       question-ID lists (committed)
results/           one folder per experiment: <run_id>.predictions.jsonl + .meta.jsonl
docs/              INTERFACE.md, DECISIONS.md
```

## Rules

- Evaluation code never imports LangChain; LangChain only wraps retrieve/answer for the demo and orchestration.
- Every run writes a RunMeta (machine, backend, versions, seed). One table = one machine + one backend.
- Nothing touches `data/splits/test.txt` except the pre-registered list in DECISIONS.md.
