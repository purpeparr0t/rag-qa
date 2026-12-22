# RAG QA — ITCIS714 project #3

Retrieval-augmented question answering on SQuAD v1.1 plus an own corpus:
BM25 / dense (FAISS) / hybrid (RRF) retrieval, Flan-T5 generation, EM/F1 evaluation.
Proposal: v3 (23 Nov 2026). Submission: 22 Dec 2026.

## Run the live demo

You need Python 3.14 (64-bit), about 6 GB of free disk space, and internet for the setup only.
No GPU, API key or account is needed.

**1. Get the code.** On GitHub press **Code > Download ZIP** and unzip it, or use
`git clone https://github.com/purpeparr0t/rag-qa`. Open a terminal in the unzipped folder
(the one that contains this README).

**2. Install and set up (once).**

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\setup_demo.py
```

macOS:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
pip install -r requirements.txt
python scripts/setup_demo.py
```

The setup downloads SQuAD v1.1 and the two models (about 1.1 GB), prepares the data and ends with
a test question. It is ready when it prints `Setup complete`.

**3. Start the demo.**

```powershell
.\.venv\Scripts\python.exe scripts\demo.py --generator flan-t5
```

On macOS: `python scripts/demo.py --generator flan-t5` in the same terminal. In a new terminal,
repeat the `source` and `export` lines first.

The browser opens at http://127.0.0.1:7860. Click one of the six example buttons or type a question.
The first answer is slower because the model loads. Keep the terminal open, and press Ctrl+C to stop.
The examples and what each one shows are described in `docs/DEMO_SCRIPT.md`.
Vectors are included for the default chunk size (50 words). Choosing 100 or 150 words in Settings with
the hybrid or dense retriever first encodes all chunks, which can take up to an hour.

## Development setup (Python 3.14)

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
