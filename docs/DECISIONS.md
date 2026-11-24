# Decision log

## 24 Nov 2026

**D1. Flan-T5 was trained on SQuAD v1 — confirmed.**
Flan-T5 is fine-tuned on the Muffin, T0-SF, NIV2 and CoT mixtures (Chung et al., 2022, §2.1).
Muffin contains 62 tasks from FLAN 2021 (Wei et al., 2021), whose reading-comprehension
cluster includes SQuAD v1 and v2. The released Flan-T5 checkpoints are trained on the full
mixture (no held-out reading-comprehension cluster), so SQuAD v1 is in-distribution.
Consequence: H4/§13 "to be confirmed" becomes "confirmed"; the own corpus is the primary
generalisation evidence; the closed-book SQuAD baseline is also likely inflated. State this
in the report's threats-to-validity section and in the RQ1 discussion.
Sources: arXiv 2210.11416 (§2.1), arXiv 2109.01652 (Fig. 3, Table 2).

**D2. Environment.** Python 3.14 (changed from 3.12 on 24 Nov: 3.12 has no Windows installers after 3.12.10; all pinned packages have 3.14 wheels for win_amd64 and macOS arm64; faiss-cpu has no 3.15 Windows wheel); direct deps pinned in requirements.txt (latest as of
24 Nov 2026); per-machine `pip freeze` lock files committed after first clean install.

**D3. Interface and schema v1** as in INTERFACE.md, with stub retriever and generator so
each track can run end-to-end without the other.

**D4. SEED = 20261124** (config.py), used for splits and bootstrap.

**D5. Instructor approval of corpus and models (Dr. Nabil, email of 10–11 Nov 2026).**
Request sent 10 Nov by Yusra Abdul Qader (20018082); reply: "You both choices are good,
you can go ahead." Approved: (1) SQuAD paragraphs plus a small set of public documents with
~50 self-written questions as the custom corpus; (2) small local open models — MiniLM or BGE
embeddings with FAISS, and Flan-T5 or a small instruct model as the generator.
Consequences: Flan-T5 as "the LLM" is instructor-approved (cite this in the report);
the planned LangChain confirmation email is dropped, since the brief itself names
"LangChain or Haystack" for orchestration.

**D6. Team of two — verbally approved.** The 10 Nov email described a solo project; the
second member joined later and Dr. Nabil approved the two-person team verbally. Proposal v3
(two tracks, Windows i7 + MacBook Air M2) stands unchanged.

**D7. Roles.** Track R (retrieval and data): Yusra. Track G (generation and analysis): Batool.
LangChain wrapper: Track R (Yusra), as suggested in proposal §9, unless agreed otherwise.

**D8. Report.** Owned jointly by both members; each writes their track's sections. It is a
course submission (not for publication); only the IEEE format is required.

**D9. Under-specified-question filter: skipped.** Such questions stay in the sets and are
counted in the failure analysis (proposal §4 fallback).

## Still to settle by 26 Nov

- [ ] Both laptops pass `check_env.py` and `pytest`

## Pre-registered test-set list (fill in before 11 Dec, then do not edit)

_empty until tuning is complete_
