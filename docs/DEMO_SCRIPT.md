# Live demo script (v5)

About 4 minutes inside the 10 to 15 minute presentation.

## Before the day

1. On the Windows laptop, get the latest `main` and check the tests.
   ```
   git fetch origin
   git checkout main
   git pull
   python -m pytest -q tests/test_demo.py tests/test_interactive.py tests/test_lc_pipeline.py
   ```
2. Start the app once while online, so Flan-T5-base and MiniLM are in the local cache.
   ```
   python scripts/demo.py --generator flan-t5
   ```
   The browser opens at http://127.0.0.1:7860. The first answer takes longer because the model loads.
3. Run the five questions below and note the answers you get. They should match the column "Expected", which comes from the tuning runs (C08 and C02, answer-tuning set). If any differ, use what your laptop gives and adjust the talking point.
4. Record a screen video of the full run as a backup (Windows key + G, or the Snipping Tool screen recorder).
5. On the day, start the app 5 minutes before you speak and ask one question to warm it up.

## What the screen shows

Type a question and press Enter, or click one of the six labelled example buttons. "What can I ask about?" lists every article the system searches, including our own five documents, so the audience can suggest questions. Click any tag there to ask a real SQuAD question about that article, and click it again for another one. Each answer appears as three cards side by side. Closed-book (Flan-T5 alone), S04 (RAG with prompt P1) and S05 (RAG with prompt P6, the final system, outlined in orange). The chunk table below marks the chunks the model actually used. "Details" shows the exact text the model saw. "Settings" holds the retriever, chunk size, k, budget and mode, and the defaults are the final system (hybrid, N 50, top 10, 200 words).

## The example questions

The first five are from the answer-tuning set. None is from the held-out test set or the own corpus. The sixth, the capital of Bahrain, is answered only by our own documents (Qal'at al-Bahrain article). "Also search our own documents" is ticked by default, and the page always opens in light mode.

| # | Question | Expected | What it shows |
|---|---|---|---|
| 1 | What coach left the Broncos after the season prior to Super Bowl 50? | RAG "John Fox". Closed-book wrong. | Retrieval helps (RQ1). |
| 2 | Where did the Broncos practice for the Super Bowl? | P6 "unknown". With P1, "the AFC Championship Game". Correct answer is Stanford University. | Retrieval miss. P6 abstains, P1 answers wrongly and confidently. |
| 3 | How many Doctor Who episodes have been shown, in total? | P6 "253". P1 "826" (correct). | The context holds both numbers. The generator picks the wrong one even with the evidence present. |
| 4 | What enemy of Doctor Who is also a Time Lord? | "the Daleks" with both prompts. Correct answer is the Master. | Wrong answer from the right passage (our C4 category). |
| 5 | In what country can most of the Amazon rainforest be found? | "Brazil", also closed-book. | The model already knows some SQuAD facts, which is why we added the own corpus. |
| 6 | What is the capital of Bahrain? | Closed-book "Bahrain". RAG "Manama" with both prompts (from our Qal'at al-Bahrain document). With our documents off, P1 "Qalat Al Bahrain" and P6 "unknown". | Our own documents add knowledge the model and SQuAD do not have. |

## Talking points

1. **Question 1.** Closed-book gets it wrong. Both RAG cards get it right. Point at the table. The "in context" column marks the chunks that fit in the 200-word budget, and the answer comes from one of them.
2. **Question 1 again, optional.** Open Settings, switch the retriever to BM25, then Dense. Show that the top chunks change.
3. **Question 2.** The answer chunk is not in the list, so retrieval missed it. The S05 card says "unknown" and the S04 card gives a confident wrong answer, on the same chunks. This is the abstention trade-off from Table IX.
4. **Question 3.** Open "Details". Both 253 and 826 are there. Retrieval did its job and the generator did not. This is why half of our sampled failures had the evidence in the context.
5. **Question 5.** Closed-book also says Brazil. Flan-T5 was trained on SQuAD, so some answers come from memory. That is why we report a closed-book baseline and test on our own corpus.

6. **Question 6.** Closed-book says "Bahrain". With our documents searched, both RAG cards say "Manama". Optional: open Settings, untick "Also search our own documents" and ask again. P1 now makes up "Qalat Al Bahrain" and P6 says "unknown". Same model, same question, the only change is what it can read.

## If something goes wrong

- The app does not start or hangs. Play the backup video.
- An answer differs from the table. Say so and move on. Greedy decoding is deterministic, but CPU thread settings can change a borderline answer.
- Slow first answer. That is model loading. After that, each click runs the model three times, so expect about 3 to 6 seconds.
