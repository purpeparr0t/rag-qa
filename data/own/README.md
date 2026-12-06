# Own corpus (proposal section 4)

Public documents on topics **outside SQuAD**, with about 50 questions. The current 51 questions
were drafted with an LLM (Claude, `written_by = C`) from the document text only, before any
system output on these documents, and reviewed and edited by both authors (decision log D25).
In the report: "AI-drafted, human-reviewed questions".
They are searched together with the 490 SQuAD articles. Build and check with:

```
python scripts/prepare_own.py --check     # lists every problem, writes nothing
python scripts/prepare_own.py             # builds the files once the check passes
```

## 1. Documents: `docs/<doc_id>.txt`

- One plain-text file per document, saved as UTF-8 (Notepad: Save as > Encoding UTF-8).
- `doc_id` = file name without `.txt`: letters, digits, `_` and `-` only, e.g. `Dilmun` or
  `Qalat_al-Bahrain` (no apostrophes or spaces).
- Copy the article text only: leave out menus, infoboxes, "References", "External links".
  Citation markers such as `[12]` or `[citation needed]` are removed automatically.
- At least 200 words each; 1,500–5,000 words is a good size.
- The title must not be a SQuAD article (the script checks this).

## 2. Sources: `sources.csv`

One row per document: `doc_id,title,url,retrieved,licence`, for example

```
Dilmun,Dilmun,https://en.wikipedia.org/wiki/Dilmun,2026-12-03,CC BY-SA 4.0
```

## 3. Questions: `questions.csv`

`qid,doc_id,question,answer,alt_answers,context,written_by`

| Column | Rule |
|---|---|
| qid | `own-001`, `own-002`, ... |
| doc_id | the document the answer is in |
| question | your own words; do not copy a sentence from the text; write it before seeing any system output |
| answer | copied **exactly** from the document, short (a name, date, number or short phrase, as in SQuAD) |
| alt_answers | optional; other acceptable answers, also copied exactly, separated by ` \| ` |
| context | optional; needed only if the answer text appears more than once in the document: a few words copied exactly around the right occurrence |
| written_by | `Y` or `B` (written by a team member), or `C` (drafted by Claude, reviewed by both). A `C` question that a reviewer rewrites substantially becomes `Y` or `B`; small wording fixes keep `C` |

Example rows (illustrative only; the document must contain the exact answer strings):

```
own-001,Dilmun,Which modern country is generally identified with the ancient civilisation?,Bahrain,,,Y
own-002,Dilmun,In which millennium BC did the trading civilisation first appear?,4th millennium BC,fourth millennium BC | 4th millennium,,B
```

Save from Excel with **Save As > CSV UTF-8 (Comma delimited)**. Commas inside a question are
fine: Excel quotes the field.

Spread the questions over the documents (about 8–12 each) and over question types (who, when,
where, how many, what). Avoid questions that only make sense with the paragraph in front of
you ("What did he do next?").
