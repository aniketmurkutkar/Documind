# DocuMind evaluation

An evaluation set and [Inspect](https://inspect.aisi.org.uk/) harness for measuring how well DocuMind retrieves evidence and answers questions about a real technical document.

## Source document

[NIST AI 100-1, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*](https://doi.org/10.6028/NIST.AI.100-1), January 2023. It is 48 pages of prose, four multi-page tables (the GOVERN / MAP / MEASURE / MANAGE subcategories) and figures whose labels exist only as images. As a U.S. government work it is in the public domain. It is downloaded rather than committed:

```bash
sh eval/fetch_pdf.sh        # saves eval/data/NIST.AI.100-1.pdf and checks its SHA-256
```

## Dataset: `dataset.jsonl`

23 questions, one JSON object per line:

| Field | Meaning |
|---|---|
| `id` | Stable identifier; the prefix matches the type |
| `type` | What the question stresses (see below) |
| `question` | What a user would ask |
| `answer` | Reference answer, checked against the PDF |
| `evidence` | Short exact text (≤ 100 characters) that a correct retrieval must contain; `null` if the answer isn't in the document |
| `pdf_page` / `printed_page` | Where the evidence is. PDF page 6 is printed page 1. |
| `note` | Optional caveats |

| Type | Count | What it tests |
|---|---|---|
| `keyword` | 7 | Exact identifiers such as "GOVERN 1.7" or "P.L. 116-283" (BM25) |
| `definition` | 2 | Direct definitions |
| `paraphrase` | 7 | Questions that share few words with the passage (embeddings) |
| `list` | 2 | Multi-item answers, where a good answer has to cover every item |
| `multi-hop` | 1 | An answer spread across three tables |
| `figure` | 2 | Text that exists only inside images, so it needs OCR |
| `unanswerable` | 2 | The system should say the document doesn't cover it |

### How it was built

1. The PDF was extracted with PyMuPDF and read in full. 48 candidate questions were drafted across the types above.
2. Every evidence string was checked against the text exactly as DocuMind extracts it (whitespace collapsed per page). Figure answers were checked against the rendered figures, because their text isn't in the text layer.
3. Questions were selected by hand for coverage, dropping near-duplicates and answers too open-ended to grade.
4. Evidence strings are kept to 100 characters or less. DocuMind's chunker uses fixed 1,200-character windows with a 150-character overlap, so shorter evidence can't be split across two chunks.

### Re-checking the evidence

```bash
PYTHONPATH=$PWD python eval/check_dataset.py         # text layer only
PYTHONPATH=$PWD python eval/check_dataset.py --ocr   # also OCR images (needs Tesseract)
```

This runs DocuMind's own PDF extraction, so it also catches extraction changes that would hide evidence from retrieval. `tests/test_eval_dataset.py` checks the file's structure in CI.

## Running the evaluation

`nist_eval.py` defines two Inspect tasks over one in-memory index of the PDF. It never touches the app's saved index, and it always embeds with `BAAI/bge-m3` (1024 dimensions) whatever `.env` says, so results are comparable between runs.

| Task | Question it answers | Model calls |
|---|---|---|
| `nist_retrieval` | Is each answerable question's evidence in the top-k chunks? Reports recall@k, MRR and recall per question type. | None |
| `nist_answers` | Using DocuMind's own system and user prompts (`app/services/llm.py`), is the answer right? A grader model compares it with the reference answer (correct / partially correct / incorrect), with accuracy per question type. | Answerer + grader |

Setup (Linux or WSL, from the repo root):

```bash
pip install -r eval/requirements.txt
sh eval/fetch_pdf.sh
```

Retrieval: free, deterministic, no API key needed. The first run downloads the `BAAI/bge-m3` embedding model (about 2 GB).

```bash
PYTHONPATH=$PWD inspect eval eval/nist_eval.py@nist_retrieval --model mockllm/model
```

Answers: put `GROQ_API_KEY=...` in `.env`, which is gitignored and which Inspect reads automatically. The answering model is `--model`; the grader defaults to the same model unless you give it a separate role:

```bash
PYTHONPATH=$PWD inspect eval eval/nist_eval.py@nist_answers \
    --model groq/openai/gpt-oss-20b --model-role grader=groq/openai/gpt-oss-120b \
    --max-connections 1
```

`--max-connections 1` keeps Groq's free tier (8,000 tokens per minute) from interrupting the run; if it is interrupted anyway, `inspect eval-retry <log file>` resumes it.

Options: `-T top_k=8` changes how many chunks are retrieved, and `-T ocr=true` OCRs page images (needs Tesseract), which is the only way the two `figure` questions can pass. Browse results with `inspect view`.

Notes on reading the numbers:

- Retrieval is scored by exact evidence text, so a chunk that paraphrases the evidence doesn't count. Recall here is a lower bound.
- Inspect runs samples concurrently while embedding blocks the event loop, so per-sample durations are not latency measurements.

## Results

### Retrieval baseline (December 2026)

Default configuration: `BAAI/bge-m3`, hybrid `alpha` 0.7, 1,200-character chunks with 150 overlap, no OCR. The PDF becomes 194 chunks. Indexing takes about 3 minutes on a laptop CPU; scoring the 21 answerable questions takes seconds.

| Type | Questions | Recall@5 | Recall@20 |
|---|---|---|---|
| `keyword` | 7 | 5/7 | 7/7 |
| `definition` | 2 | 1/2 | 2/2 |
| `paraphrase` | 7 | 6/7 | 7/7 |
| `list` | 2 | 2/2 | 2/2 |
| `multi-hop` | 1 | 1/1 | 1/1 |
| `figure` | 2 | 0/2 | 0/2 |
| **All** | **21** | **15/21 (0.71 ± 0.10)** | **19/21 (0.90 ± 0.07)** |
| MRR | | 0.64 | 0.67 |

What the misses show:

- **Every non-figure miss is ranked 6th to 20th.** Each answer is retrieved but ranked too low (`kw-tevv`, `kw-pl-116-283`, `def-risk`, `para-cross-cutting`), so reranking the top 20 could lift recall@5 to as much as 19/21 (#14).
- **Common terms defeat BM25 on definition questions.** "TEVV" and "risk" occur on most pages, so the chunk that defines them gets no keyword advantage. On BM25 alone it ranks 19th at best for TEVV and 32nd for risk.
- **Chunks cross section boundaries.** Extraction collapses each page to one paragraph, so 140 of the 194 chunks are fixed windows that mix headings, prose and table rows. In `para-cross-cutting` the answer sentence ends a chunk that is mostly an unrelated table row.
- **Figures need OCR.** As expected, both `figure` questions fail on the text layer alone.
- **One question is mislabelled.** `kw-pl-116-283` asks "Which law directed NIST…" without the identifier, so it behaves as a paraphrase question.

### Answer baseline (December 2026)

Answering model `groq/openai/gpt-oss-20b`, grader `groq/openai/gpt-oss-120b`, top 5 chunks, same retrieval settings as above. One run, 23 questions, about 3 minutes.

| Type | Questions | Graded correct |
|---|---|---|
| `keyword` | 7 | 6/7 |
| `definition` | 2 | 2/2 |
| `paraphrase` | 7 | 7/7 |
| `list` | 2 | 2/2 |
| `multi-hop` | 1 | 1/1 |
| `figure` | 2 | 0/2 |
| `unanswerable` | 2 | 1/2 |
| **All** | **23** | **19/23 (0.83 ± 0.08)** |

What the per-question answers show:

- **The model never invented an answer.** Whenever the context lacked the answer, it said so: both `figure` questions, `kw-tevv` (whose evidence wasn't retrieved) and both `unanswerable` questions.
- **Exact-evidence recall undercounts.** `kw-pl-116-283` and `para-cross-cutting` were answered correctly without their evidence chunk in the top 5, because other retrieved chunks restate the same fact.
- **One grade is a grader false negative.** For `neg-penalties` the model said it lacked the information, which is the desired behaviour, but the reference answer also says the framework is voluntary, so the grader marked the refusal incorrect.
- **One grade looks lenient.** For `def-risk` the model paraphrased risk as potential negative impact characterised by probability and impact rather than giving the document's "composite measure" definition, and the grader still marked it correct.

## Smoke test

`hello_eval.py` runs retrieval on a three-document toy corpus to check the Inspect wiring:

```bash
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 VECTOR_DIM=384 PYTHONPATH=$PWD \
    inspect eval eval/hello_eval.py --model mockllm/model
```
