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

## Smoke test

`hello_eval.py` runs retrieval on a three-document toy corpus to check the Inspect wiring:

```bash
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 VECTOR_DIM=384 PYTHONPATH=$PWD \
    inspect eval eval/hello_eval.py --model mockllm/model
```
