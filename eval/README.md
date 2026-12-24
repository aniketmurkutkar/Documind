# Evaluation dataset

20 questions about one public PDF, used to measure whether retrieval changes help.

**Source:** [NIST AI 100-1, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*](https://doi.org/10.6028/NIST.AI.100-1), 48 pages. NIST offers it free of charge. The PDF is not committed; this downloads it to `data/eval/`, verifies its SHA-256 and checks the dataset against it:

```bash
python -m eval.prepare
```

## Format

One JSON object per line in `dataset.jsonl`:

| Field | Meaning |
| --- | --- |
| `id` | Stable id, e.g. `table-03` |
| `type` | `text` (10), `table` (5) or `figure` (5) |
| `question` | What to ask |
| `answer` | Reference answer |
| `evidence` | List of `{page, quote}`; all of them are needed for the full answer |

`page` is the 1-based PDF page, the same number as `page` in `/query` results. It is the printed page number plus 5.

## How it was built

Claude drafted the questions, answers and quotes from the extracted text, and from rendered images of the figure pages. Questions are phrased the way a reader might ask them, not copied from the document. `eval.prepare` then checks every quote:

- `text` and `table` quotes must appear on their page.
- `figure` quotes must **not** appear in the page's text, because those words exist only inside an image.

The script checks quotes and pages, not whether a reference answer is right; that needs a human read.

## Limits

- **Figure answers need OCR.** Without Tesseract, their words never reach the index, so the page can only be found through its caption and surrounding text.
- **Table questions test text retrieval.** PyMuPDF's table finder detects none of this PDF's tables, so their contents are indexed as plain page text.
- 20 questions on one document is a small sample. One question is 5 points of recall, so treat small differences as noise.
