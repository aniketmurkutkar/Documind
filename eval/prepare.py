"""Download the evaluation PDF and check the dataset against it.

Run from the repo root: python -m eval.prepare
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF
import httpx

PDF_URL = "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"
# Evidence pages are only valid for this exact file.
PDF_SHA256 = "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1"

_EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = _EVAL_DIR / "dataset.jsonl"
PDF_PATH = _EVAL_DIR.parent / "data" / "eval" / "NIST.AI.100-1.pdf"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def download_pdf(path: Path = PDF_PATH) -> Path:
    """Fetch the PDF unless a copy with the right checksum is already there."""
    if path.exists() and _sha256(path.read_bytes()) == PDF_SHA256:
        return path
    resp = httpx.get(PDF_URL, follow_redirects=True, timeout=60)
    resp.raise_for_status()
    actual = _sha256(resp.content)
    if actual != PDF_SHA256:
        raise ValueError(
            f"{PDF_URL} has changed (sha256 {actual}, expected {PDF_SHA256}). "
            "Re-check the evidence pages before updating PDF_SHA256."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path


def check_evidence(rows: list[dict], page_texts: list[str]) -> list[str]:
    """Return a problem per quote that doesn't fit the PDF's text layer.

    Text and table quotes must be on their page. Figure quotes must not be: their
    words exist only inside an image, which is what makes them figure questions.
    """
    pages = [_squash(text) for text in page_texts]
    problems = []
    for row in rows:
        for item in row["evidence"]:
            page = item["page"]
            if not 1 <= page <= len(pages):
                problems.append(f"{row['id']}: the PDF has no page {page}")
                continue
            found = _squash(item["quote"]) in pages[page - 1]
            if row["type"] == "figure" and found:
                problems.append(f"{row['id']}: quote is in the text of page {page}, not only the figure")
            elif row["type"] != "figure" and not found:
                problems.append(f"{row['id']}: quote not found on page {page}")
    return problems


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _squash(text: str) -> str:
    """Letters and digits only, so line breaks, hyphenation and quote styles don't matter."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def main() -> int:
    pdf_path = download_pdf()
    with fitz.open(pdf_path) as doc:
        page_texts = [page.get_text() for page in doc]
    rows = load_dataset()
    problems = check_evidence(rows, page_texts)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    print(f"{pdf_path}: {len(page_texts)} pages, evidence for {len(rows)} questions checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
