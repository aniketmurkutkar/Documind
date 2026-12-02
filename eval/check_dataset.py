"""Check every evidence string in eval/dataset.jsonl against the PDF.

The PDF goes through DocuMind's own extraction (the same path as POST /ingest/pdf),
so a change to extraction that would hide evidence from retrieval shows up here.

Run from the repo root after `sh eval/fetch_pdf.sh`:

    PYTHONPATH=$PWD python eval/check_dataset.py          # text only
    PYTHONPATH=$PWD python eval/check_dataset.py --ocr    # also OCR images (needs Tesseract)
"""

import argparse
import json
import re
import sys
from pathlib import Path

from app.config import get_settings
from app.services.document_extract import extract_pdf_bytes

EVAL_DIR = Path(__file__).resolve().parent
PDF_PATH = EVAL_DIR / "data" / "NIST.AI.100-1.pdf"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"


def split_pages(text: str) -> dict[int, str]:
    """Split extracted text on the `## Page N` headers DocuMind writes per page."""
    parts = re.split(r"## Page (\d+)\n", text)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ocr", action="store_true", help="OCR page images too")
    args = parser.parse_args()

    settings = get_settings().model_copy(
        update={"pdf_ocr_enabled": args.ocr, "pdf_ocr_images": args.ocr}
    )
    extracted = extract_pdf_bytes(PDF_PATH.read_bytes(), PDF_PATH.name, settings)
    pages = {n: t.lower() for n, t in split_pages(extracted.text).items()}

    failures = 0
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        evidence = row["evidence"]
        if evidence is None:
            status = "skip (unanswerable)"
        else:
            found = sorted(n for n, t in pages.items() if evidence.lower() in t)
            if row["pdf_page"] in found:
                status = "ok"
            elif row["type"] == "figure":
                status = "image only: needs --ocr"
            else:
                status = f"MISSING: found on {found}, expected {row['pdf_page']}"
                failures += 1
        print(f"{row['id']:40} {status}")

    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
