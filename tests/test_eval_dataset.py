import json
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "eval" / "dataset.jsonl"
TYPES = {"keyword", "definition", "paraphrase", "list", "multi-hop", "figure", "unanswerable"}


def _rows():
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]


def test_ids_are_unique():
    ids = [row["id"] for row in _rows()]
    assert len(ids) == len(set(ids))


def test_rows_have_required_fields_and_known_types():
    for row in _rows():
        assert row["type"] in TYPES, row["id"]
        assert row["question"].strip() and row["answer"].strip(), row["id"]


def test_answerable_rows_point_at_evidence_on_a_page():
    for row in _rows():
        if row["type"] == "unanswerable":
            assert row["evidence"] is None and row["pdf_page"] is None, row["id"]
        else:
            assert row["evidence"].strip(), row["id"]
            # Short enough to survive the chunker's 150-character window overlap.
            assert len(row["evidence"]) <= 100, row["id"]
            assert isinstance(row["pdf_page"], int), row["id"]
