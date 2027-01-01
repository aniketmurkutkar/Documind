from collections import Counter

from eval.prepare import check_evidence, load_dataset


def _row(kind: str, page: int, quote: str) -> dict:
    return {"id": "q", "type": kind, "evidence": [{"page": page, "quote": quote}]}


def test_dataset_rows_are_complete():
    rows = load_dataset()

    assert len({r["id"] for r in rows}) == len(rows) == 20
    assert len({r["question"] for r in rows}) == len(rows)
    for row in rows:
        assert set(row) == {"id", "type", "question", "answer", "evidence"}
        assert row["question"].strip() and row["answer"].strip() and row["evidence"]
        for item in row["evidence"]:
            assert set(item) == {"page", "quote"}
            assert item["page"] >= 1 and item["quote"].strip()


def test_dataset_mixes_text_table_and_figure_questions():
    assert Counter(r["type"] for r in load_dataset()) == {"text": 10, "table": 5, "figure": 5}


def test_check_evidence_ignores_hyphenation_and_quote_style():
    pages = ["cover", "An \u201corga-\nnization\u201d manages risk."]

    assert check_evidence([_row("text", 2, 'an "organization" manages risk')], pages) == []


def test_check_evidence_reports_wrong_and_missing_pages():
    pages = ["cover", "Risk is managed."]

    assert check_evidence([_row("table", 1, "risk is managed")], pages) == ["q: quote not found on page 1"]
    assert check_evidence([_row("text", 3, "risk is managed")], pages) == ["q: the PDF has no page 3"]


def test_check_evidence_rejects_figure_quotes_found_in_page_text():
    assert check_evidence([_row("figure", 1, "a label")], ["Has a label."]) != []
    assert check_evidence([_row("figure", 1, "a label")], ["Fig. 1."]) == []
