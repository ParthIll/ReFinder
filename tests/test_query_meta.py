"""Type/date/recency hints read from a query (evaluation/query_meta.py), at a fixed "now"."""

from datetime import datetime

import pytest

from evaluation.query_meta import parse

NOW = datetime(2026, 6, 15, 12, 0).timestamp()  # a Monday


def ts(*args) -> float:
    return datetime(*args).timestamp()


def test_plain_query_has_no_hints():
    meta = parse("notes from the attorney meeting", now=NOW)
    assert not meta.active() and meta.content == "notes from the attorney meeting" and meta.labels == []


@pytest.mark.parametrize("query, types", [
    ("tax pdf", {"pdf"}),
    ("budget spreadsheet", {"xlsx", "csv"}),
    ("pitch deck", {"pptx"}),
    ("the word document about onboarding", {"docx"}),
    ("kayak emails", {"eml"}),
])
def test_type_hints(query, types):
    assert parse(query, now=NOW).types == types


def test_type_and_year():
    meta = parse("tax pdf from last year", now=NOW)
    assert meta.types == {"pdf"}
    assert (meta.after, meta.before) == (ts(2025, 1, 1), ts(2026, 1, 1) - 1)
    assert meta.labels == ["PDF", "from 2025"] and meta.content == "tax"


def test_downloaded_this_week_uses_date_added():
    meta = parse("slides I downloaded this week", now=NOW)
    assert meta.types == {"pptx"} and meta.date_field == "added"
    assert meta.after == pytest.approx(NOW - 7 * 86400) and meta.before is None
    assert meta.labels == ["Slides", "added past week"]


def test_month_with_preposition():
    meta = parse("edited in March 2025", now=NOW)
    assert meta.date_field == "modified"
    assert (meta.after, meta.before) == (ts(2025, 3, 1), ts(2025, 4, 1) - 1)


def test_bare_year_stays_content():
    meta = parse("lease 2025", now=NOW)
    assert not meta.active() and meta.content == "lease 2025"


def test_recent_and_only_hints():
    meta = parse("latest resume", now=NOW)
    assert meta.recent and meta.content == "resume" and "recent first" in meta.labels
    only = parse("pdfs from last week", now=NOW)
    assert only.active() and only.content == "" and only.types == {"pdf"}


def test_filename_with_extension_is_not_a_type_hint():
    assert parse("report.pdf", now=NOW).types == set()
