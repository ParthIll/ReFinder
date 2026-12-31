"""Text extraction: every supported type gives pieces, with page/slide/row/sheet locations parsed off the text."""

import pickle
import subprocess
import sys
from concurrent import futures
from datetime import datetime
from pathlib import Path

import pytest

from evaluation import custom, server
from evaluation.custom import load_corpus
from refinder.extract import SUPPORTED_SUFFIXES, UnsupportedFile, _strip_label, extract_pieces, extract_text

# Suffixes with no test file here: .markdown and .tsv share the .md and .csv extractors.
NOT_COVERED = {".markdown", ".tsv"}


def files_by_suffix(root: Path) -> dict[str, Path]:
    return {p.suffix.lower(): p for p in sorted(root.rglob("*")) if p.is_file()}


def test_corpus_covers_supported_types(corpus):
    assert SUPPORTED_SUFFIXES - NOT_COVERED <= set(files_by_suffix(corpus))


@pytest.mark.parametrize("suffix", sorted(SUPPORTED_SUFFIXES - NOT_COVERED))
def test_each_type_extracts_pieces(corpus, suffix):
    pieces = extract_pieces(files_by_suffix(corpus)[suffix])
    assert pieces and all(p.text.strip() for p in pieces)
    assert [p.location["piece"] for p in pieces] == sorted(p.location["piece"] for p in pieces)


def test_pdf_pieces_have_pages_and_no_labels(corpus):
    pieces = extract_pieces(corpus / "finance/lease_2024.pdf")
    assert all("page" in p.location for p in pieces)
    assert pieces[0].location["page"] == 1
    assert not any(p.text.startswith("Page ") for p in pieces)
    assert "RESIDENTIAL LEASE AGREEMENT" in extract_text(corpus / "finance/lease_2024.pdf")


def test_pptx_pieces_are_slides(corpus):
    pieces = extract_pieces(corpus / "talks/migration_talk.pptx")
    assert [p.location["slide"] for p in pieces] == [1, 2]
    assert "Zebra migration" in pieces[0].text and not pieces[0].text.startswith("Slide")
    assert "Crocodiles" in pieces[1].text


def test_csv_pieces_are_rows(corpus):
    pieces = extract_pieces(corpus / "finance/budget_2026.csv")
    assert pieces[0].location["row"] == 2  # row 1 is the header
    assert "Mortgage" in pieces[0].text


def test_xlsx_keeps_sheet_name_and_range(corpus):
    pieces = extract_pieces(corpus / "data/warehouse_stock.xlsx")
    assert pieces[0].location["sheet"] == "Inventory"
    assert pieces[0].location["range"] == "A1:C3"
    assert pieces[0].text.startswith("Sheet: Inventory\n")
    assert "sprocket" in extract_text(corpus / "data/warehouse_stock.xlsx")


def test_xlsx_gives_the_team_readers_pieces_in_one_pass_per_sheet(tmp_path, monkeypatch):
    from openpyxl import Workbook
    from openpyxl.worksheet._read_only import ReadOnlyWorksheet
    from refinder_extractors.extractors import EXTRACTORS

    book = Workbook()
    book.active.title = "Many rows"
    for r in range(1, 101):  # 100 rows x 7 columns: the last tiles are cut off both ways
        book.active.append([f"item {r}", r, r / 4, None, datetime(2026, 1, 1 + r % 28), r % 2 == 0, "  two   spaces "])
    gaps = book.create_sheet("Gaps")
    gaps["B2"], gaps["E11"], gaps["A30"] = "first", "middle", "last"
    book.create_sheet("Empty")
    file = tmp_path / "rows.xlsx"
    book.save(file)

    expected = [_strip_label(raw, ".xlsx") for raw in EXTRACTORS[".xlsx"](file)]
    passes = []
    rows_from = ReadOnlyWorksheet._cells_by_row
    monkeypatch.setattr(ReadOnlyWorksheet, "_cells_by_row",
                        lambda self, *args, **kw: passes.append(self.title) or rows_from(self, *args, **kw))
    pieces = extract_pieces(file)
    assert [(p.text, {k: v for k, v in p.location.items() if k != "piece"}) for p in pieces] == expected
    assert passes == ["Many rows", "Gaps", "Empty"]


def test_eml_has_headers_then_body(corpus):
    pieces = extract_pieces(corpus / "mail/kayak_rental.eml")
    assert pieces[0].text.startswith("Subject: Kayak rental confirmation")
    assert "From: alex@example.com" in pieces[0].text
    assert any("Lake Travis" in p.text for p in pieces[1:])


@pytest.mark.parametrize("name", ["photo.xyz", "noext", "~$draft.docx", ".hidden.txt"])
def test_unsupported_or_temp_files_are_rejected(tmp_path, name):
    f = tmp_path / name
    f.write_text("hello", encoding="utf-8")
    with pytest.raises(UnsupportedFile):
        extract_pieces(f)


def test_load_corpus_skips_unsupported(tmp_path):
    (tmp_path / "keep.txt").write_text("kept text", encoding="utf-8")
    (tmp_path / "image.xyz").write_bytes(b"\x00\x01")
    paths, texts, _, stats = load_corpus(tmp_path, use_cache=False)
    assert paths == ["keep.txt"] and texts == ["kept text"]
    assert stats["skipped"] == {".xyz": 1}


def test_corrupt_file_is_reported_not_raised(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "ok.md").write_text("# fine", encoding="utf-8")
    paths, _, _, stats = load_corpus(tmp_path, use_cache=False)
    assert paths == ["ok.md"]
    assert list(stats["failed"]) == ["broken.pdf"]


def test_no_cache_written_when_caching_is_off(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.txt").write_text("some text", encoding="utf-8")
    load_corpus(tmp_path / "docs", use_cache=False)
    assert not custom.EXTRACT_CACHE.exists()  # conftest points EXTRACT_CACHE at an unused tmp folder


def test_reader_processes_do_not_load_torch():
    """Loading torch in every reader process added seconds before the first file was read."""
    code = ("import pickle, sys; pickle.loads(bytes.fromhex(sys.argv[1])); "
            "assert not {'torch', 'evaluation.custom'} & set(sys.modules)")
    submitted = pickle.dumps(custom.extract_one).hex()  # what load_corpus sends to its readers
    assert subprocess.run([sys.executable, "-c", code, submitted], cwd=Path(__file__).parent.parent).returncode == 0


def test_big_folders_get_one_reader_per_core(monkeypatch):
    monkeypatch.setattr(server.os, "cpu_count", lambda: 15)
    assert server._reader_count([Path("a")] * server.PARALLEL_MIN_FILES) == 15
    assert server._reader_count([Path("a")]) == 1


def test_reader_count_is_capped_on_many_core_machines(monkeypatch):
    monkeypatch.setattr(server.os, "cpu_count", lambda: 64)
    assert server._reader_count([Path("a")] * server.PARALLEL_MIN_FILES) == server.MAX_READERS == 15


def test_parallel_reading_matches_reading_in_process(corpus, monkeypatch):
    started = []

    class Pool(futures.ProcessPoolExecutor):
        def __init__(self, workers):
            started.append(workers)
            super().__init__(workers)

    monkeypatch.setattr(futures, "ProcessPoolExecutor", Pool)
    alone, parallel = (load_corpus(corpus, workers=n, use_cache=False)[:3] for n in (1, 2))
    assert parallel == alone
    assert started == [2]
