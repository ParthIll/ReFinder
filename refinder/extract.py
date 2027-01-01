"""Bridge to the team's format extractors in refinder-extractors/ (copied from main, kept unmodified).

That folder isn't importable as-is (hyphenated name, and its relative imports expect a package), so it is
loaded here under the name `refinder_extractors`.

The extractors return pieces (paragraphs, slides, sheet tiles, CSV rows) with location labels written into the
text ("Page 3 Paragraph 2\\n...", "Slide 4\\n...", "Row 12: ..."). The labels carry no meaning for the embedding
model, so we parse them off into a `location` dict that stays attached to the piece, and to every chunk built
from it, for showing where a match came from.
"""

import ctypes
import email
import email.policy
import importlib.util
import itertools
import logging
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pypdfium2
import pypdfium2.raw as pdfium_c

_PKG_NAME = "refinder_extractors"
_PKG_DIR = Path(__file__).resolve().parent.parent / "refinder-extractors"


def _load_package() -> None:
    if _PKG_NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        _PKG_NAME, _PKG_DIR / "__init__.py", submodule_search_locations=[str(_PKG_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PKG_NAME] = module
    spec.loader.exec_module(module)


_load_package()
# pypdf logs every recoverable quirk in a PDF ("Ignoring wrong pointing object ..."); keep only real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)
from refinder_extractors.extractors import EXTRACTORS, extract  # noqa: E402
from refinder_extractors.extractors.excel import TILE_SIZE  # noqa: E402
from refinder_extractors.extractors.pdf import _page_paragraphs  # noqa: E402
from refinder_extractors.normalize import normalize_text  # noqa: E402


def _extract_eml(path: Path) -> list[str]:
    """Saved email: one piece with the headers people search by, then the body's paragraphs (quoted replies
    included, since they're part of what the file says). Attachments are listed by name, not opened."""
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    headers = "\n".join(f"{h}: {msg[h]}" for h in ("Subject", "From", "To", "Cc", "Date") if msg[h])
    body = msg.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    if body and body.get_content_type() == "text/html":
        text = re.sub(r"<[^>]+>", " ", text)
    attachments = [a.get_filename() for a in msg.iter_attachments() if a.get_filename()]
    pieces = [headers] + [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if attachments:
        pieces.append("Attachments: " + ", ".join(attachments))
    return pieces


def _extract_xlsx(path: Path) -> list[str]:
    """The same pieces as the team's extract_xlsx, reading each sheet once. Theirs calls iter_rows for every 3 rows,
    and openpyxl starts again from the first row each time (13 s for a 0.9 MB file)."""
    from openpyxl import load_workbook
    from openpyxl.utils.cell import get_column_letter

    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    pieces = []
    try:
        for sheet in workbook.worksheets:
            all_rows = sheet.iter_rows(values_only=True)
            for top in range(1, sheet.max_row + 1, TILE_SIZE):
                rows = [[normalize_text(v) for v in row] for row in itertools.islice(all_rows, TILE_SIZE)]
                bottom = top + len(rows) - 1
                for left in range(1, sheet.max_column + 1, TILE_SIZE):
                    right = min(left + TILE_SIZE - 1, sheet.max_column)
                    cells = [f"{get_column_letter(col)}{top + i}: {row[col - 1]}"
                             for col in range(left, right + 1) for i, row in enumerate(rows) if row[col - 1]]
                    if cells:
                        bounds = f"{get_column_letter(left)}{top}:{get_column_letter(right)}{bottom}"
                        pieces.append(f"Sheet: {sheet.title}; Range: {bounds}\n" + "\n".join(cells))
    finally:
        workbook.close()
    return pieces


_pdfium_lock = threading.Lock()  # PDFium isn't thread-safe
PDF_PAGES_PER_OPEN = 50  # PDFium frees a document's memory only when it is closed, so long PDFs are opened again


def _pdfium_page_text(page: pypdfium2.PdfPage) -> str:
    """The page's text lines. PDFium leaves out lines that hold only spaces, which is how Word and many other
    programs write the empty line between two paragraphs, so put an empty line back where one was drawn."""
    textpage = page.get_textpage()
    text = textpage.get_text_range()
    left, bottom, right, top = (ctypes.c_float() for _ in range(4))
    matrix, x, y = pdfium_c.FS_MATRIX(), ctypes.c_double(), ctypes.c_double()
    empty, visible = set(), set()  # heights on the page (whole points) of text that shows nothing / something
    for i in range(pdfium_c.FPDFPage_CountObjects(page)):
        obj = pdfium_c.FPDFPage_GetObject(page, i)
        if (pdfium_c.FPDFPageObj_GetType(obj) == pdfium_c.FPDF_PAGEOBJ_TEXT
                and pdfium_c.FPDFPageObj_GetBounds(obj, left, bottom, right, top)
                and pdfium_c.FPDFPageObj_GetMatrix(obj, matrix)):
            # Text made only of spaces has zero height.
            (empty if top.value == bottom.value else visible).add(round(matrix.f))
    blank = empty - visible
    if not blank:
        return text
    lines, above = [], None
    for line in re.finditer(r"[^\r\n]+", text):
        first = line.start() + len(line[0]) - len(line[0].lstrip())
        char = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, first)
        if pdfium_c.FPDFText_GetCharOrigin(textpage, char, x, y):
            # Strictly between the two lines, with 1 point of slack for the rounding.
            if above is not None and any(y.value + 1 < b < above - 1 for b in blank):
                lines.append("")
            above = y.value
        lines.append(line[0])
    return "\n".join(lines)


def _extract_pdf(path: Path) -> list[str]:
    """Same labelled paragraphs as the team's PDF reader, from PDFium (C++) instead of pypdf (pure Python, many times
    slower). Pages without text (scans) give nothing. A file PDFium can't read goes to the team's reader."""
    pages, count = [], 1  # 1 only forces the first open; the real count is read there
    try:
        with _pdfium_lock:
            while len(pages) < count:
                with pypdfium2.PdfDocument(path) as pdf:
                    count = len(pdf)
                    stop = min(count, len(pages) + PDF_PAGES_PER_OPEN)
                    pages += [_pdfium_page_text(pdf[i]) for i in range(len(pages), stop)]
    except (pypdfium2.PdfiumError, ValueError, OverflowError):  # the last two: a text position that isn't a number
        return extract(path)
    # PDFium marks a hyphen at a line end with U+FFFE and drops the line break; keep both.
    return [f"Page {n} Paragraph {k}\n{paragraph}" for n, text in enumerate(pages, 1)
            for k, paragraph in enumerate(_page_paragraphs(text.replace("\ufffe", "-\n")), 1)]


# Formats the team extractors don't cover yet, or read too slowly, handled here.
LOCAL_EXTRACTORS = {".eml": _extract_eml, ".pdf": _extract_pdf, ".xlsx": _extract_xlsx}

SUPPORTED_SUFFIXES = frozenset(EXTRACTORS) | frozenset(LOCAL_EXTRACTORS)


class UnsupportedFile(Exception):
    pass


@dataclass
class Piece:
    text: str
    location: dict  # always has "piece" (1-based order in the file); plus page/paragraph/slide/row/table/sheet/range
    kind: str = "text"
    asset: str | None = None


def _ints(**groups: str | None) -> dict:
    return {k: int(v) for k, v in groups.items() if v is not None}


# Label formats per file type, as written by refinder-extractors. Only applied to the matching suffixes so a
# .txt paragraph that happens to start with "Row 5:" isn't misread.
LABELS: dict[str, tuple[re.Pattern, Callable[[re.Match], dict]]] = {
    ".pdf": (re.compile(r"^Page (\d+)(?: Paragraph (\d+))?\n"), lambda m: _ints(page=m[1], paragraph=m[2])),
    ".pptx": (re.compile(r"^Slide (\d+)\n"), lambda m: _ints(slide=m[1])),
    ".csv": (re.compile(r"^Row (\d+): "), lambda m: _ints(row=m[1])),
    ".tsv": (re.compile(r"^Row (\d+): "), lambda m: _ints(row=m[1])),
    ".docx": (re.compile(r"^Table (\d+):\n"), lambda m: _ints(table=m[1])),
    # Keep the sheet name in the text (it's often meaningful, e.g. "Budget 2026"); drop only the cell range.
    ".xlsx": (re.compile(r"^(Sheet: .*?); Range: ([A-Z]+\d+:[A-Z]+\d+)\n"), lambda m: {"sheet": m[1][7:], "range": m[2]}),
}


def _strip_label(raw: str, suffix: str) -> tuple[str, dict]:
    pattern, parse = LABELS.get(suffix, (None, None))
    m = pattern.match(raw) if pattern else None
    if not m:
        return raw, {}
    rest = raw[m.end():]
    return (f"{m[1]}\n{rest}" if suffix == ".xlsx" else rest), parse(m)


def extract_pieces(path: Path) -> list[Piece]:
    """The file's pieces in order, with location labels moved from the text into `location`."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES or path.name.startswith(("~$", ".")):
        raise UnsupportedFile(f"skipped type {suffix or path.name}")
    pieces = []
    raw_pieces = LOCAL_EXTRACTORS[suffix](path) if suffix in LOCAL_EXTRACTORS else extract(path)
    for i, raw in enumerate(raw_pieces, 1):
        text, location = _strip_label(raw, suffix)
        if text.strip():
            pieces.append(Piece(text, {"piece": i, **location}))
    return pieces


def pieces_from_text(text: str) -> list[Piece]:
    """Split already-extracted text into paragraph pieces (blank-line separated, else one per line)."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.splitlines() if p.strip()]
    return [Piece(p, {"piece": i}) for i, p in enumerate(parts, 1)]


def extract_text(path: Path) -> str:
    """Returns the file's text without location labels (possibly empty, e.g. a scanned PDF)."""
    return "\n\n".join(p.text for p in extract_pieces(path))


def describe_location(chunk_number: int, n_chunks: int, first: dict, last: dict) -> str:
    """Where a chunk sits in its file, e.g. "chunk 3/12, page 2", "chunk 5/9, rows 27-30" or "chunk 2/4"."""
    def rng(key: str) -> str:
        a, b = first[key], last.get(key, first[key])
        return f"{a}" if a == b else f"{a}-{b}"

    where = f"chunk {chunk_number}/{n_chunks}"
    for key, singular, plural in (("page", "page", "pages"), ("slide", "slide", "slides"), ("row", "row", "rows")):
        if key in first:
            return f"{where}, {singular if first[key] == last.get(key, first[key]) else plural} {rng(key)}"
    if "sheet" in first:
        return f"{where}, sheet {first['sheet']}"
    return where
