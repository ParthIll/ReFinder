"""The test tools themselves: saved results notice code changes, and a copy of the right file counts as right."""

from types import SimpleNamespace

from evaluation import score
from evaluation.common import code_fingerprint


def test_fingerprint_changes_with_the_code(tmp_path):
    (tmp_path / "a.py").write_text("x = 1")
    before = code_fingerprint("*.py", root=tmp_path)
    assert code_fingerprint("*.py", root=tmp_path) == before
    (tmp_path / "a.py").write_text("x = 2")
    assert code_fingerprint("*.py", root=tmp_path) != before


def test_rank_counts_copies_and_missing_files(tmp_path):
    hits = [SimpleNamespace(path=str(tmp_path / p)) for p in ("other.txt", "copy.txt", "right.txt")]
    searcher = object.__new__(score.Searcher)
    searcher.ds = {"root": tmp_path}
    searcher.copies = {p: ["right.txt", "copy.txt"] for p in ("right.txt", "copy.txt")}
    searcher.server = SimpleNamespace(search=lambda **kwargs: SimpleNamespace(results=hits))
    assert searcher.rank("q", ["right.txt"])[0] == 2
    assert searcher.rank("q", ["absent.txt"])[0] == score.DEPTH + 1
