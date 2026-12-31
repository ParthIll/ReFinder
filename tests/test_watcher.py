"""FolderWatcher (evaluation/watcher.py): batches changed paths and retries a batch the callback can't take yet."""

import threading
import time

import pytest

from evaluation import watcher as watcher_module
from evaluation.watcher import FolderWatcher


class Recorder:
    def __init__(self, refuse_first: int = 0):
        self.batches: list[tuple[set[str], set[str]]] = []
        self.refuse = refuse_first
        self.event = threading.Event()

    def __call__(self, files: set[str], folders: set[str]) -> bool:
        if self.refuse:
            self.refuse -= 1
            return False
        self.batches.append((files, folders))
        self.event.set()
        return True


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(watcher_module, "QUIET_SECONDS", 0.0)


def test_notes_arrive_as_one_batch(quick):
    rec = Recorder()
    w = FolderWatcher(rec)
    w.note("/a/one.txt", folder=False)
    w.note("/a/two.pdf", folder=False)
    w.note("/a/sub", folder=True)
    assert rec.event.wait(5)
    assert rec.batches == [({"/a/one.txt", "/a/two.pdf"}, {"/a/sub"})]


def test_refused_batch_is_retried(quick):
    rec = Recorder(refuse_first=1)
    w = FolderWatcher(rec)
    w.note("/a/one.txt", folder=False)
    assert rec.event.wait(5)
    assert rec.batches == [({"/a/one.txt"}, set())]


@pytest.mark.slow
def test_real_file_changes_are_reported(quick, tmp_path):
    rec = Recorder()
    w = FolderWatcher(rec)
    w.watch([str(tmp_path)])
    time.sleep(0.5)  # let the OS watcher start
    (tmp_path / "new.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "ignored.xyz").write_text("not a supported type", encoding="utf-8")
    # macOS may first report tmp_path itself being created, so wait for the file, not for the first batch.
    seen = lambda: set().union(*(f for f, _ in rec.batches))
    deadline = time.monotonic() + 10
    while not any(p.endswith("new.txt") for p in seen()) and time.monotonic() < deadline:
        time.sleep(0.1)
    w.watch([])
    files = seen()
    assert any(p.endswith("new.txt") for p in files)
    assert not any(p.endswith(".xyz") for p in files)
