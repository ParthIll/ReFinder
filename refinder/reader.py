"""Reads one file in a reader process. Every reader process imports this module, so it must stay light: no torch, no
evaluation.* (evaluation/custom.py loads torch, which costs each reader seconds before its first file)."""

import hashlib
import os
import pickle
from pathlib import Path

from refinder.extract import Piece, UnsupportedFile, extract_pieces


def extract_cached(p: Path, cache_dir: Path | None) -> list[Piece]:
    """extract_pieces with a per-file disk cache keyed by path, size and mtime (some PDFs take minutes to parse).
    cache_dir=None neither reads nor writes it (the packaged app's code folder is read-only)."""
    if cache_dir is None:
        return extract_pieces(p)
    st = p.stat()
    key = hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:24]
    cache = cache_dir / f"{key}.pkl"
    if cache.exists():
        try:
            return pickle.loads(cache.read_bytes())
        except Exception:  # damaged entry: read the file again
            pass
    file_pieces = extract_pieces(p)
    try:  # the cache only saves time, so a full or read-only disk must not make the file fail
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")  # write then rename: quitting midway leaves no half entry
        tmp.write_bytes(pickle.dumps(file_pieces))
        os.replace(tmp, cache)
    except OSError:
        pass
    return file_pieces


def extract_one(p: Path, cache_dir: Path | None) -> tuple[str, object]:
    """extract_cached as (status, result), so it can run in a worker process."""
    try:
        return "ok", extract_cached(p, cache_dir)
    except UnsupportedFile:
        return "unsupported", None
    except Exception as e:  # corrupt PDF, password-protected docx, ...
        return "failed", f"{type(e).__name__}: {e}"
