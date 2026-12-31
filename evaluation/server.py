"""ReFinder local API (FastAPI). Run: uvicorn evaluation.server:app --host 127.0.0.1 --port 8000

Indexing a folder:  extract text (parallel processes) -> BM25 keyword index (searchable now) -> background thread
embeds a capped sample of paragraph chunks per file into Chroma, with the model picked in the app
(refinder/models.py; bge-small by default). Search fuses BM25 and vector rankings (see evaluation/database.py), so
results improve while embedding runs. POST /model switches an index to another model without re-reading files.
"""

import logging
import os
import re
import signal
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse as RawFileResponse
from pydantic import BaseModel

import numpy as np

from evaluation.database import SNIPPET_CHARS, Cancelled, ChromaIndex, Filters, _stamp
from evaluation.watcher import FolderWatcher
from refinder import models

# Smaller folders don't need a pool of reader processes (see _reader_count).
PARALLEL_MIN_FILES = 200
MAX_READERS = 15  # most reader processes at once; more were never measured
# Text already read is reused, so quitting while a big folder is being read doesn't start over next time.
USE_EXTRACT_CACHE = os.environ.get("REFINDER_EXTRACT_CACHE", "1") != "0"
log = logging.getLogger("refinder")


# ---------------------------------------------------------
# Request and response models
# ---------------------------------------------------------

class IndexRequest(BaseModel):
    # Folder to index; ignored when whole_computer is set.
    folder: str = ""
    # Index the user's home folder, skipping hidden, system, app and dependency folders.
    whole_computer: bool = False
    # "replace": the index becomes this folder only. "add": index this folder's new files alongside the folders
    # already indexed, without re-reading or re-embedding those.
    mode: str = "replace"
    # Embedding model key from GET /models, for "replace" (default: the current index's model, else bge-small).
    # "add" always keeps the index's model, so one index never mixes two models' vectors.
    model: str | None = None


class IndexResponse(BaseModel):
    status: str
    files_queued: int  # new files read by this request
    total_files: int
    failed: int
    extract_s: float


class SearchResult(BaseModel):
    path: str
    # 0-1 relevance from rank fusion: 1.0 = ranked first by both keyword and meaning search.
    score: float
    snippet: str
    # The full matched passage (best chunk or paragraph), for highlighting it in the preview.
    passage: str = ""
    chunk_id: int | None
    # Where in the file it matched: {"kind": "text", "page": 3} (or slide, row, sheet, paragraph...), or
    # {"kind": "name"} when only the file or folder name matched. None if unknown (index from an older version).
    match: dict[str, Any] | None = None
    # Unix seconds; "added" is macOS Date Added (falls back to creation time).
    modified: float
    added: float
    size: int
    type: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
    # Keyword mode only: the query with misspelled words corrected, e.g. "paystbu" -> "paystub".
    suggestion: str | None = None
    # Hints read from the query and used for ranking, e.g. ["PDF", "from 2025"].
    understood: list[str] = []


class StatusResponse(BaseModel):
    indexed_files: int
    chunks: int
    # idle | extracting | updating | embedding | error
    state: str
    # While extracting or updating: files read so far, and the share of their total size (0-1), which tracks time
    # better because the biggest files are read first.
    read_files: int = 0
    files_to_read: int = 0
    read_fraction: float = 0.0
    embedded_chunks: int
    total_chunks: int
    error: str | None = None
    # The indexed folder (absolute path), if any; `folders` lists every indexed folder.
    folder: str | None = None
    folders: list[str] = []
    whole_computer: bool = False
    # Indexed files per type, e.g. {"pdf": 312, "docx": 80}, for the type filter.
    file_types: dict[str, int] = {}
    # Key of the index's embedding model (see GET /models).
    model: str | None = None


class ModelInfo(BaseModel):
    key: str
    label: str
    description: str
    gpu_recommended: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    # The index's model, or the default when nothing is indexed yet.
    active: str
    default: str


class ModelRequest(BaseModel):
    model: str


class FileResponse(BaseModel):
    path: str
    text: str


class RemoveFolderRequest(BaseModel):
    folder: str


class OpenRequest(BaseModel):
    path: str
    # Show the file in Finder / Explorer instead of opening it.
    reveal: bool = False
    # Open with this application (macOS .app path) instead of the default one.
    app: str | None = None


# ---------------------------------------------------------
# Application and server memory
# ---------------------------------------------------------

app = FastAPI(title="ReFinder API")

# The packaged Tauri webview accesses the local API directly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

store = ChromaIndex()
embedder: Any | None = None
model_lock = threading.Lock()  # one model, used by the embedding thread and by query encoding
index_lock = threading.Lock()  # one /index at a time
index_state = "idle"
index_error: str | None = None
read_files = files_to_read = 0
read_fraction = 0.0


def _track_reading(files: list[Path]):
    """Reset the reading progress for these files and return the callback that advances it."""
    global read_files, files_to_read, read_fraction
    from evaluation.custom import _size

    total = sum(_size(f) for f in files) or 1
    read_files, files_to_read, read_fraction = 0, len(files), 0.0

    def advance(n: int, n_bytes: int) -> None:
        global read_files, read_fraction
        read_files, read_fraction = n, min(1.0, n_bytes / total)

    return advance


def _check_readable(folder: Path) -> None:
    """Raise OSError if the folder can't be listed (blocked by macOS privacy settings, or an unplugged drive)."""
    with os.scandir(folder) as entries:
        next(entries, None)


def _get_embedder():
    """The index's sentence-transformer, loaded on first use and reloaded when the index's model changes."""
    global embedder
    with model_lock:
        spec = store.spec()
        if embedder is None or embedder.model_name != spec.name:
            from refinder.embedder import Embedder

            embedder = None  # free the old model before loading the next
            # fp16 only applies on a GPU; on CPU the embedder uses float32 / ONNX instead.
            embedder = Embedder(spec.name, fp16=spec.fp16)
    return embedder


def _model_key(key: str | None) -> str:
    if key is not None and key not in models.MODELS:
        raise HTTPException(status_code=422, detail=f"Unknown model {key!r}; see GET /models")
    return key or store.model_key() or models.DEFAULT_MODEL


def _embed_in_background(generation: int) -> None:
    global index_state, index_error
    try:
        store.embed(_get_embedder(), generation, model_lock)
    except Cancelled:
        return  # a newer /index owns the state now
    except Exception as e:  # keep keyword search working even if embedding fails
        if generation == store.generation:
            index_state, index_error = "error", f"Embedding failed: {type(e).__name__}: {e}"
        return
    if generation == store.generation:
        index_state = "idle"


def _start_embedding() -> None:
    global index_state, index_error
    index_state, index_error = "embedding", None
    threading.Thread(target=_embed_in_background, args=(store.generation,), daemon=True).start()


def _reader_count(files: list[Path]) -> int:
    """One reader process per CPU core, up to MAX_READERS, for a big folder. For a small one, 0 (read in this process),
    or 1 if it has PDFs: their reader is native code, and a crash in it must not end the app."""
    if len(files) >= PARALLEL_MIN_FILES:
        return min(MAX_READERS, os.cpu_count() or 1)
    return int(any(p.suffix.lower() == ".pdf" for p in files))


def _extract(paths_by_root: dict[int, list[Path]]) -> list[tuple[int, str, list[str], list[dict]]]:
    """(root index, absolute path, piece texts, piece locations) for each file that extracts; failures are left
    out."""
    from evaluation.custom import load_corpus

    out = []
    roots = store.roots()
    for r, files in paths_by_root.items():
        root = Path(roots[r])
        workers = _reader_count(files)
        rel, _, pieces, _ = load_corpus(root, workers=workers, files=files, use_cache=USE_EXTRACT_CACHE,
                                        on_progress=_track_reading(files))
        out += [(r, str(root / p), [x.text for x in ps], [x.location for x in ps]) for p, ps in zip(rel, pieces)]
    return out


def _access_denied(path: str) -> bool:
    """Is the file (or its folder) blocked, rather than gone?"""
    try:
        os.stat(path)
        _check_readable(Path(path).parent)
    except PermissionError:
        return True
    except OSError:
        pass
    return False


def reconcile(files: set[str], folders: set[str]) -> bool:
    """Bring the index in line with the disk for these changed files and folders (a folder means everything under
    it): new files are read and embedded, changed files re-read, deleted or moved-away files dropped. Returns False
    if another indexing job is running, so the caller retries."""
    global index_state, index_error
    from evaluation.custom import list_files, wanted_file

    if not store.ready():
        return True
    if not index_lock.acquire(blocking=False):
        return False
    try:
        roots, whole = store.roots(), store.whole_roots()
        # A folder we can't list right now (no permission, unplugged drive) is not an empty folder: leave its files
        # indexed instead of dropping them all.
        unreadable = set()
        for i, r in enumerate(roots):
            try:
                _check_readable(Path(r))
            except OSError as e:
                unreadable.add(i)
                log.warning("Can't read %s, keeping its index as is: %s", r, e)
        inside = lambda child, parent: child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)

        def root_index(path: str) -> int | None:  # the innermost indexed folder holding this path
            matches = [i for i, r in enumerate(roots) if inside(path, r)]
            return max(matches, key=lambda i: len(roots[i])) if matches else None

        current: dict[str, int] = {}  # files that should be indexed, within the changed scope
        scope: set[int] = set()  # indexed files within the changed scope
        for folder in folders:
            # A changed folder may sit inside an indexed folder or (e.g. deleted parent) contain whole ones.
            targets = [folder] if root_index(folder) is not None else [r for r in roots if inside(r, folder)]
            for target in targets:
                r = root_index(target)
                if Path(target).is_dir():
                    for f in list_files(Path(target), whole_computer=whole[r]):
                        if wanted_file(f, Path(roots[r]), whole[r]):
                            current[str(f)] = r
                scope |= set(store.live_ids(under=target))
                if (i := store.path_id(target)) is not None:
                    scope.add(i)
        for f in files:
            r = root_index(f)
            if r is None:
                continue
            if (i := store.path_id(f)) is not None:
                scope.add(i)
            if wanted_file(Path(f), Path(roots[r]), whole[r]):
                current[f] = r
        paths = store.manifest["paths"]
        scope = {i for i in scope if store.manifest["root_of"][i] not in unreadable}
        current = {p: r for p, r in current.items() if r not in unreadable}
        removed = [i for i in scope if paths[i] not in current and not _access_denied(paths[i])]
        changed = []
        for i in scope:
            if paths[i] in current:
                old, now = store.stamp(i), _stamp(paths[i])
                if abs(old[0] - now[0]) > 1e-3 or old[1] != now[1]:
                    changed.append(i)
        new = [p for p in current if store.path_id(p) is None]
        if not (removed or changed or new):
            return True
        prev_state = index_state
        index_state = "updating"
        by_root: dict[int, list[Path]] = {}
        for p in new + [paths[i] for i in changed]:
            by_root.setdefault(current[p], []).append(Path(p))
        try:
            added = _extract(by_root)
            store.apply_changes(added, removed + changed)
        except Exception as e:
            index_state, index_error = prev_state, None
            log.warning("Index update failed: %s: %s", type(e).__name__, e)
            return True
        log.info("Index updated: %d new, %d changed, %d removed", len(new), len(changed), len(removed))
        _start_embedding()
        return True
    finally:
        index_lock.release()


watcher = FolderWatcher(reconcile)


def _sync_watching() -> None:
    """Watch exactly the indexed folders."""
    try:
        watcher.watch(store.roots())
    except Exception as e:  # e.g. too many folders for the OS watcher; the startup scan still catches up
        log.warning("Could not watch folders: %s", e)


def _restore_from_disk() -> None:
    """Reload the last index, finish embedding it if the server stopped part way, then catch up on files that
    changed while ReFinder was closed and start watching for new changes."""
    if not store.load():
        return
    if not store.embedding_complete():
        _start_embedding()

    def catch_up() -> None:
        for _ in range(60):  # wait out a running /index
            if reconcile(set(), set(store.roots())):
                break
            time.sleep(5)
        _sync_watching()

    threading.Thread(target=catch_up, daemon=True, name="refinder-catch-up").start()


def _exit_with_parent() -> None:
    """When started by the desktop app (REFINDER_PARENT_PID), quit if the app goes away, even after a crash."""
    pid = int(os.environ.get("REFINDER_PARENT_PID", "0") or 0)
    if not pid:
        return

    def loop() -> None:
        while True:
            time.sleep(2)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                # Take the file-reading worker processes along; they'd otherwise keep running on their own.
                if os.name == "posix" and os.getpgrp() == os.getpid():
                    os.killpg(os.getpgrp(), signal.SIGKILL)
                os._exit(0)
            except PermissionError:
                pass

    threading.Thread(target=loop, daemon=True, name="refinder-parent-watch").start()


_exit_with_parent()
_restore_from_disk()


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------

@app.post("/index", response_model=IndexResponse)
def index_folder(request: IndexRequest) -> IndexResponse:
    """Index a folder, replacing the current index or adding to it. Returns once keyword search is ready; embedding
    continues in the background (poll /status)."""
    global index_state, index_error

    model_key = _model_key(request.model)

    folder = Path.home() if request.whole_computer else Path(request.folder).expanduser().resolve()
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Folder not found")
    try:
        _check_readable(folder)
    except OSError:
        raise HTTPException(status_code=403, detail=(
            f"ReFinder isn't allowed to read “{folder.name}”. Allow it in System Settings → Privacy & Security → "
            "Files and Folders, then try again."))
    if not index_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Already indexing a folder")
    adding = request.mode == "add" and store.ready()
    prev_state = index_state
    try:
        # Set the state before the imports below, which take seconds the first time: the app is already polling.
        index_state, index_error = "extracting", None
        _track_reading([])
        from evaluation.custom import list_files, load_corpus
        from refinder.extract import SUPPORTED_SUFFIXES

        files = [f for f in list_files(folder, whole_computer=request.whole_computer)
                 if f.suffix.lower() in SUPPORTED_SUFFIXES and not f.name.startswith((".", "~$"))]
        if adding:  # never re-read files that are already indexed (e.g. a parent of an indexed folder)
            known = set(store.keyword["path_id"])
            files = [f for f in files if str(f) not in known]
            if not files:
                index_state = prev_state
                return IndexResponse(status="unchanged", files_queued=0, total_files=len(known), failed=0,
                                     extract_s=0.0)
        workers = _reader_count(files)
        new_paths, _, new_pieces, stats = load_corpus(folder, workers=workers, files=files,
                                                      use_cache=USE_EXTRACT_CACHE,
                                                      on_progress=_track_reading(files))
        if not new_paths:
            index_state = prev_state if adding else "idle"
            raise HTTPException(status_code=400, detail="Folder contains no supported files")
        abs_paths = [str(folder / p) for p in new_paths]
        piece_texts = [[p.text for p in ps] for ps in new_pieces]
        locations = [[p.location for p in ps] for ps in new_pieces]
        if adding:
            store.add(folder, abs_paths, piece_texts, whole=request.whole_computer, locations=locations)
        else:
            store.replace(folder, abs_paths, piece_texts, model_key, whole=request.whole_computer,
                          locations=locations)
        _start_embedding()
        _sync_watching()
    except HTTPException:
        raise
    except Exception as e:
        index_state, index_error = "error", f"{type(e).__name__}: {e}"
        raise HTTPException(status_code=500, detail=index_error)
    finally:
        index_lock.release()

    return IndexResponse(status="searchable", files_queued=len(new_paths), total_files=store.live_count(),
                         failed=len(stats["failed"]),
                         extract_s=round(stats["extract_s"], 2))


@app.post("/folders/remove")
def remove_folder(request: RemoveFolderRequest) -> dict[str, Any]:
    """Stop searching one indexed folder. Its files and vectors are dropped; other folders are untouched."""
    global index_state, index_error
    if not index_lock.acquire(timeout=30):
        raise HTTPException(status_code=409, detail="Busy indexing; try again shortly")
    try:
        try:
            generation = store.remove_root(request.folder)
        except KeyError:
            raise HTTPException(status_code=404, detail="That folder isn't indexed")
        if generation is None:
            index_state, index_error = "idle", None
        elif not store.embedding_complete():
            _start_embedding()
    finally:
        index_lock.release()
    _sync_watching()
    return {"folders": store.roots(), "indexed_files": store.live_count()}


def filter_params(
    types: str | None = Query(default=None, description="Comma-separated extensions, e.g. pdf,docx"),
    modified_after: float | None = Query(default=None, description="Unix seconds"),
    modified_before: float | None = None,
    added_after: float | None = None,
    added_before: float | None = None,
    min_size: int | None = Query(default=None, ge=0, description="Bytes"),
    max_size: int | None = Query(default=None, ge=0),
    folder: str | None = Query(default=None, description="Substring of the file's folder path"),
) -> Filters:
    return Filters(
        types={t.strip().lower().lstrip(".") for t in types.split(",") if t.strip()} if types else None,
        modified_after=modified_after, modified_before=modified_before,
        added_after=added_after, added_before=added_before,
        min_size=min_size, max_size=max_size, folder=folder or None,
    )


def _encode(text: str):
    if not store.count():  # skip loading the model while only keyword search is available
        return None
    enc = _get_embedder()
    with model_lock:
        return enc.encode_query(text)


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = "",
    k: int = Query(default=5, ge=1, le=100),
    mode: str = Query(default="smart", pattern="^(smart|keyword)$"),
    filters: Filters = Depends(filter_params),
) -> SearchResponse:
    """mode=smart: filename + phrase + keyword + meaning, plus file-type/date hints read from the query ("tax pdf
    from last year"). mode=keyword: plain BM25 keyword match only. Filters narrow either mode; with filters and no
    query, lists matching files newest first."""
    from evaluation.query_meta import RECENT, parse

    if not store.ready():
        raise HTTPException(status_code=409, detail="Index a folder before searching")
    if not q.strip():
        if not filters.active():
            raise HTTPException(status_code=422, detail="Enter a search or set a filter")
        return SearchResponse(results=[SearchResult(**hit) for hit in store.browse(filters, k=k)])
    if mode == "keyword":
        return SearchResponse(results=[SearchResult(**hit) for hit in store.keyword_search(q, k=k, filters=filters)],
                              suggestion=store.suggest(q))
    meta = parse(q)
    if meta.active() and not meta.content:  # only hints, e.g. "pdfs from last week"
        hits = store.browse_meta(meta, filters, k=k)
    else:
        # Search the full wording: "during May" or "pitch deck" often describe the content too. The hints only add
        # a small boost for files of that type or date.
        # "recent"/"latest" only ask for newer files, so they are left out of the text itself.
        text = " ".join(RECENT.sub(" ", q).split()) if meta.recent else q
        query = text or q
        query_vec = _encode(query)
        hits = store.search(query, query_vec, k=k, filters=filters, meta=meta)
        if query_vec is not None:
            _best_sentence_snippets(hits, query_vec, _get_embedder())
    return SearchResponse(results=[SearchResult(**hit) for hit in hits], understood=meta.labels)


@app.get("/similar", response_model=SearchResponse)
def similar(path: str, k: int = Query(default=20, ge=1, le=100),
            filters: Filters = Depends(filter_params)) -> SearchResponse:
    """"More like this": files most similar to an indexed file."""
    _indexed_file(path)
    return SearchResponse(results=[SearchResult(**hit) for hit in store.similar(path, k=k, filters=filters)])


# A sentence ends at . ! ? plus a space, except after a title or initial ("Dr. Patel", "J. Smith").
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\b[A-Z][a-z]\.)(?<!\b[A-Z]\.)\s+")
SNIPPET_SENTENCES = 16  # sentences scored per result


def _best_sentence_snippets(hits: list[dict[str, Any]], query_vec: np.ndarray, enc: Any) -> None:
    """Start each meaning match's snippet at the sentence of its chunk closest to the query, so the line that
    answers the search shows instead of the chunk's opening. Literal matches keep their keyword snippet."""
    starts = {i: [0] + [m.end() for m in SENTENCE_END.finditer(h["passage"])][:SNIPPET_SENTENCES - 1]
              for i, h in enumerate(hits) if h["chunk_id"] is not None}
    starts = {i: s for i, s in starts.items() if len(s) > 1}
    flat = [hits[i]["passage"][a:b] for i, s in starts.items() for a, b in zip(s, s[1:] + [None])]
    if not flat:
        return
    with model_lock:
        sims = enc.encode(flat) @ query_vec
    pos = 0
    for i, s in starts.items():
        best = int(np.argmax(sims[pos:pos + len(s)]))
        pos += len(s)
        if best:
            hits[i]["snippet"] = ("…" + hits[i]["passage"][s[best]:])[:SNIPPET_CHARS]


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
    roots = store.roots()
    return StatusResponse(
        indexed_files=store.live_count(),
        chunks=store.count(),
        state=index_state,
        read_files=read_files,
        files_to_read=files_to_read,
        read_fraction=read_fraction,
        embedded_chunks=store.embedded_chunks,
        total_chunks=store.total_chunks,
        error=index_error,
        folder=roots[0] if len(roots) == 1 else None,
        folders=roots,
        whole_computer=str(Path.home()) in roots,
        file_types=store.file_types(),
        model=store.model_key(),
    )


@app.get("/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    """The embedding models the app offers (refinder/models.py), and the one the index uses."""
    return ModelsResponse(
        models=[ModelInfo(**{f: getattr(m, f) for f in ModelInfo.model_fields}) for m in models.MODELS.values()],
        active=store.model_key() or models.DEFAULT_MODEL, default=models.DEFAULT_MODEL)


@app.post("/model", response_model=StatusResponse)
def set_model(request: ModelRequest) -> StatusResponse:
    """Switch the index to another embedding model. Files aren't re-read and keyword search keeps working; their
    vectors are redone in the background with the new model (poll /status). No-op if it's already the model."""
    key = _model_key(request.model)
    if not store.ready():
        raise HTTPException(status_code=409, detail="Index a folder first, or pass the model to /index")
    if key == store.model_key():
        return status()
    if not index_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Already indexing a folder")
    try:
        store.set_model(key)
        _start_embedding()
    finally:
        index_lock.release()
    return status()


@app.get("/file", response_model=FileResponse)
def get_file(path: str) -> FileResponse:
    text = store.file_text(path) if store.ready() else None
    if text is None:
        raise HTTPException(status_code=404, detail="Indexed file not found")
    return FileResponse(path=path, text=text)


def _indexed_file(path: str) -> tuple[Path, str]:
    """The path and extracted text of an indexed file; 404 for anything else, so these endpoints can't read or
    open arbitrary files."""
    text = store.file_text(path) if store.ready() else None
    if text is None:
        raise HTTPException(status_code=404, detail="Indexed file not found")
    p = Path(path)
    if not p.is_file():
        raise HTTPException(status_code=410, detail="File was moved or deleted since it was indexed")
    return p, text


@app.get("/preview")
def preview_file(path: str) -> dict[str, Any]:
    """What the preview panel shows: {"kind": "pdf" | "docx" | "table" | "slides" | "text", ...}."""
    from evaluation.preview import preview

    p, text = _indexed_file(path)
    return preview(p, text)


@app.get("/raw")
def raw_file(path: str) -> RawFileResponse:
    """The file's bytes, for rendering PDFs and Word documents in the app."""
    p, _ = _indexed_file(path)
    return RawFileResponse(p, filename=p.name, content_disposition_type="inline")


@app.get("/thumbnail")
def file_thumbnail(path: str) -> RawFileResponse:
    """A PNG of the first page or slide (macOS Quick Look)."""
    from evaluation.preview import thumbnail

    p, _ = _indexed_file(path)
    png = thumbnail(p)
    if png is None:
        raise HTTPException(status_code=404, detail="No thumbnail available")
    return RawFileResponse(png, media_type="image/png")


@app.get("/quicklook/{key}/{name}")
def quicklook_file(key: str, name: str) -> RawFileResponse:
    """Files of a Quick Look HTML render made by /preview (the page and its images)."""
    from evaluation.preview import QUICKLOOK_FILE, quicklook_dir

    if not re.fullmatch(r"[0-9a-f]{40}", key) or not QUICKLOOK_FILE.match(name):
        raise HTTPException(status_code=404, detail="Not found")
    f = quicklook_dir(key) / name
    if not f.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return RawFileResponse(f)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".avif"}


@app.get("/asset")
def asset_file(path: str) -> RawFileResponse:
    """An image inside an indexed folder, for pictures that Markdown files link to (e.g. ![](img/chart.png))."""
    p = Path(path).resolve()
    roots = [Path(r).resolve() for r in store.roots()]
    if p.suffix.lower() not in IMAGE_SUFFIXES or not any(p.is_relative_to(r) for r in roots) or not p.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return RawFileResponse(p)


@app.post("/open")
def open_file(request: OpenRequest) -> dict[str, str]:
    """Open an indexed file in its default app, or reveal it in Finder."""
    from evaluation.preview import is_app, open_file as open_path

    p, _ = _indexed_file(request.path)
    app = Path(request.app) if request.app else None
    if app is not None and not is_app(app):
        raise HTTPException(status_code=400, detail="Not an application")
    open_path(p, reveal=request.reveal, app=app)
    return {"status": "opened"}


@app.get("/open-with")
def open_with(path: str) -> dict[str, Any]:
    """Apps that can open this file, as in Finder's Open With menu (macOS)."""
    from evaluation.preview import open_with_apps

    p, _ = _indexed_file(path)
    return open_with_apps(p)


@app.get("/app-icon")
def application_icon(app: str) -> RawFileResponse:
    from evaluation.preview import app_icon

    png = app_icon(Path(app))
    if png is None:
        raise HTTPException(status_code=404, detail="No icon")
    return RawFileResponse(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ReFinder API is running"}
