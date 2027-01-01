"""Hybrid search index for the ReFinder API: BM25 keyword search over whole files plus dense vectors in ChromaDB.

Indexing happens in two stages so a folder is searchable almost immediately:
  1. `build_keyword` builds a BM25 index over every file's full text (seconds, even for thousands of files).
  2. `embed` embeds a capped sample of each file's paragraph chunks and adds them to Chroma in batches, usually
     from a background thread. Search uses whatever vectors exist so far.
Ranking puts literal matches first: a file scores
    W_NAME   * (share of the query's words in its filename) ** NAME_POW   (fuzzy: typos, plurals, compounds;
               folder names count half; power 1 for queries of <= SHORT_QUERY_WORDS words)
  + W_PHRASE * 1 if the query (or every "quoted part") appears word for word in the file
  + W_KW     / (RRF_K + BM25 rank)       BM25 over full text, with typo'd query words mapped to close index words
  + W_DENSE  / (RRF_K + embedding rank)  file rank = its best chunk
  + W_SURE   * 1 if the reranker's first file beats its second by SURE_MARGIN or more
so a filename that covers the query, or an exact phrase, outranks anything found only by meaning.
Weights were picked on the team corpus, OrgSmith, FinanceBench and the sample corpus, with natural-language
questions plus generated filename / filename-with-typo / exact-phrase queries.

This is the setup that indexed fastest at equal or better accuracy in the benchmark (evaluation/custom.py with
--max-chunks 20 --hybrid): ~15x less embedding than embedding every chunk.

The embedding model is chosen per index (refinder/models.py). Each model brings its own chunk budget, and models
with `file_vector` / `reranker` set (Harrier) replace the plain best-chunk ranking above with their own meaning
ranking: best chunk + whole-file vector - giant-file penalty, then a cross-encoder over the top chunks, fused by rank.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import re
import string
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import bm25s
import chromadb
import numpy as np
import Stemmer
from bm25s.stopwords import STOPWORDS_EN
from chromadb.config import Settings
from rapidfuzz import fuzz, process

from refinder import models

if TYPE_CHECKING:
    from evaluation.query_meta import QueryMeta
    from refinder.embedder import Embedder


# ---------------------------------------------------------------- file metadata (for filters)

class _AttrList(ctypes.Structure):
    _fields_ = [("bitmapcount", ctypes.c_ushort), ("reserved", ctypes.c_uint16), ("commonattr", ctypes.c_uint32),
                ("volattr", ctypes.c_uint32), ("dirattr", ctypes.c_uint32), ("fileattr", ctypes.c_uint32),
                ("forkattr", ctypes.c_uint32)]


class _AddedTime(ctypes.Structure):
    _pack_ = 4  # getattrlist packs attributes on 4-byte boundaries
    _fields_ = [("length", ctypes.c_uint32), ("sec", ctypes.c_int64), ("nsec", ctypes.c_int64)]


_LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True) if sys.platform == "darwin" else None
_ATTR_CMN_ADDEDTIME = 0x10000000


def _date_added(path: str) -> float | None:
    """macOS "Date Added" (when the file arrived in its folder, e.g. downloaded), as Finder shows it."""
    if _LIBC is None:
        return None
    attrs, buf = _AttrList(5, 0, _ATTR_CMN_ADDEDTIME, 0, 0, 0, 0), _AddedTime()
    if _LIBC.getattrlist(os.fsencode(path), ctypes.byref(attrs), ctypes.byref(buf), ctypes.sizeof(buf), 0) != 0:
        return None
    return float(buf.sec) if buf.length >= ctypes.sizeof(buf) else None


def file_meta(path: str) -> tuple[float, float, int]:
    """(modified, added, size in bytes). Added falls back to creation time, then modified; missing files are 0."""
    try:
        st = os.stat(path)
    except OSError:
        return 0.0, 0.0, 0
    added = _date_added(path) or getattr(st, "st_birthtime", None) or st.st_mtime
    return st.st_mtime, float(added), st.st_size


_TYPE_ALIASES = {"markdown": "md", "htm": "html", "jpeg": "jpg"}


def _stamp(path: str) -> tuple[float, int]:
    """(modified time, size), used to notice files that changed since they were indexed."""
    try:
        st = os.stat(path)
        return st.st_mtime, st.st_size
    except OSError:
        return 0.0, -1


def file_type(path: str) -> str:
    ext = Path(path).suffix.lower().lstrip(".") or "other"
    return _TYPE_ALIASES.get(ext, ext)


@dataclass
class Filters:
    """Search filters; None means no limit. Times are Unix seconds, sizes bytes, folder a case-insensitive
    substring of the file's folder path relative to the indexed root."""
    types: set[str] | None = None
    modified_after: float | None = None
    modified_before: float | None = None
    added_after: float | None = None
    added_before: float | None = None
    min_size: int | None = None
    max_size: int | None = None
    folder: str | None = None

    def active(self) -> bool:
        return any(v not in (None, "", set()) for v in vars(self).values())

COLLECTION_NAME = "refinder"
FILES_COLLECTION = "refinder_files"  # one whole-file mean vector per file, for models with file_vector
# The desktop app passes a per-user data folder; running from the repo keeps the index in evaluation/chroma_db.
DEFAULT_PERSIST_DIR = (Path(os.environ["REFINDER_DATA_DIR"]) / "chroma_db" if os.environ.get("REFINDER_DATA_DIR")
                       else Path(__file__).resolve().parent / "chroma_db")
MANIFEST_NAME = "manifest.json"
EMBED_BATCH = 256  # chunks per encode + Chroma add; also how often embedding checks for cancellation# Chunks embedded per file come from the model's spec (refinder/models.py; bge-small: first 10 + 10 spread over the
# rest). BM25 always sees the full text.
RRF_K = 60  # reciprocal rank fusion constant; a file scores sum(1 / (RRF_K + rank)) over the lists it appears in
DENSE_CANDIDATES = 400  # nearest chunks fetched from Chroma per query
SNIPPET_CHARS = 300
PASSAGE_CHARS = 3000  # matched text sent for highlighting in the preview
# Ranking weights (see module docstring). One RRF list's top rank is worth 1/61 ~ 0.016, so W_NAME = 0.05 lets a
# full filename match beat a file ranked first by both BM25 and embeddings.
W_NAME = 0.05
W_PHRASE = 0.03
W_KW = 1.0
W_DENSE = 1.0
# Filename share is raised to this power: a name covering the whole query keeps the full boost, one sharing a
# couple of words with a long question (a client name, say) barely moves it.
NAME_POW = 2
SHORT_QUERY_WORDS = 3
# Boosts for hints read from the query ("pdf", "from last week", "recent"; see query_meta.py). They only lift files
# that already match the content (about two top RRF ranks each), so a matching PDF beats a non-PDF of similar
# relevance without letting any PDF outrank a much better match.
W_META_TYPE = 0.03
W_META_DATE = 0.02
W_RECENT = 0.06  # "latest X": among files matching X (>= half the top score), newer ones first
RECENT_DAYS = 60
MLT_TERMS = 15  # distinctive words of a file used for keyword-based "more like this"  # queries this short are usually name lookups: their filename share counts linearly
FUZZY_MIN_LEN = 4  # shorter words only match exactly ("tax" must not fuzzy-match "tex")
FUZZY_CUTOFF = 85  # rapidfuzz ratio, 0-100
PHRASE_CANDIDATES = 300  # files (by BM25) checked for an exact phrase
# Meaning ranking for models with file_vector / reranker (evaluation/ITERATIONS.md: best Harrier setup).
W_FILE_VECTOR = 1.0  # weight of cos(query, file's mean chunk vector), added to its best chunk's cosine
SIZE_RATIO = 10  # files with more than this x the median chunk count count as giant ...
SIZE_PENALTY = 0.02  # ... and lose this x log(how far over) from their score
FILE_CANDIDATES = 100  # files fetched by whole-file vector, besides those of the nearest chunks
RERANK_DEPTH = 30  # nearest chunks the cross-encoder re-scores
SURE_MARGIN = 0.02  # reranker score (0-1) its first file must lead the next one by to count as a sure choice ...
W_SURE = 0.01  # ... and what that adds to its final score: about a filename holding 45% of a long query's words
_WORD = re.compile(r"[a-z0-9]+")
_NAME_BREAKS = re.compile(rf"[\s{re.escape(string.punctuation)}]+")  # not \W, which splits decomposed accents
_STOP = set(STOPWORDS_EN)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _name_words(path: str) -> tuple[list[str], list[str]]:
    """(filename words, folder words); camelCase and digit runs split, e.g. 'TaxNotes2025.txt' -> tax, notes, 2025."""
    p = Path(path)
    split = lambda t: _words(re.sub(r"([a-z])([A-Z])|([A-Za-z])(\d)|(\d)([A-Za-z])", r"\1\3\5 \2\4\6", t))
    # Keep unsplit words too, so "w4" still matches form_w4 after the split into "w", "4".
    both = lambda t: list(dict.fromkeys(split(t) + _words(t)))
    return both(p.stem), [w for part in p.parent.parts for w in both(part)]


OPEN_FILES_WANTED = 8192


def raise_open_file_limit(wanted: int = OPEN_FILES_WANTED) -> int:
    """Raise this process's open-file limit (up to `wanted`) and return it. Chroma sizes its index cache at a
    fifth of this limit; at the defaults (256 for a Mac app started from Finder, 512 on Windows) two small
    collections can push each other out of it, and a collection with under 1,000 vectors, which is never written
    to disk, then fails every query with "Error creating hnsw segment reader: Nothing found on disk" until the
    app restarts (chroma-core/chroma#7946, chromadb 1.5.9). Call before creating the Chroma client."""
    if sys.platform == "win32":
        crt = ctypes.windll.msvcrt  # the C runtime Chroma reads the limit from
        for n in (wanted, 2048):  # older C runtimes cap it at 2048
            if crt._setmaxstdio(n) != -1:
                break
        return crt._getmaxstdio()
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (ValueError, OSError):
            pass
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def _where(allowed: np.ndarray | None) -> dict | None:
    """Chroma filter for the files a search may return: None = all files, {} = none of them."""
    if allowed is None:
        return None
    ids = np.flatnonzero(allowed).tolist()
    return {"doc_id": {"$in": ids}} if ids else {}


def compact_locations(locations: list[dict] | None) -> list[dict] | None:
    """A file's piece locations as the manifest stores them: without the "piece" number (implied by position), []
    when no piece has more than that (plain text), None when unknown (index from before locations were kept)."""
    if locations is None:
        return None
    out = [{k: v for k, v in loc.items() if k != "piece"} for loc in locations]
    return out if any(out) else []


def _piece_spans(pieces: list[str], chunks: list, cap: int) -> list[tuple[int, int] | None]:
    """(first, last) piece index of each chunk. For files over 3x the cap, chunk_pieces_capped numbers pieces from
    the start of each window it chunked, so those chunks are found by their lines' text instead (None if not found,
    e.g. a giant piece re-decoded by the tokenizer)."""
    from refinder.embedder import CHARS_PER_CHUNK

    if not cap or -(-sum(map(len, pieces)) // CHARS_PER_CHUNK) <= 3 * cap:
        return [None if c.first_piece is None else (c.first_piece, c.last_piece) for c in chunks]
    joined = "\n".join(pieces)
    starts = np.cumsum([0] + [len(p) + 1 for p in pieces])
    piece_at = lambda pos: int(np.searchsorted(starts, pos, side="right")) - 1
    out, pos = [], 0
    for c in chunks:  # in file order, so each chunk is searched for from where the previous one started
        hits = []
        for line in c.text.split("\n"):
            if len(line) >= 20 and (i := joined.find(line, hits[-1] if hits else pos)) >= 0:
                hits.append(i)
        pos = hits[0] if hits else pos
        out.append((piece_at(hits[0]), piece_at(hits[-1])) if hits else None)
    return out


def _tied_ranks(order: list[int], score: dict[int, float]) -> dict[int, int]:
    """1-based rank of each id in `order` (sorted best first); equal scores share the best rank, so exact duplicate
    files stay tied after rank fusion."""
    ranks, prev, rank = {}, None, 0
    for i, d in enumerate(order, 1):
        if score[d] != prev:
            rank, prev = i, score[d]
        ranks[d] = rank
    return ranks


class Cancelled(Exception):
    """A newer index replaced the one being embedded."""


class ChromaIndex:
    def __init__(self, persist_dir: Path | None = None):
        self.persist_dir = Path(persist_dir) if persist_dir else DEFAULT_PERSIST_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.persist_dir / MANIFEST_NAME
        raise_open_file_limit()  # before the client: Chroma sizes its index cache from this limit
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"})
        self.files = self.client.get_or_create_collection(
            name=FILES_COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})
        self._median_chunks: tuple[int, float] = (-1, 1.0)  # (files counted, median chunks per file)
        self._rerankers: dict[str, Any] = {}
        self.rerank_lock = threading.Lock()
        self.stemmer = Stemmer.Stemmer("english")
        self.lock = threading.Lock()  # guards swapping the index; searches read a consistent snapshot
        self.generation = 0  # bumped by every build_keyword, so a stale background embed can stop
        self.manifest: dict[str, Any] | None = None
        self.texts: list[str] = []
        self.bm25: bm25s.BM25 | None = None
        self.keyword: dict[str, Any] = {}
        self.embedded_chunks = 0
        self.total_chunks = 0
        self.embedded_docs = 0  # files [0, embedded_docs) have all their chunks in Chroma

    # ------------------------------------------------------------ state

    def ready(self) -> bool:
        return self.bm25 is not None

    def count(self) -> int:
        return int(self.collection.count())

    def model_name(self) -> str | None:
        return self.manifest.get("model_name") if self.manifest else None

    def model_key(self) -> str | None:
        """Registry key of the index's model (older manifests stored only the Hugging Face id)."""
        if not self.manifest:
            return None
        spec = models.MODELS.get(self.manifest.get("model_key")) or models.by_name(self.manifest.get("model_name"))
        return spec.key if spec else None

    def spec(self) -> models.ModelSpec:
        return models.get(self.model_key())

    def embedding_complete(self) -> bool:
        return bool(self.manifest and self.embedded_docs >= len(self.manifest["paths"]))

    def roots(self) -> list[str]:
        return list(self.manifest["roots"]) if self.manifest else []

    def whole_roots(self) -> list[bool]:
        """Per root: indexed as a whole home folder (system/hidden folders skipped)?"""
        return list(self.manifest.get("whole") or [False] * len(self.manifest["roots"])) if self.manifest else []

    def live_count(self) -> int:
        return int(self.keyword["alive"].sum()) if self.ready() else 0

    def live_ids(self, under: str | None = None) -> list[int]:
        """Ids of indexed (not deleted) files, optionally only those inside folder `under`."""
        if not self.ready():
            return []
        paths, alive = self.manifest["paths"], self.keyword["alive"]
        prefix = under.rstrip(os.sep) + os.sep if under else None
        return [i for i in np.flatnonzero(alive).tolist() if prefix is None or paths[i].startswith(prefix)]

    def stamp(self, doc_id: int) -> tuple[float, int]:
        """(modified time, size) of the file when it was indexed."""
        st = self.manifest["stamps"][doc_id]
        return float(st[0]), int(st[1])

    def path_id(self, path: str) -> int | None:
        return self.keyword["path_id"].get(path) if self.ready() else None

    def _write_manifest(self) -> None:
        self.manifest["embedding_complete"] = self.embedding_complete()
        self.manifest["embedded_docs"] = self.embedded_docs
        self.manifest["total_chunks"] = self.total_chunks
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False), encoding="utf-8")

    def load(self) -> bool:
        """Restore the last index from disk (BM25 is rebuilt from the saved text; vectors live in Chroma).
        Returns False if there is nothing usable to restore."""
        if not self.manifest_path.is_file():
            return False
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if "pieces" not in data:  # manifest from the old window-chunk index: rebuild instead of mixing chunkings
            return False
        if "roots" not in data:  # single-folder manifest with relative paths
            root = data.pop("corpus_root")
            data["roots"], data["root_of"] = [root], [0] * len(data["paths"])
            data["paths"] = [str(Path(root) / p) for p in data["paths"]]
            data["embedded_docs"] = len(data["paths"]) if data.get("embedding_complete") else 0
        data.setdefault("deleted", [])
        data.setdefault("whole", [False] * len(data["roots"]))
        if "stamps" not in data:  # older index: treat the files as unchanged since indexing
            data["stamps"] = [list(_stamp(p)) for p in data["paths"]]
        data.setdefault("locations", [None] * len(data["paths"]))  # older index: where matches are is unknown
        self._set_keyword(data)
        self.embedded_docs = int(data.get("embedded_docs", 0))
        self.embedded_chunks = self.count()
        self.total_chunks = data.get("total_chunks", self.embedded_chunks)
        return True

    # ------------------------------------------------------------ indexing

    def _tokenize(self, texts: list[str], ids: bool = True):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, return_ids=ids, show_progress=False)

    def _set_keyword(self, manifest: dict[str, Any]) -> None:
        """Build BM25 and the filename/filter tables over every file in the manifest (paths are absolute)."""
        n = len(manifest["paths"])
        alive = np.ones(n, dtype=bool)
        alive[manifest.get("deleted", [])] = False
        texts = ["\n\n".join(ps) for ps in manifest["pieces"]]  # deleted files keep an empty slot
        # Copied files share one text (32% of the characters of a 14k-file home folder): tokenize and count each
        # distinct text once and give every copy the same result. The index is identical, built faster.
        uniq = list(dict.fromkeys(texts))
        where = {t: i for i, t in enumerate(uniq)}
        idx = [where[t] for t in texts]
        tok = self._tokenize(uniq)
        tokenized = bm25s.tokenization.Tokenized(ids=[tok.ids[i] for i in idx], vocab=tok.vocab)
        uniq_words = [_words(t) for t in uniq]
        flat_u = [" ".join(ws) for ws in uniq_words]
        copies = Counter(idx)
        bm25 = bm25s.BM25()
        bm25.index(tokenized, show_progress=False)
        roots = manifest["roots"]
        # Folder words come from the path below the indexed folder, so e.g. "Users" never counts as a match.
        names = [_name_words(os.path.relpath(p, roots[r])) if alive[i] else ([], [])
                 for i, (p, r) in enumerate(zip(manifest["paths"], manifest["root_of"]))]
        keyword = {
            "vocab": [w for w in tokenized.vocab if w],  # stemmed index words, for typo correction
            "file_words": [set(f) for f, _ in names],
            "folder_words": [set(d) for _, d in names],
            "name_vocab": sorted({w for f, d in names for w in f + d}),
            "flat": [flat_u[i] for i in idx],  # for exact-phrase checks
        }
        # Dates and sizes are read fresh (cheap: a few ms per thousand files) rather than stored in the manifest.
        meta = np.array([file_meta(p) if alive[i] else (0.0, 0.0, 0) for i, p in enumerate(manifest["paths"])],
                        dtype=np.float64).reshape(-1, 3)
        keyword["modified"], keyword["added"], keyword["size"] = meta[:, 0], meta[:, 1], meta[:, 2]
        keyword["type"] = np.array([file_type(p) for p in manifest["paths"]])
        keyword["folder"] = [str(Path(p).parent).lower() for p in manifest["paths"]]
        # Unstemmed words in file text with their counts, for "Did you mean" suggestions.
        freq = Counter()
        for i, ws in enumerate(uniq_words):
            for w, n in Counter(w for w in ws if len(w) >= 3 and not w.isdigit()).items():
                freq[w] += n * copies[i]
        keyword["word_freq"] = freq
        keyword["words"] = list(freq)
        keyword["alive"] = alive
        # A changed file is re-added under a new id, so map each path to its live id.
        keyword["path_id"] = {manifest["paths"][i]: i for i in np.flatnonzero(alive).tolist()}
        with self.lock:
            self.manifest, self.texts, self.bm25, self.keyword = manifest, texts, bm25, keyword

    def _reset_vectors(self, spec: models.ModelSpec) -> int:
        """Drop every vector (chunks and whole-file) and stop any running embed. Call with self.lock held."""
        self.generation += 1
        for name in (COLLECTION_NAME, FILES_COLLECTION):
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        meta = {"hnsw:space": "cosine", "model_name": spec.name}
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=None,
                                                               metadata=meta)
        self.files = self.client.get_or_create_collection(name=FILES_COLLECTION, embedding_function=None,
                                                          metadata=meta)
        self.embedded_chunks = self.total_chunks = self.embedded_docs = 0
        return self.generation

    def replace(self, root: Path, paths: list[str], pieces: list[list[str]], model_key: str,
                whole: bool = False, locations: list[list[dict]] | None = None) -> int:
        """Stage 1: replace the whole index with a keyword-only one over these files (absolute paths) from one
        folder, to be embedded with model `model_key`. `locations` are each piece's Piece.location, if known.
        Returns the new generation."""
        spec = models.get(model_key)
        with self.lock:
            generation = self._reset_vectors(spec)
        self._set_keyword({"roots": [str(root)], "whole": [whole], "root_of": [0] * len(paths),
                           "model_name": spec.name, "model_key": spec.key, "paths": paths, "pieces": pieces,
                           "locations": [compact_locations(l) for l in locations or [None] * len(paths)],
                           "stamps": [list(_stamp(p)) for p in paths], "deleted": []})
        self._write_manifest()
        return generation

    def set_model(self, model_key: str) -> int:
        """Switch the index to another embedding model: keyword search and extracted text stay, every vector is
        dropped so `embed` redoes them with the new model. Returns the new generation."""
        spec = models.get(model_key)
        with self.lock:
            generation = self._reset_vectors(spec)
            self.manifest = {**self.manifest, "model_name": spec.name, "model_key": spec.key}
        self._write_manifest()
        return generation

    def add(self, root: Path, paths: list[str], pieces: list[list[str]], whole: bool = False,
            locations: list[list[dict]] | None = None) -> int:
        """Stage 1 for an extra folder: append these files (absolute paths, none already indexed) and rebuild the
        keyword index over everything. Existing files keep their ids and vectors; `embed` then only embeds the new
        files. A folder containing already-indexed folders absorbs them. Returns the new generation."""
        old = self.manifest
        root_s = str(root)
        inside = lambda child, parent: child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)
        # Indexed folders inside the new one merge into it; the new one inside an indexed folder adds no root.
        parent = next((i for i, r in enumerate(old["roots"]) if inside(root_s, r)), None)
        old_whole = old.get("whole") or [False] * len(old["roots"])
        if parent is None:
            keep = [i for i, r in enumerate(old["roots"]) if not inside(r, root_s)]
            roots = [old["roots"][i] for i in keep] + [root_s]
            whole_flags = [old_whole[i] for i in keep] + [whole]
            remap = {i: (keep.index(i) if i in keep else len(roots) - 1) for i in range(len(old["roots"]))}
            root_of = [remap.get(r, -1) for r in old["root_of"]] + [len(roots) - 1] * len(paths)
        else:
            roots, whole_flags = list(old["roots"]), list(old_whole)
            root_of = list(old["root_of"]) + [parent] * len(paths)
        manifest = {**old, "roots": roots, "whole": whole_flags, "root_of": root_of, "paths": old["paths"] + paths,
                    "pieces": old["pieces"] + pieces, "stamps": old["stamps"] + [list(_stamp(p)) for p in paths],
                    "locations": old["locations"] + [compact_locations(l) for l in locations or [None] * len(paths)]}
        with self.lock:
            self.generation += 1  # a running embed stops; the next one resumes from embedded_docs
            generation = self.generation
        self._set_keyword(manifest)
        self._write_manifest()
        return generation

    def apply_changes(self, added: list[tuple], removed: list[int]) -> int:
        """Incremental update: mark `removed` ids deleted (their vectors go) and append `added` files as
        (root index, absolute path, pieces[, piece locations]). A changed file is removed and added again under a
        new id, so only it is re-embedded. Rebuilds the keyword index over everything; returns the new generation."""
        old = self.manifest
        removed = sorted(set(removed))
        with self.lock:
            self.generation += 1
            generation = self.generation
            if removed:
                self.collection.delete(where={"doc_id": {"$in": removed}})
                self.files.delete(where={"doc_id": {"$in": removed}})  # whole-file vectors (file_vector models)
                self.embedded_chunks = self.count()
        pieces, locations = list(old["pieces"]), list(old["locations"])
        for i in removed:
            pieces[i], locations[i] = [], []  # drop the text; the id stays so later ids and vectors don't move
        manifest = {**old, "pieces": pieces + [a[2] for a in added],
                    "locations": locations + [compact_locations(a[3] if len(a) > 3 else None) for a in added],
                    "paths": old["paths"] + [a[1] for a in added],
                    "root_of": old["root_of"] + [a[0] for a in added],
                    "stamps": old["stamps"] + [list(_stamp(a[1])) for a in added],
                    "deleted": sorted(set(old.get("deleted", [])) | set(removed))}
        self._set_keyword(manifest)
        self._write_manifest()
        return generation

    def remove_root(self, root: str) -> int | None:
        """Stop searching an indexed folder: its files are marked deleted and their vectors removed. Returns the
        new generation, or None if that was the last folder (the index is then cleared)."""
        roots = self.roots()
        if root not in roots:
            raise KeyError(root)
        if len(roots) == 1:
            self.clear()
            return None
        idx = roots.index(root)
        gone = [i for i in self.live_ids() if self.manifest["root_of"][i] == idx]
        generation = self.apply_changes([], gone)
        m = self.manifest
        m["roots"] = roots[:idx] + roots[idx + 1:]
        m["whole"] = (m.get("whole") or [False] * len(roots))
        m["whole"] = m["whole"][:idx] + m["whole"][idx + 1:]
        m["root_of"] = [-1 if r == idx else (r - 1 if r > idx else r) for r in m["root_of"]]
        self._write_manifest()
        return generation

    def clear(self) -> None:
        """Forget everything: no folders, no vectors."""
        with self.lock:
            self.generation += 1
            for name in (COLLECTION_NAME, FILES_COLLECTION):
                try:
                    self.client.delete_collection(name)
                except Exception:
                    pass
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"})
            self.files = self.client.get_or_create_collection(
                name=FILES_COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})
            self.manifest, self.texts, self.bm25, self.keyword = None, [], None, {}
            self.embedded_chunks = self.total_chunks = self.embedded_docs = 0
        self.manifest_path.unlink(missing_ok=True)

    def embed(self, embedder: "Embedder", generation: int, model_lock: threading.Lock,
              on_progress: Callable[[int, int], None] | None = None) -> None:
        """Stage 2: embed capped paragraph chunks of files not embedded yet (ids >= embedded_docs) into Chroma.
        Raises Cancelled if the index changed meanwhile. `model_lock` serializes model use with query encoding."""
        spec = self.spec()
        first = self.embedded_docs
        with self.lock:  # drop chunks of a file that was half done when a previous embed stopped
            self.collection.delete(where={"doc_id": {"$gte": first}})
            self.files.delete(where={"doc_id": {"$gte": first}})
            done_chunks = self.count()
        # Each file's kept chunks, and its full chunk count (for the size penalty; estimated for long files).
        chunk_texts, owner, n_full, spans = [], [], {}, []
        for d, ps in enumerate(self.manifest["pieces"][first:], start=first):
            kept, n_full[d] = embedder.chunk_pieces_capped(ps, spec.max_chunks, spec.sampling)
            chunk_texts += [c.text for c in kept]
            owner += [d] * len(kept)
            spans += _piece_spans(ps, kept, spec.max_chunks)  # which pieces each chunk came from
        owner = np.asarray(owner, dtype=int)
        sums: dict[int, np.ndarray] = {}  # running sum of each file's chunk vectors (file_vector models)
        ordinal = np.zeros(len(owner), dtype=int)  # chunk position within its file (after capping)
        for i in range(1, len(owner)):
            ordinal[i] = ordinal[i - 1] + 1 if owner[i] == owner[i - 1] else 0
        n_docs = len(self.manifest["paths"])
        self.embedded_chunks, self.total_chunks = done_chunks, done_chunks + len(chunk_texts)
        paths = self.manifest["paths"]
        # Copied files and shared boilerplate repeat chunk texts (32% of a 14k-file Downloads folder): embed each
        # once and reuse its vector. Only repeated texts are kept in memory.
        repeated = {t for t, c in Counter(chunk_texts).items() if c > 1}
        seen: dict[str, np.ndarray] = {}
        for start in range(0, len(chunk_texts), EMBED_BATCH):
            if generation != self.generation:
                raise Cancelled
            batch = chunk_texts[start:start + EMBED_BATCH]
            new = list(dict.fromkeys(t for t in batch if t not in seen))
            with model_lock:
                fresh = dict(zip(new, embedder.encode(new, batch_size=64))) if new else {}
            vecs = np.stack([fresh[t] if t in fresh else seen[t] for t in batch])
            seen.update((t, v) for t, v in fresh.items() if t in repeated)
            end = start + len(batch)
            if spec.file_vector:
                for i, v in zip(owner[start:end], vecs):
                    sums[int(i)] = sums[int(i)] + v if int(i) in sums else v.astype(np.float64)
            with self.lock:
                if generation != self.generation:
                    raise Cancelled
                if spec.file_vector:  # files whose last chunk is in this batch are complete
                    self._add_file_vectors(sums, n_full, below=int(owner[end]) if end < len(owner) else n_docs)
                self.collection.add(
                    ids=[f"{owner[i]}:{ordinal[i]}" for i in range(start, end)],
                    embeddings=vecs,
                    documents=batch,
                    metadatas=[{"path": paths[owner[i]], "doc_id": int(owner[i]), "chunk_index": int(ordinal[i]),
                                **({"piece_start": spans[i][0], "piece_end": spans[i][1]} if spans[i] else {})}
                               for i in range(start, end)],
                )
                self.embedded_chunks = done_chunks + end
                # Chunks are in file order, so every file before the next chunk's owner is complete.
                self.embedded_docs = int(owner[end]) if end < len(owner) else n_docs
            if on_progress:
                on_progress(self.embedded_chunks, self.total_chunks)
        with self.lock:
            if generation != self.generation:
                raise Cancelled
            self.embedded_docs = n_docs
            self._write_manifest()

    def _add_file_vectors(self, sums: dict[int, np.ndarray], n_full: dict[int, int], below: int) -> None:
        """Store the normalized mean vector of every finished file (doc id < below) and forget its running sum."""
        done = sorted(d for d in sums if d < below)
        if not done:
            return
        vecs = np.stack([sums.pop(d) for d in done])
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        self.files.add(ids=[str(d) for d in done], embeddings=vecs.astype(np.float32),
                       metadatas=[{"doc_id": d, "n_chunks": n_full[d]} for d in done])

    def file_text(self, path: str) -> str | None:
        i = self.path_id(path)
        return None if i is None else self.texts[i]

    # ------------------------------------------------------------ search

    def _close(self, word: str, vocab: list[str]) -> list[str]:
        if len(word) < FUZZY_MIN_LEN:
            return []
        return [m for m, _, _ in process.extract(word, vocab, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF, limit=3)]

    def file_types(self) -> dict[str, int]:
        """Indexed file count per type (extension), most common first."""
        if not self.ready():
            return {}
        return dict(Counter(self.keyword["type"][self.keyword["alive"]].tolist()).most_common())

    def filter_mask(self, f: Filters | None) -> np.ndarray | None:
        """Boolean mask of files passing the filters, or None when no filter is set."""
        if f is None or not f.active():
            return None
        kw = self.keyword
        mask = self.keyword["alive"].copy()
        if f.types:
            mask &= np.isin(kw["type"], list(f.types))
        for col, lo, hi in (("modified", f.modified_after, f.modified_before), ("added", f.added_after, f.added_before),
                            ("size", f.min_size, f.max_size)):
            if lo is not None:
                mask &= kw[col] >= lo
            if hi is not None:
                mask &= kw[col] <= hi
        if f.folder:
            needle = f.folder.lower().strip("/")
            mask &= np.array([needle in d for d in kw["folder"]], dtype=bool)
        return mask

    def _result_meta(self, f: int) -> dict[str, Any]:
        kw = self.keyword
        return {"modified": float(kw["modified"][f]), "added": float(kw["added"][f]), "size": int(kw["size"][f]),
                "type": str(kw["type"][f])}

    def _keyword_ranking(self, query: str) -> tuple[list[int], list[str]]:
        """Files with any keyword hit, best BM25 first. Query words missing from the index (typos) are replaced
        by the closest index words."""
        tokens = self._tokenize([query], ids=False)[0]
        known = self.bm25.vocab_dict
        expanded = []
        for t in tokens:
            expanded += [t] if t in known else self._close(t, self.keyword["vocab"])
        if not expanded:
            return [], tokens
        scores = self.bm25.get_scores(expanded)
        hits = np.flatnonzero(scores > 0)
        return hits[np.argsort(-scores[hits], kind="stable")].tolist(), expanded

    def _name_scores(self, words: list[str]) -> np.ndarray:
        """Per file: share of query words found in its filename (1 each) or only its folder names (0.5 each)."""
        kw = self.keyword
        n = len(self.manifest["paths"])
        if not words:
            return np.zeros(n)
        hits = np.zeros((len(words), n))
        for i, w in enumerate(words):
            # A query word matches a name word if equal, same apart from a plural "s", a close spelling, or the
            # start of it ("recurs" -> "recursion"). Matching inside a word is too loose ("lease" in "freelance").
            forms = {w, w.rstrip("s")} | set(self._close(w, kw["name_vocab"]))
            prefix = len(w) >= FUZZY_MIN_LEN
            for f in range(n):
                names = kw["file_words"][f]
                if forms & names or (prefix and any(x.startswith(w) for x in names)):
                    hits[i, f] = 1.0
                elif forms & kw["folder_words"][f]:
                    hits[i, f] = 0.5
        # Adjacent query words written as one name word: "pay stub" -> "paystub".
        for i in range(len(words) - 1):
            joined = words[i] + words[i + 1]
            for f in range(n):
                if joined in kw["file_words"][f]:
                    hits[i, f] = hits[i + 1, f] = 1.0
        return hits.sum(axis=0) / len(words)

    def _phrase_hits(self, query: str, candidates: list[int]) -> set[int]:
        """Files containing the query word for word (or every "quoted part" of it). Needs 2+ words."""
        quoted = re.findall(r'"([^"]+)"', query)
        phrases = [" ".join(_words(q)) for q in quoted] if quoted else [" ".join(_words(query))]
        phrases = [p for p in phrases if " " in p]
        if not phrases:
            return set()
        flat = self.keyword["flat"]
        return {f for f in candidates if all(p in flat[f] for p in phrases)}

    def _dense_ranking(self, query_vec: np.ndarray | None, allowed: np.ndarray | None = None,
                       query: str = "", sure: list[int] | None = None) -> list[tuple[int, str, int]]:
        """(doc_id, chunk text, chunk index) of each file's best chunk, best file first. With `allowed` (a file
        mask), only those files' chunks are searched, so a narrow filter still gets meaning-based matches.
        A `sure` list is filled with the reranker's first file (and its exact ties) when it is sure of it."""
        # `sure` is filled in place because returning a pair would break search_lab.py, which must not change.
        spec = self.spec()
        if spec.file_vector or spec.reranker:
            return self._dense_ranking_plus(spec, query, query_vec, allowed, sure)
        n = self.count()
        where = _where(allowed)
        if query_vec is None or n == 0 or where == {}:
            return []
        raw = self.collection.query(query_embeddings=[np.asarray(query_vec, dtype=np.float32)],
                                    n_results=min(n, DENSE_CANDIDATES), where=where,
                                    include=["documents", "metadatas"])
        best, seen = [], set()
        for doc, meta in zip(raw["documents"][0], raw["metadatas"][0]):  # already sorted by distance
            if meta and meta["doc_id"] not in seen:
                seen.add(meta["doc_id"])
                best.append((int(meta["doc_id"]), doc or "", int(meta["chunk_index"])))
        return best

    def _dense_ranking_plus(self, spec: models.ModelSpec, query: str, query_vec: np.ndarray | None,
                            allowed: np.ndarray | None, sure: list[int] | None) -> list[tuple[int, str, int]]:
        """Meaning ranking for models with file_vector / reranker. Files found only by their whole-file vector come
        back with empty chunk text (search then shows a keyword snippet for them)."""
        n = self.count()
        where = _where(allowed)
        if query_vec is None or n == 0 or where == {}:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        raw = self.collection.query(query_embeddings=[q], n_results=min(n, DENSE_CANDIDATES), where=where,
                                    include=["documents", "metadatas", "distances"])
        nearest = [(int(m["doc_id"]), d or "", int(m["chunk_index"]), 1.0 - float(dist))
                   for d, m, dist in zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]) if m]
        best: dict[int, tuple[str, int, float]] = {}
        for doc, text, ci, sim in nearest:  # sorted by distance, so the first chunk seen is the file's best
            best.setdefault(doc, (text, ci, sim))
        score = {doc: sim for doc, (_, _, sim) in best.items()}
        if spec.file_vector and self.files.count():
            floor = min(score.values()) if score else 0.0  # best-chunk score for files whose chunks weren't fetched
            near_files = self.files.query(query_embeddings=[q], n_results=min(self.files.count(), FILE_CANDIDATES),
                                          where=where, include=["metadatas"])
            cand = set(best) | {int(m["doc_id"]) for m in near_files["metadatas"][0] if m}
            got = self.files.get(ids=[str(d) for d in cand], include=["embeddings", "metadatas"])
            median = self._median_chunk_count()
            for emb, meta in zip(got["embeddings"], got["metadatas"]):
                doc = int(meta["doc_id"])
                excess = max(np.log(meta["n_chunks"] / (SIZE_RATIO * median)), 0.0)
                score[doc] = score.get(doc, floor) + W_FILE_VECTOR * float(np.dot(q, emb)) - SIZE_PENALTY * excess
        order = sorted(score, key=lambda d: -score[d])
        if spec.reranker and query and nearest:
            top = nearest[:RERANK_DEPTH]
            with self.rerank_lock:
                if spec.reranker not in self._rerankers:
                    from sentence_transformers import CrossEncoder

                    from refinder.embedder import pick_device

                    self._rerankers[spec.reranker] = CrossEncoder(spec.reranker, device=pick_device())
                ce = self._rerankers[spec.reranker].predict(
                    [(query, f"{self._shown_name(doc)}\n{text}") for doc, text, _, _ in top], show_progress_bar=False)
            ce_best: dict[int, float] = {}
            for (doc, _, _, _), s in zip(top, np.asarray(ce, dtype=float)):
                ce_best[doc] = max(ce_best.get(doc, -np.inf), s)
            best_copy: dict[str, float] = {}  # copies (same text) share their best score, whatever their names
            for d, s in ce_best.items():
                best_copy[self.texts[d]] = max(best_copy.get(self.texts[d], -np.inf), s)
            ce_best = {d: best_copy[self.texts[d]] for d in ce_best}
            top_score = max(ce_best.values())
            rest = [s for s in ce_best.values() if s < top_score]
            if sure is not None and rest and top_score - max(rest) >= SURE_MARGIN:
                sure += [d for d, s in ce_best.items() if s == top_score]
            fused = {d: 1.0 / (RRF_K + r) for d, r in _tied_ranks(order, score).items()}
            for d, r in _tied_ranks(sorted(ce_best, key=lambda d: -ce_best[d]), ce_best).items():
                fused[d] += 1.0 / (RRF_K + r)
            order = sorted(fused, key=lambda d: -fused[d])
        return [(d, best[d][0], best[d][1]) if d in best else (d, "", -1) for d in order]

    def _shown_name(self, doc_id: int) -> str:
        """The file's name as the reranker reads it: '3M_2018_10K.pdf' -> '3M 2018 10K'. Never embedded."""
        return _NAME_BREAKS.sub(" ", Path(self.manifest["paths"][doc_id]).stem).strip()

    def _median_chunk_count(self) -> float:
        """Median real chunk count per file, over files with a whole-file vector (cached until that count changes)."""
        n = self.files.count()
        if self._median_chunks[0] != n:
            counts = [m["n_chunks"] for m in self.files.get(include=["metadatas"])["metadatas"]]
            self._median_chunks = (n, float(np.median(counts)) if counts else 1.0)
        return max(self._median_chunks[1], 1.0)

    def signals(self, query: str, query_vec: np.ndarray | None, allowed: np.ndarray | None = None) -> dict[str, Any]:
        """Everything ranking needs for one query (split out so evaluation can try other weights)."""
        words = [w for w in _words(query) if w not in _STOP]
        keyword, tokens = self._keyword_ranking(query)
        sure: list[int] = []
        return {
            "n_words": len(words),
            "keyword": keyword,
            "tokens": tokens,
            "name": self._name_scores(words),
            "phrase": self._phrase_hits(query, keyword[:PHRASE_CANDIDATES]),
            "dense": self._dense_ranking(query_vec, allowed, query, sure),
            "sure": sure,
        }

    @staticmethod
    def fuse(sig: dict[str, Any], n_files: int, w_name=W_NAME, w_phrase=W_PHRASE, w_kw=W_KW,
             w_dense=W_DENSE, name_pow=NAME_POW) -> np.ndarray:
        pw = 1 if sig["n_words"] <= SHORT_QUERY_WORDS else name_pow
        score = w_name * sig["name"] ** pw
        for f in sig["phrase"]:
            score[f] += w_phrase
        for rank, f in enumerate(sig["keyword"], 1):
            score[f] += w_kw / (RRF_K + rank)
        for rank, (f, _, _) in enumerate(sig["dense"], 1):
            score[f] += w_dense / (RRF_K + rank)
        for f in sig["sure"]:
            score[f] += W_SURE
        return score

    def _best_piece(self, doc_id: int, tokens: list[str], phrase: str | None, span: tuple[int, int] | None = None
                    ) -> int | None:
        """Index of the paragraph holding the exact phrase, else of the one sharing the most (stemmed) query words
        (the first on ties); only among pieces span[0]..span[1] if given."""
        pieces = self.manifest["pieces"][doc_id]
        if not pieces:
            return None
        lo, hi = span or (0, len(pieces) - 1)
        ids = range(max(lo, 0), min(hi, len(pieces) - 1) + 1) or range(len(pieces))
        if phrase:
            for i in ids:
                if phrase in " ".join(_words(pieces[i])):
                    return i
        # Substring match on stems is crude but fast, and only picks which paragraph to show.
        return max(ids, key=lambda i: sum(s in pieces[i].lower() for s in set(tokens)))

    def _keyword_snippet(self, doc_id: int, tokens: list[str], phrase: str | None) -> str:
        i = self._best_piece(doc_id, tokens, phrase)
        return "" if i is None else self.manifest["pieces"][doc_id][i]

    def _chunk_spans(self, chunks: list[tuple[int, int]]) -> dict[tuple[int, int], tuple[int, int]]:
        """(first, last) piece of each (doc id, chunk index) whose file has piece locations, from Chroma metadata
        (chunks embedded before locations were kept have none)."""
        locs = self.manifest["locations"]
        chunks = [(d, c) for d, c in chunks if locs[d]]
        if not chunks:
            return {}
        got = self.collection.get(ids=[f"{d}:{c}" for d, c in chunks], include=["metadatas"])
        return {(m["doc_id"], m["chunk_index"]): (m["piece_start"], m["piece_end"])
                for m in got["metadatas"] if m and "piece_start" in m}

    def _match(self, doc_id: int, tokens: list[str], span: tuple[int, int] | None) -> dict[str, Any] | None:
        """Where in the file a result matched: {"kind": "text"} plus the location (page, slide, row, ...) of the
        piece in `span` sharing the most query words. None if the index doesn't know the file's locations."""
        locs = self.manifest["locations"][doc_id]
        if not locs:
            return None if locs is None else {"kind": "text"}
        i = self._best_piece(doc_id, tokens, None, span)
        return {"kind": "text", **(locs[i] if i is not None else {})}

    def suggest(self, query: str) -> str | None:
        """The query with each word that no file contains replaced by the closest word that one does (more
        common words win close calls), or None if every word is found or nothing is close."""
        kw, changed, out = self.keyword, False, []
        for w in re.findall(r"\S+", query):
            core = w.lower().strip(".,;:!?\"'()")
            stems = self._tokenize([core], ids=False)[0] if core else []
            if len(core) < 3 or core in _STOP or not stems or all(t in self.bm25.vocab_dict for t in stems):
                out.append(w)
                continue
            cands = process.extract(core, kw["words"], scorer=fuzz.ratio, score_cutoff=75, limit=5)
            if not cands:
                out.append(w)
                continue
            best = max(cands, key=lambda c: (round(c[1] / 5), kw["word_freq"][c[0]]))[0]
            out.append(best)
            changed = True
        return " ".join(out) if changed else None

    def browse(self, filters: Filters, k: int = 20) -> list[dict[str, Any]]:
        """Files passing the filters, most recently modified first (for a filter-only search with no query)."""
        mask = self.filter_mask(filters)
        if mask is None:
            return []
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(-self.keyword["modified"][ids], kind="stable")][:k]
        out = []
        for f in ids.tolist():
            pieces = self.manifest["pieces"][f]
            out.append({"path": self.manifest["paths"][f], "score": 1.0, "chunk_id": None,
                        "snippet": " ".join((pieces[0] if pieces else "").split())[:SNIPPET_CHARS],
                        **self._result_meta(f)})
        return out

    def keyword_search(self, query: str, k: int = 5, filters: Filters | None = None) -> list[dict[str, Any]]:
        """Pure BM25 over file text: only files containing the query words (stemmed), no typo correction,
        filename boost or meaning. Score is BM25 relative to the top result."""
        if not self.ready():
            return []
        tokens = [t for t in self._tokenize([query], ids=False)[0] if t in self.bm25.vocab_dict]
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        mask = self.filter_mask(filters)
        hits = np.flatnonzero((scores > 0) & (self.keyword["alive"] if mask is None else mask))
        top = hits[np.argsort(-scores[hits], kind="stable")][:k]
        best = float(scores[top[0]]) if len(top) else 1.0
        phrase = " ".join(_words(query))
        out = []
        for f in top.tolist():
            piece = self._best_piece(f, tokens, phrase if " " in phrase else None)
            text = " ".join(self.manifest["pieces"][f][piece].split()) if piece is not None else ""
            out.append({"path": self.manifest["paths"][f], "score": float(scores[f]) / best,
                        "snippet": text[:SNIPPET_CHARS], "passage": text[:PASSAGE_CHARS], "chunk_id": None,
                        "match": self._match(f, tokens, None if piece is None else (piece, piece)),
                        **self._result_meta(f)})
        return out

    def _meta_masks(self, meta: "QueryMeta") -> tuple[np.ndarray | None, np.ndarray | None]:
        """(type match, date match) per file for the hints in a query; None where the query has no such hint."""
        kw = self.keyword
        types = np.isin(kw["type"], list(meta.types)) if meta.types else None
        dates = None
        if meta.after is not None or meta.before is not None:
            lo = -np.inf if meta.after is None else meta.after
            hi = np.inf if meta.before is None else meta.before
            fields = {"modified": ["modified"], "added": ["added"]}.get(meta.date_field, ["modified", "added"])
            dates = np.zeros(len(kw["alive"]), dtype=bool)
            for col in fields:
                dates |= (kw[col] >= lo) & (kw[col] <= hi)
        return types, dates

    def browse_meta(self, meta: "QueryMeta", filters: Filters | None, k: int = 20) -> list[dict[str, Any]]:
        """A query that is only hints ("pdfs from last week"): matching files, newest first."""
        mask = self.filter_mask(filters)
        mask = self.keyword["alive"].copy() if mask is None else mask
        types, dates = self._meta_masks(meta)
        if types is not None:
            mask &= types
        if dates is not None:
            mask &= dates
        col = "added" if meta.date_field == "added" else "modified"
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(-self.keyword[col][ids], kind="stable")][:k]
        out = []
        for f in ids.tolist():
            pieces = self.manifest["pieces"][f]
            text = " ".join((pieces[0] if pieces else "").split())
            out.append({"path": self.manifest["paths"][f], "score": 1.0, "chunk_id": None,
                        "snippet": text[:SNIPPET_CHARS], "passage": "", **self._result_meta(f)})
        return out

    def similar(self, path: str, k: int = 10, filters: Filters | None = None) -> list[dict[str, Any]]:
        """"More like this": files closest in meaning to this one (the average of its chunk vectors), fused with a
        keyword search for its most distinctive words, so it also works before the file is embedded."""
        f = self.path_id(path)
        if f is None:
            return []
        mask = self.filter_mask(filters)
        allowed = self.keyword["alive"].copy() if mask is None else mask
        allowed[f] = False
        score = np.zeros(len(allowed))
        dense_hit: dict[int, tuple[str, int]] = {}
        got = self.collection.get(where={"doc_id": f}, include=["embeddings"])
        embs = got.get("embeddings")
        if embs is not None and len(embs):
            v = np.asarray(embs, dtype=np.float32).mean(axis=0)
            v /= np.linalg.norm(v) or 1.0
            for rank, (g, text, ci) in enumerate(
                    (d for d in self._dense_ranking(v, allowed if mask is not None else None) if d[0] != f), 1):
                score[g] += 1.0 / (RRF_K + rank)
                if text:  # files found only by their whole-file vector have no chunk text: keyword snippet instead
                    dense_hit[g] = (text, ci)
        # Keyword side: the file's words that are frequent in it but rare elsewhere.
        stems = self._tokenize([self.texts[f]], ids=False)[0]
        counts = Counter(t for t in stems if t in self.bm25.vocab_dict and len(t) > 2)
        n_docs = int(self.keyword["alive"].sum()) or 1
        weighted = []
        for t, c in counts.most_common(200):
            df = int((self.bm25.get_scores([t]) > 0).sum())
            if 1 < df < 0.5 * n_docs:
                weighted.append((c * np.log(n_docs / df), t))
        terms = [t for _, t in sorted(weighted, reverse=True)[:MLT_TERMS]]
        if terms:
            kw_scores = self.bm25.get_scores(terms)
            hits = np.flatnonzero((kw_scores > 0) & allowed)
            for rank, g in enumerate(hits[np.argsort(-kw_scores[hits], kind="stable")].tolist(), 1):
                score[g] += 0.5 / (RRF_K + rank)
        score[~allowed] = 0
        top = [int(g) for g in np.argsort(-score, kind="stable")[:k] if score[g] > 0]
        best = float(score[top[0]]) if top else 1.0
        spans = self._chunk_spans([(g, dense_hit[g][1]) for g in top if g in dense_hit])
        out = []
        for g in top:
            if g in dense_hit:
                (text, ci), span = dense_hit[g], spans.get((g, dense_hit[g][1]))
            else:
                piece, ci = self._best_piece(g, terms, None), None
                text, span = ("", None) if piece is None else (self.manifest["pieces"][g][piece], (piece, piece))
            text = " ".join(text.split())
            out.append({"path": self.manifest["paths"][g], "score": float(score[g]) / best,
                        "snippet": text[:SNIPPET_CHARS], "passage": text[:PASSAGE_CHARS], "chunk_id": ci,
                        "match": self._match(g, terms, span), **self._result_meta(g)})
        return out

    def search(self, query: str, query_vec: np.ndarray | None, k: int = 5,
               filters: Filters | None = None, meta: "QueryMeta | None" = None) -> list[dict[str, Any]]:
        """Top-k files. Score is scaled to 0-1, where 1 means a literal match plus top ranks from both searches."""
        if not self.ready():
            return []
        mask = self.filter_mask(filters)
        sig = self.signals(query, query_vec, mask)
        w_kw = self.spec().w_kw
        score = self.fuse(sig, len(self.manifest["paths"]), w_kw=w_kw)
        score[~(self.keyword["alive"] if mask is None else mask)] = 0
        if meta is not None and meta.active():
            relevant = score > 0
            types, dates = self._meta_masks(meta)
            if types is not None:
                score[relevant & types] += W_META_TYPE
            if dates is not None:
                score[relevant & dates] += W_META_DATE
            if meta.recent:
                # "Latest" means the newest version, so go by date modified (a download keeps the original's).
                close = score >= 0.5 * score.max()
                age_days = np.maximum(0.0, (time.time() - self.keyword["modified"]) / 86400.0)
                score[close] += W_RECENT * np.exp(-age_days[close] / RECENT_DAYS)
        top = [int(f) for f in np.argsort(-score, kind="stable")[:k] if score[f] > 0]
        best_possible = W_NAME + (w_kw + W_DENSE) / (RRF_K + 1) + W_SURE * bool(sig["sure"])
        if meta is not None and meta.active():
            best_possible += W_META_TYPE * bool(meta.types) + W_META_DATE * (meta.after is not None or meta.before is not None)
        dense_hit = {f: (text, ci) for f, text, ci in sig["dense"] if text}
        phrase = " ".join(_words(query))
        spans = self._chunk_spans([(f, dense_hit[f][1]) for f in top if f not in sig["phrase"] and f in dense_hit])
        keyword_hit = set(sig["keyword"])
        results = []
        for f in top:
            # Show the matching paragraph for literal matches, else the closest chunk by meaning.
            if f in sig["phrase"] or f not in dense_hit:
                piece, chunk_index = self._best_piece(f, sig["tokens"], phrase if f in sig["phrase"] else None), None
                text, span = ("", None) if piece is None else (self.manifest["pieces"][f][piece], (piece, piece))
            else:
                (text, chunk_index), span = dense_hit[f], spans.get((f, dense_hit[f][1]))
            # Found by its name alone: no word of the query is in its text.
            name_only = sig["name"][f] > 0 and f not in keyword_hit
            results.append({
                "path": self.manifest["paths"][f],
                "score": min(1.0, float(score[f]) / best_possible),
                "snippet": " ".join(text.split())[:SNIPPET_CHARS],
                "passage": " ".join(text.split())[:PASSAGE_CHARS],
                "chunk_id": chunk_index,
                "match": {"kind": "name"} if name_only else self._match(f, sig["tokens"], span),
                **self._result_meta(f),
            })
        return results
