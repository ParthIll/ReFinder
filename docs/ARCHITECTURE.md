# Architecture: what the code does today

Checked against commit `ab0fafd` on Dec 19, 2026. Line numbers are from that commit and will drift; function names
are the stable reference. For where the code is going, see `ROADMAP.md` and `CONTRACTS.md`.

## Components

```
Tauri desktop app (frontend/, React)              MCP client (Claude Desktop, Claude Code)
  │ HTTP to 127.0.0.1:8000                           │ stdio
  │ (dev: Vite proxies /api -> :8000)                v
  │                                               mcp_server/server.py ──HTTP──┐
  v                                                                            │
FastAPI app: evaluation/server.py  <───────────────────────────────────────────┘
  │
  ├─ /index, /folders/remove, reconcile() ──> evaluation/custom.py: list_files, load_corpus
  │                                              └─> refinder/extract.py: extract_pieces
  │                                                    └─> refinder-extractors/ (pdf, docx, pptx, xlsx, txt, md, csv, tsv)
  │
  ├─ store = ChromaIndex (evaluation/database.py)
  │     ├─ manifest.json        file list, extracted text, stamps, embed progress (source of truth)
  │     ├─ in memory            BM25 (bm25s), filename/folder words, phrase strings, filter columns
  │     └─ Chroma PersistentClient
  │           ├─ "refinder"        one row per embedded chunk
  │           └─ "refinder_files"  one mean vector per file (models with file_vector)
  │
  ├─ background thread: _embed_in_background -> ChromaIndex.embed
  │     └─ refinder/embedder.py (Embedder, chunking, ONNX on CPU) + refinder/models.py (ModelSpec)
  │
  ├─ FolderWatcher (evaluation/watcher.py, watchdog) ──> reconcile()
  │
  └─ /preview /raw /thumbnail /quicklook /asset /open /open-with /app-icon ──> evaluation/preview.py
```

There is no SQLite and no job queue. One Uvicorn process holds one `ChromaIndex` and one embedding thread. Never
run several Uvicorn workers against the same Chroma folder.

## Indexing flow

1. **`POST /index`** (`server.index_folder`). Takes `folder` or `whole_computer`, `mode` (`replace` or `add`) and
   `model` (replace only). Holds `index_lock`, so one indexing job runs at a time (409 otherwise). Sets state
   `extracting`.
2. **List files.** `custom.list_files`. A normal folder takes every file under it. `whole_computer` walks the home
   folder and skips hidden, system, app and dependency folders (`SYSTEM_DIRS`, `PACKAGE_SUFFIXES`), symlinks and
   files over `MAX_FILE_MB = 100`. `mode=add` drops files already indexed.
3. **Extract.** `custom.load_corpus` calls `extract.extract_pieces` per file (through `refinder/reader.py`), in one
   process per CPU core, up to `MAX_READERS = 15`, when there are at least `PARALLEL_MIN_FILES = 200` files. Fewer
   files are read in the server process, or in one reader process if there are PDFs: `extract._extract_pdf` reads
   those with PDFium (native code; the team's pypdf reader is the fallback), and a crash there must not end the
   server. A file that crashes its reader is reported as failed and the others are still read. `.xlsx` files are read
   by `extract._extract_xlsx`, one pass per sheet. Each file becomes a list of `Piece(text, location)`; the
   extractor's labels ("Page 3 Paragraph 2", "Slide 4", "Row 12") are parsed into `location` by `extract.LABELS`.
   Results are cached in `.cache/extract/` by path, size and mtime, except in the packaged app or with
   `REFINDER_EXTRACT_CACHE=0`.
4. **Locations are dropped.** The server keeps only `p.text` (`server._extract`, line 209; `server.index_folder`,
   line 374). The manifest stores plain strings. Being changed under MM-04.
5. **Keyword stage.** `ChromaIndex.replace` or `ChromaIndex.add` calls `_set_keyword`, which builds BM25 over each
   file's full text (each distinct text tokenized once), filename and folder word sets, phrase strings, and filter
   columns (type, modified, added, size, folder). Then `_write_manifest`. `/index` returns `status: "searchable"`.
6. **Embedding stage.** `_start_embedding` starts a daemon thread running `ChromaIndex.embed`:
   - files from `embedded_docs` onward are chunked with `Embedder.chunk_pieces_capped(pieces, spec.max_chunks,
     spec.sampling)`: ~200-token chunks built from whole pieces, 50-token carry-over, capped per file by
     `models.sample_chunks` (head or even). Files over 3x the cap are chunked only around the kept positions.
   - repeated chunk texts are embedded once.
   - batches of `EMBED_BATCH = 256`, encoded under `model_lock` (the embedder caps batches at `MAX_BATCH = 32`).
   - each chunk goes to `refinder` with id `"doc_id:ordinal"` and metadata `path`, `doc_id`, `chunk_index`.
   - for `file_vector` models, the normalized mean of a file's chunk vectors goes to `refinder_files` with
     metadata `doc_id`, `n_chunks` (full chunk count, estimated for long files).
   - `embedded_docs` advances as files finish. A newer job bumps `generation`, and the old thread stops with
     `Cancelled`.
7. **Restart.** `server._restore_from_disk` runs at import: `ChromaIndex.load` rebuilds BM25 from the manifest,
   embedding resumes if `embedded_docs` is short, then a catch-up `reconcile` pass and folder watching start.
8. **Keeping current.** `FolderWatcher` batches watchdog events (2 s quiet period) and calls `server.reconcile`,
   which re-reads new and changed files (by `stamps`) and drops deleted ones through `ChromaIndex.apply_changes`.
   State shows `updating` meanwhile.
9. **Other index changes.** `POST /folders/remove` (`remove_root`) drops one folder. `POST /model` (`set_model`)
   keeps text and BM25 and redoes only vectors with another model.

`refinder/indexer.py` (`index_files`) is not used by the server. Only `evaluation/index_bench.py` imports it. Ask
before changing it.

## Storage

Index folder: `$REFINDER_DATA_DIR/chroma_db` when set (the desktop app sets it to the app data folder), else
`evaluation/chroma_db/` in the repo (`database.DEFAULT_PERSIST_DIR`).

**`manifest.json`** (written by `ChromaIndex._write_manifest`, read by `load`):

| Key | Meaning |
|---|---|
| `roots` | indexed folders, absolute paths |
| `whole` | per root: indexed as a whole home folder |
| `root_of` | per file: index into `roots` (-1 after its folder was removed) |
| `model_name`, `model_key` | Hugging Face id and registry key of the index's model |
| `paths` | absolute path per file; the position is the file's `doc_id` |
| `pieces` | per file: list of piece texts (no locations yet) |
| `stamps` | per file: `[mtime, size]` when read |
| `deleted` | tombstoned doc ids |
| `embedding_complete`, `embedded_docs`, `total_chunks` | embedding progress, for resume |

**Doc ids are append-only.** A deleted file keeps its slot with empty pieces and is listed in `deleted`; its vectors
are removed. A changed file is tombstoned and appended again under a new id. Ids never shift, so vectors never need
renumbering.

**Chroma** (cosine space, collection metadata holds `model_name`):

| Collection | Row id | Vector | Document | Metadata |
|---|---|---|---|---|
| `refinder` | `"doc_id:ordinal"` | chunk vector | chunk text | `path`, `doc_id`, `chunk_index` |
| `refinder_files` | `"doc_id"` | normalized mean of the file's chunk vectors | none | `doc_id`, `n_chunks` |

Dates and sizes are not stored: `_set_keyword` reads them from disk (`file_meta`) each time it runs.

## Search flow

`GET /search` (`server.search`): `q`, `k` (default 5, max 100), `mode` (`smart` or `keyword`), filters (`types`,
`modified_after/before`, `added_after/before`, `min_size`, `max_size`, `folder`).

1. No query, filters set: `ChromaIndex.browse`, newest first.
2. `mode=keyword`: `ChromaIndex.keyword_search` (plain BM25, no typo fixing) plus a "did you mean" `suggestion`.
3. `mode=smart`:
   - `query_meta.parse` reads type, date and recency hints ("tax pdf from last year"). Hints only: `browse_meta`.
   - `server._encode` embeds the query (skipped while no vectors exist).
   - `ChromaIndex.signals` gathers five signals:
     - `name`: share of query words in the filename (folder words count 0.5; fuzzy, plurals, prefixes, joined words)
     - `phrase`: the query (or every "quoted part") appears word for word, checked in the top 300 BM25 files
     - `keyword`: BM25 ranking, with unknown query words replaced by close index words
     - `dense`: `_dense_ranking` (best chunk per file among the 400 nearest chunks), or `_dense_ranking_plus` for
       specs with `file_vector` or `reranker`
   - `ChromaIndex.fuse`: `W_NAME * name ** NAME_POW + W_PHRASE * phrase + w_kw / (60 + BM25 rank) +
     W_DENSE / (60 + dense rank) + W_SURE * sure`. `W_NAME = 0.05`, `W_PHRASE = 0.03`, `W_DENSE = 1`,
     `W_SURE = 0.01`, `NAME_POW = 2` (1 for queries of 3 words or fewer), `RRF_K = 60`, `w_kw` from the spec. `sure`
     is 1 for the reranker's first file (and its exact ties) when it leads the next one by `SURE_MARGIN = 0.02`.
   - query hints add `W_META_TYPE = 0.03`, `W_META_DATE = 0.02`, and `W_RECENT = 0.06` decayed over 60 days, only
     to files that already score. Measured when added: team Hit@1 0.516 -> 0.520, sample 0.870 -> 0.878.
   - score is scaled to 0-1 by the best possible fused score.
   - snippet: literal matches show the paragraph with the phrase or most query words (`_keyword_snippet`); meaning
     matches show the best chunk. `server._best_sentence_snippets` then starts the snippet at the chunk sentence
     closest to the query (up to 16 sentences scored). `passage` (up to 3,000 chars) is unchanged and drives
     highlighting in the preview.

**`_dense_ranking_plus`** (bge-small and MiniLM do not use it; Harrier 270M, Harrier 0.6B and leaf-ir do):
- file score = best chunk cosine + `W_FILE_VECTOR (1.0)` x cos(query, file vector) − `SIZE_PENALTY (0.02)` x
  log(chunks / (10 x median)) for giant files. Candidates: files of the 400 nearest chunks plus the 100 nearest file
  vectors.
- the gte reranker (`CrossEncoder`, PyTorch) scores the top `RERANK_DEPTH = 30` chunks, reading each as the file's
  name (`_shown_name`), then the chunk text. Names are never embedded or added to the keyword index. Its per-file
  best is fused with the file ranking by RRF. Copies with the same text share their best score, whatever their names,
  and tied scores share a rank (`_tied_ranks`), so exact duplicates stay tied.

`GET /similar` ("More like this", `ChromaIndex.similar`): the file's mean chunk vector through the dense ranking,
fused with BM25 over its 15 most distinctive words (weight 0.5).

Response: `results` (path, score, snippet, passage, chunk_id, modified, added, size, type), `suggestion`,
`understood` (hint labels). See `CONTRACTS.md`.

## Model registry

`refinder/models.py`: `MODELS` keyed by what the frontend sends. `DEFAULT_MODEL = "bge-small"` (line 52).

| Key | Hugging Face id | Chunks per file | file_vector + gte reranker | `w_kw` | ONNX on CPU |
|---|---|---|---|---|---|
| `bge-small` (default) | BAAI/bge-small-en-v1.5 | 20, head | no | 1 | yes |
| `harrier-270m` | microsoft/harrier-oss-v1-270m | 50, even | yes | 0.25 | yes |
| `harrier-0.6b` | microsoft/harrier-oss-v1-0.6b | 100, even | yes | 1 | no |
| `minilm` | sentence-transformers/all-MiniLM-L6-v2 | 20, head | no | 1 | yes |
| `leaf-ir` ("Fast + accurate") | MongoDB/mdbr-leaf-ir | 20, head | yes | 0.25 | no (Dense layer) |

- Reranker: `Alibaba-NLP/gte-reranker-modernbert-base`, loaded once per index in `_dense_ranking_plus`.
- `fp16` applies on a GPU only; it is off for Harrier (NaN vectors in fp16).
- `refinder/embedder.py`: `Embedder` wraps Sentence Transformers. `encode` for documents, `encode_queries` for
  queries; vectors are L2-normalized float32. `MODEL_PROMPTS` adds missing query prefixes (bge, Harrier, nomic).
  On CPU, models load in float32, and `ONNX_MODELS` (line 40) run through `refinder/onnx_encoder.py`, which exports
  to `CACHE_DIR = .cache/onnx/` on first use and falls back to PyTorch on failure. `embedder.DEFAULT_MODEL` is
  MiniLM; the app does not use that constant.
- Adding a model: add a `ModelSpec`, plus its prompts in `MODEL_PROMPTS` if the model card asks for them.
- Measured results per model: `evaluation/ITERATIONS.md` ("Models inside the app's search", "Fast models with the
  search extras"). leaf-ir + gte: team Hit@1 0.652, 187 chunks/s on CPU. Harrier 270M 0.600 vs bge-small 0.552
  through the app's search; `w_kw = 0.25` took Harrier 270M to 0.633. The filename/folder bonus costs OrgSmith
  16-21 points for every model and gains the team corpus 2-4 (team decision pending).
- An earlier bge-small run through the API (before the model picker): team Hit@1 0.414 / Hit@5 0.755, searchable
  in about 15 s, fully embedded in about 75 s. It matched
  `custom.py --models BAAI/bge-small-en-v1.5 --fp16 --max-chunks 20 --hybrid`.

## Preview and file routes

All take a path that must be in the index (`server._indexed_file`: 404 if not indexed, 410 if gone from disk).

| Route | What it does | Where |
|---|---|---|
| `GET /file` | extracted text | `ChromaIndex.file_text` |
| `GET /preview` | `{"kind": "pdf" \| "docx" \| "table" \| "slides" \| "html" \| "text", ...}` | `preview.preview` |
| `GET /raw` | file bytes (supports byte ranges) | Starlette `FileResponse` |
| `GET /thumbnail` | PNG of first page or slide, macOS Quick Look (`qlmanage`) | `preview.thumbnail` |
| `GET /quicklook/{key}/{name}` | Quick Look HTML render of a PPTX and its images | `preview.quicklook_html` |
| `GET /asset` | an image inside an indexed folder (Markdown image links) | `server.asset_file` |
| `POST /open` | open, reveal, or open with an app | `preview.open_file` |
| `GET /open-with`, `GET /app-icon` | Finder "Open With" list and icons (macOS) | `preview.open_with_apps`, `app_icon` |

Frontend: `frontend/src/App.tsx` (search, filters, folders, model picker in Settings), `Preview.tsx` (PDFs with
pdf.js, DOCX with docx-preview, PPTX as Quick Look HTML), `highlight.ts` (highlights `passage` by word overlap).
Thumbnails and Quick Look renders are cached in the system temp folder (`preview.THUMB_DIR`).

## Desktop launcher and packaging

- `frontend/src-tauri/src/backend.rs`: on app start, reuses a backend already answering on 127.0.0.1:8000;
  otherwise starts the packaged backend (resource `backend/refinder-backend/`, with `REFINDER_DATA_DIR` set to
  the app data folder) or, in development, `.venv` Python running `uvicorn evaluation.server:app`
  (`REFINDER_PYTHON` overrides). Passes `REFINDER_PARENT_PID`; the backend exits when the app dies
  (`server._exit_with_parent`). Logs go to `backend.log` in the app log folder. Stops the backend on quit.
- `packaging/build_backend.sh`: PyInstaller one-folder build of `packaging/refinder_backend.py` into
  `frontend/src-tauri/backend/`. Models are not bundled; they download to the Hugging Face cache on first use.
- `npm run build:app` (in `frontend/`) runs that script, then `tauri build` with `tauri.backend.conf.json`.
  The .app is about 1.5 GB.
- Not done yet: signing, notarizing, updater (MM-18).

## Other code

- `mcp_server/server.py`: MCP tools `search_files`, `index_folder`, `index_status`, `read_file` over HTTP.
  `dev/stub_backend.py` is a fake backend for testing it.
- `refinder/tree.py`: experimental semantic category tree (spherical k-means), not used by the app.
- `refinder-extractors/`: the team's per-format extractors, kept unmodified, loaded through `refinder/extract.py`
  (hyphenated folder, not importable on its own). It also holds a standalone SQLite indexer that the app does not
  use.
- `evaluation/`: benchmarks and tools.
  - `custom.py`: main benchmark. Corpus folder plus query CSVs; auto-discovers the team's per-folder CSVs
    (`source_file`/`corpus_path`, `secondary_relevant_files`, `query_type`, `split`). Dense vs BM25, Hit@1/5/10,
    Recall@10, MRR@10, graded nDCG@10, breakdowns by folder, category and file type, latency; `--chunking`,
    `--tree-*`, `--file-vector`, `--size-penalty`, `--rerank`, `--rerank-fuse`. Caches embeddings in `.cache/eval/`
    (`--fresh` to re-time).
  - `api_eval.py`: scores each registry model through the app's real search (`--models`, `--w-kw`, `--extras`,
    `--max-chunks`).
  - `lab.py`: one change at a time, leave-one-member-out + bootstrap, logs to `.cache/lab/lab_log.jsonl`.
  - `index_bench.py`: indexing profiler (extraction per type, chunking, embedding per model, device and batch;
    `--cap`, `--int8`, `--limit-chunks`).
  - `beir.py` (SciFact, NFCorpus, FiQA), `orgsmith.py`, `financebench.py` (download test corpora into
    `datasets/`), `semantic_matching.py` (Kaggle known-item).
  - `evaluation/sample/`: 45-file corpus with 115 queries.
- `main.py`: toy embedding smoke test.

## Platform-specific parts

| Part | macOS | Windows | Linux |
|---|---|---|---|
| Date Added filter (`database._date_added`, lines 57-79) | `getattrlist` | creation time if Python reports it, else mtime | mtime |
| `/thumbnail`, Quick Look slides (`preview.thumbnail`, `quicklook_html`) | `qlmanage`, `sips` | returns nothing | returns nothing |
| Open With, app icons (`preview.open_with_apps`, `app_icon`) | LaunchServices via ctypes | not available | not available |
| `/open` (`preview.open_file`) | `open` | `os.startfile`, `explorer /select` | `xdg-open` |
| Folder watching | FSEvents | ReadDirectoryChangesW | inotify |

Mac-only parts switch themselves off instead of failing.

## Known limitations

- Piece locations are thrown away before indexing, so results cannot say which page or slide matched (MM-04).
- One `model_lock` serializes query encoding with background embedding (`server._encode`, lines 436-438;
  `ChromaIndex.embed`, line 525), so a search can wait for an embedding batch (MM-15).
- One model and one progress counter per index (`embedded_docs`, `total_chunks`), so there is no room for a second
  vector space such as pictures (MM-12).
- `onnx_encoder.CACHE_DIR` (line 12) is repo-relative, so a packaged build writes the ONNX cache inside the app
  bundle (MM-18).
- leaf-ir and the gte reranker run on PyTorch (leaf-ir is not in `ONNX_MODELS`; the reranker is a `CrossEncoder`,
  `database.py` lines 711-715). Dropping PyTorch is real work (MM-30).
- Port 8000 is hard-coded in `backend.rs` and the frontend (`App.tsx`, `vite.config.ts`).
- `StatusResponse.state` is documented as `idle | extracting | embedding | error`, but `reconcile` also sets
  `updating`.
- The `/preview` docstring lists five kinds; `preview.preview` also returns `html`.
- `mcp_server/server.py` describes an older API contract (`/index` returning `started`, state `idle|indexing`).
- Nothing reads images, audio or video. Scanned PDFs give no text.
- No tests and no CI yet (MM-03).

## Docs vs code

Where the old `CLAUDE.md` (before Dec 19) and other notes disagreed with the code:

| Old claim | What the code does |
|---|---|
| SQLite is the source of truth for file state | No SQLite. `manifest.json` plus Chroma. |
| `/search` k max 20 | `le=100` in `server.search` (line 444). The MCP tool caps at 20 itself. |
| `refinder/indexer.py` is meant to be called by the backend's worker | Only `evaluation/index_bench.py` imports it. |
| Default model is MiniLM (`embedder.DEFAULT_MODEL`) | App default is `bge-small` (`models.DEFAULT_MODEL`). |
| Harrier pipeline "not yet wired into the API" | Wired in: specs with `file_vector` and `reranker` use `_dense_ranking_plus`. |
| Status flow `queued -> extracting -> embedding -> ready` per file | One global state: `idle`, `extracting`, `embedding`, `updating`, `error`. |
| `FileState`, `ChunkRecord` with `file_id`, `content_hash`, `index_version` | Not implemented. Files are keyed by path and positional `doc_id`; no content hash. |
| Root `README.md` setup uses MiniLM via `main.py` | Still true for `main.py`, but the app uses `models.DEFAULT_MODEL`. |
