# Text in Images Implementation Plan (Phase 1, part A: MM-10, MM-11)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Screenshots, photos, scanned PDF pages and pictures inside PDFs, slides and Word files become searchable by
the text in them, and a result says where that text was (page, slide, image, box).

**Architecture:** Image files are indexed by name at once (stage 1, no text). After text embedding finishes, a
background pass reads text from every image (OCR) and re-adds each file with extra `kind="ocr"` pieces through the
existing `ChromaIndex.apply_changes`, the same path a changed file takes; the normal embed thread then embeds the new
pieces. Results are cached by file content, so nothing is read twice.

**Tech Stack:** Python 3.12+, Pillow, pypdf, python-pptx, python-docx (all installed), `rapidocr` (PP-OCRv6 models,
ONNX Runtime, every OS), `ocrmac` (Apple Vision, macOS only), pytest.

**Spec:** `docs/ROADMAP.md` (Phase 1, MM-10, MM-11), `docs/CONTRACTS.md`, `docs/evaluation/BAKEOFF_PLAN.md`,
`docs/research/2026-12-multimodal.md` ("Model for each part", licences). Plans for the rest of Phase 1 come after
this one: picture vectors (MM-12..MM-14), background stages and search not waiting (MM-15), app screens (MM-16,
MM-17), release (MM-18).

## Global Constraints

- Everything runs on the computer. After the first model download, no network use.
- Default engine everywhere: RapidOCR with PP-OCRv6 through ONNX Runtime. Apple Vision is used on macOS only if the
  bake-off shows it at least 2x faster at equal or better word recall (keep rule in `BAKEOFF_PLAN.md`).
- Drop OCR lines with score below 0.5. Skip images whose shorter side is under 100 px inside documents and under
  30 px for image files. Dedupe identical images within one file by content hash.
- Do not edit `refinder-extractors/` (kept unmodified) or `refinder/indexer.py` (ask Andrew first).
- Do not embed file or folder names into chunk text.
- Existing result fields do not change; new information goes in `match`.
- Tests never download a model: they use `FakeOcrEngine`. Real-engine tests are marked `ocr_model` and run in one
  separate CI job.
- Ranking of text-only files must not change (existing tests and `tests/test_locations.py` stay green).
- Setting `REFINDER_OCR=0` turns the background pass off.

## Review Focus

1. A phone photo stored sideways (EXIF rotation): text is read upright. Test in Task 2.
2. A tall full-page screenshot (e.g. 1200 x 9000 px): small text survives because the image is cut into tiles, not
   shrunk to 2000 px. Test in Task 2.
3. A folder holding only photos (no text anywhere): indexing does not crash, files are found by name. Test in Task 5.
4. A broken or unreadable image file: that image is skipped, the rest of the file and the folder still index. Test
   in Task 3.
5. A file edited after it was read: it is read again; an unchanged file moved to another folder is not (cache by
   content). Test in Task 6.

---

### Task 1: OCR engine interface and RapidOCR engine

**Files:**
- Create: `refinder/media/__init__.py` (empty), `refinder/media/ocr.py`
- Create: `tests/test_ocr_engine.py`
- Modify: `requirements.txt` (add `rapidocr` and `pillow`), `pytest.ini` (marker `ocr_model`), `tests/conftest.py`
  (fixture `fake_ocr`)

**Interfaces:**
- Produces:
  - `OcrLine(text: str, box: tuple[float, float, float, float], score: float)`: frozen dataclass; box is
    (left, top, right, bottom) in pixels of the image passed in.
  - `class OcrEngine(Protocol): name: str; def read(self, image: PIL.Image.Image) -> list[OcrLine]`
  - `RapidOcrEngine(model: str = "small")`, `name == "rapidocr-ppocrv6-small"`; `model` is `"tiny"` or `"small"`.
  - `get_engine(name: str | None = None) -> OcrEngine`: `None` reads `REFINDER_OCR_ENGINE`, default `"rapidocr"`;
    `"vision"` is added in Task 7. Cached per name.
  - `tests/conftest.py`: `FakeOcrEngine(texts: dict[str, list[OcrLine]])`, which returns lines by the image's
    `info["fake_key"]` (tests set it), else `[]`, and counts calls in `.calls`; fixture `fake_ocr` monkeypatches
    `refinder.media.ocr.get_engine` to return one.

- [ ] **Step 1:** Write `test_rapidocr_box_and_score_shape`: mark `ocr_model`. Draw "Quarterly zebra report" in black
  on a 900x200 white `PIL.Image` (default font, size via `ImageFont.load_default(size=48)`), `read` it, and assert some
  line's lowercased text contains "zebra", `0 <= box[0] < box[2] <= 900`, and `0.5 <= score <= 1`.
- [ ] **Step 2:** Write `test_get_engine_default_and_cache`: with `REFINDER_OCR_ENGINE` unset, `get_engine()` returns
  a `RapidOcrEngine` and the same object twice (construct with a monkeypatched `RapidOCR` class so no model loads).
- [ ] **Step 3:** Run `python -m pytest tests/test_ocr_engine.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Implement `refinder/media/ocr.py`. `RapidOcrEngine` builds `rapidocr.RapidOCR(params={...})`
  lazily with PP-OCRv6 det/rec of the chosen size, `Global.log_level: "warning"`, onnxruntime
  `intra_op_num_threads` = `max(1, os.cpu_count() // 2)`; `read` converts the image to RGB numpy, calls the engine,
  and maps `boxes` (4-point polygons) to axis-aligned boxes. Model files go under
  `$REFINDER_DATA_DIR/models/ocr` when that is set (`Global.model_root_dir`), else RapidOCR's default.
- [ ] **Step 5:** Add the `ocr_model` marker to `pytest.ini` and change `addopts` to
  `-q -m "not ocr_model"` (CI already passes `-m "not slow"`; make it `-m "not slow and not ocr_model"`), and a CI job `ocr-model` (ubuntu only) that runs `python -m pytest -m ocr_model`.
- [ ] **Step 6:** Run `python -m pytest tests/test_ocr_engine.py -v -m "ocr_model or not ocr_model"`. Expected: PASS
  where RapidOCR's model host is reachable; here, the `ocr_model` test needs `www.modelscope.cn` allowed (see Needs).
- [ ] **Step 7:** Commit: `MM-10: OCR engine interface and RapidOCR (PP-OCRv6) engine`.

### Task 2: Image preparation, tiling and line grouping

**Files:**
- Modify: `refinder/media/ocr.py`
- Create: `tests/test_ocr_text.py`

**Interfaces:**
- Consumes: `OcrLine`, `OcrEngine` (Task 1).
- Produces:
  - `prepare(image: PIL.Image.Image) -> PIL.Image.Image`: EXIF rotation applied, RGB.
  - `tiles(image) -> list[tuple[PIL.Image.Image, int]]`: (tile, top offset in px). One tile unless
    height > 2.5 x width; then tiles of height 1.5 x width, overlapping 10%.
  - `read_image(image, engine: OcrEngine) -> list[tuple[str, tuple[float, float, float, float]]]`: paragraphs as
    (cleaned text, box normalized to 0-1 of the whole image), top to bottom. Lines from overlapping tiles that repeat
    (same text, boxes overlapping) are kept once. Lines with score < 0.5 dropped.
  - `clean(text: str) -> str`: NFKC, drop control characters, rejoin "exam-\nple", drop lines with fewer than 2
    letters or digits or under half alphanumeric (rules from `git show a37f911:refinder-extractors/extractors/ocr.py`,
    `_clean_ocr`).

- [ ] **Step 1:** Write tests with `FakeOcrEngine` (no model):
  - `test_exif_rotation_applied`: a 200x100 image saved as JPEG with EXIF orientation 6 comes out of `prepare` as
    100x200.
  - `test_tall_screenshot_is_tiled`: `tiles` of a 1200x9000 image gives 6 tiles of height 1800 with tops
    `[0, 1620, 3240, 4860, 6480, 7200]` (last tile clamped to the bottom).
  - `test_lines_grouped_into_paragraphs`: three lines at y 10, 40, 70 (height 20) and two at y 300, 330 become two
    paragraphs, joined with "\n", boxes normalized (first paragraph's top == 10 / image height).
  - `test_low_score_lines_dropped`: a line with score 0.4 is not in the output.
  - `test_overlap_duplicates_kept_once`: the same line returned by two overlapping tiles appears once.
  - `test_clean_rules`: `clean("exam-\nple\n~~ |\nTotal: $1,450")` == `"example\nTotal: $1,450"`.
- [ ] **Step 2:** Run `python -m pytest tests/test_ocr_text.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Paragraph break when the vertical gap between consecutive lines exceeds 1.5 x the median
  line height of the image; lines sorted by top, then left.
- [ ] **Step 4:** Run `python -m pytest tests/test_ocr_text.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit: `MM-10: image preparation, tiling and paragraph grouping for OCR`.

### Task 3: Where images come from in each file type

**Files:**
- Create: `refinder/media/images.py`, `tests/test_images.py`

**Interfaces:**
- Produces:
  - `IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"})`
  - `OCR_SUFFIXES = IMAGE_SUFFIXES | {".pdf", ".pptx", ".docx"}`
  - `images_in(path: Path) -> Iterator[tuple[dict, PIL.Image.Image]]`: location and image, in file order. Image
    files: `{}` (one image; first frame of a GIF). PDF: `{"page": n, "image": k}` from `pypdf` `page.images`.
    PPTX: `{"slide": n, "image": k}` from picture shapes. DOCX: `{"image": k}` from the document's inline images.
    Skips images under the size limits (Global Constraints) and repeats within the file (sha256 of pixels).
    An image that fails to decode is logged at debug level and skipped.

- [ ] **Step 1:** Write tests that build files on the fly in `tmp_path` (Pillow draws the pictures):
  - `test_image_file_yields_one_image` (PNG) and `test_tiny_image_file_skipped` (20x20 PNG yields nothing).
  - `test_scanned_pdf_pages`: a 2-page PDF made with `Image.save(..., save_all=True, append_images=[...])` yields
    locations `[{"page": 1, "image": 1}, {"page": 2, "image": 1}]`.
  - `test_pptx_pictures_by_slide`: 2 slides, one picture on slide 2 (python-pptx `add_picture`) yields
    `[{"slide": 2, "image": 1}]`.
  - `test_docx_images_numbered`: two different pictures and one repeat yield `[{"image": 1}, {"image": 2}]`.
  - `test_broken_image_skipped`: a PNG file of random bytes yields nothing and raises nothing.
- [ ] **Step 2:** Run `python -m pytest tests/test_images.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `images_in`.
- [ ] **Step 4:** Run `python -m pytest tests/test_images.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit: `MM-11: list the images inside image files, PDFs, slides and Word files`.

### Task 4: OCR pieces for a file, cached by content

**Files:**
- Create: `refinder/media/ocr_pieces.py`, `tests/test_ocr_pieces.py`

**Interfaces:**
- Consumes: `images_in` (Task 3), `prepare`, `read_image`, `get_engine` (Tasks 1-2), `Piece` (`refinder/extract.py`).
- Produces: `ocr_pieces(path: Path, engine: OcrEngine, cache_dir: Path) -> list[Piece]`: one `Piece` per paragraph,
  `kind="ocr"`, `location = {**image_location, "bbox": [l, t, r, b]}` (4 floats, rounded to 4 places; `piece` is
  filled in by the caller). Cache file `cache_dir / f"{sha256(file bytes)[:24]}-{engine.name}.json"` holds the
  pieces as JSON; a hit does not open the image. An empty result is cached too.

- [ ] **Step 1:** Write tests with `FakeOcrEngine`:
  - `test_pieces_have_kind_and_bbox`: a PNG whose fake text is "Midterm 2 in room GDC 2.216" gives one piece with
    `kind == "ocr"` and a 4-number `bbox` inside [0, 1].
  - `test_cache_hit_skips_engine`: second call on the same bytes under a different path makes `engine.calls` stay at
    1.
  - `test_changed_file_read_again`: rewriting the PNG with different pixels makes `engine.calls` reach 2.
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run, expect PASS.
- [ ] **Step 5:** Commit: `MM-11: OCR pieces per file with a content-hash cache`.

### Task 5: Image files in the index, `kind` in results, image type hints

**Files:**
- Modify: `refinder/extract.py`, `evaluation/server.py` (`_extract`, `index_folder`), `evaluation/database.py`
  (`compact_locations`, `_match`, `_set_keyword`), `evaluation/query_meta.py` (`TYPE_PHRASES`, `TYPE_LABELS`)
- Test: `tests/test_image_files.py`

**Interfaces:**
- Consumes: `IMAGE_SUFFIXES` (Task 3).
- Produces:
  - `LOCAL_EXTRACTORS` maps every `IMAGE_SUFFIXES` entry to a function returning `[]` (found by name at once).
  - `stored_location(piece: Piece) -> dict` in `refinder/extract.py`: `piece.location` plus `"kind"` when
    `piece.kind != "text"`. `server._extract` and `index_folder` store `stored_location(p)` instead of `p.location`.
  - `_match` takes `kind` from the stored location (default `"text"`), so an OCR hit returns
    `{"kind": "ocr", "page": 2, "image": 1, "bbox": [...]}`.
  - `_set_keyword` handles a corpus whose every text is empty (bm25s raises `max() iterable argument is empty`
    today): keyword scores are all zero and name matching still works.
  - Query hints: "screenshot", "screenshots", "photo", "photos", "picture", "pictures", "image", "images" map to
    `IMAGE_SUFFIXES`.

- [ ] **Step 1:** Write tests using the `client` fixture:
  - `test_folder_of_only_photos_indexes`: a folder with `beach_trip.jpg` and `dog.png` (no text) indexes, and
    `/search?q=beach trip` returns `beach_trip.jpg` first with `match.kind == "name"`.
  - `test_image_type_hint`: with a PDF and a PNG both named `syllabus`, `/search?q=syllabus screenshot` ranks the
    PNG first.
  - `test_stored_location_kind`: `stored_location(Piece("x", {"piece": 1}, kind="ocr"))["kind"] == "ocr"` and a
    text piece has no `"kind"` key.
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run the whole suite `python -m pytest -q`,
  expect PASS (text ranking unchanged).
- [ ] **Step 5:** Commit: `MM-11: image files indexed by name; ocr kind in match; image type hints`.

### Task 6: Background OCR pass

**Files:**
- Create: `evaluation/ocr_stage.py`, `tests/test_ocr_stage.py`
- Modify: `evaluation/server.py` (`_embed_in_background`, `StatusResponse`, `/status`), `evaluation/database.py`
  (manifest key `ocr_done`, kept by `load`/`_write_manifest`)

**Interfaces:**
- Consumes: `ocr_pieces` (Task 4), `stored_location` (Task 5), `ChromaIndex.apply_changes(added, removed)`,
  `ChromaIndex.manifest`, `ChromaIndex.generation`, `Cancelled` (`evaluation/database.py`).
- Produces:
  - `run(store: ChromaIndex, engine: OcrEngine, generation: int, cache_dir: Path,
    on_progress: Callable[[int, int], None] | None = None) -> int`: number of files that gained text. Candidates:
    live (not deleted) files with suffix in `OCR_SUFFIXES` whose `[path, mtime, size]` is not in
    `manifest["ocr_done"]`. Smallest files first. Every 20 files, files with new pieces are re-added in one
    `apply_changes` call as `(root index, path, old texts + ocr texts, old locations + ocr locations)` with
    `piece` numbers continuing after the file's own pieces, and their old ids removed; every processed file goes
    into `ocr_done`. Raises `Cancelled` when `store.generation != generation` between batches.
  - `server._embed_in_background`: after `store.embed` returns, unless `REFINDER_OCR == "0"`, set `index_state` to
    `"reading_images"` (the frontend shows it like `"embedding"`; Jishnu adds the label in MM-16), call `ocr_stage.run(...)` with `cache_dir = data dir / "ocr_cache"`, and if it returns > 0 start
    embedding again (which then runs OCR again and finds nothing new).
  - `/status` gains `ocr: {"done": int, "total": int} | None`.
  - Contract change in `docs/CONTRACTS.md`: a file that gains OCR pieces gets a new id (tombstone + re-add, as for
    a changed file); the planned "keeps its id" rule moves to MM-12.

- [ ] **Step 1:** Write tests with `FakeOcrEngine` through the `client` fixture:
  - `test_screenshot_found_by_its_text`: index a folder with `IMG_0412.png` (fake text "Midterm 2 is in GDC 2.216")
    and a text file; after `wait_idle`, `/search?q=midterm room GDC` returns `IMG_0412.png` first, `match.kind ==
    "ocr"`, `match` has `bbox`.
  - `test_scanned_pdf_page_found`: a 2-page image-only PDF with fake text on page 2 returns `match.page == 2`.
  - `test_ocr_runs_once`: indexing, then restarting the backend and waiting idle, leaves `engine.calls` unchanged.
  - `test_edited_image_read_again`: after the watcher sees new pixels in the PNG, its new fake text is searchable.
  - `test_ocr_off`: with `REFINDER_OCR=0`, `engine.calls == 0` and the PNG is still found by name.
  - `test_status_reports_ocr_progress`: `/status` during the pass has `ocr.total == 2`.
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run `python -m pytest -q`, expect PASS.
- [ ] **Step 5:** Update `docs/CONTRACTS.md` (`match.kind "ocr"`, `bbox`, `/status.ocr`, id change) and
  `docs/ARCHITECTURE.md` (the OCR pass). Commit: `MM-11: background OCR pass; screenshots and scanned pages
  searchable by their text`.

### Task 7: Apple Vision engine (macOS)

**Files:**
- Modify: `refinder/media/ocr.py` (`VisionEngine`, `get_engine("vision")`), `requirements.txt`
  (`ocrmac; sys_platform == "darwin"`)
- Test: `tests/test_ocr_engine.py`

**Interfaces:**
- Produces: `VisionEngine(level: str = "accurate")`, `name == "apple-vision-accurate"`; `read` returns `OcrLine`s
  with boxes converted from Vision's normalized bottom-left origin to pixels top-left. `get_engine("vision")` on
  non-macOS raises `RuntimeError("Apple Vision needs macOS")`.

- [ ] **Step 1:** Write `test_vision_reads_text` (skip unless `sys.platform == "darwin"`; GitHub's macOS runner has
  Vision): same drawn image as Task 1, assert "zebra" is read and the box's top is above its bottom.
- [ ] **Step 2:** Run on CI macOS, expect FAIL. **Step 3:** Implement with `ocrmac.ocrmac.OCR(image,
  recognition_level=level).recognize()`. **Step 4:** CI macOS PASS.
- [ ] **Step 5:** Commit: `MM-10: Apple Vision OCR engine for macOS`.

### Task 8: OCR bake-off script

**Files:**
- Create: `evaluation/ocr_bakeoff.py`
- Modify: `docs/evaluation/BAKEOFF_PLAN.md` (how to run it)

**Interfaces:**
- Consumes: `get_engine`, `prepare`, `read_image`.
- Produces: `python -m evaluation.ocr_bakeoff --images DIR --transcripts CSV --engines rapidocr-tiny rapidocr-small
  vision` prints per engine: images, median and p90 seconds per image, word recall against the hand transcripts
  (CSV columns `file,transcript`; recall = share of transcript words, lowercased, found in the OCR words), peak
  memory, and writes `evaluation/results/ocr_bakeoff_<timestamp>/summary.json`.

- [ ] **Step 1:** Write `tests/test_ocr_bakeoff.py::test_word_recall` for the recall helper:
  `word_recall(transcript="Total due $1,450 by May", ocr="total due 1,450 may") == 0.8` (4 of 5 transcript words; "$" stripped).
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run, expect PASS; run the script once on
  three generated images with `rapidocr-small` and check the table prints.
- [ ] **Step 5:** Commit: `MM-10: OCR bake-off script`.

---

## Needs from Andrew

- Allow `www.modelscope.cn` in the ReFinder cloud environment (one approval prompt): RapidOCR downloads its PP-OCRv6
  models from there. Without it, Tasks 1, 7 and 8 run their real-engine checks only in CI and on his Mac.
- The bake-off on the 8 GB Mac and a Windows laptop (`BAKEOFF_PLAN.md`) decides Apple Vision vs RapidOCR on Mac and
  tiny vs small; this plan ships RapidOCR small as the default until then.

## Verification (whole plan)

- `python -m pytest -q` green here; CI green on Linux, macOS, Windows, plus the `ocr-model` job.
- By hand, with the real engine: index a folder of 20 real screenshots and a scanned PDF through
  `uvicorn evaluation.server:app`, search for a phrase seen in one screenshot, and check it comes first with
  `match.kind == "ocr"` and a sensible `bbox`.
- Text-only accuracy unchanged: `api_eval --models leaf-ir` on sample and OrgSmith gives the same Hit@1 as the
  Dec 19 baseline (those sets hold few images).
