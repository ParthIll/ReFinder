# Shared formats (contract)

The team builds against this file. Backend, ML and frontend work can run in parallel as long as each side keeps
to it. Task MM-01. Written Dec 19, 2026.

Status labels used below:
- **Now**: in the code today.
- **MM-04**: being added now (keep piece locations; `match` with document locations).
- **Planned**: agreed here, not built yet. The task ID that builds it is given.

## 1. Piece

What an extractor returns: one piece per paragraph, slide, sheet tile, row, OCR line group or transcript passage.

```python
Piece(text, location, kind="text", asset=None)
```

| Field | Type | Meaning | Status |
|---|---|---|---|
| `text` | str | the piece's text, location labels removed | Now |
| `location` | dict | where the piece sits in its file (keys below) | Now in `refinder/extract.py`; dropped by the server until MM-04 |
| `kind` | str | where the text came from (values below) | Planned (MM-04 adds the field, MM-10 / MM-21 use it) |
| `asset` | str or None | content hash of a picture to embed: an image file, a video keyframe, an image inside a PDF or slide | Planned (MM-11, MM-13) |

### `kind` values

| Value | Text came from | Built in |
|---|---|---|
| `text` | the file's own text (default) | Now (implicit) |
| `ocr` | text read from an image, scanned page or video frame | MM-10, MM-11, MM-22 |
| `transcript` | speech in audio or video | MM-21 |
| `caption` | a description generated for a picture | later (Phase 4 or after) |

### `location` keys

Every key is optional except `piece`. Use only the keys that apply. All counts are 1-based unless noted.

| Key | Type | Unit and meaning | File types | Status |
|---|---|---|---|---|
| `piece` | int | order of the piece in its file, from 1 | all | Now |
| `page` | int | PDF page number, from 1 | pdf | Now |
| `paragraph` | int | paragraph number within the page, from 1 | pdf | Now |
| `slide` | int | slide number, from 1 | pptx | Now |
| `row` | int | line number in the file; the header is row 1, so data starts at 2 | csv, tsv | Now |
| `table` | int | table number in the document, from 1 | docx | Now |
| `sheet` | str | sheet name | xlsx | Now |
| `range` | str | A1-style cell range of the tile, e.g. `A1:F40` | xlsx | Now |
| `t_start`, `t_end` | float | seconds from the start of the recording | audio, video | Planned (MM-21, MM-22) |
| `bbox` | list of 4 floats | `[x0, y0, x1, y1]`, fractions 0-1 of the image, page or frame width and height, origin top-left | images, scanned pages, video frames | Planned (MM-10, MM-11) |
| `frame` | int | frame number in the video, from 0; always sent with `t_start` | video | Planned (MM-22) |

Rules:
- Never put location labels or file and folder names into `text`. They do not help the embedding model.
- A new key needs a change to this file first (see the last section).

## 2. Search result

`GET /search` returns `{"results": [...], "suggestion": str | null, "understood": [str]}`. `/similar` returns the
same shape.

### Fields that exist now (they do not change)

| Field | Type | Meaning |
|---|---|---|
| `path` | str | absolute path; the key the frontend uses for a file |
| `score` | float | 0-1 from rank fusion; 1 = literal match plus top ranks from both searches |
| `snippet` | str | up to 300 chars shown on the result row |
| `passage` | str | the matched chunk or paragraph, up to 3,000 chars, for highlighting in the preview |
| `chunk_id` | int or null | chunk ordinal of a meaning match; null for literal matches |
| `modified`, `added` | float | Unix seconds; `added` is macOS Date Added, else creation time |
| `size` | int | bytes |
| `type` | str | extension without the dot, e.g. `pdf` (`jpeg` reports as `jpg`, `markdown` as `md`) |

**Rule: existing fields keep their name, type and meaning.** New fields are added beside them, so the current UI
keeps working until the new result cards are ready.

### New fields

```json
{"path": "/Users/me/Lectures/week7.mp4", "score": 0.83, "type": "mp4", "snippet": "...", "passage": "...",
 "match": {"kind": "transcript", "t_start": 872.4, "t_end": 889.0},
 "thumb": "/thumbnail?path=...&t=872"}
```

| Field | Type | Meaning | Status |
|---|---|---|---|
| `match` | object or null | where in the file the result matched and how | MM-04 for documents; media keys Planned |
| `match.kind` | str | one of `text`, `ocr`, `transcript`, `visual`, `name` | MM-04 (`text`, `name`); `ocr` MM-11; `transcript` MM-21; `visual` MM-14 |
| `match.page`, `slide`, `paragraph`, `row`, `sheet`, `piece` | as in `location` | document location of the match | MM-04 |
| `match.t_start`, `t_end`, `frame` | as in `location` | moment in a recording | MM-21, MM-22 |
| `match.bbox` | as in `location` | region of the matched text or picture | MM-11, MM-17 |
| `thumb` | str or null | API path of a small image for the result row | Planned (MM-16, MM-17) |

`match.kind` values:

| Value | Meaning | Location keys sent |
|---|---|---|
| `text` | matched the file's own text | document keys |
| `ocr` | matched text read from an image or frame | `bbox`, plus `page` or `t_start`/`frame` if any |
| `transcript` | matched what was said | `t_start`, `t_end` |
| `visual` | matched what a picture looks like (picture vectors) | `bbox` or `t_start`/`frame` if known |
| `name` | matched only the file or folder name | none |

Rules:
- Send only the keys that apply. A client must ignore keys it does not know.
- A matched chunk can cover several pieces. `match` gives the location of its first piece. Adding a range (for
  example `page_end`) is a contract change.
- `match` is null when the backend cannot tell (for example a file found only by its whole-file vector).
- Mapping `caption` pieces to a `match.kind` is open. Decide it when captions are built.

## 3. `GET /status`

Fields now: `indexed_files`, `chunks`, `state` (`idle`, `extracting`, `embedding`, `updating`, `error`),
`embedded_chunks`, `total_chunks`, `error`, `folder`, `folders`, `whole_computer`, `file_types`, `model`. They do
not change.

Planned (MM-15): per-stage progress beside them.

```json
{"stages": {"text":   {"done": 2300, "total": 2810},
            "ocr":    {"done": 40,   "total": 512},
            "image":  {"done": 0,    "total": 512},
            "speech": {"done": 0,    "total": 12}}}
```

- `done` and `total` count files (for `speech`, files with audio).
- A stage that does not apply is left out. Stages run in this order: `text`, `ocr`, `image`, `speech`.
- `embedded_chunks` and `total_chunks` keep reporting the text stage, as now.

## 4. `GET /preview`

Kinds now: `pdf`, `docx`, `table`, `slides`, `html`, `text`.

Planned kinds (MM-17, MM-24): `image`, `audio`, `video`. Their payload is agreed between backend and frontend
owners in the PR that adds them, and written here then. `/raw` already serves byte ranges, so a player can seek.

## 5. File identity

- Now: a file's `doc_id` is its position in the manifest's `paths`. Ids are append-only. A deleted file is
  tombstoned; a changed file (new mtime or size) is tombstoned and re-added under a new id. Results do not expose
  `doc_id`; clients use `path`.
- Planned (MM-11, MM-15, MM-21): a file keeps its id while it gains pieces in later stages (first its name, then
  its text, then text read from images, then its transcript). Only a change to the file on disk gives it a new id.
- Derived text (OCR, transcripts, picture vectors) is cached by content hash, so a moved or renamed file is not
  processed again.

## Changing this contract

- Change it by a pull request that edits this file, in the same PR as the code or before it.
- The backend owner and the frontend owner of the affected part both review it. ML reviews changes to `Piece`.
- Additions are fine if old clients can ignore them. Renaming or removing a field needs a version plan in the PR.
