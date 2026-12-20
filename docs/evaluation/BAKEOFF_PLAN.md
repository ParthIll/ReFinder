# Bake-off plan (MM-08)

Picks the engine for each media part on our own files before anything ships. The keep rules below are written
**before any result**. Before each run, the owner copies the rules for that part into `evaluation/ITERATIONS.md`,
then adds the result table after.

Numbers marked [P] come from the project's own page (via `docs/research/2026-12-multimodal.md`). Estimates are
marked. Nothing here is measured on our files yet.

| Part | Task | Owner |
|---|---|---|
| Text in images | MM-10 | Sanjay |
| Speech to text and speech detection | MM-20 | Parth |
| Picture vectors | MM-13 | Parth |
| Video frames | MM-22 | Elliot |

## Machines

| Machine | Used for | Notes |
|---|---|---|
| 8 GB Apple Silicon Mac | the speed and memory numbers that decide; Mac-only engines | the smallest supported machine. Which Mac: open |
| Windows laptop | Windows speed; Windows built-in OCR | teammate to be named (see ROADMAP "Needs from Andrew") |
| This Linux machine | ONNX engines: correctness, accuracy, first speed check | its speeds do not count toward targets |
| Andrew's M5 Pro | optional reference | faster than the target machine; its speeds do not count toward targets |

## Test data (from `MULTIMODAL_TEST_SET.md`)

| For | Data | Labels |
|---|---|---|
| Text in images | 30 images: 10 screenshots, 8 handwritten or whiteboard, 8 scanned pages, 4 slide pictures (proposed mix) | transcript typed by one person, checked by a second |
| Text in images | `text-in-image` questions | file and `region` |
| Speech | 3 clips of 5 minutes: one clean lecture, one meeting with several speakers, one noisy or phone recording (proposed mix) | transcript typed by hand, checked by a second person against the audio. If a draft from an engine is corrected instead, note which engine: it may favour that engine |
| Speech | `said-in-recording` questions | file, `t_start`, `t_end` |
| Pictures | `looks-like` and `text-in-image` questions | file |
| Frames | `shown-in-video` questions | file, `t_start`, `t_end` |

## How each measurement is taken

| Measurement | Method |
|---|---|
| Word recall (OCR) | lowercase, strip punctuation, count words with repeats; recall = reference words found in the engine's output / reference words |
| WER (speech) | same normalisation; word error rate against the hand transcript |
| File Hit@1 / Hit@5 | through the app's real search (`evaluation.api_eval` path), leaf-ir + gte, reranker on |
| Moment within 30 s | hit if the top result is a correct file and its `match.t_start` is within 30 s of the labelled `t_start` |
| Seconds per item | wall time over the set / items, after one warm-up item; model load timed separately; median of 3 runs |
| Peak memory | maximum resident memory of the process (`/usr/bin/time -l` on Mac, `/usr/bin/time -v` on Linux, Task Manager peak working set on Windows) |
| Download size | bytes of model files fetched on first use |

## Keep rules (written Dec 19, 2026, before results)

| # | Rule |
|---|---|
| K1 | The default on every computer is the cross-platform ONNX engine for that part. |
| K2 | A Mac-only engine is added beside it only if it is **at least 2x faster on the 8 GB Mac** at equal or better accuracy. "Equal" means within 1 point on the part's main metric. |
| K3 | Within a family (same engine, different sizes or versions), pick the **smallest model within 1 point of the best** on the main metric. Smallest = download size; ties go to the faster one. |
| K4 | A pick must meet the speed and memory targets below on the 8 GB Mac and the Windows laptop. If no candidate does, nothing ships for that part and the target goes back to Andrew. |
| K5 | The existing 660 text questions must not drop beyond bootstrap noise: the team Hit@1 change, 90% cluster bootstrap (clusters = target file, as in `evaluation/lab.py`), must not lie wholly below 0. |
| K6 | The new question type beats today's behaviour (file name only) with a 95% interval above zero (ROADMAP keep-rule shape). |
| K7 | Every licence check below passes. |

Main metric per part: word recall (OCR), WER (speech, lower is better), `looks-like` Hit@1 (pictures),
`shown-in-video` Hit@1 (frames). One point = one percentage point.

Targets (from the plan, `docs/ROADMAP.md`):

| Target | 8 GB Mac | Windows laptop |
|---|---|---|
| Text read from images | >= 2 images/s | >= 1 image/s |
| Picture vectors | >= 15 images/s | >= 15 images/s |
| One hour of recording indexed | <= 5 min | <= 10 min |
| Memory while indexing / idle | <= 2 GB / <= 1 GB | not set |
| Search median, every lens on, also while indexing | <= 0.5 s | <= 0.5 s |

## 1. Text in images (MM-10)

| Candidate | Runs on | Known so far |
|---|---|---|
| Apple Vision, accurate, via `ocrmac` | Mac | 0 MB download; 0.21 s per image on an M3 Max [P] |
| Apple Vision, fast, via `ocrmac` | Mac | none |
| RapidOCR, PP-OCRv6 tiny | Mac, Windows, Linux (ONNX) | 0.22 s per image on a server CPU [P]; Apache-2.0 [P] |
| RapidOCR, PP-OCRv6 small | Mac, Windows, Linux (ONNX) | 0.61 s per image on a server CPU [P]; meant for scans and handwriting |
| Windows built-in OCR | Windows | none |

Measure: word recall on the 30 images (also split by item type), file Hit@1 on `text-in-image` questions,
seconds per image, peak memory, download size. Tall screenshots are cut into tiles first, the same for every
engine.

Results (fill in after the run):

| Engine | Machine | Word recall | `text-in-image` Hit@1 | s / image | Peak memory | Download | Keep? |
|---|---|---|---|---|---|---|---|
| Vision accurate | 8 GB Mac | | | | | 0 MB | |
| Vision fast | 8 GB Mac | | | | | 0 MB | |
| PP-OCRv6 tiny | 8 GB Mac | | | | | | |
| PP-OCRv6 small | 8 GB Mac | | | | | | |
| PP-OCRv6 tiny | Windows | | | | | | |
| PP-OCRv6 small | Windows | | | | | | |
| Windows OCR | Windows | | | | | 0 MB | |

## 2. Speech to text and speech detection (MM-20)

| Candidate | Runs on | Known so far |
|---|---|---|
| Parakeet TDT 0.6B v2, int8, via `onnx-asr` | Mac, Windows, Linux (ONNX) | 30x real time on a desktop CPU [P] (version not stated) |
| Parakeet TDT 0.6B v3, int8, via `onnx-asr` | Mac, Windows, Linux (ONNX) | as above |
| Parakeet TDT 0.6B via FluidAudio | Mac (Neural Engine) | 146x real time on an M4 Pro [P]; needs a small Swift helper |
| Apple SpeechAnalyzer | Mac | none; which macOS versions have it (check) |
| Whisper small | Mac, Windows, Linux | reference only; not a candidate to ship |
| Silero VAD (speech detection, used with all) | all | MIT [P]; 1 hour scanned in about 3 s [P] |

Measure: WER on the 3 clips; moment within 30 s on `said-in-recording` questions; minutes to index 1 hour; peak
memory; download size. Speech detection: WER on one 30-60 min recording with and without cutting at pauses
(Parakeet's error rises from 4% to 16% on uncut 60-minute files [P]), and words output on silence or music.

Results:

| Engine | Machine | WER clip 1 / 2 / 3 | Moment within 30 s | min per hour | Peak memory | Download | Keep? |
|---|---|---|---|---|---|---|---|
| Parakeet v2 onnx-asr | 8 GB Mac | | | | | | |
| Parakeet v3 onnx-asr | 8 GB Mac | | | | | | |
| Parakeet FluidAudio | 8 GB Mac | | | | | | |
| SpeechAnalyzer | 8 GB Mac | | | | | 0 MB | |
| Whisper small (reference) | 8 GB Mac | | | | | | n/a |
| Parakeet v2 onnx-asr | Windows | | | | | | |
| Parakeet v3 onnx-asr | Windows | | | | | | |

| Speech detection | WER long file | Words on silence or music | Scan time per hour |
|---|---|---|---|
| Silero on | | | |
| Silero off | | | n/a |

## 3. Picture vectors (MM-13)

| Candidate | Known so far |
|---|---|
| SigLIP 2 ViT-B/16, 224 px | about 750 MB at half precision; 5.8 ms per image on a desktop CPU; COCO 52.1 [P]; both halves loaded take about 3 GB [P] |
| SigLIP v1 B/16, 224 px | about 410 MB; 3 recall points below SigLIP 2 [P] |
| PE-Core B/16 | COCO 50.9 [P] |

All run through ONNX on every machine, so they form one family (K3). The image half and the text half are timed
and measured separately: the image half loads while indexing, the text half only when a search needs it.

Measure: file Hit@1 and Hit@5 on `looks-like` questions (picture ranking fused with text search, and picture
alone), `text-in-image` Hit@1 with and without fusion, images per second, peak memory of each half, download size.

Extra gate (ROADMAP decision gates): picture vectors are kept only if fused search beats text-only on `looks-like`
questions without lowering `text-in-image` questions.

Results:

| Model | Machine | `looks-like` Hit@1 / Hit@5 fused | alone | `text-in-image` Hit@1 change | images/s | Memory image / text half | Download | Keep? |
|---|---|---|---|---|---|---|---|---|
| SigLIP 2 B/16 | 8 GB Mac | | | | | | | |
| SigLIP v1 B/16 | 8 GB Mac | | | | | | | |
| PE-Core B/16 | 8 GB Mac | | | | | | | |
| best of above | Windows | | | | | | | |

## 4. Video frames (MM-22)

| Candidate | Known so far |
|---|---|
| Keyframes only, shrunk to a small grey image, keep a frame only if it differs from the last kept one | about 100x faster than decoding every frame (estimate) |
| One frame every 2 s | none |

Both feed the same text reader (part 1 pick) and picture model (part 3 pick). Frame rule (written now): keyframes
only is the default; the 2 s interval replaces it only if it gains more than 1 point of `shown-in-video` Hit@1
and still meets the 1-hour target. Screen recordings with few keyframes are reported apart; full scene detection
is their fallback (plan).

Results:

| Method | Machine | Frames kept per hour | min per hour (frames only) | `shown-in-video` Hit@1 | Moment within 30 s | Keep? |
|---|---|---|---|---|---|---|
| Keyframes + drop | 8 GB Mac | | | | | |
| Every 2 s | 8 GB Mac | | | | | |
| Keyframes + drop | Windows | | | | | |
| Every 2 s | Windows | | | | | |

## Licence checks (must pass before a pick ships)

| Item | Check | Passes if |
|---|---|---|
| Parakeet TDT 0.6B v2 / v3 | model pages disagree on the wording: read the licence file itself, for the original weights and for the int8 ONNX copy `onnx-asr` downloads | a licence that allows shipping the weights (listed as CC-BY-4.0, check), with the attribution it asks for in the app |
| FFmpeg used by PyAV | the common PyAV wheels include GPL parts (plan) | the shipped build is LGPL and decode-only, or the operating system's decoder is used instead |
| SigLIP 2 | Apache-2.0 code, CC-BY-4.0 weights [P] | the app's licences screen credits Google with the licence and a link; the ONNX export keeps the licence file |
| SigLIP v1, PE-Core | not yet read | checked like SigLIP 2 before either can be picked |
| RapidOCR, PP-OCRv6 | Apache-2.0 [P] | notice included in the app |
| Silero VAD | MIT [P] | notice included |
| `ocrmac`, FluidAudio, `onnx-asr` | not yet read | read before the engine ships |
| Whisper small | reference only | not shipped |

## Open

- Which 8 GB Apple Silicon Mac runs the speed tests. Andrew's M5 Pro is faster than the target machine.
- Which teammate's Windows laptop is used.
