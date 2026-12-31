# Research: multimodal search, Dec 2026

Five research agents ran on Dec 19, 2026, followed by three targeted checks. This page summarizes what they found
and is the input to `ROADMAP.md` and decisions 0001-0004.

**Read this first.** Many sites were blocked for the agents, so several figures came from search-engine summaries,
not from the original page. Those are unverified. Markers used on this page:
- **[P]**: read from the project's own page, licence file or results file.
- **(check)**: not confirmed from the original source. Confirm in Phase 0 before relying on it.
- **estimate**: worked out by us from other numbers, not measured.

Nothing here has been measured on our files yet. The Phase 0 bake-off (MM-08) replaces every speed and accuracy
figure with a number from the 8 GB Mac and a Windows laptop.

## 1. Competitors

| Product | What it does | Status | Confidence |
|---|---|---|---|
| macOS 27 Spotlight | rebuilt index; Siri answers over files, Mail, Messages and Photos | shipped Sept 2026 | reviews and Apple pages; details below |
| Windows Recall | opt-in screen snapshots, searchable later, on Copilot+ PCs | shipping | (check) current state |
| Windows semantic indexing | natural-language file and photo search on Copilot+ PCs | shipping on those PCs | (check) which file types and how deep |
| Cluely | cloud meeting overlay; cheating reputation | CEO admitted publicly lying about revenue numbers (Mar 2026) | news report |
| Rewind / Limitless | always-on recording and recall | shut down after Meta bought Limitless (Dec 2025) | news report |
| Screenpipe | records screen and audio on the computer, turns them into text (OCR, transcripts) and searches that | active, open source | (check) |
| Fenn | Mac app for local search inside files | active | (check) which file types, how it ranks |
| DEVONthink | Mac document manager with its own search and AI features | active | (check) what runs locally |
| Immich | self-hosted photo library; search by picture meaning and by text in images | active, open source | [P] its search docs |

**macOS 27 Spotlight, what is confirmed and what is not**

| Confirmed (reviews, Apple pages) | Not confirmed |
|---|---|
| rebuilt index, shipped Sept 2026 | a meaning-based index over the contents of any file |
| Siri answers over files, Mail, Messages, Photos | showing the exact passage that matched |
| a Spotlight tool for developers (WWDC26 session 246) | searching recordings by what was said |
| heavy requests can go to Apple's or Google's servers | how it ranks; how long the first index takes (reported: several nights plugged in, (check)) |

What this means for us:
- Email is less unique, since Siri now covers Mail.
- Recordings and "show me the exact spot" are more unique.
- Do not brand ReFinder as Cluely-like.
- Always-on capture (Rewind, Screenpipe, Recall) is the riskiest path: recurring permission prompts, no Mac App
  Store, battery and disk cost, consent law. A one-off "look at this window now" hotkey avoids most of that.
- The cheapest way in, used by Immich and Screenpipe: turn media into text with a location, then add a separate
  picture-meaning index for photos with no text.

## 2. Model for each part

Rule: the default on every computer is the cross-platform ONNX engine. A Mac-only engine is added behind the same
interface only when it is at least 2x faster on the 8 GB Mac at equal or better accuracy.

| Part | Mac pick | Windows pick | Licence | Why |
|---|---|---|---|---|
| Read text in images | Apple Vision, accurate mode, via `ocrmac` (0 MB; 0.21 s per image on an M3 Max [P]) | RapidOCR with PP-OCRv6: "tiny" for bulk (0.22 s on a server CPU [P]), "small" for scans and handwriting (0.61 s [P]) | Vision: part of macOS. PP-OCRv6 and RapidOCR: Apache-2.0 [P] | Vision about 3-5x faster on a Mac (estimate) with no download; PP-OCRv6 is the newest PaddleOCR and runs on the ONNX Runtime we already ship |
| Speech to text | Parakeet TDT 0.6B on the Neural Engine via FluidAudio (146x real time on an M4 Pro [P]); fallback: Windows pick | Parakeet TDT 0.6B int8 via `onnx-asr` (30x real time on a desktop CPU [P]) | CC-BY-4.0, confirmed from the model card Dec 19 [P] | about 2% error on clean speech [P]; word timestamps; invents less text on silence than Whisper |
| Speech detection | Silero VAD (1 hour scanned in about 3 s [P]) | same | MIT [P] | skips silence and music; cuts long files at pauses, which matters because Parakeet's error rises from 4% to 16% on uncut 60-minute files [P] |
| Video frames | decode keyframes only, shrink to a small grey image, keep a frame only if it differs from the last kept one | same | depends on the FFmpeg build (see open checks) | about 100x faster than decoding every frame (estimate); one frame per slide is what we want |
| Picture meaning | SigLIP 2 ViT-B/16 at 224 px via ONNX (about 750 MB at half precision; 5.8 ms per image on a desktop CPU [P]). On 8 GB machines: SigLIP v1 B/16 (about 410 MB, 3 recall points lower [P]) | same | Apache-2.0 code, CC-BY-4.0 weights [P]: credit Google in the app | best measured accuracy at its size (COCO 52.1 [P]; Immich recall 84.9 [P]); larger models add under 1 point for 5-9x the time [P]. PE-Core B/16 (COCO 50.9 [P]) stays in the bake-off |
| Text search | leaf-ir + gte reranker, as today | same | see model cards | measured: team Hit@1 0.652, 187 chunks/s on CPU (`evaluation/ITERATIONS.md`) |

Memory note: SigLIP 2 with both halves loaded takes about 3 GB [P], so the image half loads only while indexing and
the text half only when a search needs it.

## 3. Ruled out

| Model or tool | Why |
|---|---|
| Apple MobileCLIP v1 and v2 | Apple changed both model licences to research-only in Aug 2025 [P] (LICENSE_MODELS, commit e15d36e). Sanjay's reverted image commit used MobileCLIP2, so that model cannot ship (his image clean-up steps can be reused) |
| Apple FastVLM | research-only licence [P] |
| jina-clip-v2 | non-commercial licence |
| nomic vision embeddings | licence non-commercial or unclear (check) |
| Mistral Clipstral | 1.2B, too heavy for an 8 GB laptop |
| Surya OCR | model weights licence limits commercial use (check exact terms) |
| Tesseract | weak on handwriting |
| Vision-language readers | about 30 s per page on a CPU (estimate); only as an optional "deep read" of one scanned PDF |
| Whisper large-v3-turbo | 4-5x real time on a desktop CPU [P]: too slow for a laptop. Whisper small stays as a reference in the bake-off |
| Moonshine | no published speed |
| Large 2026 speech models | no laptop numbers yet |
| Full scene detection | decodes every frame; only a fallback for screen recordings with few keyframes |

## 4. Indexing time compared with documents

Documents today, on Andrew's M5 Pro: a 14,000-file folder is searchable by keyword in about 20 s and fully embedded
in about 3 minutes on CPU (leaf-ir; `evaluation/ITERATIONS.md` gives the 3 min estimate from chunk counts). Roughly
0.01 s per file. Every media row below is an estimate.

| Type | Per item, 8 GB Mac | Per item, Windows laptop | In real terms | vs one document |
|---|---|---|---|---|
| Document (today) | 0.01 s | 0.02-0.04 s (estimate) | 14,000 files in about 3 min on the Mac | 1x |
| Image: read text | 0.3-0.6 s (from 0.21 s on M3 Max [P]) | 0.4-2 s (from 0.22-0.61 s server CPU [P]) | 1,000 screenshots: 5-10 min Mac, 7-30 min Windows | about 30-100x |
| Image: picture vector | 0.03-0.06 s (from 5.8 ms desktop CPU [P], plus decoding) | 0.05-0.1 s | 1,000 images in about 1 min; 30,000 photos in 15-40 min | about 3-10x |
| Audio, per hour | 1-2 min Neural Engine; 4-8 min ONNX fallback | 4-6 min (from 30x desktop CPU [P]) | 40-hour semester of lectures: about 1 h Mac, 3-4 h Windows, once | 1 hour ≈ 10,000-30,000 documents |
| Video, per hour | audio time + about 0.5 min for frames | audio time + about 0.5-1 min | 1-hour lecture video: 2-3 min Mac, 6-7 min Windows | same as audio |

What keeps this acceptable: documents are always done first, media fills in behind with its own progress bar,
results are cached by content hash, and the stage can be paused or limited to plugged-in time.

## 5. Distribution

- **Signed, notarized DMG first.** About 1 week of work (estimate) plus $99 a year for the Apple Developer
  Program. Every binary inside a Tauri + PyInstaller bundle has to be signed before notarizing; one write-up of
  doing this for the same stack is in Sources (read before MM-18).
- **Mac App Store later, if ever.** The sandbox is hard for a bundled Python backend, and it rules out reading Mail
  and indexing the whole home folder. Check which review guideline sections apply before deciding (check).
- **Homebrew** cask as an extra channel once a signed DMG exists; reaches developers more than students. Homebrew
  is tightening rules on casks that fail Gatekeeper (check).
- **Windows:** unsigned installer first (SmartScreen warning). Code signing costs about $10 a month, for example
  through Microsoft's signing service (check).

## 6. On-device language models

| Option | Where | Notes |
|---|---|---|
| Apple Foundation Models | Macs with Apple Intelligence | free, no download; Python package `apple-fm-sdk` (check) |
| Qwen3.5 small models | any machine, via llama.cpp | candidate; licence (check) |
| Gemma 4 E2B / E4B | any machine, via llama.cpp | candidate; licence terms (check) |
| LFM2.5 | any machine | licence limits commercial use (check the threshold) |

Machines without Apple's model would use llama.cpp with a 2-4 GB model (estimate).

**Where a language model helps most: at indexing time.** A summary and likely questions per file, kept in a
separate field, gave about +4.5 points in published tests (EnrichIndex; figure from a search summary, (check)),
with no delay at search time. "Ask your files" with citations is the most visible feature. Rewriting the query at
search time has mixed evidence and adds about 2 s (estimate).

## 7. Open checks (Phase 0, before anything ships)

- [x] Parakeet TDT 0.6B licence: CC-BY-4.0. The v2 and v3 cards say "Use of this model is governed by the
      CC-BY-4.0 license"; the ONNX (istupakov) and Core ML (FluidInference) conversions are CC-BY-4.0 too. Credit
      NVIDIA and the converter. Checked Dec 19 from the Hugging Face pages.
- [ ] FFmpeg for audio and video decoding: the PyAV wheels build FFmpeg with libx264 and libx265 (pyav-ffmpeg
      `scripts/build-ffmpeg.py`), which are GPL. Treat the wheels as GPL. Fix: build PyAV against our own LGPL
      decode-only FFmpeg, or ship a separate `ffmpeg` binary. Confirm on a built wheel before release.
- [ ] RapidOCR PP-OCRv6 model files: hosted on ModelScope (not reachable from the cloud machine); confirm their
      licence and sizes, and mirror the files rather than download at run time. The RapidOCR code is Apache-2.0.
- [ ] `apple-fm-sdk`: package name, what it exposes, which macOS versions.
- [ ] macOS 27 Spotlight: whether it indexes file contents by meaning, and how long the first index takes.
- [ ] Windows Recall and semantic indexing: current state and file types covered.
- [ ] Screenpipe, Fenn, DEVONthink: what each does locally today.
- [ ] Surya and nomic vision licence terms.
- [ ] Licences of Qwen3.5, Gemma 4 and LFM2.5.
- [ ] EnrichIndex +4.5 points: confirm from the paper.
- [ ] Homebrew cask rules and the Windows signing price.
- [ ] Every [P] speed above: replace with our own bake-off numbers (MM-08, MM-10, MM-13, MM-20).

## 8. Licences and download sizes (checked Dec 19 from Hugging Face [P])

| Model | Licence | Download |
|---|---|---|
| Parakeet TDT 0.6B v2 / v3, ONNX (istupakov) | CC-BY-4.0 | int8: 652 MB (v2), 666 MB (v3) |
| Parakeet TDT 0.6B v3, Core ML (FluidInference) | CC-BY-4.0 | about 0.45-0.6 GB (one encoder variant) |
| SigLIP 2 B/16-224, ONNX (onnx-community) | Apache-2.0 | vision fp16 186 MB, int8 95 MB; text fp16 565 MB, int8 283 MB |
| SigLIP v1 B/16-224, ONNX (Xenova) | Apache-2.0 (base model; repo has no licence field) | vision fp16 186 MB; text fp16 221 MB |
| PE-Core B/16-224 | Apache-2.0 | 1.79 GB, PyTorch only (no ONNX build seen) |
| Silero VAD | MIT | 2.2 MB |
| mdbr-leaf-ir (in use) | Apache-2.0 | 90 MB; ONNX int8 23 MB |
| gte-reranker-modernbert-base (in use) | Apache-2.0 | 598 MB; ONNX int8 151 MB |

Credits page needs: NVIDIA (Parakeet, CC-BY-4.0, with the converter), Google (SigLIP), Meta (PE-Core if used),
MongoDB, Alibaba, PaddleOCR/RapidOCR, Silero, onnx-asr; the Apache-2.0 notice text. Use the `onnx-community` SigLIP
repo, which states its licence. SigLIP 2's text half is large (283 MB at int8), so on 8 GB Macs SigLIP v1 stays the
fallback.

## Sources

Licences and models
- https://github.com/apple/ml-mobileclip (LICENSE_MODELS) [P]
- https://github.com/apple/ml-mobileclip/commit/e15d36e (licence change, Aug 2025) [P]
- https://github.com/apple/ml-fastvlm [P]
- https://raw.githubusercontent.com/mlfoundations/open_clip/main/docs/openclip_retrieval_results.csv [P]
- https://raw.githubusercontent.com/google-research/big_vision/main/big_vision/configs/proj/image_text/README_siglip2.md
- https://raw.githubusercontent.com/immich-app/immich/main/docs/docs/features/searching.md
- https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.en.md
- https://github.com/RapidAI/RapidOCR
- https://github.com/straussmaximilian/ocrmac
- https://github.com/istupakov/onnx-asr
- https://github.com/FluidInference/FluidAudio
- https://github.com/snakers4/silero-vad
- https://github.com/PyAV-Org/pyav-ffmpeg

Research
- https://arxiv.org/html/2504.03598v1 (EnrichIndex, index-time enrichment)

Apple and distribution
- https://developer.apple.com/wwdc26/246/ (Spotlight tool)
- https://developer.apple.com/app-store/review/guidelines/
- https://timetobuildbob.github.io/blog/four-prs-to-sign-one-app (signing a Tauri + PyInstaller app)

Competitors and news
- https://eclecticlight.co/2026/06/28/last-week-on-my-mac-spotlight-on-semantics/
- https://sixcolors.com/post/2026/09/macos-27-golden-gate-review-bridging-the-tahoe-gap/
- https://techcrunch.com/2026/03/05/cluely-ceo-roy-lee-admits-to-publicly-lying-about-revenue-numbers-last-year/
- https://9to5mac.com/2025/12/05/rewind-limitless-meta-acquisition/
