# 0003. Text-first media pipeline

- Date: Dec 19, 2026
- Decided by: Andrew (approved with the Dec 19 plan)
- Status: accepted

## Context
- The text search path (BM25 + leaf-ir + gte reranker, rank fusion) is already tuned and measured.
- Immich and Screenpipe add images and recordings by turning them into text: text read from images, transcripts
  with timestamps.
- Picture-meaning models find photos with no text, but their benefit on our questions is unmeasured.
- Some candidate models have licences we cannot ship (see `research/2026-12-multimodal.md`).

## Decision
Turn images, audio and video into located text pieces first (`kind="ocr"` with `bbox`, `kind="transcript"` with
`t_start`/`t_end`) and send them through the existing search. Add a separate picture-vector index (SigLIP 2 is the
lead candidate) as one more rank-fusion term, kept only if it passes its gate.

## Alternatives considered
- One multimodal model for everything: no verified CPU numbers yet; revisit in April.
- Picture vectors only: misses the text in screenshots, slides and scanned pages, and cannot use the tuned
  keyword search and reranker.
- Vision-language readers for every page: about 30 s per page on a CPU (estimate).

## Consequences
- OCR, speech and video plug in behind interfaces (`OcrEngine`, `Transcriber`) with a cross-platform ONNX default.
  A Mac-only engine is added only if at least 2x faster at equal accuracy on the 8 GB Mac.
- The index needs named vector spaces (`text`, `file`, `image`, MM-12) and ordered background stages (MM-15).
- Derived text is cached by content hash, so each file is processed once.
- Picture vectors stay only if fused search beats text-only on "what it looks like" questions without lowering
  "text in the image" questions.
