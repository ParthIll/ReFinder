# 0004. Signed download before the App Store

- Date: Dec 19, 2026
- Decided by: Andrew (approved with the Dec 19 plan)
- Status: accepted

## Context
- The app is Tauri plus a bundled PyInstaller Python backend, about 1.5 GB today, not signed.
- Real users need an install without Gatekeeper warnings, by late January (v0.1).
- The Mac App Store sandbox is hard for a bundled Python backend and rules out reading Mail and indexing the whole
  home folder (see `research/2026-12-multimodal.md`).

## Decision
Ship v0.1 as a signed, notarized download (DMG) with an updater. The Mac App Store is not the first release.

## Alternatives considered
- Mac App Store first: sandbox limits above, plus review time.
- Unsigned download: Gatekeeper warnings stop most students.
- Homebrew only: reaches developers, not most students; possible later as an extra channel.

## Consequences
- Needs the Apple Developer Program ($99 a year) by late January; about 1 week of work (estimate).
- MM-18 covers signing, notarizing, the updater and a landing page. The ONNX cache must move out of the app
  bundle into the data folder first (`refinder/onnx_encoder.py`, `CACHE_DIR`).
- Windows installer follows in March (MM-31), unsigned at first; signing is about $10 a month if needed.
