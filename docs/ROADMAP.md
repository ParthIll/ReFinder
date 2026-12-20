# Roadmap to May 2027

Approved by Andrew on Dec 19, 2026. Kept current: update the Status column as tasks move. Details of why are in
`decisions/`; research is in `research/2026-12-multimodal.md`.

## Product

**One sentence:** ReFinder finds the exact spot (the page, slide, screenshot, or second of a recording) from what
you remember, entirely on your computer.

Spotlight finds files. ReFinder finds the spot and shows why. Images, audio and video are more kinds of files that
have spots, not separate products.

**Rules against dilution**
- One search box. Every result says which file, where in it, and why it matched.
- A new file type gets in only if it goes through the same pipeline and passes a keep rule written before the test.
- Lenses (All, Documents, Images, Recordings) change how results look. They are not separate apps.
- Nothing is recorded in the background. Nothing leaves the computer.

**First users: students and researchers, starting with UT.**
- Nothing free searches a lecture recording by what was said or shown.
- The team can reach 30 of them in a week, and the team's test files are already coursework.
- Research interviews often must stay off the cloud, so "local" is a requirement.
- The engine stays general, so anyone with a messy Mac can use it.

**Not doing (for now)**
- Always-on screen or audio capture
- Cloud drive connectors
- A live overlay
- Mac App Store as the first release
- Branding it "Cluely-like" or copying Cluely's features

## Calls made in the plan (Andrew can overrule)

- Smallest supported machine: Apple Silicon Mac, 8 GB, macOS 14+. Every feature works there through ONNX.
  Apple-only fast paths are optional extras.
- All accuracy work uses leaf-ir + gte. Making it the app default (in place of bge-small) needs Andrew and Parth.
- v0.1 ships at today's size (~1.5 GB) with PyTorch inside. Shrinking is gated (MM-30).
- Every date assumes agents build each piece. Team time improves review, polish and test sets.
- Images and recordings are indexed in folders the user picks, on by default. Whole-computer mode leaves them off
  until the user turns them on, with a time estimate first. The Photos library is skipped.
- Test items are things the contributor owns and is fine sharing with the team. Nothing from the set is committed.
- Mac-only engines are allowed where they clearly win (at least 2x faster at equal accuracy on the 8 GB Mac).
- Windows moves up to Phase 3 (March).

## Phases

| Phase | Dates | Ships | Measured result |
|---|---|---|---|
| 0. Foundations | Dec 19 - Jan 3 | shared formats, docs, tests + CI, locations kept, baseline re-measured, Spotlight script, test-set spec, bake-off plan | baseline table; old-Spotlight number before the macOS 27 upgrade |
| 1. Images and screenshots | Jan 4 - Jan 31 | text in images, scanned PDFs, images inside PDFs and slides, picture vectors, thumbnails, Images lens; **v0.1 signed download** (today's text search) by late Jan, v0.2 after | Hit@1/5 by question type; images per second; download size |
| 2. Recordings | Feb 1 - Feb 28 | audio and video search by what was said and shown; player jumps to the second; v0.3 | file Hit@1; right moment within 30 s; minutes to index 1 hour |
| 3. Real users | Mar 1 - Mar 21 | Windows installer (beta), smaller app if the ONNX gate passes, onboarding, 15-30 student testers, time-to-find study, macOS 27 Spotlight head-to-head | downloads, task success rate, median seconds to find vs Spotlight |
| 4. Ask your files | Mar 22 - Apr 18 | per-file summaries if they pass the keep rule; answers with citations; v0.4 | Hit@1 change; share of answers with a correct citation; time to first word |
| 5. Finish | Apr 19 - May 9 | one stretch from tester feedback (local mail, or on-demand "related to this window"); v1.0; write-up, demo video, resume bullets | final scoreboard |

Winter break runs to mid-January: agents and Andrew do Phase 0 and start Phase 1. Team kickoff is at the start of
the semester.

**Measured so far (starting point):** text search with leaf-ir + gte, team Hit@1 0.652, about 0.4 s per search,
187 chunks/s on CPU (`evaluation/ITERATIONS.md`). Phase 0 re-measures this on current `main` (MM-05).

## Tasks

Every task has one human owner and an agent that writes the first working version. The owner reviews, tests on
real files and decides. Tasks become GitHub issues after Andrew has seen this list.

| ID | Task | Owner | Phase | Depends on | Status |
|---|---|---|---|---|---|
| MM-01 | Shared formats (`docs/CONTRACTS.md`) | Andrew | 0 | | in review (PR #5) |
| MM-02 | Docs clean-up (architecture, roadmap, decisions, research) | Andrew | 0 | | in review (PR #5) |
| MM-03 | Tests and CI on Linux, macOS and Windows | Elliot | 0 | | in review (PR #5) |
| MM-04 | Keep locations; `match` in results | Sanjay | 0 | MM-01 | in review (PR #5) |
| MM-05 | Baseline re-measured | Andrew | 0 | | sample + OrgSmith done, unchanged (ITERATIONS.md); team corpus needs Andrew's Mac |
| MM-06 | Spotlight check script (old and macOS 27) | Andrew | 0 | | written, run on Andrew's Mac |
| MM-07 | Test-set spec and collection sheet | Parth | 0 | | in review (PR #5) |
| MM-08 | Bake-off plan with keep rules | Andrew, Parth | 0 | | in review (PR #5) |
| MM-10 | Text-reading engines behind one interface, bake-off | Sanjay | 1 | MM-08 | not started |
| MM-11 | Image files, scanned pages, images inside PDFs and slides become pieces | Sanjay | 1 | MM-04, MM-10 | not started |
| MM-12 | Named vector spaces (`text`, `file`, `image`) | Elliot | 1 | MM-03 | not started |
| MM-13 | Picture model bake-off and ONNX export | Parth | 1 | MM-08 | not started |
| MM-14 | Fuse picture ranking; keep-rule test | Andrew | 1 | MM-12, MM-13, MM-19 | not started |
| MM-15 | Background stages, search not waiting on indexing, CPU limit | Dagem | 1 | MM-03 | not started |
| MM-16 | Lens row and result cards with thumbnails | Jishnu | 1 | MM-01 | not started |
| MM-17 | Image preview with boxed match; thumbnails that work on any OS | Jishnu | 1 | MM-11 | not started |
| MM-18 | v0.1 release: signing, notarizing, updater, landing page | Andrew | 1 | Apple account | not started |
| MM-19 | Image test set collected (about 40 items each) | Parth, everyone | 1 | MM-07 | not started |
| MM-20 | Speech engines behind one interface, bake-off | Parth | 2 | MM-08 | not started |
| MM-21 | Audio files become timestamped transcript pieces, cached | Dagem | 2 | MM-15, MM-20 | not started |
| MM-22 | Video: distinct frames, text on frames, audio track | Elliot | 2 | MM-10, MM-21 | not started |
| MM-23 | Moment-level results and the "within 30 s" metric | Andrew | 2 | MM-21 | not started |
| MM-24 | Player that jumps to the second, transcript pane, Recordings lens | Jishnu | 2 | MM-01 | not started |
| MM-25 | Recordings test set collected | Parth, everyone | 2 | MM-07 | not started |
| MM-30 | ONNX leaf-ir and reranker; drop PyTorch if the gate passes | Andrew | 3 | | not started |
| MM-31 | Windows installer (beta) | Elliot | 3 | MM-03, MM-17 | not started |
| MM-32 | Onboarding and settings (media switches, CPU limit) | Jishnu | 3 | | not started |
| MM-33 | Testers and the time-to-find study | Andrew, Parth | 3 | v0.3 | not started |
| MM-34 | macOS 27 Spotlight head-to-head | Andrew | 3 | MM-06 | not started |
| MM-40 | Language-model provider (Apple on-device, llama.cpp) | Parth | 4 | | not started |
| MM-41 | Per-file summaries in their own field; keep-rule test | Andrew | 4 | MM-40 | not started |
| MM-42 | Answers with citations and their test | Sanjay | 4 | MM-40 | not started |
| MM-43 | Ask screen | Jishnu | 4 | MM-42 | not started |
| MM-50 | Stretch chosen from tester feedback | decided in April | 5 | | not started |
| MM-51 | Email search written plan | Dagem | 1-2 | | not started |
| MM-52 | Codebase search written plan | Elliot | 1-2 | | not started |
| MM-53 | Write-up, demo video, resume bullets | Andrew | 5 | | not started |

## Team split (proposed; Andrew confirms with the team)

| Person | Role | Owns |
|---|---|---|
| Andrew | ML, lead | formats, keep rules, fusion, moment-level results, release, user study |
| Parth | ML | picture and speech model bake-offs, test-set collection, language-model provider |
| Sanjay | Backend | reading text from images and scanned pages; answers endpoint |
| Elliot | Backend | named vector spaces, video frames, Windows build; codebase-search plan |
| Dagem | Backend | background stages, audio transcripts and caching; email plan |
| Jishnu | Frontend | lenses, result cards, image viewer, player, onboarding, Ask screen |

## Speed and size targets (proposed; fixed in Phase 0 before any test)

| Target | 8 GB Mac | Windows laptop |
|---|---|---|
| Search median, every lens on, also while indexing | <= 0.5 s | <= 0.5 s |
| Text read from images | >= 2 images/s | >= 1 image/s |
| Picture vectors | >= 15 images/s | >= 15 images/s |
| One hour of recording indexed | <= 5 min | <= 10 min |
| Memory while indexing / idle | <= 2 GB / <= 1 GB | not set |
| App download before models | <= 500 MB from Phase 3, only if the ONNX gate passes (1.5 GB today) | same |

- Optional models download on first use, with their size shown.
- Stages run one at a time and unload their model afterwards. The picture model's image half loads for indexing,
  its text half only when a search needs it.

## Decision gates (settled by measurement)

| Gate | Rule |
|---|---|
| Manifest vs SQLite | move pieces into SQLite only if manifest writes pass 0.5 s at 10,000 files plus 50 hours of transcripts |
| Picture vectors | keep only if fused search beats text-only on "what it looks like" questions without lowering "text in the image" questions |
| Smaller app (MM-30) | ONNX leaf-ir and reranker give the same Hit@1 within noise, or PyTorch stays and the 500 MB target is dropped |
| Mac speech engine | built only if the bake-off shows at least 2x over the ONNX engine |
| One model for everything | revisit in April, only once verified on a CPU |
| Keep rule, every phase | the 660 text questions do not drop beyond bootstrap noise; the new question type beats file-name-only with a 95% interval above zero; the speed target is met. Exact thresholds go in `evaluation/ITERATIONS.md` before each run |

## Scoreboard (only measured numbers)

- Accuracy: Hit@1 / Hit@5 / MRR per file type on a new team set (about 200 items and 400 from-memory questions,
  tagged text-in-image, what-it-looks-like, said-in-recording, shown-in-video) mixed into the existing 280 files.
- Against macOS 27 Spotlight on the same questions.
- Speed: images per second, minutes per hour of recording, search median and p95 while indexing.
- Size: app download, memory in use.
- People: downloads, testers, task success and time-to-find from the study.
- Engineering: tests in CI, releases shipped, signed and auto-updating.

## Windows

- The app shell, backend and every default model run on Windows. `/open` already has a Windows branch.
- Needs a Windows version: slide thumbnails and previews (`qlmanage`), Date Added filter, Open With and app icons.
  See `ARCHITECTURE.md`, "Platform-specific parts".
- Tests run on Windows in CI from Phase 0 (MM-03).
- First installer ships with v0.3 in March (MM-31), unsigned at first (SmartScreen warning). Signing is about $10
  a month if testers need it.
- A teammate with a Windows laptop tests it by hand.

## Needs from Andrew (none block Phase 0 docs)

- [ ] On his Mac: push the leftover experiment records and tools to a branch (without the A + B tweak). About 5 min.
- [ ] Run the Spotlight script before upgrading to macOS 27.
- [ ] $99 a year for the Apple Developer Program, by late January.
- [ ] Tell the team and confirm the proposed split.
- [ ] Confirm Sanjay is fine with reusing his image clean-up code.
- [ ] Say which teammate has a Windows laptop for hand testing in March.
- [ ] Be at his Mac for the bake-off runs in early January (about 1 hour total).
