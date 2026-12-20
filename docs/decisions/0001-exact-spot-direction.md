# 0001. Exact spot, all file types

- Date: Dec 19, 2026
- Decided by: Andrew
- Status: accepted

## Context
- Text search is good enough to build on: team Hit@1 0.652 with leaf-ir + gte, about 0.4 s per search.
- macOS 27 Spotlight (Sept 2026) is now a free competitor for finding files by meaning. Not confirmed for it:
  showing the exact passage, or searching recordings by what was said.
- Siri now covers Mail, so email search is less unique than before.
- Andrew wants images, video and audio covered, real users, and measured results by early May 2027, without the
  product becoming "does everything".

## Decision
ReFinder finds the exact spot (page, slide, screenshot, or second of a recording) from what you remember, on your
computer. Images, audio and video are more file types with spots. First users are UT students and researchers.

## Alternatives considered
- Stay text-only and polish: Spotlight closes much of that gap.
- Email-first: less unique now that Siri reads Mail.
- "Cluely-like" assistant or always-on capture: cloud overlay with a poor reputation; recording in the background
  brings permission prompts, battery cost and consent law.
- Separate products per media type: dilutes the one idea.

## Consequences
- Every result must say which file, where in it, and why (see `CONTRACTS.md`, `match`).
- A new file type ships only through the same pipeline and after a keep rule written before the test.
- Piece locations must survive indexing first (MM-04).
- Not doing for now: background capture, cloud drives, live overlay, Mac App Store first.
