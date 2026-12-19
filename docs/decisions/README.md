# Decision records

One short page per decision that shapes the product or the code. Write one when a choice is hard to undo, affects
more than one owner, or will be questioned later.

- Name: `NNNN-short-title.md`, numbered in order. Never renumber.
- Under 40 lines. Link to evidence (`evaluation/ITERATIONS.md`, `research/`) instead of copying it.
- A decision that is replaced stays. Mark it `Superseded by NNNN` and write the new one.

| # | Decision | Date |
|---|---|---|
| 0001 | [Exact spot, all file types](0001-exact-spot-direction.md) | Dec 19, 2026 |
| 0002 | [One search box with lenses](0002-one-box-with-lenses.md) | Dec 19, 2026 |
| 0003 | [Text-first media pipeline](0003-text-first-media-pipeline.md) | Dec 19, 2026 |
| 0004 | [Signed download before the App Store](0004-signed-download-before-app-store.md) | Dec 19, 2026 |

## Template

```markdown
# NNNN. Title

- Date: Mon DD, YYYY
- Decided by: name
- Status: accepted | superseded by NNNN

## Context
What problem or question forced a choice. Facts only, with sources.

## Decision
What we will do, in one or two sentences.

## Alternatives considered
- Option: why not.

## Consequences
- What gets easier, what gets harder, what we must now do.
```
