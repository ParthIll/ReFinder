# Multimodal test set (MM-07)

A new team test set of about **200 items and 400 from-memory questions**, mixed into the existing 280-file team
corpus. Images are collected in MM-19, recordings in MM-25. The set is used by the keep-rule tests (MM-14), the
"right moment within 30 s" metric (MM-23), the bake-offs (`BAKEOFF_PLAN.md`) and the Spotlight head-to-head
(MM-34).

## Where it lives

- In the team Drive folder "ReFinder File Corpus", inside your own member folder, in a subfolder `media/`.
- Questions go in a new CSV in your member folder: `media_queries.csv`. Leave your existing CSV as it is.
  The evaluation tools find every query CSV in the corpus on their own.
- A separate Google Sheet "ReFinder media sources", in the team Drive but **outside** the corpus folder, records
  where each item came from. A sheet inside the corpus would be indexed as a document.
- **Nothing from the set is committed to the repo.** Not the files, not the questions, not the results.

## Items per member

Targets for 6 members. If only 5 people collect, raise each row by about a fifth (about 40 items each, as in
MM-19).

| Item type | `document_type` | Per member | Team total | Two questions about |
|---|---|---|---|---|
| Screenshots | `screenshot` | 8 | 48 | words on screen; what the screen shows |
| Photos (little or no text) | `photo` | 5 | 30 | what is in the picture |
| Whiteboard or handwritten notes | `handwritten` | 4 | 24 | words written; what was drawn |
| Scanned PDF pages (no text layer) | `scanned-pdf` | 4 | 24 | words on a page |
| Slides where a key point is a picture or chart | `slides` | 4 | 24 | text in the picture; what the picture shows |
| Audio recordings, 5-60 min | `audio` | 4 | 24 | something said, with its second |
| Lecture or meeting videos, 5-60 min | `video` | 4 | 24 | something said; something shown, with its second |
| **Total** | | **33** | **198** | **about 400 questions** |

- Use the file types your devices make (`.png`, `.jpg`, `.heic`, `.pdf`, `.pptx`, `.m4a`, `.mp3`, `.mp4`,
  `.mov`). Do not convert or rename them.
- At least one of your recordings should be 30 minutes or longer. Long files are where speech engines slip.
- Scanned pages: phone scanner app or a real scanner, saved as PDF. Check you cannot select the text.
- Do not add the same file twice. If a copy must exist, list it under `secondary_relevant_files`.

## Consent and privacy

- Only add things you own or made, and that you are fine sharing with the team.
- Recordings: prefer openly licensed lectures or the team's own talks and meetings. **No classmates' voices.** A
  meeting recording needs a yes from everyone in it.
- Photos: no faces of people who have not agreed.
- Screenshots: no passwords, bank or card details, IDs, grades, health details, or other people's messages.
  Crop or skip.
- Log each item in "ReFinder media sources": file, origin (`mine`, `team`, or the licence and link), and who is in
  it.
- Anyone can ask for an item to be removed at any time. Delete the file and its CSV rows.
- The repo is public. No names of testers, no question text and no item content go into issues, PRs or docs.

## Writing questions from memory

1. Collect your items first. Do not write questions while looking at them.
2. Close everything. Wait at least an hour, ideally until the next day.
3. Write **2 questions per item**, the way you would really search for it: what you remember being in it.
4. Make the two questions use different memories: one about words you read or heard, one about how it looked or
   what happened. For a video, one about something said and one about something shown.
5. Do not use the file name, the folder name, or words copied from the item.
6. Then open the item, only to fill in `t_start`, `t_end`, `page` and `region`. Do not edit the question.
7. If the detail you remembered is not in the item, delete that question and write a new one from memory.
8. Recordings: note the second where the answer starts (`t_start`) and where it ends (`t_end`). To the nearest
   second is enough; 14:32 is 872.

## Question types (`query_type`)

| Tag | The answer depends on | Typical items |
|---|---|---|
| `text-in-image` | words visible in a picture, scan, chart or video frame | screenshot, handwritten, scanned-pdf, slides |
| `looks-like` | what a picture shows, not its words | photo, screenshot, slides, handwritten drawings |
| `said-in-recording` | something spoken | audio, video |
| `shown-in-video` | something visible at a moment in a video (a slide, the board, a demo) | video |
| your existing types | keep the `query_type` values from your current CSV for questions about ordinary documents | any |

## Split (`split`)

- Same values as the existing team CSVs: `tune` or `test`, in about the same share as your current CSV.
- Decide each item's split **before** writing its questions (alternate, or flip a coin). Never change it after
  seeing results.
- Both questions about one item get the same split.
- Tuning still uses leave-one-member-out (`python -m evaluation.lab`), as for the text questions.

## CSV columns (`media_queries.csv`)

| Column | Required | Value |
|---|---|---|
| `query_id` | yes | unique in your CSV, e.g. `m001` |
| `query` | yes | the question as you would type it |
| `source_file` | yes | path from your member folder, e.g. `media/IMG_4821.jpg` |
| `secondary_relevant_files` | no | other files that also answer it, `;`-separated |
| `document_type` | yes | item type from the table above |
| `query_type` | yes | tag from the table above |
| `split` | yes | `tune` or `test` |
| `t_start` | recordings | seconds from the start where the answer begins |
| `t_end` | recordings | seconds where it ends |
| `page` | no | page or slide number from 1, for scanned PDFs and slides |
| `region` | no | box around the answer: `x0 y0 x1 y1`, fractions 0-1 of width and height, top-left origin (same as `bbox` in `docs/CONTRACTS.md`). Rough is fine; blank if unsure |

`page` is an addition beyond `t_start`, `t_end` and `region`, so scanned pages and slides can also be scored by
exact spot.

Ready to copy:

```csv
query_id,query,source_file,secondary_relevant_files,document_type,query_type,split,t_start,t_end,page,region
m001,screenshot of the terminal error saying the port was already in use,media/Screenshot 2026-12-19 at 10.41.03.png,,screenshot,text-in-image,test,,,,0.05 0.60 0.95 0.75
m002,photo of the whiteboard with the binary tree drawing from office hours,media/IMG_4821.jpg,,handwritten,looks-like,tune,,,,
m003,the part of the lecture where the speaker explains why a learning rate that is too high diverges,media/lecture_week3.mp4,,video,said-in-recording,test,1312,1350,,
```

Today `evaluation.custom` and `api_eval` only resolve files ReFinder can read, so they skip image and recording
rows until MM-11 and MM-21 land. `evaluation/spotlight_check.py` already scores them.

## Collection checklist (about 30-45 min per member, estimate)

Session 1, collect (about 20 min):
- [ ] Make `media/` in your member folder in "ReFinder File Corpus".
- [ ] 8 screenshots, 5 photos, 4 whiteboard or handwritten notes, 4 scanned pages.
- [ ] 4 slide decks where a key point is in a picture or chart.
- [ ] 4 audio recordings and 4 videos (own, team with consent, or openly licensed). One is 30 min or longer.
- [ ] Log every item in "ReFinder media sources".
- [ ] Give every item a split (`tune` or `test`).

Session 2, the next day, without opening anything (about 20 min):
- [ ] Copy the CSV header above into `media_queries.csv`.
- [ ] Write 2 questions per item from memory, with `document_type`, `query_type` and `split`.

Session 3, with the items open (about 5-10 min):
- [ ] Fill `t_start` and `t_end` for every recording question; `page` and `region` where easy.
- [ ] Delete any question whose detail is not in the item; write a replacement from memory.
- [ ] Check the privacy list once more, then tell Parth you are done.
