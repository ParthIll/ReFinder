# Spotlight check (MM-06)

Measures macOS Spotlight on the same questions and with the same scoring as ReFinder. Run it on Andrew's Mac
on macOS 26.6.2 **before** the macOS 27 upgrade, then again after. The second run feeds MM-34 (head-to-head).

## What it measures

| Item | Detail |
|---|---|
| Search | `evaluation/spotlight_check.swift`: one `NSMetadataQuery` per question, limited to the corpus folder |
| `words` mode (default) | every word must match file contents or name, as a word prefix, ignoring case and accents. Close to typing the question into the Spotlight bar |
| `phrase` mode | the whole question must match as one phrase |
| Order | Spotlight's content relevance, best first. Not the exact order of the Spotlight window, which also mixes in recent use and categories |
| Scoring | `evaluation/spotlight_check.py`: file level, as `evaluation.custom` and `api_eval`. Rank of the best correct file; exact duplicate files share a rank; query CSVs are left out |
| Output | Hit@1/3/5/10 and MRR@10, overall and by `query_type` and member folder; search time per question; macOS version from `sw_vers` |
| Files | `evaluation/results/spotlight_<timestamp>/` (gitignored): `summary.json`, `per_query.csv`, `spotlight.jsonl` |

This is the **keyword Spotlight baseline**. It is the search that apps can call, not Siri answers.

**Untested:** the Swift script was written on Linux with no Swift compiler. The first run on the Mac is its test.
If it fails, send the error.

## Before running

- Spotlight must have finished indexing the corpus folder, or its score is too low for the wrong reason.
- Keep the corpus in a normal local folder (`ReFinder File Corpus/` at the repo root). A folder that is
  only streamed from Google Drive, or that is listed under Spotlight's privacy exclusions, may not be indexed.
- Swift comes with Apple's command line tools.

## Commands (Mac, repo root, venv on)

Check Swift. If this fails, run `xcode-select --install` first.

```bash
swift --version
```

Check that Spotlight indexing is on for the disk. It should say "Indexing enabled."

```bash
mdutil -s /System/Volumes/Data
```

Ask Spotlight to index the corpus folder now. Give it a few minutes afterwards.

```bash
mdimport "ReFinder File Corpus"
```

Compare what Spotlight knows with what is on disk. The two numbers should be about the same.

```bash
mdfind -onlyin "$PWD/ReFinder File Corpus" -count 'kMDItemFSName == "*"'
```

```bash
find "ReFinder File Corpus" -not -name '.*' | wc -l
```

Check files and questions without running Spotlight (also works on Linux).

```bash
python -m evaluation.spotlight_check --corpus "ReFinder File Corpus" --dry-run
```

Quick test on the small sample set.

```bash
python -m evaluation.spotlight_check --corpus evaluation/sample/Corpus --queries evaluation/sample/queries.csv
```

Team corpus, words mode (the main number).

```bash
python -m evaluation.spotlight_check --corpus "ReFinder File Corpus" --mode words
```

Team corpus, phrase mode.

```bash
python -m evaluation.spotlight_check --corpus "ReFinder File Corpus" --mode phrase
```

Make the 50-question hand-test sheet from the team words run. Replace the folder name with the one the run
printed. Do this before upgrading, so both macOS versions use the same 50 questions.

```bash
python - "evaluation/results/spotlight_YYYYMMDD-HHMMSS/per_query.csv" <<'EOF'
import csv, random, sys
rows = list(csv.DictReader(open(sys.argv[1])))
random.Random(0).shuffle(rows)
with open("evaluation/results/spotlight_hand_test.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query", "expected", "macos_26", "macos_27"])
    for r in rows[:50]:
        w.writerow([r["query"], r["expected"], "", ""])
EOF
```

## How long

About 15 minutes for all runs (estimate from the plan; not measured). Each run prints its real time and saves it
as `wall_s`. A question that takes over 20 s is cut off and counted under `timeouts`.

## After the macOS 27 upgrade

1. Run the two team-corpus commands again. Same questions, same scoring.
2. Do the hand test below. macOS 27's rebuilt Spotlight may not be what apps get through `NSMetadataQuery`, so
   the script alone may not show the new Spotlight.

## Hand test (macOS 27; also on 26.6.2 if there is time)

Use `evaluation/results/spotlight_hand_test.csv` (50 questions).

1. Press Cmd-Space. Type the question exactly as written.
2. Look only at the file results. Ignore apps, web, Siri answers and suggestions.
3. Write in the column for this macOS version:
   - `1` if the expected file is the first file
   - `5` if it is among the first five files
   - `0` if it is not found
4. An exact copy of the expected file counts as found (for example the Drive copy of the same file).

About 25 minutes (estimate: about 30 s per question). Report the counts of `1`, `5` and `0`.

## Reading the result

| Field in `summary.json` | Meaning |
|---|---|
| `macos` | version and build from `sw_vers` |
| `accuracy.overall` | Hit@1/3/5/10, MRR@10, number of questions |
| `accuracy.query_type`, `accuracy.folder` | the same, per question type and per member folder |
| `no_results` | questions where Spotlight returned nothing |
| `timeouts` | questions cut off after `--timeout` seconds |
| `spotlight_known_items` | items Spotlight lists in the corpus folder; far below the file count means indexing was not done |
| `predicate_forms` | `any` = matched any text field (preferred); `explicit` = fallback to contents or name only |

`per_query.csv` has one row per question with the rank of the correct file (blank if not found) for reviewing
misses. It holds the question text, so it stays out of the repo.
