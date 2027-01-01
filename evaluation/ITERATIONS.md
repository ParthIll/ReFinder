# Retrieval improvement iterations (Nov 2, 2026)

Goal: raise "right file ranked first" (Hit@1) on the team corpus without overfitting, using semantic methods only.
Harness: `python -m evaluation.lab` (one change at a time; every run is logged to `.cache/lab/lab_log.jsonl`).

## Test sets
| Set | What | Queries | Role |
|---|---|---|---|
| Team corpus | `ReFinder File Corpus/` from Drive: 280 files, 4 members' query CSVs | 660 | main target; tuned only via leave-one-member-out |
| OrgSmith | 8 synthetic companies (`python -m evaluation.orgsmith --company all`; brackenridge-civil skipped: .doc/.ppt only) | 419 | never tuned on |
| Sample | `evaluation/sample/` | 115 | never tuned on |

## Protocol (fixed before any experiment)
- A tunable value is chosen by **leave-one-member-out**: pick it on 3 members' queries, score the 4th, rotate.
  The team number reported for a change is the pooled held-out result.
- **Keep** only if: team held-out ΔHit@1 > 0 with the 90% cluster-bootstrap interval (clusters = target file)
  above 0, OrgSmith ΔHit@1 ≥ −1 point, and the sample loses at most 1 query. Otherwise revert.
- Each kept change becomes the base for the next one.

## Result
| Model | Setup | Team | OrgSmith | Sample | Search p50 |
|---|---|---|---|---|---|
| bge-small (current default) | baseline | 0.445 | 0.759 | 0.878 | 7 ms |
| bge-small | **final pipeline** | **0.582** | **0.811** | **0.939** | not measured (reranker dominates) |
| Qwen3-Embedding-0.6B | baseline | 0.570 | 0.687 | 0.896 | 18 ms |
| Qwen3-Embedding-0.6B | **final pipeline** | **0.677** | **0.807** | **0.974** | 394 ms |
| Harrier-OSS-v1-0.6B | baseline | 0.565 | 0.761 | 0.939 | 17 ms |
| **Harrier-OSS-v1-0.6B** | **final pipeline (recommended)** | **0.679** | **0.838** | **0.957** | 380 ms (p95 425) |

Final pipeline = best chunk + 1.0 × whole-file vector − outlier size penalty (0.02), then the gte reranker fused
by reciprocal rank (weight 1, top 30 chunks). Speeds measured on an M-series MacBook (MPS), Nov 2026.

```bash
python -m evaluation.custom --corpus "ReFinder File Corpus" --models microsoft/harrier-oss-v1-0.6b \
    --file-vector 1 --size-penalty 0.02 --rerank Alibaba-NLP/gte-reranker-modernbert-base --rerank-fuse 1
```

## Iterations
Base model: Qwen3 for 1–11, Harrier from 12. "Team" = held-out Hit@1 change; brackets = 90% interval.

| # | Change | Team | OrgSmith | Decision |
|---|---|---|---|---|
| 1 | Query instruction written for file finding | −0.5 [−1.7, +0.8] | +0.5 | revert |
| 2 | **Whole-file vector**: + 1.0 × cos(query, normalized mean of the file's chunk vectors) | **+5.2 [+3.0, +7.4]**, every member up | −0.2 | **keep** |
| 2b | Larger file-vector weights (1.5, 2, 3) | −0.3 | 0 | revert (plateau at 1.0) |
| 3 | Mean of top-2/3 chunks instead of best chunk | 0 (all members chose best) | 0 | revert |
| 4 | **Outlier size penalty**: files > 10× median chunk count lose 0.02 × log(excess) | **+1.2 [+0.2, +2.3]** | 0 (no outliers) | **keep** (weak: only the team corpus has outliers) |
| 5 | BM25 rank fusion | (measured with the tie bug below; keyword search then dropped by request) | | revert |
| 6 | **gte-reranker-modernbert-base, rank-fused** (after the tie fix) | **+3.3 [+0.9, +5.8]** | **+12.2** | **keep** |
| 7 | Bonus for matching the file's first chunk (title/intro) | +0.8 [−0.9, +2.3] | 0 | revert |
| 8 | Pseudo-relevance feedback (query moved toward top-3 files) | 0 (all chose off) | 0 | revert |
| 9 | Embed each chunk with its document's opening words | −0.6 [−2.3, +0.9] | top-5 −5.0 | revert |
| 10 | Ensemble with bge-small | −0.9 [−1.8, 0] | (+1.9 if forced) | revert |
| 11 | 400-token chunks | 0 (all chose 200) | 0 | revert |
| 12 | **Harrier-0.6b instead of Qwen3** (same pipeline, not retuned) | −2.3 [−4.8, +0.3], not significant | **+9.1 [+5.7, +12.3]** | **switch** (better all-round) |
| 13 | **gte reranker, rank-fused, on Harrier** | **+5.8 [+3.5, +8.0]**, all members chose w=1 | **+6.2 [+3.5, +9.2]** | **keep** |
| 13b | …only for queries that read like fact questions (semantic router) | worse | | revert |
| 14 | Bigger reranker bge-reranker-v2-m3 | 0 (all chose gte) | | revert (also 2.5× slower) |
| 15 | Rerank 15 or 60 chunks instead of 30 | −1.5 [−2.7, −0.3] | −0.7 | revert (15 ≈ same accuracy at half the latency) |
| 16 | Reranker sees each passage with its document's opening words | +1.4 [−0.2, +2.9], all members chose on | **+4.1 [+1.9, +6.4]** | revert by rule — **top candidate to confirm** |
| 17 | Reranker candidates = pipeline's top 15 files × 2 chunks | −0.8 [−1.8, +0.2] | 0 | revert |

## Findings
- **Rank-fusion tie bug (fixed).** 54 files are exact text duplicates of another file (Dagem's and Sanjay's CS 314
  slides). Duplicates tie, and a tie for first correctly counts as a hit. Rank fusion that broke ties by file order
  marked every query labeled with Sanjay's copy as a miss, which made the reranker look harmful (−5 to −8).
  `evaluation/lab.py` and `RerankRetriever(fuse=...)` in `evaluation/custom.py` now give tied scores the same rank.
- **The reranker must be fused, not trusted outright.** Replacing the ranking with the reranker's helped OrgSmith but
  not the team corpus; rank fusion helped both, at ~0.4 s per search.
- **Year/number queries remain the weakest:** 58 team queries naming a year or number ("Fall 2025 Exam 2",
  "Lecture 14") score 0.19 Hit@1 vs 0.69 for the rest. Embeddings barely separate "2023" from "2025".
- **Companion files are ambiguous.** Sanjay's stats Slides N and Worksheet N cover the same topic; queries that don't
  say "slides" or "worksheet" can't be answered with a single label. Only 51 team queries list secondary files.
- **Harrier vs Qwen3:** equal on the team corpus (difference not significant), Harrier clearly better on fact-style
  questions; same size (0.6B, 1024-d) and speed.

## Next steps
1. Put the final pipeline into the API (`evaluation/server.py`, `database.py`): Harrier, file mean vectors stored per
   file, size penalty, gte reranker fused by rank. Group exact-duplicate files in results.
2. Confirm #16 and the whole pipeline on fresh, blind queries: write queries for Elliot's and Jishnu's files
   (~60 files with none yet) without looking at results.
3. Year/number queries: decide as a team whether parsing course / exam / lecture numbers and years from a
   document's first lines into metadata (used as a filter or tie-breaker) fits the semantic-only goal.
4. Clean labels: list duplicate copies and companion files as secondary relevant files.
5. Speed: rerank 15 chunks instead of 30, or an ONNX/quantized reranker, if 0.4 s is too slow on target hardware.

# Indexing speed (Nov 11, 2026)

Goal: index a folder in 5–10 minutes on a laptop without a GPU, keeping Harrier 270M's accuracy (final pipeline:
team 0.642, OrgSmith 0.823, sample 0.957 Hit@1). Measured on an M5 Pro (CPU = 5 threads); other laptops will differ.
Profiler: `python -m evaluation.index_bench`. Accuracy check: `python -m evaluation.lab --speed` (a shortcut passes if
team and OrgSmith Hit@1 drop at most 1 point and the sample loses at most 1 query).

## Result: team corpus (280 files), CPU, whole index including extraction
| Setup | Chunks embedded | Whole index | 90% of files searchable |
|---|---|---|---|
| Harrier 270M as it loaded before (bfloat16, PyTorch) | 26,298 | ~4.5 h (1.6 chunks/s) | — |
| + float32 | 26,298 | ~24 min (18 chunks/s) | — |
| + ONNX Runtime | 26,298 | ~15 min (31 chunks/s) | — |
| **+ files capped at 100 chunks, smallest first (`refinder/indexer.py`)** | **5,709** | **3.9 min** | **2.7 min** |
| bge-small, same indexer | 5,617 | 2.0 min | 1.1 min |

The last two rows are real end-to-end runs of `index_files` (offline); the others are extrapolated from 2,000 chunks.
On the Mac GPU the full 26,298 chunks take about 3.5 min with Harrier 270M and 9–10 min with Qwen3-0.6B.

## Where the time goes
- Embedding dominates. Uncached extraction takes 1.2 min (PDFs 55 s, one 19 s; one spreadsheet 15 s), chunking 2 s.
  With the cap, extraction is now about a quarter of Harrier's time and half of bge-small's.
- 5 files (textbook PDFs, a spreadsheet) hold 72% of the team corpus's chunks; the median file has 12.

## Experiments
| Change | Chunks | Accuracy (team / OrgSmith / sample Hit@1) | Decision |
|---|---|---|---|
| **Cap files at 200 / 100 / 50 evenly spaced chunks** | 24% / 22% / 19% | +0.5 / +0.6 / +1.4 pts team (within noise); OrgSmith and sample unchanged (no file that big) | **keep 100** |
| Chunk overlap 25 instead of 50 | 92% | 0.0 / −1.2 / +2 queries | revert |
| Chunk overlap 0 | 94% | −1.1 / −1.0 / +3 queries | revert |
| ONNX Runtime on CPU (float32) | — | identical vectors (cosine 1.0000) | **keep**: Harrier 270M 1.7x, bge-small and MiniLM ~10% |
| ONNX int8 | — | vectors 0.99 cosine, OrgSmith −2 / sample −3 queries (Harrier 270M, embeddings only) | revert: no faster on Apple silicon; `index_bench --int8` to retest on Intel/AMD |
| Batch size 16–32 instead of 64–128 | — | identical | **keep** (`MAX_BATCH = 32`): 5–15% faster on CPU and GPU |
| Static model `minishlab/potion-retrieval-32M` | — | final pipeline 0.544 / 0.759 / 0.930 (bge-small 0.582 / 0.811 / 0.939) | not adopted: ~26,000 chunks/s on CPU, so a possible "instant first pass" later |
| Pruning / distilling Harrier | — | not tried | needs retraining; the cap gave more for far less |

### Fewer chunks in the app (Nov 12, `api_eval`, app's real search, Harrier 270M)
Andrew's 14,223-file Downloads index, real chunker: 84,725 chunks at the 100 cap, of which 32% repeat another
chunk's text exactly (copied files, shared boilerplate); 233 files at the cap hold 31%.

| Change | Chunks embedded (14k folder) | Accuracy (team / OrgSmith / sample Hit@1) | Decision |
|---|---|---|---|
| Embed each repeated chunk text once (`ChromaIndex.embed`), all models | 84,725 → 57,714 | identical for Harrier 270M and bge-small; stop + resume gives identical vectors | **keep** |
| Cap 50 instead of 100 (w_kw 0.25) | 57,714 → 44,795 | 0.633 → 0.636 / 0.621 = / 0.861 = | **keep** for Harrier 270M |
| Spreadsheets (csv/tsv/xlsx) capped at 10 | 44,795 → 38,539 | within 1 pt (w_kw 1) | not adopted: test-set spreadsheets are tiny (removed 95 chunks), so untested on big CSVs |

Total: 84,725 → 44,795 chunks (−47%), roughly 11 → 6 min of embedding on the M5 Pro GPU (~130 chunks/s) and
47 → 25 min on its CPU (~30 chunks/s); estimates from chunk counts, since the timed runs shared the GPU with other
jobs. The repeated-text check costs ~4 ms per 85,000 chunks, so folders without copies lose nothing.
`api_eval --max-chunks N` overrides the cap.

## Notes
- The cap's cost shows up in the 24 team queries aimed at a file over 100 chunks: Hit@1 0.917 → 0.833 (2 queries).
  A query for a detail deep inside a textbook can miss; the file-level queries we have mostly don't.
- A capped file keeps its full chunk count (`IndexedFile.n_chunks`) for the size penalty.
- Parth's ~90 min with Qwen on a GPU isn't explained by this Mac (about 10 min). Running
  `python -m evaluation.index_bench --models Qwen/Qwen3-Embedding-0.6B --limit-chunks 2000` on his machine will show
  which stage is slow.

# Models inside the app's search (Nov 12, 2026)

`python -m evaluation.api_eval` runs each model in `refinder/models.py` through `evaluation/database.py` exactly as
the app does: BM25 + filename/folder bonus + exact-phrase bonus + meaning ranking, fused by rank, with each model's
own chunk budget, and the whole-file vector + gte reranker for the Harrier models. Exact-duplicate files count as
hits, as in `evaluation.custom` (the app ranks two identical copies one after the other). Mac GPU (MPS).

| Model (chunks per file) | Team Hit@1 / @5 | OrgSmith | Sample | Team embedding | Search p50 |
|---|---|---|---|---|---|
| bge-small (20, head) | 0.552 / 0.776 | 0.609 / 0.926 | 0.878 / 0.974 | 7 s | 17 ms |
| MiniLM (20, head) | 0.555 / 0.776 | 0.630 / 0.936 | 0.887 / 0.974 | 17 s | 25 ms |
| **Harrier 270M (100, even) + file vector + reranker** | **0.600 / 0.788** | 0.623 / 0.928 | 0.870 / 0.974 | 54 s | 406 ms |
| Harrier 0.6B (100, even) + file vector + reranker | 0.614 / 0.808 | 0.625 / 0.931 | 0.887 / 0.974 | 117 s | 423 ms |

## What the app's fusion does to each model (same indexes, only the weights changed)
| Change to the fusion | bge-small team / OrgSmith / sample | Harrier 270M | Harrier 0.6B |
|---|---|---|---|
| as shipped (name 0.05, phrase 0.03, BM25 1, meaning 1) | 0.552 / 0.609 / 0.878 | 0.600 / 0.623 / 0.870 | 0.614 / 0.625 / 0.887 |
| no filename/folder bonus | 0.509 / 0.783 / 0.852 | 0.577 / 0.816 / 0.843 | 0.586 / 0.833 / 0.861 |
| meaning ranking only | 0.491 / 0.754 / 0.878 | 0.614 / 0.785 / 0.904 | 0.664 / 0.816 / 0.939 |
| BM25 weight 0.25 | 0.567 / 0.613 / 0.887 | 0.635 / 0.621 / 0.861 | 0.645 / 0.616 / 0.896 |
| BM25 only | 0.405 / 0.776 / 0.783 | | |

- The filename/folder bonus costs OrgSmith 16–21 points for every model (its questions share words with folder
  names, so whole folders get the same boost) and gains the team corpus 2–4 points. Parth tuned it on filename
  and exact-phrase queries, which these test sets don't have, so it may still be right for real users: needs a
  team decision, not changed here.
- Harrier's own meaning ranking is the best single signal on the team corpus and sample; mixed with BM25 at equal
  weight it loses 1–5 points there. A per-model fusion weight (in `ModelSpec`) would let Harrier keep it.
- The app's Harrier meaning ranking (0.614 / 0.785 / 0.904) is below the benchmark's (0.648 / 0.823 / 0.957):
  the app scores only files near the top 400 chunks and 100 file vectors, while the benchmark scores every file.
- Search: the Harrier reranker adds ~0.4 s per query on the Mac GPU; CPU not measured yet.

## Per-model BM25 weight (Nov 12, 2026)
`ModelSpec.w_kw` sets BM25's weight against the meaning ranking (weight 1); filename and phrase bonuses unchanged.
`python -m evaluation.api_eval --models harrier-270m --w-kw 1 0.5 0.25 0.1 0` (one index, five fusions, Mac GPU):

| Harrier 270M, w_kw | Team Hit@1 / @5 | OrgSmith | Sample |
|---|---|---|---|
| 1 (old) | 0.598 / 0.789 | 0.623 / 0.928 | 0.870 / 0.974 |
| 0.5 | 0.611 / 0.806 | 0.623 / 0.931 | 0.861 / 0.974 |
| **0.25 (shipped)** | **0.633 / 0.820** | 0.621 / 0.926 | 0.861 / 0.983 |
| 0.1 | 0.618 / 0.842 | 0.618 / 0.924 | 0.861 / 1.000 |
| 0 (meaning only + bonuses) | 0.624 / 0.841 | 0.616 / 0.919 | 0.861 / 1.000 |

Rule: best team Hit@1 losing at most 1 point on OrgSmith and 1 sample query. 0.25 passes (+23 team queries).
Keywords still help a little: 0 is below 0.25 on every set. Only Harrier 270M was swept; Harrier 0.6B, bge-small
and MiniLM keep 1. (w_kw 1 gives 0.598 here vs 0.600 above: run-to-run GPU noise.) Idea from scry
(github.com/xxx12e/scry), which weights meaning 0.7 / keywords 0.3.

# Fast models with the search extras (Nov 12, 2026)

Question: can a small model index much faster than Harrier 270M and stay as accurate? `api_eval --extras` gives any
model Harrier's search extras (whole-file vector + size penalty + gte reranker fused by rank); every model was swept
over BM25 weights 1 / 0.5 / 0.25 / 0.1 / 0, through the app's real search, 20 chunks per file (first half + spread)
unless noted. Rule: team Hit@1 >= 0.606 (at most 3 points under Harrier, agreed with Andrew), OrgSmith and sample at
most 1 point under Harrier, indexing at least 3x faster.

| Model (params) + extras, best weight | Team | OrgSmith | Sample | GPU chunks/s | CPU chunks/s | Result |
|---|---|---|---|---|---|---|
| Harrier 270M, 50/file, 0.25 (before) | 0.636 | 0.621 | 0.861 | 90 | 22 (ONNX) | baseline |
| **MongoDB/mdbr-leaf-ir (23M), 0.25** | **0.653** | **0.623** | **0.870** | **750** | **187** | **pass: better on all three, ~8x faster** |
| Snowflake/snowflake-arctic-embed-s (33M), 0.5 | 0.627 | 0.632 | 0.878 | 434 | 95 | pass |
| ibm-granite/granite-embedding-small-english-r2 (47M), 0.5 | 0.617 | 0.609 | 0.870 | — | — | borderline (OrgSmith −1.2) |
| bge-small (33M), 0.1 | 0.594 | 0.601 | 0.887 | — | — | fail |
| MiniLM (22M), 0.25 | 0.598 | 0.613 | 0.878 | — | — | fail (team) |
| potion-retrieval-32M (static), 1 | 0.555 | 0.625 | 0.896 | — | — | fail (team) |

- mdbr-leaf-ir passes at every BM25 weight (team 0.642–0.655), so the choice of 0.25 isn't what makes it win.
- Speeds: `index_bench --limit-chunks 2000`, M5 Pro, nothing else running. mdbr-leaf-ir has a Dense projection, so
  it runs on PyTorch on CPU (the ONNX path only reproduces pooling); 187 chunks/s is without ONNX.
- On Andrew's 14k-file Downloads folder: ~31,600 chunks to embed (20/file, repeated text once) vs 44,795 for
  Harrier, so about 40 s vs 8 min on the GPU and 3 min vs 35 min on the CPU (estimates from chunk counts).
- Search through `/search` (sample corpus, GPU, reranker and sentence snippets included): 0.36–0.49 s.
- `MongoDB/mdbr-leaf-ir-asym` was not tested: it encodes documents with the 109M teacher, so indexing gets slower.
- Added to the registry as `leaf-ir` ("Fast + accurate"). The app's default model is unchanged.

**Outside check (BEIR, Nov 13; model alone, best chunk per document, no app extras), nDCG@10:**

| Model | SciFact | NFCorpus |
|---|---|---|
| mdbr-leaf-ir | 0.698 | 0.359 |
| Harrier 270M | 0.716 | 0.365 |
| bge-small | 0.725 | 0.345 |
| BM25 | 0.686 | 0.321 |

With the app's reranker (gte, top 30, fused by rank; `beir --rerank Alibaba-NLP/gte-reranker-modernbert-base`):

| Model + reranker | SciFact | NFCorpus |
|---|---|---|
| mdbr-leaf-ir | 0.749 | 0.380 |
| Harrier 270M | 0.753 | 0.383 |

Hit@1 / Hit@5 / Hit@10 (any relevant document in the top k), with the reranker:

| Model + reranker | SciFact | NFCorpus |
|---|---|---|
| mdbr-leaf-ir | 0.637 / 0.840 / 0.870 | 0.489 / 0.709 / 0.749 |
| Harrier 270M | 0.630 / 0.847 / 0.887 | 0.498 / 0.703 / 0.762 |

On public data mdbr-leaf-ir is 1.8 / 0.6 points under Harrier 270M alone and 0.4 / 0.3 under it with the reranker,
so "about as accurate", not better: its lead on our three sets (picked among 7 models on those same sets) is within
selection noise. The ~8x indexing speed holds
either way. Stronger check still open: fresh blind queries for files that have none (Next steps, item 2).

## Chunk only what's kept (Nov 13, 2026)
Before embedding, the app chunked every file whole and then kept 20-50 chunks per file: on Andrew's 14,224-file index,
706,967 chunks made to keep ~46,000 (120 s with mdbr-leaf-ir's tokenizer, the "understanding 0%" wait).
`Embedder.chunk_pieces_capped` chunks files up to 3x the cap exactly as before (13,800 of 14,224 files), and longer
files only around the kept positions, estimated from length (`CHARS_PER_CHUNK = 450`); their chunk count for the
size penalty is estimated too (median estimate/true 0.99 for mdbr-leaf-ir, 0.85 for Harrier).

| Model | Chunking, 14k index | Team | OrgSmith | Sample (Hit@1, before → after) |
|---|---|---|---|---|
| mdbr-leaf-ir | 120 s → 8 s | 0.653 → 0.652 | 0.623 = | 0.870 = |
| Harrier 270M | 89 s → 10 s | 0.636 → 0.633 | 0.621 = | 0.861 = |
| bge-small | — | 0.552 → 0.548 | 0.609 = | 0.878 = |

Kept (rule: no set drops more than 1 point). Stop + resume still gives identical vectors. Chunking on 4 threads
(own tokenizer copy each) gave 8.3 → 6.9 s, and 4-8 worker processes were slower than one (start-up), so neither
was kept: the tokenizer already uses several cores.

## Keyword index: each distinct text once (Nov 13, 2026)
`_set_keyword` tokenized, stemmed and word-counted every copy of a duplicated file again (32% of the characters of
Andrew's 14k-file index are in copies), and counted words in a second pass over the phrase strings. It now does each
distinct text once and gives copies the same result. Output is identical (vocab, phrase strings, word counts in the
same order, filter tables, BM25 scores for 50 queries; mdbr-leaf-ir Hit@1 0.652 / 0.623 / 0.870 unchanged).
Time on the 14k index: 12.3 -> 9.8 s (3 runs each). Runs on every Replace all, Add folder and backend start.

> **Note (Dec 31, 2026): A + B is not in this code.** The next two sections were measured in a checkout with an
> uncommitted ranking tweak ("A + B": folder names only for short queries, and a year bonus) and a reranker header hook.
> Where they say "in the app", that means that checkout. This branch ranks as "Before (as shipped)", and
> `search_lab.py` here no longer has the A, B, no-folder-credit and header variants. Don't retry them.

# Four search ideas, checked across test sets (Nov 13, 2026)

Goal: higher Hit@1 on many kinds of data, not only on our own test sets. Model: mdbr-leaf-ir + reranker, the app's
real search (`python -m evaluation.search_lab`).

## Rules (written before any result)
- Question sets: team corpus (660), OrgSmith (419), sample (115), and FinanceBench (150 analyst questions over 368
  public 10-K/10-Q filings, new to this work). Guard sets: lookups generated from each corpus (2-4 consecutive
  filename words, the same with two letters swapped, 6 consecutive words of the text), so that finding a file by
  its name or a phrase keeps working.
- Each idea has a few variants fixed in advance. A variant is chosen on three question sets and scored on the
  fourth, rotating (leave-one-set-out), so no set is scored with a choice made on it.
- **Keep** only if the held-out average Hit@1 goes up with its 90% bootstrap interval above 0, no set loses more
  than 1 point held-out, and lookups lose at most 1 point. Kept changes become the base for the next idea.
- Order and variants:
  1. Filename/folder bonus: as shipped; no folder credit; only for queries of 3 words or fewer; a third of the
     weight for longer queries; only when the name covers half the query or more; none.
  4. Numbers: files whose filename or first 10 words hold every number in the query ("Spring 2023 Exam 2",
     "FY2018") get a bonus of 0.008 / 0.016 / 0.03 (one top RRF rank is 0.016).
  2. Reranker sees each chunk after its document's first 20 words (lab #16).
  3. Chunks per file: 20 first (now), 50 first, 50 spread. Costs indexing time, so reported with the cost.

## Results: the four ideas (leave-one-set-out, rules above)
Hit@1 / Hit@5; lookups = filename / typo / phrase kinds pooled over all corpora.

| Idea, variant | Team | OrgSmith | Sample | FinanceBench | Lookups |
|---|---|---|---|---|---|
| Before (as shipped) | 0.652 / 0.847 | 0.623 / 0.919 | 0.870 / 0.983 | 0.327 / 0.667 | 0.965 |
| 1. no folder credit | 0.653 | 0.656 | 0.870 | 0.327 | 0.965 |
| 1. name bonus only for queries of 3 words or fewer | 0.629 | 0.773 | 0.887 | 0.293 | 0.899 |
| 1. a third of the weight for longer queries | 0.648 | 0.630 | 0.904 | 0.307 | 0.963 |
| 1. only when the name covers half the query | 0.629 | 0.706 | 0.896 | 0.293 | 0.965 |
| 1. no name bonus | 0.629 | 0.773 | 0.896 | 0.293 | 0.681 |
| 4. numbers match, bonus 0.008 | 0.648 | 0.623 | 0.861 | 0.507 / 0.767 | 0.968 |
| 2. reranker sees the first 20 words | 0.647 / 0.855 | 0.618 / 0.924 | 0.887 | 0.347 / 0.687 | 0.965 |
| 3. 50 chunks, first | 0.645 | 0.623 | 0.870 | 0.273 / 0.700 | 0.965 |
| 3. 50 chunks, spread | 0.644 | 0.623 | 0.870 | 0.287 / 0.740 | 0.963 |

**None passed the rule.**
- 1: the variants trade sets against each other. Without a name bonus OrgSmith gains 15 points but the team corpus
  loses 2.3, FinanceBench 3.4 and filename lookups 28 (the bonus is what finds a file by its name). Held-out average
  −0.8 [−2.0, +0.4].
- 4: FinanceBench +18 points (its questions name a fiscal year, its filenames hold it: `3M_2018_10K`), but chosen
  on the other three sets the bonus is 0, so held-out −0.3 [−0.7, 0]. The 4 questions it lost elsewhere all
  hinge on a one-digit number ("k + 2", "level 5"). The team's number questions are already at 0.903 in the app
  (the 0.19 above was meaning only, without BM25 and the filename bonus).
- 2: held-out +0.7 [−0.6, +2.0]: not proven. In the app's fusion it is much weaker than in the lab (#16).
- 3: no gain at Hit@1 anywhere, and 43% more chunks to embed (29,400 → 41,900 distinct on Andrew's 8,333-file
  Downloads index). FinanceBench Hit@5 rises (0.667 → 0.740): long filings benefit from more coverage, but not at #1.

## After the fact: two narrower variants (now in the app)
Designed **after** seeing the results above, so these numbers are optimistic until fresh data confirms them.
- **A. Folder names count only for queries of 3 words or fewer.** Removing folder credit everywhere was tested
  first and costs folder lookups ("practice exams spring 2023": 0.995 → 0.920 Hit@1, a new guard set of 200),
  so short lookup-style queries keep it. Long questions often name a client or course that is also a folder name,
  which boosted every file in that folder alike.
- **B. Years, not all numbers.** Files whose filename or first 10 words hold every year (1900-2099) in the query get
  +0.008 (half a top rank). One-digit numbers, which caused all the losses in 4, no longer count.

`python -m evaluation.search_lab --only after` (90% intervals of the change vs before, per set):

| Variant | Team | OrgSmith | Sample | FinanceBench | name / typo / phrase / folder lookups |
|---|---|---|---|---|---|
| Before | 0.652 | 0.623 | 0.870 | 0.327 | 0.996 / 0.906 / 0.987 / 0.995 |
| A | 0.653 [−0.3, +0.6] | 0.656 [+2.0, +4.7] | 0.870 | 0.327 | same |
| B | 0.652 | 0.623 | 0.870 | 0.527 [+14.4, +26.7] | same |
| **A + B (in the app)** | **0.653** | **0.656** | **0.870** | **0.527** | **same** |

No set and no lookup kind got worse. A's gain comes from 3 of 8 OrgSmith companies (quillon-harbor +7 questions,
saltmarsh +4, verdant-health +3), B's from FinanceBench only. Confirm both on fresh queries before trusting the
size of the gain.

Through the app's own code (`ChromaIndex.signals` + `fuse`, as `api_eval` runs it), Hit@1 / Hit@5 / Hit@10: team
0.653 / 0.847 / 0.897, OrgSmith 0.656 / 0.924 / 0.990, sample 0.870 / 0.983 / 0.991, FinanceBench 0.533 / 0.780 /
0.853 (before: 0.327 / 0.667). Search p50 ~400 ms, unchanged. The reranker experiment hook
(`RERANK_HEADER_WORDS`, default 0) stays in `database.py` for the next try of idea 2.

# Rerankers compared, on our sets and public sets (Nov 13, 2026)

Goal: a reranker that is better on data we have never seen, not only on our own test sets.
`python -m evaluation.reranker_check`

## Rules (written before any result)
- Candidates, all Apache-2.0, used exactly as the app uses its reranker (top 30 nearest chunks, fused by rank with
  the meaning ranking, default prompt, nothing tuned): gte-reranker-modernbert-base (now, 149M),
  ibm-granite/granite-embedding-reranker-english-r2 (149M), mixedbread-ai/mxbai-rerank-base-v2 (0.5B),
  Qwen/Qwen3-Reranker-0.6B (0.6B). Not tested: jina-reranker-v3 (non-commercial license), bge-reranker-v2-m3
  (no gain on Nov 2, lab #14).
- Seven question sets, Hit@1 each, equal weight: team, OrgSmith, sample, FinanceBench through the app's real
  search (`search_lab`, ranking as committed), plus three public BEIR sets never tuned on: SciFact, NFCorpus, FiQA
  (mdbr-leaf-ir best chunk per document, its top 30 documents reranked and fused by rank as in the app; nDCG@10
  also reported). Guard: the filename / typo / phrase / folder lookups.
- Added after a dry run with the current reranker only, before any candidate was scored: the reranker reads at
  most 512 tokens of each BEIR document, for every model (the app gives it ~200-token chunks; whole long abstracts
  made SciFact alone take 11 min).
- The model is chosen on six sets and scored on the seventh, rotating (leave-one-set-out).
- **Keep** only if the held-out average Hit@1 goes up with its 90% bootstrap interval above 0, no set loses more
  than 1 point held-out, lookups lose at most 1 point, and a search takes 1 s or less (p50, this Mac, MPS).

## Results (run stopped by hand after FiQA with gte only; the decision could no longer change)

Hit@1 (BEIR nDCG@10 in brackets). Search = p50 of a whole search on the team set, this Mac.

| reranker | team | OrgSmith | sample | FinanceBench | SciFact | NFCorpus | FiQA | search |
|---|---|---|---|---|---|---|---|---|
| (SciFact, first stage only) | | | | | 0.570 [0.698] | | | |
| gte-reranker-modernbert-base (now) | **0.652** | 0.623 | 0.870 | 0.327 | **0.637 [0.750]** | **0.492** [0.381] | 0.434 [0.436] | 0.42 s |
| granite-embedding-reranker-english-r2 | 0.639 | 0.625 | **0.887** | 0.280 | 0.617 [0.739] | 0.477 [0.374] | not run | 0.39 s |
| mxbai-rerank-base-v2 | 0.636 | **0.628** | 0.878 | 0.313 | 0.627 [0.743] | 0.489 [**0.385**] | not run | 0.78 s |
| Qwen3-Reranker-0.6B | 0.647 | 0.616 | 0.878 | **0.333** | 0.623 [0.744] | 0.477 [0.380] | not run | 1.45 s |

- **Decision: keep gte (no change).** Applied by hand, because the script stops before its rule step:
  - Qwen3 0.6B fails the speed rule (1.45 s per search).
  - Granite and mxbai each lose more than 1 point on one of our sets (granite FinanceBench -4.7, mxbai team -1.6),
    and the other one also loses more than 1 point there (mxbai FinanceBench -1.4, granite team -1.3). So whenever
    either is picked on the other six sets, the held-out set drops by more than 1 point, and no FiQA result could
    change that. The bootstrap interval and lookups were not computed.
- gte is best on 3 of 6 sets that all four finished (team, SciFact, NFCorpus Hit@1), including both public ones.
  No candidate beats it by more than 2 points anywhere (granite sample +1.7). mxbai's NFCorpus nDCG +0.4 is noise.
- Speed: the two bigger rerankers cost 2-3.5x per search for no accuracy gain. Swapping the reranker does not fix
  the misses.

## Baseline re-measured; locations kept (Dec 20, 2026, MM-05)
Keep rule (written before the run): MM-04 stores piece locations and adds `match` to results but must not move
ranking, so every accuracy number must be identical before (`ab0fafd`, `main`) and after (this branch).
Run: `python -m evaluation.api_eval --models leaf-ir --device cpu` (whole-file vector and gte reranker on), Linux
cloud CPU. Team corpus not run here (its files are on Andrew's Mac).

| Set | Code | Hit@1 | Hit@5 | Hit@10 | MRR | Chunks | Search p50 |
|---|---|---|---|---|---|---|---|
| OrgSmith (419) | before | 0.623 | 0.919 | 0.986 | 0.742 | 3,582 | 4.4 s |
| OrgSmith (419) | after | 0.623 | 0.919 | 0.986 | 0.742 | 3,582 | 4.2 s |
| Sample (115) | before | 0.870 | 0.983 | 0.991 | 0.926 | 264 | 4.1 s |
| Sample (115) | after | 0.870 | 0.983 | 0.991 | 0.926 | 264 | 3.8 s |

Kept: identical, and equal to the Nov 13 reference (0.623 / 0.870). Search times are slow because this machine has a
shared CPU and no GPU; they are not comparable with the Mac numbers above.
Pitfall found on the way: running the old code through a symlinked `datasets/` folder stops `lab.py` from excluding
OrgSmith's `TOC.md` and `PERMISSIONS.md` (the exclusion compares unresolved paths). `TOC.md` lists every filename,
which gave OrgSmith Hit@1 0.630. Use a real folder, not a symlink.

# Self-improvement loop (Dec 31, 2026)
Goal: more right files in first place and faster indexing, without losing filename, phrase and other lookups.
`python -m evaluation.score` (accuracy) and `python -m evaluation.speed` (indexing), leaf-ir with the gte reranker,
this Mac. Baseline = commit `8f258f5`. The check set is a held-out set of searches, looked at only a few times. Ranges
in brackets are 90% bootstrap ranges. "Lookups" are the generated name, typo, phrase, folder, type, latest and date
searches, pooled.

## Result

| | Baseline | Final (all five changes) |
|---|---|---|
| Hit@1 team | 0.654 | **0.689** |
| Hit@1 OrgSmith | 0.623 | **0.716** |
| Hit@1 sample | 0.878 | **0.965** |
| Hit@1 FinanceBench | 0.324 | **0.360** |
| Hit@1 average of the four | 0.620 | **0.6825** (+6.3 points, +4.3 to +8.5) |
| Hit@5 / Hit@10 average | | 0.874 / 0.931 |
| Hit@1 check set | 0.704 | **0.844** |
| Hit@1 lookups | 0.946 | 0.946 |
| Typical search | 0.42-0.66 s | 0.43-0.67 s |
| Indexing, team folder | 27.5 s | **7.8 s** |
| Indexing, all four sets | 225.9 s | **45.3 s** (read 18.0, keyword index 10.0, embed 17.0) |

## Kept: search
Changes in Hit@1 points as team / OrgSmith / sample / FinanceBench.
- **Sure-reranker bonus.** `W_SURE` (0.01) is added when the reranker's first file leads its second by `SURE_MARGIN`
  (0.02) or more. Alone: +1.8 / +8.4 / +7.8 / -1.3, average +4.2 (+2.7 to +5.6), check set 0.806. The two settings were
  first chosen on all four sets. A fixed grid afterwards (margin 0.01, 0.02, 0.03, 0.05 x bonus 0.005, 0.01, 0.015),
  picked on three sets and scored on the fourth, gave +2.1 held out, so expect less than +4.2 on new files. A bigger
  bonus, or forcing the file into first place, broke lookups.
- **The reranker reads the file's name.** The cleaned filename is a first line above each chunk. It is never embedded.
  Alone: +0.5 / +0.5 / +1.7 / +7.3, average +2.5 (+1.4 to +3.7). Most of it is picking the right year of the same
  company. Adding the parent folder gained nothing. Stress test with a meaningless name line on public sets: about 1
  point of Hit@1 lost on SciFact, NFCorpus and FiQA (nDCG@10 -0.001 / -0.005 / -0.001). Copies of a file share their
  best reranker score, whatever their names.
- Both together: +4.0 / +9.3 / +8.7 / +7.6, average +7.4 (+5.5 to +9.3), check set 0.838.

## Kept: indexing
- **Light reader processes**, without torch, one per core up to 15: all four sets 127.9 s. That run also had a garbage
  collector setting, dropped later because its gain was not proven.
- **Spreadsheets read in one pass**: one file 13.3 s -> 0.2 s. A shortcut for pypdf's font tables was kept at first and
  dropped when PDFium came in.
- With these two and the sure bonus: team 14.0 s, all four sets 132.4 s. Text and vectors identical to the baseline.
- **PDFs read with PDFium** (pypdfium2) instead of pypdf, with pypdf as the fallback. PDFium drops lines made only of
  spaces, so an empty line is put back there; without it paragraphs merged and team lost 1.5 points. The document is
  opened again every 50 pages to free memory (one textbook: peak 2.5 GB -> 0.4 GB). A file that crashes its reader
  fails alone. Accuracy of this change alone: team -0.5, FinanceBench +1.1, phrase lookups -3.4 (7 of the 8 lost
  phrases hold a word the old reader glued together or split wrongly).
- PDFium cost some accuracy on top of the two search changes: FinanceBench -4.0 (11 searches won, 17 lost), team -0.5,
  average -1.1 (-2.7 to +0.5), check set +0.6. Kept for the speed.

## Tried and not kept
- Order guard, "never rank a file below one it beats in both the keyword and the reranker list": average +5.9,
  OrgSmith +16.7, but filename searches with one extra word fell from 99 to 76 in a simulation. Softer versions added
  at most +1.3.
- Reranker also reads each top file's best keyword passage: +0.8 at best. It lifts wrong files nearly as often.
- Reranker reads neighbouring chunks: +0.57 at best, and reranker time went from 0.35 to 0.62 s.
- PDFium without the empty-line fix: team -1.5.
- Bundle of the three near-misses: keyword passages for the top 10 keyword files, each reranked chunk read with its
  next chunk, and the order guard (only for files with a name share of 0.5 or more), on top of the two search changes
  with the old PDF reader. By rule never a candidate to keep. Against the two search changes: Hit@1 team 0.0 (34 won,
  34 lost), OrgSmith +2.9, sample +2.6, FinanceBench +0.7, average +1.5 (-0.2 to +3.2). Team Hit@5 -1.2, FinanceBench
  Hit@5 +4.7 and Hit@10 +8.4. Typical team search 0.975 s against 0.453 s (30 searches, nothing else running). Fails on
  the average gain (under 2 points), team Hit@5 and search time. Check set not scored.

## Notes
- `search_lab.py` builds its own "shipped" ranking. It picks up the names automatically but lacks the sure bonus, so
  its results, and those of `reranker_check.py`, which uses it, no longer match the app. Use `evaluation/score.py`.
- The public sets in `reranker_check.py` and `beir.py` rerank text only and show no names.

## Open
- The packaged app must bundle PDFium's library. `packaging/build_backend.sh` doesn't name pypdfium2; not tested.
- After a reader crash, the files not read yet are read one at a time, so a big folder gets slow.
- Searching while 15 readers run is about 30% slower: 0.58 s against 0.45 s (median of the same 20 team searches,
  while the 1,373 files of all four sets were being read). Not measured during embedding.
