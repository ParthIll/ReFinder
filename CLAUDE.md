# ReFinder

Local semantic file search for macOS (Windows from March 2027). A user picks folders; ReFinder indexes them on the
computer and finds files from a description of what is in them. File contents and queries never leave the
computer. UT Austin student team.

**Direction (Dec 19, 2026):** ReFinder finds the exact spot (the page, slide, screenshot, or second of a recording)
from what you remember, entirely on your computer. One search box with lenses (All, Documents, Images,
Recordings). Images, audio and video are turned into located text first, then a picture-vector index is added.
Nothing records in the background. See `docs/ROADMAP.md` and `docs/decisions/`.

## Where things are

| Need | Read |
|---|---|
| What the code does today (indexing, storage, search, fusion, models, preview, packaging, platforms) | `docs/ARCHITECTURE.md` |
| Shared formats: `Piece`, result `match`, `/status`, `/preview`, file ids | `docs/CONTRACTS.md` |
| Phases, tasks MM-01..MM-53 with owners and status, targets, gates | `docs/ROADMAP.md` |
| Why we chose what we chose | `docs/decisions/` |
| Competitors, model picks, licences, timing | `docs/research/2026-12-multimodal.md` |
| Every measured accuracy and speed result | `evaluation/ITERATIONS.md` |

Key code: `evaluation/server.py` (FastAPI app), `evaluation/database.py` (`ChromaIndex`: manifest + BM25 + Chroma,
ranking), `refinder/extract.py` (pieces with locations), `refinder/embedder.py`, `refinder/models.py` (model
registry, default `bge-small`), `frontend/` (Tauri + React app), `packaging/` (PyInstaller backend).

Facts that older notes got wrong: there is no SQLite (state is `manifest.json` in the index folder plus Chroma);
`/search` allows k up to 100; `refinder/indexer.py` is not used by the server; the app's default model is
`bge-small`, not MiniLM.

Planning also lives in Notion "ReFinder HQ" (older Feature Backlog IDs like M04, Decision Log DEC01-DEC08). Still
open from there: chunk overlap is 50 tokens in code vs 40 in the PRD.

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
uvicorn evaluation.server:app --reload          # API at http://127.0.0.1:8000/docs
HF_HUB_OFFLINE=1 ...                            # prove a command runs offline once models are cached
pytest -q                                       # once tests exist (MM-03)
python -m evaluation.api_eval --models leaf-ir  # accuracy through the app's real search
python -m evaluation.custom --corpus evaluation/sample/Corpus --queries evaluation/sample/queries.csv \
    --models BAAI/bge-small-en-v1.5
python -m evaluation.custom --corpus "ReFinder File Corpus"   # team corpus
python -m evaluation.beir --datasets scifact --models BAAI/bge-small-en-v1.5
python -m evaluation.lab --model harrier270 --set w_mean=1 w_size=0.02 w_ce=1 ce=gte --speed --key index --grid cap100
cd frontend && npm run build:app                # packaged .app (backend + Tauri), about 1.5 GB
```

Embedding caches go to `.cache/eval/`, keyed by model + chunk params + corpus content; pass `--fresh` to re-time
indexing.

## Evaluation data

- Team corpus: Google Drive folder "ReFinder File Corpus", one subfolder per member with per-folder query CSVs.
  Mirror it locally as `ReFinder File Corpus/` at the repo root (gitignored). 280 files, 660 questions.
- Other sets: OrgSmith and FinanceBench (`evaluation/orgsmith.py`, `financebench.py` download into `datasets/`),
  BEIR (`evaluation/beir.py`), and `evaluation/sample/` (45 files, 115 queries, committed).
- Never commit corpora, results, caches or index data: `.cache/`, `evaluation/results/`, `chroma_db/`,
  `datasets/`, `ReFinder File Corpus/`. Test items for new media sets are never committed either.
- 54 team-corpus files are exact duplicates. Ties count as hits; any rank fusion must give tied scores the same
  rank (`_tied_ranks`).
- Tune only with `python -m evaluation.lab` (leave-one-member-out + bootstrap). OrgSmith and sample are never tuned
  on.
- Current reference: leaf-ir + gte, team Hit@1 0.652, OrgSmith 0.623, sample 0.870 (Nov 13; re-measure on `main`
  before comparing, MM-05). PRD gate: Hit@1 >= 0.75, Hit@5 >= 0.90.
- Andrew/ alone (50 synthetic PDFs, 150 queries), Oct 14 baseline: bge-small Hit@1 134/150, Hit@5 148/150,
  MRR 0.935; BM25 133/147; BGE+BM25 RRF Hit@1 137/150.
- Older checks: OrgSmith (441 questions) BM25 Hit@1 0.782 beat bge-base 0.773, bge-small 0.762, Qwen3-0.6B 0.694;
  sample with bge-small paragraph chunks Hit@1 0.878 / Hit@5 1.000, BM25 0.783 / 0.930. Exact-term misses and
  year/number queries remain the weak spots.

## Conventions

- Evaluate at the file level (unique files, file score = best chunk). Report Hit@1/3/5, MRR, per-category misses,
  latency, memory, index size.
- Freeze corpus, labels, model revision and chunk settings before comparing. Change one thing at a time.
- Write the keep rule in `evaluation/ITERATIONS.md` before seeing results. Small or after-the-fact gains are not
  committed.
- Accuracy checks always run with the reranker on.
- Don't embed filenames or folder names into chunk text. Query instructions go on queries only.
- Keep everything offline after the first model download. Don't log file text or raw queries.
- Keep to `docs/CONTRACTS.md`; change it by PR with backend and frontend owners reviewing.
- Tie commits and PRs to task IDs (e.g. `MM-04`).
- Docs: plain short sentences, tables over paragraphs, no invented numbers (mark estimates). The repo is public: no
  tester names or personal data.

## Working rules

- Commit and push freely to the `claude/` working branch; one draft PR into `main`. Nothing merges without Andrew.
- Never push to `main` or `testing-environment` directly. No PR into `testing-environment`.
- No attribution lines in commits or PRs.
- Ask before touching `refinder/indexer.py`.
- One Uvicorn process per index folder; never several workers on the same Chroma folder.
- Changing the model, dimension or chunking means re-embedding (`POST /model`); never mix vectors from two models.
- Put questions for Andrew on the last line of a message (he reads on his phone).

## Team

| Person | Role |
|---|---|
| Andrew | ML, lead: formats, keep rules, fusion, release, user study |
| Parth | ML: model bake-offs, test sets, language-model provider |
| Sanjay | Backend: text in images and scanned pages; answers endpoint |
| Elliot | Backend: index internals, video frames, Windows build; codebase-search plan |
| Dagem | Backend: background stages, transcripts, caching; email plan |
| Jishnu | Frontend: lenses, result cards, viewers, onboarding |

Branches: `main` holds the merged app and ML work (Dec 1, `ab0fafd`). `testing-environment`, `andrew` and
`andrew-model-picker` are older branches.
