"""Rerankers compared on our four question sets and on public BEIR sets, with a leave-one-set-out check.

Each candidate is a public cross-encoder used exactly as the app uses its reranker: it re-scores the 30 nearest
chunks and its order is fused by rank with the meaning ranking. Nothing is tuned. Our sets (team, OrgSmith, sample,
FinanceBench) run through the app's real search code with mdbr-leaf-ir (evaluation/search_lab.py); the BEIR sets
(SciFact, NFCorpus, FiQA) rerank mdbr-leaf-ir's top 30 documents (evaluation/beir.py). Rules: ITERATIONS.md,
"Rerankers compared".

    python -m evaluation.orgsmith --company all && python -m evaluation.financebench   # test data, once
    python -m evaluation.reranker_check
"""

import dataclasses
import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from evaluation import beir, lab
from evaluation import search_lab as S
from evaluation.common import REPO_ROOT, RESULTS_DIR
from refinder import models
from refinder.embedder import Embedder

RERANKERS = ["Alibaba-NLP/gte-reranker-modernbert-base",  # the app's now; first, so ties go to it
             "ibm-granite/granite-embedding-reranker-english-r2",
             "mixedbread-ai/mxbai-rerank-base-v2",
             "Qwen/Qwen3-Reranker-0.6B"]
BEIR_SETS = ("scifact", "nfcorpus", "fiqa")
BEIR_MAX_TOKENS = 512  # the app's chunks are ~200 tokens; whole long abstracts made SciFact alone take 11 min
APP = {"index": "c20", "name": "shipped", "w_kw": S.BASE_SPEC.w_kw, "w_num": 0.0}
MAX_SEARCH_S = 1.0  # p50 of a whole search on this machine
LATENCY_QUERIES = 40


def free_rerankers() -> None:
    S._RERANKERS.clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def latency(ds: dict, embedder: Embedder, work: Path, reranker: str) -> tuple[float, float]:
    """p50 / p95 seconds of the app's search signals (query embedding, BM25, names, meaning + reranker)."""
    store = S.store_for(ds, "c20", embedder, work)
    models.MODELS[S.MODEL] = dataclasses.replace(S.BASE_SPEC, reranker=reranker)
    times = []
    for i, q in enumerate(q["query"] for q in ds["queries"][:LATENCY_QUERIES + 3]):
        t = time.perf_counter()
        store.signals(q, embedder.encode_query(q))
        if i >= 3:  # warm-up
            times.append(time.perf_counter() - t)
    return float(np.median(times)), float(np.percentile(times, 95))


def summarize(ranked: np.ndarray, qrels: list[dict[int, int]]) -> dict:
    first = np.array([next((i + 1 for i, d in enumerate(row) if int(d) in rel), 10**6)
                      for row, rel in zip(ranked, qrels)])
    return {"rank": first, "ndcg": beir.evaluate(ranked, qrels)["nDCG@10"]}


def beir_runs() -> dict:
    """Per BEIR set and reranker: rank of the first relevant document per query, and nDCG@10."""
    out = {}
    for name in BEIR_SETS:
        _, texts, queries, qrels = beir.load_beir(name)
        scores, _ = beir.dense_scores(S.BASE_SPEC.name, texts, queries)
        ranked = beir.top_k(scores)
        del scores
        out[name] = {"first stage only": summarize(ranked, qrels)}
        for r in RERANKERS:
            t = time.perf_counter()
            out[name][r] = summarize(beir.rerank(ranked, texts, queries, r, max_length=BEIR_MAX_TOKENS), qrels)
            free_rerankers()
            print(f"  [{name}] {r}: Hit@1 {S.hit1(out[name][r]['rank']):.3f}  nDCG@10 {out[name][r]['ndcg']:.3f}  "
                  f"({time.perf_counter() - t:.0f} s)", flush=True)
    return out


def main() -> None:
    dsets = lab.load_datasets() + [S.financebench()]
    for ds in dsets:
        S.prepare(ds)
    embedder = Embedder(S.BASE_SPEC.name, fp16=S.BASE_SPEC.fp16)
    work = Path(tempfile.mkdtemp(prefix="refinder_reranker_check_"))
    team = next(d for d in dsets if d["name"] == "team")

    ours, speed = {}, {}
    for r in RERANKERS:
        # None = the spec's own reranker, whose signals are already cached by search_lab.
        ours[r] = S.run(dsets, {**APP, "reranker": None if r == S.BASE_SPEC.reranker else r}, embedder, work)
        speed[r] = latency(team, embedder, work, r)
        free_rerankers()
        print(f"  {r}: " + "  ".join(f"{s} {S.hit1(ours[r][s]['q']):.3f}" for s in S.SETS)
              + f"   search p50 {speed[r][0]:.2f} s", flush=True)
    bres = beir_runs()

    sets = list(S.SETS) + list(BEIR_SETS)
    ranks = {r: {**{s: ours[r][s]["q"] for s in S.SETS}, **{b: bres[b][r]["rank"] for b in BEIR_SETS}}
             for r in RERANKERS}
    clusters = {**{s: ours[RERANKERS[0]][s]["cl"] for s in S.SETS},
                **{b: np.arange(len(bres[b][RERANKERS[0]]["rank"])) for b in BEIR_SETS}}  # BEIR: one per query
    macro = lambda r, ss: float(np.mean([S.hit1(ranks[r][s]) for s in ss]))
    kinds = lambda r: np.concatenate([ours[r][s]["kind"] for s in S.SETS])
    lks = lambda r: np.concatenate([ours[r][s]["lk"] for s in S.SETS])

    print("\n== Hit@1 per set (BEIR nDCG@10 in brackets), lookups name/typo/phrase/folder, search p50 / p95")
    print(f"  {'reranker':<52}" + "".join(f"{s[:12]:>14}" for s in sets) + f"{'average':>9}  lookups")
    for b in BEIR_SETS:
        print(f"  {'(' + b + ': first stage only)':<52}" + " " * 14 * sets.index(b)
              + f"{S.hit1(bres[b]['first stage only']['rank']):>6.3f} [{bres[b]['first stage only']['ndcg']:.3f}]")
    for r in RERANKERS:
        cells = [f"{S.hit1(ranks[r][s]):.3f}" + (f" [{bres[s][r]['ndcg']:.3f}]" if s in BEIR_SETS else "")
                 for s in sets]
        print(f"  {r:<52}" + "".join(f"{c:>14}" for c in cells) + f"{macro(r, sets):>9.3f}  "
              + "/".join(f"{S.hit1(lks(r)[kinds(r) == k]):.3f}" for k in ("name", "typo", "phrase", "folder"))
              + f"   {speed[r][0]:.2f} / {speed[r][1]:.2f} s")

    # Leave one set out among the rerankers fast enough to ship; ties go to the current one.
    base = RERANKERS[0]
    fast = [r for r in RERANKERS if r == base or speed[r][0] <= MAX_SEARCH_S]
    chosen = {s: max(fast, key=lambda r: macro(r, [t for t in sets if t != s])) for s in sets}
    deltas = {s: S.hit1(ranks[chosen[s]][s]) - S.hit1(ranks[base][s]) for s in sets}
    d_macro = float(np.mean(list(deltas.values())))
    ci = S.boot_macro([(ranks[chosen[s]][s], ranks[base][s], clusters[s]) for s in sets])
    deploy = max(fast, key=lambda r: macro(r, sets))
    d_lk = S.hit1(lks(deploy)) - S.hit1(lks(base))
    keep = (deploy != base and d_macro > 0 and ci[0] > 0 and min(deltas.values()) >= -S.MARGIN
            and d_lk >= -S.MARGIN)
    print(f"\n  within {MAX_SEARCH_S:.0f} s per search: {fast}")
    print("  held-out (chosen on the other 6 sets): "
          + "   ".join(f"{s} {deltas[s] * 100:+.1f} ({chosen[s].split('/')[-1]})" for s in sets))
    print(f"  held-out average {d_macro * 100:+.1f} pts, 90% CI [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]   "
          f"deployed: {deploy}, lookups {d_lk * 100:+.1f} pts")
    print(f"  DECISION: {'KEEP ' + deploy if keep else 'REVERT (keep ' + base + ')'}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"reranker_check_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({
        "hit1": {r: {s: S.hit1(ranks[r][s]) for s in sets} for r in RERANKERS},
        "ndcg10": {b: {r: v["ndcg"] for r, v in bres[b].items()} for b in BEIR_SETS},
        "lookups": {r: S.hit1(lks(r)) for r in RERANKERS}, "search_s": speed,
        "held_delta": deltas, "chosen": chosen, "macro": d_macro, "ci": ci, "deploy": deploy, "keep": keep,
    }, indent=2))
    print(f"saved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
