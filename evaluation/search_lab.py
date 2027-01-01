"""Search changes tried through the app's real search code (evaluation/database.py), with overfitting checks.

Every query runs once per index setup through ChromaIndex with mdbr-leaf-ir (BM25 ranking, filename shares, exact
phrases, meaning ranking with whole-file vector + reranker). The signals are cached, and each ranking variant is
scored from them. Test sets: the team corpus, OrgSmith, the sample corpus and FinanceBench (real questions), plus
lookups generated from each corpus (a few consecutive filename words, the same with one typo, a 6-word phrase
from the text) so that finding a file by its name or a phrase keeps working.

Overfitting check (fixed before any run): a variant is chosen on three of the four question sets and scored on the
fourth, rotating (leave-one-set-out). A change is kept only if the held-out average Hit@1 goes up with its 90%
bootstrap interval above 0, no set loses more than 1 point held-out, and lookups lose at most 1 point.

    python -m evaluation.orgsmith --company all && python -m evaluation.financebench   # test data, once
    python -m evaluation.search_lab
"""

import argparse
import dataclasses
import hashlib
import json
import pickle
import random
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from evaluation import custom, lab
from evaluation.common import ALL_CODE, CACHE_DIR, REPO_ROOT, RESULTS_DIR
from evaluation.database import (PHRASE_CANDIDATES, RRF_K, SHORT_QUERY_WORDS, W_NAME, W_PHRASE, ChromaIndex, _STOP,
                                 _words)
from refinder import models
from refinder.embedder import Embedder

CACHE = CACHE_DIR.parent / "search_lab"
MODEL = "leaf-ir"
BASE_SPEC = models.MODELS[MODEL]
SETS = ("team", "orgsmith", "sample", "financebench")
INDEXES = {"c20": (20, "head"), "c50h": (50, "head"), "c50e": (50, "even")}  # chunks per file, which ones
NUM_HEADER_WORDS = 10  # a file's numbers come from its filename and its first this-many words
MARGIN = 0.01


def set_of(name: str) -> str:
    return "orgsmith" if name.startswith("org/") else name


def _key(*parts) -> str:
    h = hashlib.sha256(ALL_CODE.encode())
    for p in parts:
        h.update(str(p).encode() + b"\x1f")
    return h.hexdigest()[:16]


def _split(text: str) -> list[str]:
    """Words with camelCase and letter/digit runs split, as filename matching does: 'FY2018' -> fy, 2018."""
    return _words(re.sub(r"([a-z])([A-Z])|([A-Za-z])(\d)|(\d)([A-Za-z])", r"\1\3\5 \2\4\6", text))


def numbers(words: list[str]) -> set[str]:
    return {str(int(w)) for w in words if w.isdigit() and len(w) <= 8}  # '07' == '7'


# ---------------------------------------------------------------- data

def financebench() -> dict:
    root = REPO_ROOT / "datasets/FinanceBench/pdfs"
    paths, texts, pieces, _ = custom.load_corpus(root, workers=8)
    queries, _ = custom.load_queries([REPO_ROOT / "datasets/financebench_queries.csv"], root, paths)
    return dict(name="financebench", root=root, paths=paths, texts=texts, pieces=pieces, queries=queries,
                cluster=np.array([f"financebench:{paths[min(q['gold'])]}" for q in queries]))


def lookups(ds: dict, n_files: int) -> list[dict]:
    """Known-item lookups from `n_files` random files: 2-4 consecutive filename words, the same with two letters
    swapped, and 6 consecutive words of the text. Any file the lookup fits (all its words in the filename, or
    the phrase in the text) counts as correct."""
    rng = random.Random(ds["name"])
    names = [_split(Path(p).stem) for p in ds["paths"]]
    name_sets = [set(w) for w in names]
    flat = [f" {' '.join(_words(t))} " for t in ds["texts"]]
    out = []
    for f in rng.sample(range(len(names)), min(n_files, len(names))):
        w = names[f]
        good = [i for i, x in enumerate(w) if x.isalpha() and len(x) >= 3 and x not in _STOP]
        if good:
            k, g = min(rng.choice((2, 3, 4)), len(w)), rng.choice(good)
            start = rng.randint(max(0, g - k + 1), min(g, len(w) - k))
            q = w[start:start + k]
            gold = {i for i, s in enumerate(name_sets) if set(q) <= s}
            out.append({"query": " ".join(q), "gold": gold, "kind": "name"})
            long = [x for x in q if x.isalpha() and len(x) >= 5]
            if long:
                x = max(long, key=len)
                j = rng.randint(1, len(x) - 3)
                typo = x[:j] + x[j + 1] + x[j] + x[j + 2:]
                if typo != x:
                    out.append({"query": " ".join(typo if y == x else y for y in q), "gold": gold, "kind": "typo"})
        lines = [p.text.split() for p in ds["pieces"][f] if len(p.text.split()) >= 12]
        if lines:
            line = rng.choice(lines)
            s = rng.randint(0, len(line) - 6)
            q = " ".join(line[s:s + 6])
            core = " ".join(_words(q))
            if len(core.split()) >= 4:
                out.append({"query": q, "gold": {i for i, t in enumerate(flat) if f" {core} " in t}, "kind": "phrase"})
    out = [q for q in out if q["gold"]]
    for q in out:
        q["cluster"] = f"{ds['name']}:{ds['paths'][min(q['gold'])]}"
    return out


def folder_lookups(ds: dict, n: int) -> list[dict]:
    """Up to n lookups of 1-2 words of a folder name + 1-2 words of the filename ('practice exams spring 2023').
    Any file whose folder and filename hold those words counts as correct."""
    rng = random.Random("folder:" + ds["name"])
    parts = [[_split(x) for x in Path(p).parent.parts] for p in ds["paths"]]
    fwords = [{w for x in ps for w in x} for ps in parts]
    names = [_split(Path(p).stem) for p in ds["paths"]]
    good = lambda ws: [i for i, x in enumerate(ws) if x.isalpha() and len(x) >= 3 and x not in _STOP]
    out = []
    for f in rng.sample(range(len(names)), len(names)):
        dirs = [d for d in parts[f] if good(d)]
        if not dirs or not good(names[f]):
            continue
        d = rng.choice(dirs)
        g = rng.choice(good(d))
        dq = d[g:g + rng.choice((1, 2))]
        w = names[f]
        g = rng.choice(good(w))
        nq = w[g:g + rng.choice((1, 2))]
        gold = {i for i in range(len(names)) if set(dq) <= fwords[i] and set(nq) <= set(names[i])}
        out.append({"query": " ".join(dq + nq), "gold": gold, "kind": "folder"})
        if len(out) >= n:
            break
    return out


def prepare(ds: dict) -> None:
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(ds["texts"]):
        groups.setdefault(t, []).append(i)
    ds["dups"] = [g for g in groups.values() if len(g) > 1]
    n = 15 if ds["name"].startswith("org/") else 40
    ds["lookups"] = lookups(ds, n)
    ds["all_queries"] = ds["queries"] + ds["lookups"]
    ds["folder_lookups"] = folder_lookups(ds, n)
    firsts = [next((x.text for x in ps if x.text.strip()), "") for ps in ds["pieces"]]
    for part, qs in (("", ds["all_queries"]), ("folder_", ds["folder_lookups"])):
        ds[part + "qnums"] = [numbers(_split(q["query"])) for q in qs]
    ds["fnums"] = [numbers(_split(Path(p).stem)) | numbers(_split(" ".join(first.split()[:NUM_HEADER_WORDS])))
                   for p, first in zip(ds["paths"], firsts)]


# ---------------------------------------------------------------- signals (the slow part, cached)

_STORES: dict[tuple, ChromaIndex] = {}
_SIGS: dict[tuple, list[dict]] = {}
_RERANKERS: dict = {}  # one loaded copy of each reranker, shared by every test corpus's index


def store_for(ds: dict, index: str, embedder: Embedder, work: Path) -> ChromaIndex:
    key = (ds["name"], index)
    if key not in _STORES:
        max_chunks, sampling = INDEXES[index]
        models.MODELS[MODEL] = dataclasses.replace(BASE_SPEC, max_chunks=max_chunks, sampling=sampling)
        store = ChromaIndex(work / f"{ds['name'].replace('/', '_')}_{index}")
        store._rerankers = _RERANKERS
        store.replace(ds["root"], [str(ds["root"] / p) for p in ds["paths"]],
                      [[p.text for p in ps] for ps in ds["pieces"]], MODEL)
        t = time.perf_counter()
        store.embed(embedder, store.generation, threading.Lock())
        print(f"  [{ds['name']}] {index}: {store.count():,} chunks embedded in {time.perf_counter() - t:.1f} s",
              flush=True)
        _STORES[key] = store
    return _STORES[key]


def signals(ds: dict, index: str, embedder: Embedder, work: Path, part: str = "",
            reranker: str | None = None) -> list[dict]:
    """Per query (part "": questions, then lookups; part "folder_": folder lookups): the ranking signals.
    `reranker`: a cross-encoder in place of the model spec's own (None: the spec's)."""
    key = (ds["name"], index, part, reranker)
    if key in _SIGS:
        return _SIGS[key]
    queries = ds["folder_lookups"] if part else ds["all_queries"]
    tag = _key(ds["name"], len(ds["paths"]), *INDEXES[index], MODEL, BASE_SPEC,
               *([reranker] if reranker else []), *[q["query"] for q in queries])  # None: same key as before
    f = CACHE / f"sig_{tag}.pkl"
    if f.exists():
        _SIGS[key] = pickle.loads(f.read_bytes())
        return _SIGS[key]
    store = store_for(ds, index, embedder, work)
    models.MODELS[MODEL] = dataclasses.replace(BASE_SPEC, max_chunks=INDEXES[index][0], sampling=INDEXES[index][1],
                                               reranker=reranker or BASE_SPEC.reranker)
    t, out = time.perf_counter(), []
    for q in queries:
        words = [w for w in _words(q["query"]) if w not in _STOP]
        kw, _ = store._keyword_ranking(q["query"])
        dense = store._dense_ranking(embedder.encode_query(q["query"]), None, q["query"])
        out.append({"n_words": len(words), "keyword": np.asarray(kw, dtype=np.int64),
                    "name": store._name_scores(words),
                    "phrase": np.asarray(sorted(store._phrase_hits(q["query"], kw[:PHRASE_CANDIDATES])), dtype=int),
                    "dense": np.asarray([d for d, _, _ in dense], dtype=np.int64)})
    print(f"  [{ds['name']}] {index}: {len(out)} queries in {time.perf_counter() - t:.0f} s",
          flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    _SIGS[key] = out
    return out


# ---------------------------------------------------------------- ranking variants (cheap)

def fuse(sig: dict, n: int, qnums: set[str], fnums: list[set[str]], p: dict) -> np.ndarray:
    """The app's ranking (name "shipped", w_num 0) plus the variants under test. p["name"]: shipped | short_only |
    long_third | cover_half | none. p["w_num"]: bonus for files whose filename or opening words hold every number
    of the query."""
    long = sig["n_words"] > SHORT_QUERY_WORDS
    share = sig["name"]
    bonus = W_NAME * share ** (2 if long else 1)
    if p["name"] == "none" or (p["name"] == "short_only" and long):
        bonus = np.zeros(n)
    elif p["name"] == "long_third" and long:
        bonus = bonus / 3
    elif p["name"] == "cover_half":
        bonus = np.where(share >= 0.5, bonus, 0.0)
    score = np.array(bonus, dtype=np.float64)
    score[sig["phrase"]] += W_PHRASE
    score[sig["keyword"]] += p["w_kw"] / (RRF_K + np.arange(1, len(sig["keyword"]) + 1))
    score[sig["dense"]] += 1.0 / (RRF_K + np.arange(1, len(sig["dense"]) + 1))
    if p["w_num"] and qnums:
        score += p["w_num"] * np.array([qnums <= f for f in fnums])
    return score


def run(dsets: list[dict], p: dict, embedder: Embedder, work: Path) -> dict:
    """Ranks of the correct file per test set: questions, their clusters, lookups (+ kinds), number questions."""
    out = {s: {"q": [], "cl": [], "lk": [], "kind": [], "num": []} for s in SETS}
    for ds in dsets:
        n = len(ds["paths"])
        ranks = {}
        for part, queries in (("", ds["all_queries"]), ("folder_", ds["folder_lookups"])):
            if not queries:
                continue
            sigs = signals(ds, p["index"], embedder, work, part, p.get("reranker"))
            scores = np.stack([fuse(s, n, qn, ds["fnums"], p) for s, qn in zip(sigs, ds[part + "qnums"])])
            for g in ds["dups"]:  # either copy of an exact duplicate answers the query
                scores[:, g] = scores[:, g].max(axis=1, keepdims=True)
            ranks[part] = custom.ranks_of_gold(scores, queries)
        r = ranks[""]
        nq = len(ds["queries"])
        o = out[set_of(ds["name"])]
        o["q"].append(r[:nq])
        o["cl"].append(ds["cluster"])
        o["num"].append(np.array([bool(x) for x in ds["qnums"][:nq]]))
        o["lk"] += [r[nq:], ranks.get("folder_", np.array([], dtype=int))]
        o["kind"] += [np.array([q["kind"] for q in ds["lookups"]]),
                      np.array([q["kind"] for q in ds["folder_lookups"]], dtype=str)]
    return {s: {k: np.concatenate(v) for k, v in o.items()} for s, o in out.items() if o["q"]}


# ---------------------------------------------------------------- one experiment

def hit1(r: np.ndarray) -> float:
    return float(np.mean(r <= 1)) if len(r) else float("nan")


def boot_macro(pairs, n: int = 4000) -> tuple[float, float]:
    """90% interval of the average over sets of Hit@1(a) - Hit@1(b), resampling target files within each set."""
    rng = np.random.default_rng(0)
    stats = np.zeros(n)
    for a, b, cl in pairs:
        d = (a <= 1).astype(float) - (b <= 1).astype(float)
        _, inv = np.unique(cl, return_inverse=True)
        sums, cnt = np.bincount(inv, d), np.bincount(inv)
        idx = rng.integers(0, len(sums), (n, len(sums)))
        stats += sums[idx].sum(1) / cnt[idx].sum(1)
    stats /= len(pairs)
    return float(np.percentile(stats, 5)), float(np.percentile(stats, 95))


def experiment(label: str, key: str, values: list, p: dict, dsets, embedder, work, log: list) -> dict:
    """values[0] must be the current value (ties go to it). Returns p, updated if the change is kept."""
    res = {v: run(dsets, {**p, key: v}, embedder, work) for v in values}
    macro = lambda v, sets: float(np.mean([hit1(res[v][s]["q"]) for s in sets]))
    lk = lambda v: hit1(np.concatenate([res[v][s]["lk"] for s in SETS]))
    print(f"\n== {label}: {key} in {values}")
    print(f"  {'value':<12}" + "".join(f"{s:>13}" for s in SETS) + f"{'average':>9}{'numbers':>9}"
          f"{'lookups':>9}  name/typo/phrase/folder")
    for v in values:
        kinds = np.concatenate([res[v][s]["kind"] for s in SETS])
        lks = np.concatenate([res[v][s]["lk"] for s in SETS])
        num = np.concatenate([res[v][s]["q"][res[v][s]["num"]] for s in SETS])
        print(f"  {str(v):<12}" + "".join(f"  {hit1(res[v][s]['q']):.3f}/{np.mean(res[v][s]['q'] <= 5):.3f}"
                                          for s in SETS)
              + f"{macro(v, SETS):>9.3f}{hit1(num):>9.3f}{lk(v):>9.3f}  "
              + "/".join(f"{hit1(lks[kinds == k]):.3f}" for k in ("name", "typo", "phrase", "folder")))
    # Leave one set out: choose on the other three, score on the held-out one.
    base = res[values[0]]
    held, chosen = {}, {}
    for s in SETS:
        others = [t for t in SETS if t != s]
        chosen[s] = max(values, key=lambda v: macro(v, others))
        held[s] = res[chosen[s]][s]["q"]
    deltas = {s: hit1(held[s]) - hit1(base[s]["q"]) for s in SETS}
    d_macro = float(np.mean(list(deltas.values())))
    ci = boot_macro([(held[s], base[s]["q"], base[s]["cl"]) for s in SETS])
    deploy = max(values, key=lambda v: macro(v, SETS))
    d_lk = lk(deploy) - lk(values[0])
    keep = deploy != values[0] and d_macro > 0 and ci[0] > 0 and min(deltas.values()) >= -MARGIN and d_lk >= -MARGIN
    print("  held-out (chosen on the other 3 sets): "
          + "   ".join(f"{s} {deltas[s] * 100:+.1f} ({chosen[s]})" for s in SETS))
    print(f"  held-out average {d_macro * 100:+.1f} pts, 90% CI [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]   "
          f"deployed: {deploy}, lookups {d_lk * 100:+.1f} pts")
    print(f"  DECISION: {'KEEP ' + key + '=' + str(deploy) if keep else 'REVERT (keep ' + str(values[0]) + ')'}",
          flush=True)
    log.append({"label": label, "key": key, "values": values, "base": dict(p), "chosen": chosen, "deploy": deploy,
                "held_delta": deltas, "macro": d_macro, "ci": ci, "lookup_delta": d_lk, "keep": keep,
                "hit1": {str(v): {s: hit1(res[v][s]["q"]) for s in SETS} for v in values},
                "lookups": {str(v): lk(v) for v in values}})
    return {**p, key: deploy} if keep else p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=["name", "numbers", "chunks"],
                    help="experiments to run, in order; each kept change is the base for the next")
    args = ap.parse_args()
    dsets = lab.load_datasets() + [financebench()]
    for ds in dsets:
        prepare(ds)
    for s in SETS:
        sel = [d for d in dsets if set_of(d["name"]) == s]
        print(f"{s}: {sum(len(d['paths']) for d in sel)} files, {sum(len(d['queries']) for d in sel)} questions, "
              f"{sum(len(d['lookups']) for d in sel)} lookups")
    embedder = Embedder(BASE_SPEC.name, fp16=BASE_SPEC.fp16)
    work = Path(tempfile.mkdtemp(prefix="refinder_search_lab_"))
    p = {"index": "c20", "name": "shipped", "w_kw": BASE_SPEC.w_kw, "w_num": 0.0}
    log = []
    plan = {
        "name": ("1. filename/folder bonus", "name", ["shipped", "short_only", "long_third", "cover_half", "none"]),
        "numbers": ("4. numbers in the query match the file's name/title", "w_num", [0.0, 0.008, 0.016, 0.03]),
        "chunks": ("3. more chunks per file", "index", ["c20", "c50h", "c50e"]),
    }
    for name in args.only:
        label, key, values = plan[name]
        values = [p[key]] + [v for v in values if v != p[key]]
        p = experiment(label, key, values, p, dsets, embedder, work, log)
    print(f"\nfinal: {p}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"search_lab_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"final": p, "experiments": log}, indent=2, default=str))
    print(f"saved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
