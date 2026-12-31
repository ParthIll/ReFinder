"""One score for the app's search: every question goes through server.search, the function behind GET /search.

    python -m evaluation.score --freeze <repo folder with the original files>   # once: dates, copies and lookups
    python -m evaluation.score --out base.json --check check_queries.csv <folder> # score the code in this checkout
    python -m evaluation.score --compare base.json new.json                      # differences and the keep rule

Sets: team, OrgSmith, sample, FinanceBench. Lookups: search_lab's name / typo / phrase / folder ones, plus lookups
for the hints in query_meta.py (file type, "latest", "from last year"). "Now", the files' dates, which files are
copies of each other and the lookups are frozen in datasets/rsi/frozen.json, so a rerun, a copied file or a new
file reader can't change the test. Hint lookups use invented dates, since the real ones are all from two months.
A copy of the right file counts as right.

--check takes search lists (.csv with file and query columns, run against the team corpus) and folders with their own
files/ and queries.csv; a folder's dates and copies are frozen in it on first use. Only totals are printed and saved.

Chroma's index is built with some randomness: files with repeated text leave a few chunks unreachable, different ones
in every build (FinanceBench: 45 of 150 searches miss a truly nearer chunk). So questions on indexes big enough to be
affected are asked on BUILDS separate builds, and scores are averages over them. Lookups and times use the first build.
"""

import argparse
import hashlib
import json
import random
import tempfile
import threading
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluation import custom, lab, search_lab
from evaluation.common import REPO_ROOT, RESULTS_DIR
from evaluation.database import ChromaIndex, Filters, file_meta
from refinder import models
from refinder.embedder import Embedder
from refinder.extract import SUPPORTED_SUFFIXES

FROZEN = REPO_ROOT / "datasets/rsi/frozen.json"
NOW = datetime(2026, 12, 31, 12).timestamp()
BUILDS = 5
SMALL_INDEX = 1000  # chunks; on smaller sets every build gave the same ranks (Dec 31), so one is enough
DEPTH = 30  # results asked for; a right file below that counts as missing
HINTS = {"pdf": ("pdf about {}", "{} pdf"), "docx": ("{} word doc", "word document about {}"),
         "xlsx": ("{} spreadsheet", "excel file for {}"), "pptx": ("{} slides", "powerpoint about {}")}
RULE = {"gain": 0.02, "loss": 0.01, "loss_searches": 3, "lookups": 0.01, "check": 0.03, "search_s": 1.0}


# ---------------------------------------------------------------- the frozen part of the test

def invented_date(path: str) -> float:
    return NOW - 3 * 365 * 86400 * int(hashlib.sha256(path.encode()).hexdigest()[:8], 16) / 16**8


def hint_lookups(ds: dict, n: int) -> list[dict]:
    """Filename words shared by several files, plus a hint that only some of those files fit."""
    rng = random.Random("hints:" + ds["name"])
    names = [search_lab._split(Path(p).stem) for p in ds["paths"]]
    ext = [Path(p).suffix[1:].lower() for p in ds["paths"]]
    date = [invented_date(p) for p in ds["paths"]]
    out = {"type": [], "latest": [], "date": []}
    for f in rng.sample(range(len(names)), len(names)):
        start = rng.randrange(max(len(names[f]) - 1, 1))
        words = names[f][start:start + 2]
        if not any(w.isalpha() and len(w) >= 3 for w in words) or set(words) & {"pdf", "slides", "presentation"}:
            continue
        fits = {i for i, w in enumerate(names) if set(words) <= set(w)}
        text = " ".join(words)
        last_year = {i for i in fits if datetime.fromtimestamp(date[i]).year == datetime.fromtimestamp(NOW).year - 1}
        same_type = {i for i in fits if ext[i] == ext[f]}
        if ext[f] in HINTS and same_type != fits:
            out["type"].append((rng.choice(HINTS[ext[f]]).format(text), same_type))
        if len(fits) > 1:
            out["latest"].append((f"latest {text}", {max(fits, key=lambda i: date[i])}))
        if last_year and last_year != fits:
            out["date"].append((f"{text} from last year", last_year))
    return [{"query": q, "gold": g, "kind": kind} for kind, found in out.items()
            for q, g in list({q: (q, g) for q, g in found}.values())[:n]]


def copies_of(ds: dict) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for path, text in zip(ds["paths"], ds["texts"]):
        groups.setdefault(text, []).append(path)
    return [g for g in groups.values() if len(g) > 1]


def files_of(ds: dict, root: Path) -> dict:
    """Dates of every supported file under root, and which of them today's readers can't open or the test leaves out."""
    paths = [p.relative_to(root).as_posix() for p in custom.list_files(root) if p.suffix.lower() in SUPPORTED_SUFFIXES]
    return {"dates": {p: file_meta(str(root / p))[:2] for p in paths}, "not_read": sorted(set(paths) - set(ds["paths"]))}


def check_files(ds: dict, frozen: dict) -> None:
    """Every file read when the test was frozen must still be read; a better reader may open more."""
    if not set(frozen["dates"]) - set(frozen["not_read"]) <= set(ds["paths"]) <= set(frozen["dates"]):
        raise SystemExit(f"{ds['name']}: files differ from the frozen test")


def freeze(source: Path) -> None:
    frozen = {}
    for ds in load_sets():
        n = 15 if ds["name"].startswith("org/") else 40
        looks = search_lab.lookups(ds, n) + search_lab.folder_lookups(ds, n) + hint_lookups(ds, n // 3)
        frozen[ds["name"]] = {
            "questions": len(ds["queries"]),
            **files_of(ds, source / ds["root"].relative_to(REPO_ROOT)),
            "copies": copies_of(ds),
            "lookups": [{"query": q["query"], "kind": q["kind"], "gold": sorted(ds["paths"][i] for i in q["gold"])}
                        for q in looks]}
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(frozen, indent=1))
    print({k: (v["questions"], len(v["lookups"]), len(v["copies"])) for k, v in frozen.items()})


def folder_set(folder: Path) -> tuple[dict, dict]:
    """A folder with files/ and queries.csv as (data set, its frozen part)."""
    root = folder.resolve() / "files"
    paths, texts, pieces, _ = custom.load_corpus(root, workers=8)
    ds = dict(name=folder.name, root=root, paths=paths, texts=texts, pieces=pieces,
              queries=questions(folder / "queries.csv", root, paths))
    saved = folder / "frozen.json"
    if not saved.is_file():
        saved.write_text(json.dumps({**files_of(ds, root), "copies": copies_of(ds)}, indent=1))
    frozen = json.loads(saved.read_text())
    check_files(ds, frozen)
    return ds, frozen


def questions(csv_path: Path, root: Path, paths: list[str]) -> list[dict]:
    queries, problems = custom.load_queries([csv_path], root, paths)
    if problems or not queries:
        raise SystemExit(f"{csv_path.name}: {len(problems)} searches name files that couldn't be read")
    return queries


# ---------------------------------------------------------------- scoring

def load_sets() -> list[dict]:
    return lab.load_datasets() + [search_lab.financebench()]


def app_server():
    """evaluation.server with an empty data folder and a fixed clock."""
    from evaluation import database, query_meta

    database.DEFAULT_PERSIST_DIR = Path(tempfile.mkdtemp(prefix="refinder_score_"))  # never this checkout's own index
    from evaluation import server

    database.time = query_meta.time = types.SimpleNamespace(**{**vars(time), "time": lambda: NOW})
    return server


class RememberScores:
    """The app's reranker, but a (search, text) pair already scored in this run isn't scored again for another build."""

    def __init__(self, reranker):
        self.reranker, self.known = reranker, {}

    def predict(self, pairs, **kwargs):
        new = [p for p in pairs if tuple(p) not in self.known]
        if new:
            self.known.update(zip(map(tuple, new), self.reranker.predict(new, **kwargs)))
        return np.array([self.known[tuple(p)] for p in pairs])

    def __getattr__(self, name: str):
        return getattr(self.reranker, name)


class Searcher:
    """One data set, indexed as the app does it, and searched through server.search."""

    def __init__(self, server, ds: dict, frozen: dict, model: str, rerankers: dict):
        self.server, self.ds = server, ds
        store = server.store = ChromaIndex(Path(tempfile.mkdtemp(prefix="refinder_score_")))
        store._rerankers = rerankers
        store.replace(ds["root"], [str(ds["root"] / p) for p in ds["paths"]],
                      [[p.text for p in ps] for ps in ds["pieces"]], model,
                      locations=[[p.location for p in ps] for ps in ds["pieces"]])
        store.embed(server.embedder, store.generation, threading.Lock())
        self.set_dates([frozen["dates"][p] for p in ds["paths"]])
        self.copies = {p: g for g in frozen["copies"] for p in g}
        for q in ds["queries"][:3]:  # warm-up
            self.rank(q["query"], [])
        for name, reranker in rerankers.items():
            if not isinstance(reranker, RememberScores):
                rerankers[name] = RememberScores(reranker)

    def set_dates(self, dates: list[tuple[float, float]]) -> None:
        self.server.store.keyword["modified"], self.server.store.keyword["added"] = np.array(dates).T

    def rank(self, query: str, gold: list[str]) -> tuple[int, float]:
        """(rank of the first right file or a copy of it, DEPTH + 1 if missing; seconds)."""
        right = {str(self.ds["root"] / c) for p in gold for c in self.copies.get(p, [p])}
        t = time.perf_counter()
        found = self.server.search(q=query, k=DEPTH, mode="smart", filters=Filters()).results
        seconds = time.perf_counter() - t
        return next((r for r, h in enumerate(found, 1) if h.path in right), DEPTH + 1), seconds

    def ranks(self, queries: list[dict]) -> tuple[list[int], list[float]]:
        found = [self.rank(q["query"], [self.ds["paths"][i] for i in q["gold"]]) for q in queries]
        return [r for r, _ in found], [s for _, s in found]


def average_builds(first: Searcher, again, asked: dict[str, list[dict]]) -> dict[str, list[int]]:
    """Ranks of each question list, BUILDS per question: [q1 build 1, q1 build 2, ..., q2 build 1, ...]."""
    builds = [{name: first.ranks(qs)[0] for name, qs in asked.items()}]
    if first.server.store.count() >= SMALL_INDEX:
        for _ in range(BUILDS - 1):
            searcher = again()
            builds.append({name: searcher.ranks(qs)[0] for name, qs in asked.items()})
    else:
        builds *= BUILDS
    return {name: np.array([b[name] for b in builds]).T.ravel().tolist() for name in asked}


def score(model: str, only: list[str], check: list[Path]) -> dict:
    if "team" not in only and any(p.suffix == ".csv" for p in check):
        raise SystemExit("search lists run against the team corpus: add team to --only")
    frozen = json.loads(FROZEN.read_text())
    dsets = [d for d in load_sets() if search_lab.set_of(d["name"]) in only]
    server, spec, rerankers = app_server(), models.MODELS[model], {}
    server.embedder = Embedder(spec.name, fp16=spec.fp16)
    out = {"model": model, "test": hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:12], "sets": {s: {"rank": [], "cluster": []} for s in only}, "lookups": {},
           "seconds": {s: [] for s in only}}
    checked = {}  # part -> (ranks, target files)
    targets = lambda name, queries: [f"{name}{min(q['gold'])}" for q in queries for _ in range(BUILDS)]
    for ds in dsets:
        fz, name = frozen[ds["name"]], search_lab.set_of(ds["name"])
        check_files(ds, fz)
        if len(ds["queries"]) != fz["questions"]:
            raise SystemExit(f"{ds['name']}: questions differ from the frozen test")
        build = lambda: Searcher(server, ds, fz, model, rerankers)
        searcher = build()
        out["seconds"][name] += searcher.ranks(ds["queries"])[1]  # every pair is new to the reranker, as in the app
        dates = [fz["dates"][p] for p in ds["paths"]]
        for q in sorted(fz["lookups"], key=lambda q: q["kind"] in ("type", "latest", "date")):
            if q["kind"] in ("type", "latest", "date"):
                searcher.set_dates([(invented_date(p),) * 2 for p in ds["paths"]])
            out["lookups"].setdefault(q["kind"], []).append(searcher.rank(q["query"], q["gold"])[0])
        searcher.set_dates(dates)
        asked = {"": ds["queries"]} | {p.stem: questions(p, ds["root"], ds["paths"]) for p in check
                                       if name == "team" and p.suffix == ".csv"}
        ranks = average_builds(searcher, build, asked)
        out["sets"][name]["rank"] += ranks.pop("")
        out["sets"][name]["cluster"] += [hashlib.sha256(c.encode()).hexdigest()[:12]
                                         for c in ds["cluster"] for _ in range(BUILDS)]
        checked.update({part: (r, targets(part, asked[part])) for part, r in ranks.items()})
        print(f"  {ds['name']} done", flush=True)
    for folder in (p for p in check if p.suffix != ".csv"):
        ds, fz = folder_set(folder)
        build = lambda: Searcher(server, ds, fz, model, rerankers)
        checked[folder.name] = (average_builds(build(), build, {"": ds["queries"]})[""],
                                targets(folder.name, ds["queries"]))
    if checked:
        checked["all"] = tuple(sum((list(part[i]) for part in checked.values()), []) for i in (0, 1))
        out["check"] = {part: {**hits(r, BUILDS), "Hit@1 90% range": interval(r, c)}
                        for part, (r, c) in checked.items()}
    return out


def hits(ranks, builds: int = 1) -> dict:
    r = np.asarray(ranks)
    return {**{f"Hit@{k}": float(np.mean(r <= k)) for k in (1, 5, 10)},
            f"missing from top {DEPTH}": float(np.mean(r > DEPTH)), "n": len(r) // builds}


def interval(ranks, clusters) -> list[float]:
    """90% range of Hit@1, resampling target files."""
    return list(search_lab.boot_macro([(np.asarray(ranks), np.full(len(ranks), DEPTH + 1), np.asarray(clusters))]))


def report(out: dict) -> None:
    line = lambda name, h: print(f"  {name:<21}" + "  ".join(f"{k} {v:.3f}" for k, v in h.items() if k != "n") + f"  n={h['n']}", end="")
    for s, res in out["sets"].items():
        ms = np.array(out["seconds"][s])
        line(s, hits(res["rank"], BUILDS))
        print(f"   search typical {np.median(ms):.2f} s, slow (p95) {np.percentile(ms, 95):.2f} s")
    print(f"  average Hit@1 {np.mean([np.mean(np.array(r['rank']) <= 1) for r in out['sets'].values()]):.3f}")
    for kind, ranks in out["lookups"].items():
        line("~" + kind, hits(ranks))
        print()
    for part, h in out.get("check", {}).items():
        lo, hi = h["Hit@1 90% range"]
        line(f"check {part}", {k: v for k, v in h.items() if k != "Hit@1 90% range"})
        print(f"   Hit@1 90% range {lo:.3f} to {hi:.3f}")


# ---------------------------------------------------------------- the keep rule

def compare(base: dict, new: dict) -> bool:
    """Differences and the accuracy keep rule (RULE). Settings picked on these sets still need the leave-one-out."""
    asked = lambda out: (out["model"], out["test"], {k: len(v["rank"]) for k, v in out["sets"].items()},
                         {k: len(v) for k, v in out["lookups"].items()},
                         {k: v["n"] for k, v in out.get("check", {}).items()})
    if asked(base) != asked(new) or set(base["sets"]) != set(search_lab.SETS):
        raise SystemExit("not comparable: both need the same model, test, --check parts and all four sets")
    sets, ok, eps = list(base["sets"]), {}, 1e-9  # eps: a loss of exactly the limit is allowed
    ranks = lambda out, s: np.array(out["sets"][s]["rank"])
    gain = {}
    for s in sets:
        a, b = ranks(new, s), ranks(base, s)
        d = {k: float(np.mean(a <= k) - np.mean(b <= k)) for k in (1, 5, 10)}
        gain[s] = d[1]
        n = len(b) // BUILDS
        ok[f"{s} loses little"] = all(-x <= max(RULE["loss"], RULE["loss_searches"] / n) + eps for x in d.values())
        change = ((a <= 1).astype(float) - (b <= 1)).reshape(n, BUILDS).mean(axis=1)
        print(f"  {s:<13}" + "  ".join(f"Hit@{k} {x * 100:+.1f}" for k, x in d.items())
              + f"   won {int((change > 0.5).sum())}, lost {int((change < -0.5).sum())}")
    mean = float(np.mean(list(gain.values())))
    lo, hi = search_lab.boot_macro([(ranks(new, s), ranks(base, s), np.array(base["sets"][s]["cluster"])) for s in sets])
    print(f"  average Hit@1 {mean * 100:+.1f} points, 90% range {lo * 100:+.1f} to {hi * 100:+.1f}")
    ok["average gain"] = mean >= RULE["gain"] - eps and lo > 0
    ok["two sets up, and up without the best"] = (sum(g > 0 for g in gain.values()) >= 2
                                                  and sum(gain.values()) - max(gain.values()) > 0)
    for kind in base["lookups"]:
        d = hits(new["lookups"][kind])["Hit@1"] - hits(base["lookups"][kind])["Hit@1"]
        print(f"  ~{kind} lookups {d * 100:+.1f}")
    pooled = lambda out: hits(sum(out["lookups"].values(), []))["Hit@1"]  # single kinds are too few for a 1-point rule
    ok["lookups"] = pooled(new) - pooled(base) >= -RULE["lookups"] - eps
    if "check" in base:
        d = new["check"]["all"]["Hit@1"] - base["check"]["all"]["Hit@1"]
        ok["check"] = d >= -RULE["check"] - eps
        print(f"  check Hit@1 {d * 100:+.1f}")
    ok["search time"] = all(np.median(t) < RULE["search_s"] for t in new["seconds"].values())
    if "check" not in base:
        print("  check wasn't scored: run both with --check before keeping anything")
    print("  " + "\n  ".join(f"{'pass' if v else 'FAIL'}  {k}" for k, v in ok.items()))
    return all(ok.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path)
    ap.add_argument("--model", default="leaf-ir", choices=list(models.MODELS))
    ap.add_argument("--only", nargs="+", default=list(search_lab.SETS), choices=search_lab.SETS)
    ap.add_argument("--check", type=Path, nargs="+", default=[])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / f"score_{time.strftime('%Y%m%d-%H%M%S')}.json")
    args = ap.parse_args()
    if args.freeze:
        return freeze(args.freeze)
    if args.compare:
        print("KEEP" if compare(*(json.loads(p.read_text()) for p in args.compare)) else "DON'T KEEP")
        return
    out = score(args.model, args.only, args.check)
    report(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
