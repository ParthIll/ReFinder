"""Spotlight baseline (MM-06): macOS Spotlight on the same questions, scored the same way as ReFinder.

Runs evaluation/spotlight_check.swift (one NSMetadataQuery per question, limited to the corpus folder), maps the
paths it returns back to corpus files, and scores them at the file level as evaluation.custom and
evaluation.api_eval do: the rank of the best-ranked correct file, with exact duplicate files (same extracted text)
sharing the best rank among their copies. Query CSVs (and same-named copies) are left out, as in the index.

    python -m evaluation.spotlight_check --corpus "ReFinder File Corpus"          # team CSVs found inside
    python -m evaluation.spotlight_check --corpus evaluation/sample/Corpus --queries evaluation/sample/queries.csv
    python -m evaluation.spotlight_check --corpus ... --mode phrase               # whole question as one phrase
    python -m evaluation.spotlight_check --corpus ... --dry-run                   # counts only; runs on any OS

Writes evaluation/results/spotlight_<timestamp>/ (gitignored): summary.json, per_query.csv, spotlight.jsonl.
Guide: docs/evaluation/SPOTLIGHT_CHECK.md
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation import custom
from evaluation.common import REPO_ROOT, RESULTS_DIR

SWIFT_SCRIPT = Path(__file__).with_suffix(".swift")
HIT_KS = (1, 3, 5, 10)
NOT_FOUND = 10**6  # rank given to a correct file Spotlight did not return


def corpus_files(root: Path, exclude: set[Path]) -> list[str]:
    """Every regular file under root (any type, so image and recording answers resolve), minus hidden files and
    the query CSVs. Spotlight can return any of these, so all of them take up rank positions."""
    out = []
    for p in custom.list_files(root):
        rel = p.relative_to(root)
        if p.resolve() in exclude or any(part.startswith(".") for part in rel.parts):
            continue
        out.append(rel.as_posix())
    return out


def duplicate_keys(root: Path, paths: list[str]) -> list[str]:
    """One key per file; files with the same key are exact duplicates. Same rule as api_eval.merge_duplicates
    (identical extracted text) for files ReFinder reads; identical bytes for the rest and for files with no text."""
    from refinder.extract import SUPPORTED_SUFFIXES

    readable = [root / p for p in paths if Path(p).suffix.lower() in SUPPORTED_SUFFIXES]
    t_paths, texts, _, _ = custom.load_corpus(root, files=readable)
    text_of = dict(zip(t_paths, texts))
    keys = []
    for p in paths:
        text = text_of.get(p, "")
        keys.append("text:" + text if text else "bytes:" + hashlib.sha256((root / p).read_bytes()).hexdigest())
    return keys


def run_spotlight(root: Path, queries: list[str], mode: str, k: int, timeout: float) -> list[dict]:
    """Feeds the questions to the Swift script, one per line, and reads one JSON line back per question."""
    cmd = ["swift", str(SWIFT_SCRIPT), "--scope", str(root), "--k", str(k), "--mode", mode, "--timeout", str(timeout)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def feed():  # in a thread, so a full output pipe can never block the input side
        for q in queries:
            proc.stdin.write(q + "\n")
        proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    out = []
    for line in proc.stdout:
        out.append(json.loads(line))
        if len(out) % 50 == 0:
            print(f"  {len(out)}/{len(queries)} questions", flush=True)
    if proc.wait() != 0 or len(out) != len(queries):
        sys.exit(f"Swift script failed (exit {proc.returncode}, {len(out)} of {len(queries)} answers)")
    return out


def score_matrix(answers: list[dict], root: Path, paths: list[str], excluded: set[str], k: int):
    """Spotlight's lists as a (questions x files) score matrix: k for its first result, k-1 for the next, ...,
    -inf for files it did not return. Results inside the corpus that are not in `paths` get extra columns."""
    root = root.resolve()
    col = {p: i for i, p in enumerate(paths)}
    extra, outside, lists = [], 0, []
    for a in answers:
        kept = []
        for p in a["results"]:
            try:
                rel = Path(p).resolve().relative_to(root).as_posix()
            except ValueError:
                outside += 1
                continue
            if rel in excluded or rel in kept:
                continue
            if rel not in col:
                col[rel] = len(paths) + len(extra)
                extra.append(rel)
            kept.append(rel)
        lists.append(kept[:k])
    scores = np.full((len(answers), len(paths) + len(extra)), -np.inf)
    for i, kept in enumerate(lists):
        for pos, rel in enumerate(kept):
            scores[i, col[rel]] = k - pos
    return scores, lists, extra, outside


def summarize(ranks: np.ndarray) -> dict:
    """Hit@k and MRR@10 from the rank of the best correct file (same formulas as evaluation.custom.metrics)."""
    out = {f"Hit@{k}": round(float((ranks <= k).mean()), 3) for k in HIT_KS}
    out["MRR@10"] = round(float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean()), 3)
    out["n"] = len(ranks)
    return out


def grouped(ranks: np.ndarray, queries: list[dict], paths: list[str]) -> dict:
    groups = {"query_type": defaultdict(list), "folder": defaultdict(list), "split": defaultdict(list),
              "file_type": defaultdict(list)}
    for i, q in enumerate(queries):
        target = paths[min(q["gold"])]
        groups["query_type"][q["query_type"]].append(i)
        groups["folder"][target.split("/")[0] if "/" in target else "(root)"].append(i)
        groups["split"][q["split"]].append(i)
        groups["file_type"][Path(target).suffix.lower() or "(none)"].append(i)
    return {kind: {name: summarize(ranks[idx]) for name, idx in sorted(g.items())} for kind, g in groups.items()}


def command_output(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def print_table(title: str, rows: dict[str, dict]) -> None:
    width = max(len(n) for n in rows) + 2
    print(f"\n{title}\n{'':<{width}}" + "".join(f"{c:>8}" for c in [f"Hit@{k}" for k in HIT_KS] + ["MRR@10", "n"]))
    for name, m in rows.items():
        print(f"{name:<{width}}" + "".join(f"{m[f'Hit@{k}']:>8.3f}" for k in HIT_KS) + f"{m['MRR@10']:>8.3f}{m['n']:>8}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=REPO_ROOT / "ReFinder File Corpus")
    ap.add_argument("--queries", type=Path, nargs="+", help="query CSV(s); default: every query CSV inside the corpus")
    ap.add_argument("--mode", choices=("words", "phrase"), default="words",
                    help="words: every word must match, as typed into the Spotlight bar; phrase: the whole question")
    ap.add_argument("--k", type=int, default=10, help="results kept per question")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds to wait for Spotlight per question")
    ap.add_argument("--out", type=Path, help="output folder (default evaluation/results/spotlight_<timestamp>/)")
    ap.add_argument("--dry-run", action="store_true", help="only count files and questions; works on any OS")
    args = ap.parse_args()

    root = args.corpus
    if not root.is_dir():
        sys.exit(f"corpus folder not found: {root}")
    csvs = args.queries or custom.find_query_csvs(root)
    if not csvs:
        sys.exit(f"no query CSVs given or found inside {root}")
    for c in csvs:
        if not c.is_file():
            sys.exit(f"queries CSV not found: {c}")
    exclude = custom.query_file_exclusions(csvs)
    excluded = {p.relative_to(root.resolve()).as_posix() for p in exclude if p.is_relative_to(root.resolve())}
    paths = corpus_files(root, exclude)
    queries, problems = custom.load_queries(csvs, root, paths)
    print(f"Corpus: {len(paths)} files in {root}; types {dict(Counter(Path(p).suffix.lower() for p in paths).most_common())}")
    print(f"Questions: {len(queries)} usable from {len(csvs)} CSV(s), covering "
          f"{len({g for q in queries for g in q['gold']})} files; {len(excluded)} query file(s) left out of the corpus")
    print(f"  by query_type: {dict(sorted(Counter(q['query_type'] for q in queries).items()))}")
    for p in problems[:10]:
        print(f"  SKIPPED {p}")
    if len(problems) > 10:
        print(f"  ... and {len(problems) - 10} more skipped rows")
    if args.dry_run:
        print(f"\nDry run: would send {len(queries)} questions to `swift {SWIFT_SCRIPT.relative_to(REPO_ROOT)} "
              f"--scope {root.resolve()} --k {args.k + len(excluded)} --mode {args.mode}`")
        return
    if sys.platform != "darwin":
        sys.exit("The Spotlight check needs macOS (Spotlight and the Swift script run only there). "
                 "Use --dry-run on other systems to check the files and questions.")
    if not shutil.which("swift"):
        sys.exit("swift not found: install Apple's command line tools with `xcode-select --install`")
    if not queries:
        sys.exit("no usable questions")

    macos = {"version": command_output(["sw_vers", "-productVersion"]),
             "build": command_output(["sw_vers", "-buildVersion"])}
    # How many corpus files Spotlight knows at all; far below the file count means indexing has not finished.
    known = command_output(["mdfind", "-onlyin", str(root.resolve()), "-count", 'kMDItemFSName == "*"'])
    print(f"macOS {macos['version']} ({macos['build']}); Spotlight knows {known or '?'} items in the corpus folder "
          f"(files plus folders; corpus has {len(paths)} files)")

    print("Finding duplicate files (extraction is cached after the first run)...")
    keys = duplicate_keys(root, paths)
    lines = [" ".join(q["query"].split()) for q in queries]  # one line per question
    print(f"Asking Spotlight {len(lines)} questions ({args.mode} mode)...")
    t0 = time.perf_counter()
    # Ask for a few extra results, since query CSVs Spotlight returns are dropped before keeping k.
    answers = run_spotlight(root.resolve(), lines, args.mode, args.k + len(excluded), args.timeout)
    wall_s = time.perf_counter() - t0

    # Heavy import (Chroma), so only on a real run.
    from evaluation.api_eval import merge_duplicates

    scores, lists, extra, outside = score_matrix(answers, root, paths, excluded, args.k)
    all_paths = paths + extra
    keys = keys + [f"extra:{p}" for p in extra]
    scores = merge_duplicates(scores, {"texts": keys})
    ranks = custom.ranks_of_gold(scores, queries)
    # ranks_of_gold puts a never-returned answer just past the last file, which is inside the top k when the
    # corpus is smaller than k. Spotlight returns at most k files, so "not returned" must mean "not found".
    found = np.array([any(np.isfinite(scores[i, g]) for g in q["gold"]) for i, q in enumerate(queries)])
    ranks = np.where(found, ranks, NOT_FOUND)
    ms =np.array([a["ms"] for a in answers])
    report = {"overall": summarize(ranks)} | grouped(ranks, queries, all_paths)

    out_dir = args.out or RESULTS_DIR / f"spotlight_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "macos": macos, "swift": command_output(["swift", "--version"]).splitlines()[:1],
        "mode": args.mode, "k": args.k, "timeout_s": args.timeout, "corpus": str(root.resolve()),
        "query_csvs": [str(c) for c in csvs], "files": len(paths), "questions": len(queries),
        "skipped_rows": len(problems), "spotlight_known_items": known,
        "predicate_forms": dict(Counter(a.get("form") for a in answers)),
        "timeouts": int(sum(a.get("timed_out", False) for a in answers)),
        "no_results": int(sum(not lst for lst in lists)),
        "results_outside_corpus": outside, "results_not_in_file_list": len(extra),
        "latency_ms": {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))},
        "wall_s": round(wall_s, 1), "accuracy": report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "spotlight.jsonl").open("w") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")
    with (out_dir / "per_query.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "query_type", "split", "source", "expected", "rank", "hit1", "hit5", "top1",
                    "found", "ms", "timed_out"])
        for i, q in enumerate(queries):
            r = int(ranks[i])
            w.writerow([q["query"], q["query_type"], q["split"], q["source"],
                        " | ".join(all_paths[g] for g in sorted(q["gold"])), r if r <= args.k else "",
                        int(r <= 1), int(r <= 5), lists[i][0] if lists[i] else "", answers[i]["found"],
                        answers[i]["ms"], answers[i]["timed_out"]])

    print_table(f"SPOTLIGHT ({args.mode} mode, macOS {macos['version']})", {"overall": report["overall"]})
    for kind in ("query_type", "folder"):
        if len(report[kind]) > 1:
            print_table(f"by {kind}", report[kind])
    print(f"\nsearch p50 {summary['latency_ms']['p50']:.0f} ms, p95 {summary['latency_ms']['p95']:.0f} ms; "
          f"{summary['no_results']} questions with no results; {summary['timeouts']} timeouts; "
          f"predicate {summary['predicate_forms']}")
    shown = out_dir.resolve().relative_to(REPO_ROOT) if out_dir.resolve().is_relative_to(REPO_ROOT) else out_dir
    print(f"saved {shown}/ (summary.json, per_query.csv, spotlight.jsonl)")


if __name__ == "__main__":
    main()
