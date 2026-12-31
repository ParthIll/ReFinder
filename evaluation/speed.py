"""How long the app takes to index a new folder: server.index_folder, the function behind POST /index, then embedding.

    python -m evaluation.speed --out base_speed.json              # team folder and all four practice sets, 3 runs each
    python -m evaluation.speed --slowest                          # the 10 slowest files to read, 8 at once

Every run is a new process with an empty data folder: no saved text, no vectors, no loaded model. Run it with
nothing else going on. Folders are cloned from the files listed in the frozen test (evaluation/score.py).
Memory is the peak of this process plus its file readers; the graphics chip's own memory isn't included.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Not imported from evaluation.common: that loads torch, which the app does inside the first /index request.
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
STAGES = ("total", "read", "keyword index", "load model", "embed")
ROOTS = {"team": "ReFinder File Corpus", "sample": "evaluation/sample/Corpus",
         "financebench": "datasets/FinanceBench/pdfs"}


def clone(sets: list[str], frozen: dict) -> Path:
    """The files of these test sets in a new folder (APFS clones: quick, no extra space)."""
    out = Path(tempfile.mkdtemp(prefix="refinder_speed_")).resolve()
    for name in sets:
        root = REPO_ROOT / ROOTS.get(name, f"datasets/OrgSmith/companies/{name.removeprefix('org/')}")
        for rel in sorted(set(frozen[name]["dates"]) - set(frozen[name]["not_read"])):
            (out / name / rel).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-cp", root / rel, out / name / rel], check=True)
    return out


def index_once(folder: str, model: str) -> dict:
    """One indexing run in this process, timed by stage."""
    import psutil

    os.environ["REFINDER_DATA_DIR"] = tempfile.mkdtemp(prefix="refinder_speed_data_")
    from evaluation import custom, server

    out, peak, done = {}, [0], threading.Event()

    def timed(owner, name: str, stage: str) -> None:
        fn = getattr(owner, name)

        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                out[stage] = time.perf_counter() - t
        setattr(owner, name, wrapper)

    def watch_memory() -> None:
        me = psutil.Process()
        while not done.wait(0.1):
            total = 0
            for p in [me, *me.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            peak[0] = max(peak[0], total)

    timed(custom, "load_corpus", "read")
    timed(server.store, "replace", "keyword index")
    timed(server.store, "embed", "embed")
    timed(server, "_get_embedder", "load model")
    threading.Thread(target=watch_memory, daemon=True).start()
    t = time.perf_counter()
    answer = server.index_folder(server.IndexRequest(folder=folder, model=model))
    while server.index_state == "embedding":
        time.sleep(0.01)
    out["total"] = time.perf_counter() - t
    done.set()
    assert server.index_state == "idle", server.index_error
    store = server.store

    def digest(*collections, vectors: bool) -> str:
        """Id of everything stored for search: byte-exact, so "changed" means "score it", not "wrong"."""
        h = hashlib.sha256()
        for c in collections:
            got = c.get(include=["documents", "metadatas", "embeddings"])
            for i in sorted(range(len(got["ids"])), key=got["ids"].__getitem__):
                h.update(json.dumps([got["ids"][i], got["documents"][i], got["metadatas"][i]], sort_keys=True).encode())
                if vectors:
                    h.update(got["embeddings"][i].tobytes())
        if not vectors:
            h.update(json.dumps([store.manifest["pieces"], store.manifest["locations"]]).encode())
        return h.hexdigest()[:16]

    return {**out, "memory_gb": peak[0] / 1e9, "files": answer.total_files, "failed": answer.failed,
            "chunks": store.count(),
            "text_id": digest(store.collection, store.files, vectors=False),
            "vectors_id": digest(store.collection, store.files, vectors=True)}


def read_time(path: str) -> tuple[float, str]:
    from refinder.extract import extract_pieces

    t = time.perf_counter()
    try:
        extract_pieces(Path(path))
    except Exception:
        pass
    return time.perf_counter() - t, path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--folders", nargs="+", default=["team", "all"], choices=["team", "all"])
    ap.add_argument("--model", default="leaf-ir")
    ap.add_argument("--slowest", action="store_true")
    ap.add_argument("--one", help=argparse.SUPPRESS)  # used by this script itself: index this folder, print JSON
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / f"speed_{time.strftime('%Y%m%d-%H%M%S')}.json")
    args = ap.parse_args()
    if args.one:
        print(json.dumps(index_once(args.one, args.model)))
        return
    frozen = json.loads((REPO_ROOT / "datasets/rsi/frozen.json").read_text())
    folders = {f: clone(["team"] if f == "team" else list(frozen), frozen) for f in args.folders}
    if args.slowest:
        for name, folder in folders.items():
            files = sorted((str(p) for p in folder.rglob("*") if p.is_file()), key=os.path.getsize, reverse=True)
            with ProcessPoolExecutor(8) as pool:
                times = sorted(pool.map(read_time, files), reverse=True)
            print(f"\n{name}: {len(files)} files, {sum(t for t, _ in times):.0f} s of reading in all")
            for t, p in times[:10]:
                print(f"  {t:6.1f} s  {os.path.getsize(p) / 1e6:6.1f} MB  {Path(p).relative_to(folder)}")
        return
    out = {}
    for name, folder in folders.items():
        runs = []
        for i in range(args.runs):
            p = subprocess.run([sys.executable, "-m", "evaluation.speed", "--one", str(folder), "--model", args.model],
                               capture_output=True, text=True, cwd=REPO_ROOT)
            if p.returncode:
                raise SystemExit(p.stderr[-3000:])
            runs.append(json.loads(p.stdout.splitlines()[-1]))
            print(f"  {name} run {i + 1}: " + "  ".join(f"{s} {runs[-1][s]:.1f}" for s in STAGES), flush=True)
        mid = {k: statistics.median(r[k] for r in runs) for k in (*STAGES, "memory_gb")}
        out[name] = {"median": mid, "runs": runs}
        print(f"{name}: {runs[0]['files']} files, {runs[0]['chunks']} chunks. Middle times in seconds: "
              + "  ".join(f"{s} {mid[s]:.1f}" for s in STAGES) + f"  peak memory {mid['memory_gb']:.1f} GB")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
