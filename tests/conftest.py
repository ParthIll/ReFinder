"""Shared fixtures: a fake embedder (no model downloads), a small corpus, a built index and an API client.

Everything runs offline on CPU. The fake embedder hashes words into a 256-d bag-of-words vector, so a query that
shares words with a chunk is closer to it, which is enough for ranking tests.
"""

import os
import re
import shutil
import tempfile
import threading
import time
import zlib
from pathlib import Path

# Before anything imports transformers / chromadb / evaluation.database (which reads REFINDER_DATA_DIR at import).
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["REFINDER_EXTRACT_CACHE"] = "0"
os.environ["REFINDER_DATA_DIR"] = tempfile.mkdtemp(prefix="refinder-test-data-")  # never the real index

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import refinder.embedder as embedder_module  # noqa: E402
from refinder.embedder import Embedder  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SAMPLE = REPO / "evaluation" / "sample" / "Corpus"

# Sample files copied into the test corpus (one or two of each type the sample has).
SAMPLE_FILES = [
    "finance/lease_2024.pdf",
    "Downloads/invoice_4471.pdf",
    "career/resume_new.docx",
    "personal/wedding_toast_draft.docx",
    "finance/budget_2026.csv",
    "health/running_plan.md",
    "personal/recipes/banana_bread.md",
    "hobbies/dnd/veldmoor_campaign.md",
    "school/cs101/notes.txt",
]
DIM = 256
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "is", "it", "my", "i", "at", "by"}


# ---------------------------------------------------------------- fakes

class WordTokenizer:
    """Whitespace tokenizer with the bits of the transformers API the chunkers use."""

    def __init__(self):
        self.ids: dict[str, int] = {}
        self.words: list[str] = []
        self.lock = threading.Lock()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        with self.lock:
            for w in text.split():
                if w not in self.ids:
                    self.ids[w] = len(self.words)
                    self.words.append(w)
            return [self.ids[w] for w in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.words[i] for i in ids)

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict:
        return {"input_ids": [self.encode(t) for t in texts]}


def bag_of_words(text: str) -> np.ndarray:
    """Hashed bag of words, L2-normalised. A small constant component keeps empty texts from being zero vectors."""
    v = np.zeros(DIM, dtype=np.float32)
    v[0] = 0.01
    for w in _WORD.findall(text.lower()):
        if w not in _STOP:
            v[1 + zlib.crc32(w.encode()) % (DIM - 1)] += 1.0
    return v / np.linalg.norm(v)


class FakeEmbedder(Embedder):
    """Embedder without a model: the real chunkers (on whitespace tokens) and bag-of-words vectors."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.cache_id = model_name
        self.fp16 = False
        self.dim = DIM
        self.max_seq_length = 512
        self.tokenizer = WordTokenizer()
        self.onnx_session = None
        self.encoded = 0  # texts encoded so far, for tests that check what got embedded

    def encode(self, texts, batch_size=64, show_progress=False) -> np.ndarray:
        self.encoded += len(texts)
        return np.stack([bag_of_words(t) for t in texts]) if texts else np.empty((0, DIM), np.float32)

    def encode_queries(self, queries, batch_size=64) -> np.ndarray:
        return self.encode(queries)


class FakeCrossEncoder:
    """Stands in for sentence_transformers.CrossEncoder: scores a pair by how many query words the text has."""

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, show_progress_bar=False, **kwargs) -> np.ndarray:
        return np.array([len(set(_WORD.findall(q.lower())) & set(_WORD.findall(t.lower()))) for q, t in pairs],
                        dtype=float)


class _NoModel:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("tests must not load a real model; use the fake_embedder fixture")


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch, tmp_path):
    """Fail loudly if anything tries to load a real model, swap in the fake reranker, and keep extraction caches
    out of the repo."""
    import sentence_transformers

    import evaluation.custom as custom

    monkeypatch.setattr(embedder_module, "SentenceTransformer", _NoModel)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)
    monkeypatch.setattr(custom, "EXTRACT_CACHE", tmp_path / "extract-cache")


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# ---------------------------------------------------------------- corpus

def write_pptx(path: Path, slides: list[tuple[str, str]]) -> None:
    from pptx import Presentation

    deck = Presentation()
    for title, body in slides:
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    deck.save(path)


def write_xlsx(path: Path, rows: list[list]) -> None:
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.title = "Inventory"
    for row in rows:
        sheet.append(row)
    book.save(path)


def write_eml(path: Path, subject: str, body: str) -> None:
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, "alex@example.com", "sam@example.com"
    msg["Date"] = "Mon, 02 Nov 2026 09:00:00 -0600"
    msg.set_content(body)
    path.write_bytes(msg.as_bytes())


def make_corpus(root: Path) -> Path:
    """Copy SAMPLE_FILES and add generated pptx/xlsx/eml/txt files. Modified times step back one day per file in
    sorted path order, so "newest first" is predictable."""
    for rel in SAMPLE_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SAMPLE / rel, root / rel)
    for d in ("talks", "data", "mail", "notes"):
        (root / d).mkdir(parents=True, exist_ok=True)
    write_pptx(root / "talks/migration_talk.pptx", [
        ("Zebra migration", "Every year the herds cross the Mara river in search of fresh grazing."),
        ("Predators", "Crocodiles wait at the crossings; lions follow the herds across the savanna."),
    ])
    write_xlsx(root / "data/warehouse_stock.xlsx", [
        ["item", "quantity", "aisle"], ["sprocket", 40, "A3"], ["flange", 12, "B7"], ["gasket", 300, "C1"]])
    write_eml(root / "mail/kayak_rental.eml", "Kayak rental confirmation",
              "Your two kayaks are booked for Saturday at Lake Travis.\n\nPaddles and life jackets are included.")
    (root / "notes/telescope.txt").write_text(
        "Telescope night\n\nSaw the rings of Saturn through the refractor. Jupiter had four moons visible.\n",
        encoding="utf-8")
    (root / "notes/plants.md").write_text(
        "# Houseplants\n\nWater the fiddle leaf fig weekly; the monstera likes bright indirect light.\n",
        encoding="utf-8")
    now = time.time()
    for i, f in enumerate(sorted(p for p in root.rglob("*") if p.is_file())):
        t = now - (i + 1) * 86400
        os.utime(f, (t, t))
    return root


@pytest.fixture
def corpus(tmp_path) -> Path:
    """A folder of 14 files: pdf x2, docx x2, csv, md x4, txt x2, pptx, xlsx, eml."""
    return make_corpus(tmp_path / "corpus")


# ---------------------------------------------------------------- index

def read_folder(root: Path, files: list[Path] | None = None) -> tuple[list[str], list[list[str]]]:
    """(absolute paths, piece texts) per supported file, as POST /index reads a folder."""
    from evaluation.custom import load_corpus

    rel, _, pieces, _ = load_corpus(root, files=files, use_cache=False)
    return [str(root / p) for p in rel], [[p.text for p in ps] for ps in pieces]


def build_index(index, root: Path, embedder, model_key: str = "bge-small") -> None:
    """Keyword index over `root`, then embed every file (in this thread)."""
    paths, pieces = read_folder(root)
    generation = index.replace(root, paths, pieces, model_key)
    index.embed(embedder, generation, threading.Lock())


@pytest.fixture
def index(tmp_path, corpus, fake_embedder):
    """A ChromaIndex over `corpus` with the default model (bge-small spec), fully embedded with the fake."""
    from evaluation.database import ChromaIndex

    store = ChromaIndex(tmp_path / "db")
    build_index(store, corpus, fake_embedder)
    return store


def query(index, embedder, text: str, **kwargs) -> list[str]:
    """Hybrid search; returns result paths relative to the indexed folder, best first, with / separators."""
    root = Path(index.roots()[0])
    hits = index.search(text, embedder.encode_query(text), **kwargs)
    return [Path(h["path"]).relative_to(root).as_posix() for h in hits]


# ---------------------------------------------------------------- API

def wait_idle(client, timeout: float = 30.0) -> dict:
    """Poll /status until background embedding/updating is done; returns the last status."""
    deadline = time.monotonic() + timeout
    while True:
        st = client.get("/status").json()
        if st["state"] not in ("embedding", "updating", "extracting"):
            return st
        if time.monotonic() > deadline:
            raise TimeoutError(f"index still {st['state']} after {timeout}s")
        time.sleep(0.05)


@pytest.fixture
def server(tmp_path, monkeypatch, fake_embedder):
    """evaluation.server with a fresh empty index in tmp, the fake embedder, and folder watching off."""
    from evaluation import server as srv
    from evaluation.database import ChromaIndex

    monkeypatch.setattr(srv, "store", ChromaIndex(tmp_path / "server-db"))
    monkeypatch.setattr(srv, "_get_embedder", lambda: fake_embedder)
    monkeypatch.setattr(srv, "_sync_watching", lambda: None)
    monkeypatch.setattr(srv, "index_state", "idle")
    monkeypatch.setattr(srv, "index_error", None)
    return srv


@pytest.fixture
def client(server):
    """TestClient for the API; waits for background embedding before the test's patches are undone."""
    from fastapi.testclient import TestClient

    with TestClient(server.app) as c:
        yield c
        wait_idle(c)


@pytest.fixture
def indexed_client(client, corpus):
    """API client with `corpus` indexed (mode replace) and fully embedded."""
    r = client.post("/index", json={"folder": str(corpus), "mode": "replace"})
    assert r.status_code == 200, r.text
    wait_idle(client)
    return client
