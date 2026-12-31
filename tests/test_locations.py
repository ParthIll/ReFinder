"""MM-04: search results say where in the file they matched (`match`: page, slide, row, sheet...).

Self-contained (own fake embedder and corpus, names prefixed `_loc_`), so it runs with or without tests/conftest.py.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import time
import zlib
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("REFINDER_EXTRACT_CACHE", "0")
os.environ.setdefault("REFINDER_DATA_DIR", tempfile.mkdtemp(prefix="refinder-loc-data-"))  # never the real index

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from refinder.embedder import Embedder  # noqa: E402

_LOC_SAMPLE = Path(__file__).resolve().parent.parent / "evaluation" / "sample" / "Corpus"
_LOC_PDF = "school/thesis/chapter3_methods.pdf"
_LOC_DIM = 256
_LOC_WORD = re.compile(r"[a-z0-9]+")


class _LocTokenizer:
    """Whitespace tokens with the parts of the transformers API the real chunkers call."""

    def __init__(self):
        self.ids, self.words, self.lock = {}, [], threading.Lock()

    def encode(self, text, add_special_tokens=False):
        with self.lock:
            for w in text.split():
                if w not in self.ids:
                    self.ids[w] = len(self.words)
                    self.words.append(w)
            return [self.ids[w] for w in text.split()]

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}


class _LocEmbedder(Embedder):
    """No model: the real chunkers over whitespace tokens, hashed bag-of-words vectors."""

    def __init__(self, model_name):
        self.model_name, self.cache_id, self.fp16 = model_name, model_name, False
        self.dim, self.max_seq_length, self.onnx_session = _LOC_DIM, 512, None
        self.tokenizer = _LocTokenizer()

    def encode(self, texts, batch_size=64, show_progress=False):
        out = np.zeros((len(texts), _LOC_DIM), dtype=np.float32)
        out[:, 0] = 0.01
        for i, t in enumerate(texts):
            for w in _LOC_WORD.findall(t.lower()):
                out[i, 1 + zlib.crc32(w.encode()) % (_LOC_DIM - 1)] += 1.0
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def encode_queries(self, queries, batch_size=64):
        return self.encode(queries)


def _loc_pptx(path: Path, slides: list[str]) -> None:
    from pptx import Presentation

    deck = Presentation()
    for i, body in enumerate(slides, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = f"Part {i}"
        slide.placeholders[1].text = body
    deck.save(path)


_LOC_TOPICS = ["harbor", "glacier", "orchard", "canyon", "meadow", "lagoon", "tundra", "prairie", "delta", "summit"]


def _loc_make_corpus(root: Path) -> Path:
    """The 45-file sample corpus plus a 3-slide deck, a 90-slide deck (long enough to be chunked around the kept
    positions only) and a note whose name, not its text, matches "zebra quokka"."""
    shutil.copytree(_LOC_SAMPLE, root)
    (root / "decks").mkdir()
    _loc_pptx(root / "decks/robot_roadmap.pptx", [
        "Welcome and agenda for the quarterly review of the fleet.",
        "The aurora borealis migration plan for the warehouse robots moves charging docks north.",
        "Closing remarks and budget questions from finance.",
    ])
    _loc_pptx(root / "decks/field_course.pptx", [
        " ".join(f"lesson{n} covers the {_LOC_TOPICS[n % 10]} site with transect{n} counts, quadrat{n} photos and "
                 f"notes on {_LOC_TOPICS[(n + 3) % 10]} soils, water levels, bird calls and weather for station{n}."
                 for _ in range(3)) for n in range(1, 91)])
    (root / "notes").mkdir(exist_ok=True)
    (root / "notes/zebra_quokka_checklist.txt").write_text("Buy oat milk, eggs and sourdough on Friday.\n")
    t = time.time() - 86400
    for f in sorted(root.rglob("*")):
        if f.is_file():
            os.utime(f, (t, t))
    return root


@pytest.fixture(scope="module")
def _loc_api(tmp_path_factory):
    """(TestClient, server module, corpus root) with the corpus indexed through POST /index and fully embedded."""
    from fastapi.testclient import TestClient

    from evaluation import server as srv
    from evaluation.database import ChromaIndex
    from refinder import models

    tmp = tmp_path_factory.mktemp("loc")
    corpus = _loc_make_corpus(tmp / "corpus")
    enc = _LocEmbedder(models.get("bge-small").name)
    mp = pytest.MonkeyPatch()
    mp.setattr(srv, "store", ChromaIndex(tmp / "db"))
    mp.setattr(srv, "_get_embedder", lambda: enc)
    mp.setattr(srv, "_sync_watching", lambda: None)
    mp.setattr(srv, "USE_EXTRACT_CACHE", False)
    mp.setattr(srv, "index_state", "idle")
    mp.setattr(srv, "index_error", None)
    with TestClient(srv.app) as client:
        r = client.post("/index", json={"folder": str(corpus), "mode": "replace", "model": "bge-small"})
        assert r.status_code == 200, r.text
        deadline = time.monotonic() + 120
        while client.get("/status").json()["state"] != "idle":
            assert time.monotonic() < deadline, "embedding did not finish"
            time.sleep(0.05)
        yield client, srv, corpus
    mp.undo()


def _loc_search(client, corpus, q, mode="smart", k=5):
    r = client.get("/search", params={"q": q, "mode": mode, "k": k})
    assert r.status_code == 200, r.text
    return [{**h, "rel": Path(h["path"]).relative_to(corpus).as_posix()} for h in r.json()["results"]]


def _loc_pdf_page_of(path: Path, phrase: str) -> int:
    """Page holding the phrase, read straight from the PDF (not through ReFinder's extractor)."""
    from pypdf import PdfReader

    pages = [i for i, p in enumerate(PdfReader(path).pages, 1) if phrase in " ".join((p.extract_text() or "").split())]
    assert len(pages) == 1, pages
    return pages[0]


# ---------------------------------------------------------------- ranking is unchanged

# Recorded from the code before MM-04 (same corpus, fake embedder): (mode, query) -> [(file, score)] best first.
_LOC_BASELINE = {
    ('smart', 'notes from the lecture on recursion and sorting algorithms'): [
        ('school/thesis/chapter3_methods.pdf', 0.383467),
        ('decks/field_course.pptx', 0.371756),
        ('school/internships/cover_letter.txt', 0.363799),
        ('hobbies/writing/chapter1.md', 0.360295),
        ('hobbies/music/song_idea.txt', 0.353763),
    ],
    ('smart', 'lease agreement monthly rent'): [
        ('finance/lease_2024.pdf', 0.430593),
        ('finance/lease_2025.pdf', 0.430593),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.366121),
        ('school/history/essay_draft_v2.docx', 0.356504),
        ('personal/home/moving_todo.txt', 0.345191),
    ],
    ('smart', 'hot needle test ambiguous particles'): [
        ('personal/home/for_sam.md', 0.378306),
        ('school/thesis/chapter3_methods.pdf', 0.368149),
        ('hobbies/garden/garden_plan_2026.md', 0.35279),
        ('hobbies/photography/IMG_list.txt', 0.348487),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.338626),
    ],
    ('smart', 'particles ambiguous needle hot test'): [
        ('personal/home/for_sam.md', 0.378306),
        ('school/thesis/chapter3_methods.pdf', 0.368149),
        ('hobbies/garden/garden_plan_2026.md', 0.35279),
        ('hobbies/photography/IMG_list.txt', 0.348487),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.338626),
    ],
    ('smart', 'aurora borealis migration plan for the warehouse robots'): [
        ('decks/robot_roadmap.pptx', 0.775193),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.391889),
        ('school/internships/cover_letter.txt', 0.363469),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.354966),
        ('hobbies/garden/garden_plan_2026.md', 0.35231),
    ],
    ('smart', 'robots warehouse migration aurora'): [
        ('decks/robot_roadmap.pptx', 0.427501),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.377844),
        ('work/brightwell/draft_v2.docx', 0.369369),
        ('school/internships/cover_letter.txt', 0.360573),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.350196),
    ],
    ('smart', 'zebra quokka'): [
        ('notes/zebra_quokka_checklist.txt', 0.725973),
        ('hobbies/writing/chapter1.md', 0.19802),
        ('finance/notes_from_attorney_mtg.txt', 0.194826),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.191733),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.188738),
    ],
    ('smart', 'banana bread recipe'): [
        ('personal/recipes/banana_bread.md', 0.864553),
        ('personal/recipes/chocolate_chip_cookies.txt', 0.432849),
        ('personal/recipes/cookies2.txt', 0.418743),
        ('health/meal_prep.txt', 0.377475),
        ('school/scholarships/personal_statement.md', 0.344771),
    ],
    ('smart', 'glacier transect counts station42'): [
        ('decks/field_course.pptx', 0.389753),
        ('school/thesis/chapter3_methods.pdf', 0.377567),
        ('personal/home/for_sam.md', 0.350196),
        ('school/internships/cover_letter_v3.txt', 0.340359),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.340259),
    ],
    ('smart', 'slides about charging docks'): [
        ('decks/robot_roadmap.pptx', 0.545675),
        ('decks/field_course.pptx', 0.381135),
        ('school/cs101/notes.txt', 0.259666),
        ('health/sleep_log.csv', 0.25721),
        ('personal/recipes/banana_bread.md', 0.256219),
    ],
    ('keyword', 'notes from the lecture on recursion and sorting algorithms'): [
        ('school/cs101/notes.txt', 1.0),
        ('hobbies/music/song_idea.txt', 0.272332),
        ('school/thesis/chapter3_methods.pdf', 0.263052),
        ('school/internships/cover_letter.txt', 0.230354),
        ('finance/budget_2026.csv', 0.1407),
    ],
    ('keyword', 'lease agreement monthly rent'): [
        ('finance/lease_2025.pdf', 1.0),
        ('finance/lease_2024.pdf', 0.945138),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.529549),
        ('work/brightwell/draft_v2.docx', 0.287113),
        ('work/brightwell/reports/annual_vendor_review.pdf', 0.175234),
    ],
    ('keyword', 'hot needle test ambiguous particles'): [
        ('school/thesis/chapter3_methods.pdf', 1.0),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.252084),
        ('hobbies/garden/garden_plan_2026.md', 0.190583),
        ('personal/recipes/cookies2.txt', 0.175537),
        ('personal/recipes/chocolate_chip_cookies.txt', 0.168379),
    ],
    ('keyword', 'particles ambiguous needle hot test'): [
        ('school/thesis/chapter3_methods.pdf', 1.0),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.252084),
        ('hobbies/garden/garden_plan_2026.md', 0.190583),
        ('personal/recipes/cookies2.txt', 0.175537),
        ('personal/recipes/chocolate_chip_cookies.txt', 0.168379),
    ],
    ('keyword', 'aurora borealis migration plan for the warehouse robots'): [
        ('decks/robot_roadmap.pptx', 1.0),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.194498),
        ('work/brightwell/draft_v2.docx', 0.169387),
        ('work/brightwell/meetings/q2_planning_notes.txt', 0.166097),
        ('work/brightwell/onboarding_checklist.md', 0.112961),
    ],
    ('keyword', 'robots warehouse migration aurora'): [
        ('decks/robot_roadmap.pptx', 1.0),
        ('work/brightwell/meetings/q3_planning_notes.txt', 0.164795),
        ('work/brightwell/draft_v2.docx', 0.161),
        ('work/brightwell/onboarding_checklist.md', 0.15785),
        ('career/resume_new.docx', 0.141012),
    ],
    ('keyword', 'zebra quokka'): [
    ],
    ('keyword', 'banana bread recipe'): [
        ('personal/recipes/banana_bread.md', 1.0),
        ('personal/recipes/cookies2.txt', 0.427737),
        ('personal/recipes/chocolate_chip_cookies.txt', 0.410296),
        ('health/meal_prep.txt', 0.37174),
        ('school/scholarships/personal_statement.md', 0.370686),
    ],
    ('keyword', 'glacier transect counts station42'): [
        ('decks/field_course.pptx', 1.0),
        ('school/internships/cover_letter_v3.txt', 0.199112),
        ('school/thesis/chapter3_methods.pdf', 0.169245),
        ('career/resume_old.docx', 0.168699),
        ('hobbies/music/setlist.txt', 0.1682),
    ],
    ('keyword', 'slides about charging docks'): [
        ('decks/robot_roadmap.pptx', 1.0),
        ('hobbies/music/setlist.txt', 0.469241),
        ('health/physio_exercises.pdf', 0.452665),
        ('hobbies/dnd/veldmoor_campaign.md', 0.376406),
        ('finance/lease_2025.pdf', 0.363068),
    ],
}


def test_ranking_and_scores_match_pre_change_baseline(_loc_api):
    client, _, corpus = _loc_api
    for (mode, q), want in _LOC_BASELINE.items():
        got = [(h["rel"], round(h["score"], 6)) for h in _loc_search(client, corpus, q, mode)]
        assert got == want, (mode, q)



# ---------------------------------------------------------------- where each result matched

def test_pdf_keyword_result_points_at_page_of_phrase(_loc_api):
    client, _, corpus = _loc_api
    top = _loc_search(client, corpus, "hot needle test ambiguous particles", mode="keyword")[0]
    assert top["rel"] == _LOC_PDF
    assert top["match"]["kind"] == "text"
    assert top["match"]["page"] == _loc_pdf_page_of(corpus / _LOC_PDF, "hot needle test") == 3


def test_pdf_meaning_result_points_at_page_of_phrase(_loc_api):
    client, _, corpus = _loc_api
    hit = next(h for h in _loc_search(client, corpus, "particles ambiguous needle hot test") if h["rel"] == _LOC_PDF)
    assert hit["chunk_id"] is not None  # the passage is an embedded chunk, not a keyword paragraph
    assert hit["match"]["kind"] == "text"
    assert hit["match"]["page"] == 3


@pytest.mark.parametrize("mode", ["smart", "keyword"])
def test_pptx_result_points_at_slide(_loc_api, mode):
    client, _, corpus = _loc_api
    top = _loc_search(client, corpus, "robots warehouse migration aurora", mode=mode)[0]
    assert top["rel"] == "decks/robot_roadmap.pptx"
    assert top["match"] == {"kind": "text", "slide": 2}


def test_name_only_match_says_name(_loc_api):
    client, _, corpus = _loc_api
    top = _loc_search(client, corpus, "zebra quokka")[0]
    assert top["rel"] == "notes/zebra_quokka_checklist.txt"
    assert top["match"] == {"kind": "name"}


def test_name_and_text_match_says_text(_loc_api):
    client, _, corpus = _loc_api
    top = _loc_search(client, corpus, "banana bread recipe")[0]
    assert top["rel"] == "personal/recipes/banana_bread.md"
    assert top["match"] == {"kind": "text"}  # markdown paragraphs have no page/slide to point at


def test_chunk_piece_ranges_of_a_long_deck_point_at_its_slides(_loc_api):
    """The 90-slide deck is past 3x the chunk cap, so it is chunked only around the kept positions; every stored
    chunk must still name the slides its text came from."""
    _, srv, corpus = _loc_api
    store = srv.store
    doc = store.path_id(str(corpus / "decks/field_course.pptx"))
    got = store.collection.get(where={"doc_id": doc}, include=["documents", "metadatas"])
    assert 0 < len(got["ids"]) <= store.spec().max_chunks
    slides = [loc.get("slide") for loc in store.manifest["locations"][doc]]
    for text, meta in zip(got["documents"], got["metadatas"]):
        nums = [int(n) for n in re.findall(r"(?:Part |lesson|transect|quadrat|station)(\d+)", text)]
        assert (slides[meta["piece_start"]], slides[meta["piece_end"]]) == (nums[0], nums[-1]), text[:80]
    assert max(m["piece_start"] for m in got["metadatas"]) > 60  # reaches deep into the deck, not window-relative


# ---------------------------------------------------------------- older indexes and tombstones

def test_old_manifest_without_locations_loads_and_ranks_the_same(_loc_api, tmp_path):
    from evaluation.database import ChromaIndex
    from evaluation.server import SearchResult

    _, srv, _ = _loc_api
    old = json.loads(srv.store.manifest_path.read_text(encoding="utf-8"))
    old.pop("locations")
    old["embedded_docs"], old["embedding_complete"] = 0, False
    store = ChromaIndex(tmp_path / "old")
    store.manifest_path.write_text(json.dumps(old), encoding="utf-8")
    assert store.load()
    for q in ("hot needle test ambiguous particles", "robots warehouse migration aurora", "lease agreement"):
        a, b = srv.store.keyword_search(q, k=5), store.keyword_search(q, k=5)
        assert [(h["path"], h["score"]) for h in a] == [(h["path"], h["score"]) for h in b]
        a, b = srv.store.search(q, None, k=5), store.search(q, None, k=5)
        assert [(h["path"], h["score"]) for h in a] == [(h["path"], h["score"]) for h in b]
        assert all(SearchResult(**h).match is None for h in b)


def test_tombstoned_file_keeps_an_empty_location_slot(tmp_path):
    from evaluation.custom import load_corpus
    from evaluation.database import ChromaIndex

    root = tmp_path / "c"
    (root / "t").mkdir(parents=True)
    shutil.copy2(_LOC_SAMPLE / _LOC_PDF, root / "t/methods.pdf")
    (root / "t/other.txt").write_text("Granola recipe with oats and honey.\n")
    rel, _, pieces, _ = load_corpus(root, use_cache=False)
    paths = [str(root / p) for p in rel]
    store = ChromaIndex(tmp_path / "db")
    store.replace(root, paths, [[p.text for p in ps] for ps in pieces], "bge-small",
                  locations=[[p.location for p in ps] for ps in pieces])
    pdf = store.path_id(str(root / "t/methods.pdf"))
    assert store.keyword_search("hot needle test", k=1)[0]["match"]["page"] == 3

    store.apply_changes([], [pdf])
    m = store.manifest
    assert m["pieces"][pdf] == [] and m["locations"][pdf] == [] and len(m["locations"]) == len(m["paths"])
    assert store.keyword_search("hot needle test", k=5) == []

    _, _, again, _ = load_corpus(root, files=[root / "t/methods.pdf"], use_cache=False)
    store.apply_changes([(0, str(root / "t/methods.pdf"), [p.text for p in again[0]],
                          [p.location for p in again[0]])], [])
    reloaded = ChromaIndex(tmp_path / "db")
    assert reloaded.load()
    assert len(reloaded.manifest["locations"]) == len(reloaded.manifest["paths"]) == 3
    hit = reloaded.keyword_search("hot needle test", k=1)[0]
    assert (hit["path"], hit["match"]["page"]) == (str(root / "t/methods.pdf"), 3)
