"""ChromaIndex (evaluation/database.py): build, hybrid and keyword search, filters, browse, incremental updates."""

import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from conftest import FakeCrossEncoder, build_index, query, read_folder
from evaluation.database import RRF_K, W_DENSE, W_NAME, W_SURE, ChromaIndex, Filters


def rel(index, hits) -> list[str]:
    root = Path(index.roots()[0])
    return [Path(h["path"]).relative_to(root).as_posix() for h in hits]


def test_build_embeds_every_file(index, corpus):
    n_files = len(read_folder(corpus)[0])
    assert index.ready() and index.embedding_complete()
    assert index.live_count() == n_files == 14
    assert index.count() == index.total_chunks > 0
    assert index.file_types()["md"] == 4
    assert index.model_key() == "bge-small"


@pytest.mark.parametrize("text, expected", [
    ("recursion base case stack overflow", "school/cs101/notes.txt"),
    ("half marathon training paces", "health/running_plan.md"),
    ("crocodiles at the river crossing", "talks/migration_talk.pptx"),
    ("kayaks Lake Travis", "mail/kayak_rental.eml"),
    ("best man speech wedding", "personal/wedding_toast_draft.docx"),
    ("sprocket flange gasket", "data/warehouse_stock.xlsx"),
])
def test_search_finds_the_file(index, fake_embedder, text, expected):
    assert query(index, fake_embedder, text, k=5)[0] == expected


def test_search_result_fields(index, fake_embedder):
    hit = index.search("Saturn rings", fake_embedder.encode_query("Saturn rings"), k=3)[0]
    assert {"path", "score", "snippet", "passage", "chunk_id", "modified", "added", "size", "type"} <= set(hit)
    assert 0 < hit["score"] <= 1
    assert "Saturn" in hit["snippet"] and hit["type"] == "txt" and hit["size"] > 0
    assert Path(hit["path"]).is_absolute()


def test_search_without_vectors_is_keyword_only(index):
    assert rel(index, index.search("Saturn rings", None, k=3))[0] == "notes/telescope.txt"


def test_filename_match_ranks_first(index, fake_embedder):
    assert query(index, fake_embedder, "banana bread")[0] == "personal/recipes/banana_bread.md"


def test_keyword_search(index):
    hits = index.keyword_search("crocodiles", k=5)
    assert rel(index, hits) == ["talks/migration_talk.pptx"]
    assert hits[0]["score"] == 1.0 and "Crocodiles" in hits[0]["snippet"]
    assert index.keyword_search("xylophonequartz") == []


def test_typo_suggestion(index):
    assert index.suggest("telescpoe") == "telescope"
    assert index.suggest("telescope") is None


def test_type_filter_narrows_both_modes(index, fake_embedder):
    pdf_only = Filters(types={"pdf"})
    hits = index.search("lease rent", fake_embedder.encode_query("lease rent"), k=10, filters=pdf_only)
    assert hits and {h["type"] for h in hits} == {"pdf"}
    assert {h["type"] for h in index.keyword_search("rent", k=10, filters=pdf_only)} <= {"pdf"}


def test_folder_and_size_filters(index, fake_embedder):
    in_notes = rel(index, index.search("notes", fake_embedder.encode_query("notes"), k=20,
                                       filters=Filters(folder="notes")))
    assert in_notes and all(p.startswith("notes/") for p in in_notes)
    small = index.browse(Filters(max_size=1000), k=50)
    assert small and all(h["size"] <= 1000 for h in small)


def test_browse_lists_matching_files_newest_first(index):
    hits = index.browse(Filters(types={"md"}), k=20)
    assert len(hits) == 4 and {h["type"] for h in hits} == {"md"}
    modified = [h["modified"] for h in hits]
    assert modified == sorted(modified, reverse=True)
    assert index.browse(Filters(), k=20) == []  # no filter: nothing to list


def test_similar_excludes_the_file_itself(index, corpus):
    path = str(corpus / "finance/lease_2024.pdf")
    hits = index.similar(path, k=5)
    assert hits and path not in [h["path"] for h in hits]
    assert index.similar(str(corpus / "nope.txt")) == []


def test_reload_from_disk(index, fake_embedder, tmp_path):
    again = ChromaIndex(tmp_path / "db")
    assert again.load()
    assert again.embedding_complete() and again.count() == index.count()
    assert query(again, fake_embedder, "Saturn rings telescope")[0] == "notes/telescope.txt"


def test_deleted_file_is_tombstoned(index, fake_embedder, corpus):
    path = str(corpus / "notes/telescope.txt")
    doc_id = index.path_id(path)
    before = index.live_count()
    index.apply_changes([], [doc_id])
    index.embed(fake_embedder, index.generation, threading.Lock())
    assert index.path_id(path) is None and index.live_count() == before - 1
    assert doc_id in index.manifest["deleted"] and index.manifest["pieces"][doc_id] == []
    assert len(index.manifest["paths"]) == before  # ids never shift
    assert index.collection.get(where={"doc_id": doc_id})["ids"] == []
    assert "notes/telescope.txt" not in query(index, fake_embedder, "Saturn rings telescope", k=20)
    assert index.keyword_search("Saturn") == []


def test_changed_file_is_reindexed_under_a_new_id(index, fake_embedder, corpus):
    f = corpus / "notes/telescope.txt"
    old_id = index.path_id(str(f))
    f.write_text("Telescope night\n\nNeptune looked blue and tiny through the eyepiece.\n", encoding="utf-8")
    [path], [pieces] = read_folder(corpus, files=[f])
    index.apply_changes([(0, path, pieces)], [old_id])
    index.embed(fake_embedder, index.generation, threading.Lock())
    new_id = index.path_id(str(f))
    assert new_id != old_id and old_id in index.manifest["deleted"]
    assert index.embedding_complete()
    assert query(index, fake_embedder, "Neptune eyepiece")[0] == "notes/telescope.txt"
    assert index.keyword_search("Saturn") == []
    assert index.stamp(new_id)[1] == f.stat().st_size


def test_add_folder_keeps_existing_vectors(index, fake_embedder, tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "volcano.txt").write_text("Lava flows from the volcano near the caldera.", encoding="utf-8")
    chunks_before, encoded_before = index.count(), fake_embedder.encoded
    paths, pieces = read_folder(extra)
    index.add(extra, paths, pieces)
    index.embed(fake_embedder, index.generation, threading.Lock())
    assert len(index.roots()) == 2
    assert fake_embedder.encoded - encoded_before == 1  # only the new file's one chunk
    assert index.count() == chunks_before + 1
    top = index.search("volcano caldera", fake_embedder.encode_query("volcano caldera"))[0]
    assert top["path"] == str(extra / "volcano.txt")


def test_file_vector_and_reranker_model(tmp_path, corpus, fake_embedder):
    """leaf-ir: whole-file vectors + reranker (the fake cross-encoder from conftest)."""
    store = ChromaIndex(tmp_path / "db-leaf")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")
    assert store.spec().file_vector and store.spec().reranker
    assert store.files.count() == store.live_count()
    assert query(store, fake_embedder, "crocodiles at the river crossing")[0] == "talks/migration_talk.pptx"
    assert query(store, fake_embedder, "kayaks Lake Travis")[0] == "mail/kayak_rental.eml"


class LeadingReranker:
    """Scores texts with "crocodiles" in them `lead` above all others, which tie."""
    lead = 0.0

    def predict(self, pairs, **kwargs):
        return [0.5 + self.lead * ("crocodiles" in text.lower()) for _, text in pairs]


def test_sure_reranker_choice_beats_partial_name_match(tmp_path, corpus, fake_embedder):
    """The reranker's first file gets W_SURE only if it leads by SURE_MARGIN; a full filename match still wins."""
    store = ChromaIndex(tmp_path / "db-sure")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")

    reranker = store._rerankers[store.spec().reranker] = LeadingReranker()
    text = "kayak rental booking where crocodiles wait"
    reranker.lead = 0.01  # first, but not by enough
    assert query(store, fake_embedder, text)[0] == "mail/kayak_rental.eml"
    reranker.lead = 0.03
    assert query(store, fake_embedder, text)[0] == "talks/migration_talk.pptx"
    assert query(store, fake_embedder, "banana bread")[0] == "personal/recipes/banana_bread.md"


def test_sure_bonus_goes_to_every_exact_tie(tmp_path, corpus, fake_embedder):
    """Two copies of the reranker's first file tie exactly: both are sure choices, not rivals that cancel the lead."""
    (corpus / "copy").mkdir()
    shutil.copy2(corpus / "talks/migration_talk.pptx", corpus / "copy/migration_talk.pptx")
    store = ChromaIndex(tmp_path / "db-sure-tie")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")
    reranker = store._rerankers[store.spec().reranker] = LeadingReranker()
    reranker.lead = 0.03
    top = query(store, fake_embedder, "kayak rental booking where crocodiles wait")[:2]
    assert set(top) == {"talks/migration_talk.pptx", "copy/migration_talk.pptx"}


def test_renamed_copies_tie_for_the_reranker(tmp_path, corpus, fake_embedder):
    """The reranker reads names, but copies with different names still share a score: same rank, both sure."""
    shutil.copy2(corpus / "talks/migration_talk.pptx", corpus / "talks/herds.pptx")
    store = ChromaIndex(tmp_path / "db-renamed")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")

    class NameReranker(LeadingReranker):
        liked = ""

        def predict(self, pairs, **kwargs):
            return [s + 0.01 * t.startswith(self.liked + "\n") for s, (_, t) in zip(super().predict(pairs), pairs)]

    reranker = store._rerankers[store.spec().reranker] = NameReranker()
    reranker.lead = 0.03
    text = "kayak rental booking where crocodiles wait"
    copies = {store.path_id(str(corpus / "talks" / n)) for n in ("migration_talk.pptx", "herds.pptx")}
    orders = []
    for reranker.liked in ("migration talk", "herds"):
        sig = store.signals(text, fake_embedder.encode_query(text))
        assert set(sig["sure"]) == copies
        orders.append([d for d, _, _ in sig["dense"]])
    assert orders[0] == orders[1]  # a split rank would put the liked name first


def test_shown_name_keeps_accents(index):
    index.manifest["paths"][0] = "/files/Re\u0301sume\u0301_final-v2.pdf"  # accents as separate marks
    assert index._shown_name(0) == "Re\u0301sume\u0301 final v2"


def test_displayed_score_counts_the_sure_bonus(tmp_path, corpus, fake_embedder):
    """The 0-1 score is a share of the best possible one, which includes W_SURE when a file got it."""
    store = ChromaIndex(tmp_path / "db-sure-score")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")
    reranker = store._rerankers[store.spec().reranker] = LeadingReranker()
    text = "kayak rental booking where crocodiles wait"
    vec = fake_embedder.encode_query(text)
    for lead, bonus in ((0.0, 0.0), (0.03, W_SURE)):
        reranker.lead = lead
        w_kw = store.spec().w_kw
        fused = store.fuse(store.signals(text, vec), len(store.manifest["paths"]), w_kw=w_kw).max()
        best = W_NAME + (w_kw + W_DENSE) / (RRF_K + 1) + bonus
        assert store.search(text, vec)[0]["score"] == pytest.approx(fused / best)


def test_reranker_reads_file_names_but_embedder_does_not(tmp_path, corpus, fake_embedder, monkeypatch):
    store = ChromaIndex(tmp_path / "db-leaf")
    build_index(store, corpus, fake_embedder, model_key="leaf-ir")
    read = []
    monkeypatch.setattr(FakeCrossEncoder, "predict",
                        lambda self, pairs, **kwargs: read.extend(t for _, t in pairs) or [0.0] * len(pairs))
    query(store, fake_embedder, "sprocket flange gasket")
    embedded = store.collection.get(where={"path": str(corpus / "data/warehouse_stock.xlsx")})["documents"]
    assert embedded and all(f"warehouse stock\n{text}" in read for text in embedded)
    assert not any("warehouse" in text for text in embedded)


def test_new_index_cancels_running_embed(index, fake_embedder, corpus):
    from evaluation.database import Cancelled

    paths, pieces = read_folder(corpus)
    stale = index.replace(corpus, paths, pieces, "bge-small")
    index.replace(corpus, paths, pieces, "bge-small")
    with pytest.raises(Cancelled):
        index.embed(fake_embedder, stale, threading.Lock())


@pytest.mark.xfail(strict=True, reason="product bug: ChromaIndex.fuse ranks BM25/dense lists with enumerate(), so "
                   "exact duplicate files get different scores; CLAUDE.md says tied scores must share a rank")
def test_duplicate_files_tie(index, fake_embedder, corpus, tmp_path):
    (corpus / "copy").mkdir()
    shutil.copy2(corpus / "notes/telescope.txt", corpus / "copy/telescope.txt")
    store = ChromaIndex(tmp_path / "db-dup")
    build_index(store, corpus, fake_embedder)
    hits = store.search("Saturn rings refractor", fake_embedder.encode_query("Saturn rings refractor"), k=2)
    assert {Path(h["path"]).parent.name for h in hits} == {"notes", "copy"}
    assert hits[0]["score"] == hits[1]["score"]


def test_open_file_limit_raised_before_chroma(tmp_path):
    """Chroma's index cache is a fifth of the open-file limit; at the OS defaults it is small enough for two
    collections to evict each other (chroma-core/chroma#7946). ChromaIndex raises the limit first."""
    store = ChromaIndex(tmp_path / "db-limit")
    assert store.client._server.hnsw_cache_size >= 400
