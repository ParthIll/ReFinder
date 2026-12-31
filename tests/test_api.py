"""The FastAPI app (evaluation/server.py) through TestClient, with the fake embedder and an index in tmp."""

from pathlib import Path

import pytest

from conftest import wait_idle

RESULT_FIELDS = {"path", "score", "snippet", "passage", "chunk_id", "modified", "added", "size", "type"}


def search(client, **params) -> dict:
    r = client.get("/search", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def names(body: dict) -> list[str]:
    return [Path(h["path"]).name for h in body["results"]]


# ---------------------------------------------------------------- before indexing

def test_health_and_empty_status(client):
    assert client.get("/").status_code == 200
    st = client.get("/status").json()
    assert st["state"] == "idle" and st["indexed_files"] == 0 and st["folders"] == [] and st["model"] is None


def test_search_needs_an_index(client):
    assert client.get("/search", params={"q": "anything"}).status_code == 409


@pytest.mark.parametrize("body, code", [
    ({"folder": "/definitely/not/a/folder"}, 404),
    ({"folder": ".", "model": "no-such-model"}, 422),
])
def test_index_rejects_bad_requests(client, body, code):
    assert client.post("/index", json=body).status_code == code


def test_index_folder_without_supported_files(client, tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty/picture.xyz").write_bytes(b"\x00")
    assert client.post("/index", json={"folder": str(tmp_path / "empty")}).status_code == 400


def test_models(client):
    body = client.get("/models").json()
    assert {"bge-small", "leaf-ir"} <= {m["key"] for m in body["models"]}
    assert body["active"] == body["default"] == "bge-small"


# ---------------------------------------------------------------- indexing and status

def test_new_folders_and_updates_use_the_reader_count(client, server, corpus, monkeypatch):
    from evaluation import custom

    used, load = [], custom.load_corpus
    monkeypatch.setattr(custom, "load_corpus",
                        lambda *args, workers, **kwargs: used.append(workers) or load(*args, **kwargs))
    monkeypatch.setattr(server, "_reader_count", lambda files: 1000 + len(files))
    assert client.post("/index", json={"folder": str(corpus), "mode": "replace"}).status_code == 200
    wait_idle(client)
    server._extract({0: [corpus / "notes/telescope.txt"]})
    assert used == [1014, 1001]


def test_index_replace_then_status(client, corpus):
    r = client.post("/index", json={"folder": str(corpus), "mode": "replace"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "searchable" and body["files_queued"] == body["total_files"] == 14
    assert body["failed"] == 0
    st = wait_idle(client)
    assert st["state"] == "idle" and st["error"] is None
    assert st["indexed_files"] == 14 and st["chunks"] == st["embedded_chunks"] == st["total_chunks"] > 0
    assert st["folder"] == str(corpus) and st["folders"] == [str(corpus)]
    assert st["file_types"]["pdf"] == 2 and st["model"] == "bge-small"


def test_switch_model_redoes_vectors(indexed_client):
    chunks = indexed_client.get("/status").json()["chunks"]
    r = indexed_client.post("/model", json={"model": "minilm"})
    assert r.status_code == 200 and r.json()["model"] == "minilm"
    st = wait_idle(indexed_client)
    assert st["model"] == "minilm" and st["chunks"] == chunks


# ---------------------------------------------------------------- search

def test_search_response_shape(indexed_client):
    body = search(indexed_client, q="crocodiles at the river crossing")
    assert {"results", "suggestion", "understood"} <= set(body)
    assert body["results"] and all(RESULT_FIELDS <= set(h) for h in body["results"])
    top = body["results"][0]
    assert Path(top["path"]).name == "migration_talk.pptx" and top["type"] == "pptx"
    assert 0 < top["score"] <= 1 and top["snippet"] and top["passage"]
    assert len(body["results"]) <= 5  # k defaults to 5


def test_search_k_limits(indexed_client):
    assert len(search(indexed_client, q="notes", k=2)["results"]) <= 2
    for k in (0, 101):
        assert indexed_client.get("/search", params={"q": "notes", "k": k}).status_code == 422


def test_keyword_mode_with_suggestion(indexed_client):
    body = search(indexed_client, q="telescpoe", mode="keyword")
    assert body["results"] == [] and body["suggestion"] == "telescope"
    body = search(indexed_client, q="telescope", mode="keyword")
    assert names(body) == ["telescope.txt"] and body["suggestion"] is None


def test_filters_and_browse(indexed_client):
    assert indexed_client.get("/search", params={"q": ""}).status_code == 422
    body = search(indexed_client, q="", types="md,pdf", k=20)
    assert len(body["results"]) == 6 and {h["type"] for h in body["results"]} == {"md", "pdf"}
    modified = [h["modified"] for h in body["results"]]
    assert modified == sorted(modified, reverse=True)
    assert {h["type"] for h in search(indexed_client, q="lease rent", types="pdf")["results"]} == {"pdf"}


def test_query_hints_are_understood(indexed_client):
    body = search(indexed_client, q="saturn rings txt")
    assert body["understood"] == ["Text"] and names(body)[0] == "telescope.txt"
    only_hints = search(indexed_client, q="pdfs", k=20)  # nothing but a type hint: list the PDFs
    assert only_hints["understood"] == ["PDF"] and {h["type"] for h in only_hints["results"]} == {"pdf"}


def test_similar(indexed_client, corpus):
    path = str(corpus / "finance/lease_2024.pdf")
    r = indexed_client.get("/similar", params={"path": path})
    assert r.status_code == 200 and path not in [h["path"] for h in r.json()["results"]]


# ---------------------------------------------------------------- file access stays inside the index

def test_file_and_preview_for_indexed_file(indexed_client, corpus):
    path = str(corpus / "notes/telescope.txt")
    r = indexed_client.get("/file", params={"path": path})
    assert r.status_code == 200 and "Saturn" in r.json()["text"]
    assert indexed_client.get("/preview", params={"path": path}).json()["kind"] == "text"
    csv = indexed_client.get("/preview", params={"path": str(corpus / "finance/budget_2026.csv")}).json()
    assert csv["kind"] == "table"
    assert indexed_client.get("/raw", params={"path": path}).content == Path(path).read_bytes()


@pytest.mark.parametrize("endpoint", ["/file", "/preview", "/raw", "/similar", "/open-with"])
def test_paths_outside_the_index_are_refused(indexed_client, corpus, tmp_path, endpoint):
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    sneaky = corpus / "notes" / ".." / ".." / "secret.txt"  # resolves outside the indexed folder
    for path in (secret, sneaky, Path(__file__)):
        r = indexed_client.get(endpoint, params={"path": str(path)})
        assert r.status_code == 404, (endpoint, path, r.status_code)


def test_open_refuses_unindexed_path(indexed_client, tmp_path):
    assert indexed_client.post("/open", json={"path": str(tmp_path / "x.txt")}).status_code == 404


def test_asset_only_serves_images_inside_roots(indexed_client, corpus, tmp_path):
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    (corpus / "notes/chart.png").write_bytes(png)
    (tmp_path / "outside.png").write_bytes(png)
    assert indexed_client.get("/asset", params={"path": str(corpus / "notes/chart.png")}).status_code == 200
    for path in (tmp_path / "outside.png", corpus / "notes" / ".." / ".." / "outside.png",
                 corpus / "notes/telescope.txt"):
        assert indexed_client.get("/asset", params={"path": str(path)}).status_code == 404


def test_moved_file_is_gone(indexed_client, corpus):
    path = corpus / "notes/telescope.txt"
    path.unlink()
    assert indexed_client.get("/raw", params={"path": str(path)}).status_code == 410


# ---------------------------------------------------------------- folders

def test_add_and_remove_folders(indexed_client, corpus, tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "volcano.txt").write_text("Lava flows from the volcano near the caldera.", encoding="utf-8")
    r = indexed_client.post("/index", json={"folder": str(extra), "mode": "add"})
    assert r.status_code == 200 and r.json()["files_queued"] == 1 and r.json()["total_files"] == 15
    assert wait_idle(indexed_client)["folders"] == [str(corpus), str(extra)]
    assert names(search(indexed_client, q="volcano caldera"))[0] == "volcano.txt"

    r = indexed_client.post("/folders/remove", json={"folder": str(corpus)})
    assert r.status_code == 200 and r.json() == {"folders": [str(extra)], "indexed_files": 1}
    assert search(indexed_client, q="crocodiles", mode="keyword")["results"] == []
    assert "migration_talk.pptx" not in names(search(indexed_client, q="crocodiles river", k=20))
    assert indexed_client.get("/file", params={"path": str(corpus / "notes/telescope.txt")}).status_code == 404

    assert indexed_client.post("/folders/remove", json={"folder": str(corpus)}).status_code == 404
    r = indexed_client.post("/folders/remove", json={"folder": str(extra)})
    assert r.json() == {"folders": [], "indexed_files": 0}
    assert indexed_client.get("/search", params={"q": "volcano"}).status_code == 409


# ---------------------------------------------------------------- keeping the index current

def test_reconcile_new_changed_and_deleted_files(indexed_client, server, corpus):
    gone, changed, new = corpus / "notes/telescope.txt", corpus / "notes/plants.md", corpus / "notes/comet.md"
    gone.unlink()
    changed.write_text("# Houseplants\n\nThe cactus on the windowsill finally bloomed.\n", encoding="utf-8")
    new.write_text("# Comet\n\nA green comet crossed Orion before dawn.\n", encoding="utf-8")
    assert server.reconcile({str(gone), str(changed), str(new)}, set())
    st = wait_idle(indexed_client)
    assert st["indexed_files"] == 14 and st["state"] == "idle"
    assert names(search(indexed_client, q="green comet Orion"))[0] == "comet.md"
    assert names(search(indexed_client, q="cactus windowsill bloomed"))[0] == "plants.md"
    assert search(indexed_client, q="Saturn", mode="keyword")["results"] == []
    assert names(search(indexed_client, q="fiddle leaf fig monstera", mode="keyword")) == []


def test_restart_restores_the_index(indexed_client, server, tmp_path):
    from evaluation.database import ChromaIndex

    restored = ChromaIndex(tmp_path / "server-db")
    assert restored.load() and restored.embedding_complete()
    assert restored.live_count() == 14 and restored.count() == server.store.count()
