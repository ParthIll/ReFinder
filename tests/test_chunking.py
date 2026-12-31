"""Chunkers in refinder/embedder.py, run on the fake embedder's whitespace tokenizer (1 word = 1 token)."""

import pytest

from refinder.embedder import CHUNK_OVERLAP, CHUNK_TOKENS
from refinder.models import MODELS, sample_chunks


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def n_tokens(text: str) -> int:
    return len(text.split())


def test_short_pieces_pack_into_one_chunk(fake_embedder):
    chunks = fake_embedder.chunk_pieces(["alpha beta", "gamma", "delta epsilon"])
    assert len(chunks) == 1
    assert chunks[0].text == "alpha beta\ngamma\ndelta epsilon"
    assert (chunks[0].first_piece, chunks[0].last_piece) == (0, 2)


def test_chunks_respect_size_and_keep_piece_ranges(fake_embedder):
    pieces = [words(f"p{i}w", 30) for i in range(20)]  # 600 tokens in 30-token pieces
    chunks = fake_embedder.chunk_pieces(pieces)
    assert len(chunks) > 1
    assert all(n_tokens(c.text) <= CHUNK_TOKENS for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for c in chunks:  # every piece in a chunk's range appears in it
        assert all(pieces[i] in c.text for i in range(c.first_piece, c.last_piece + 1))
    assert chunks[0].first_piece == 0 and chunks[-1].last_piece == len(pieces) - 1
    firsts = [c.first_piece for c in chunks]
    assert firsts == sorted(firsts)
    covered = set().union(*(range(c.first_piece, c.last_piece + 1) for c in chunks))
    assert covered == set(range(len(pieces)))


def test_next_chunk_carries_overlap(fake_embedder):
    pieces = [words(f"p{i}w", 30) for i in range(20)]
    a, b = fake_embedder.chunk_pieces(pieces)[:2]
    # A 30-token last piece fits the 50-token overlap, so it is carried whole into the next chunk.
    assert b.first_piece == a.last_piece
    assert b.text.startswith(pieces[a.last_piece])


def test_long_piece_is_split_into_overlapping_windows(fake_embedder):
    long = words("w", 500)
    chunks = fake_embedder.chunk_pieces(["intro", long, "outro"])
    windows = [c for c in chunks if c.first_piece == c.last_piece == 1]
    step = CHUNK_TOKENS - CHUNK_OVERLAP
    assert [c.start_token for c in windows] == [0, step, 2 * step]
    assert all(n_tokens(c.text) <= CHUNK_TOKENS for c in windows)
    assert windows[0].text.split()[-CHUNK_OVERLAP:] == windows[1].text.split()[:CHUNK_OVERLAP]
    assert chunks[0].text == "intro" and chunks[-1].last_piece == 2


def test_chunking_is_deterministic(fake_embedder):
    pieces = [words(f"p{i}w", 45) for i in range(15)]
    first = [(c.text, c.first_piece, c.last_piece) for c in fake_embedder.chunk_pieces(pieces)]
    again = [(c.text, c.first_piece, c.last_piece) for c in fake_embedder.chunk_pieces(pieces)]
    assert first == again


def test_empty_input_and_bad_overlap(fake_embedder):
    assert fake_embedder.chunk_pieces([]) == []
    assert fake_embedder.chunk("") == []
    with pytest.raises(ValueError):
        fake_embedder.chunk_pieces(["a"], chunk_tokens=10, overlap=10)


def test_capped_keeps_the_sampled_chunks(fake_embedder):
    # One-letter words: few characters per token, so the file is short enough to be chunked whole.
    pieces = [" ".join(chr(97 + (i + j) % 26) for j in range(30)) for i in range(40)]
    full = fake_embedder.chunk_pieces(pieces)
    kept, n = fake_embedder.chunk_pieces_capped(pieces, cap=4, how="head")
    assert n == len(full) > 4
    assert [c.text for c in kept] == [full[i].text for i in sample_chunks(len(full), 4, "head")]


def test_capped_under_cap_keeps_everything(fake_embedder):
    pieces = ["one two", "three four"]
    kept, n = fake_embedder.chunk_pieces_capped(pieces, cap=20)
    assert n == 1 and [c.text for c in kept] == ["one two\nthree four"]


def test_capped_long_file_estimates_and_respects_cap(fake_embedder):
    pieces = [words(f"p{i}w", 60) for i in range(200)]  # ~100k characters: chunked only around kept positions
    for how in ("head", "even"):
        kept, n = fake_embedder.chunk_pieces_capped(pieces, cap=5, how=how)
        assert 0 < len(kept) <= 5
        assert n > 3 * 5  # an estimate of the full chunk count
        assert kept[0].text.startswith("p0w0")  # both samplings keep the first chunk
        assert all(n_tokens(c.text) <= CHUNK_TOKENS for c in kept)


def test_sample_chunks():
    assert sample_chunks(5, 10) == [0, 1, 2, 3, 4]
    assert sample_chunks(5, 0) == [0, 1, 2, 3, 4]
    assert sample_chunks(100, 10, "head")[:5] == [0, 1, 2, 3, 4]
    assert len(sample_chunks(100, 10, "head")) == 10
    even = sample_chunks(100, 10, "even")
    assert even[0] == 0 and even[-1] == 99 and len(even) == 10


@pytest.mark.parametrize("key", sorted(MODELS))
def test_model_specs_are_consistent(key):
    spec = MODELS[key]
    assert spec.key == key
    assert spec.max_chunks > 0 and spec.sampling in ("head", "even")
