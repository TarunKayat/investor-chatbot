import pytest

from embed_store import chunk_text
from language import detect_language


@pytest.mark.parametrize(
    "text, expected",
    [
        ("What was the revenue in FY25?", "en"),
        ("今年度の売上高はいくらですか？", "ja"),
        ("トヨタ", "ja"),
        ("Tata Motors and its partner トヨタ reported strong growth this year in all segments", "en"),
        ("", "en"),
        ("12345 !!!", "en"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_chunks_respect_size_and_cover_all_words():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(500))


def test_chunks_do_not_cut_words():
    text = " ".join(f"word{i}" for i in range(500))
    for chunk in chunk_text(text, size=100, overlap=20):
        assert all(token.startswith("word") and token[4:].isdigit() for token in chunk.split())


def test_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_text(text, size=60, overlap=20)
    for first, second in zip(chunks, chunks[1:]):
        assert first.split()[-1] in second.split()


def test_chunks_prefer_sentence_boundaries():
    text = "First sentence is here. " * 20
    for chunk in chunk_text(text, size=100, overlap=10)[:-1]:
        assert chunk.endswith(".")


def test_japanese_chunks_break_at_full_stop():
    text = "売上高は前年比で増加しました。" * 30
    chunks = chunk_text(text, size=50, overlap=10)
    assert all(len(c) <= 50 for c in chunks)
    assert all(c.endswith("。") for c in chunks[:-1])


def test_empty_and_invalid():
    assert chunk_text("   ", 100, 10) == []
    with pytest.raises(ValueError):
        chunk_text("abc", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("abc", 10, 10)


def test_text_without_spaces_still_splits():
    chunks = chunk_text("x" * 1000, size=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) >= 10
