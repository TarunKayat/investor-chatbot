import os
import time

import pytest

from conftest import fake_embed, make_pdf
from embed_store import load_or_build_index
from ingest import IngestError, load_documents
from retriever import retrieve


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    make_pdf(
        folder / "report.pdf",
        [
            "Revenue for the year was 4,39,695 crore, up 1.3 percent.",
            "Jaguar Land Rover sold 401,303 vehicles during the year.",
        ],
    )
    (folder / "notes.txt").write_text("The dividend declared was 6 rupees per share.", encoding="utf-8")
    return folder


def test_load_documents_reads_pdf_pages_and_txt(data_dir):
    pages = load_documents(data_dir)
    assert [(p.source, p.page) for p in pages] == [("notes.txt", 1), ("report.pdf", 1), ("report.pdf", 2)]


def test_missing_or_empty_folder(tmp_path):
    with pytest.raises(IngestError, match="not found"):
        load_documents(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(IngestError, match="No PDF or TXT"):
        load_documents(tmp_path / "empty")


def test_corrupt_pdf_is_skipped(data_dir):
    (data_dir / "broken.pdf").write_bytes(b"not a pdf at all")
    sources = {p.source for p in load_documents(data_dir)}
    assert "broken.pdf" not in sources and "report.pdf" in sources


def test_only_unreadable_files_raise(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"garbage")
    with pytest.raises(IngestError, match="readable text"):
        load_documents(tmp_path)


def test_index_is_cached_and_rebuilt_when_files_change(data_dir, tmp_path, counting_embed):
    index_dir = tmp_path / "index"
    index, chunks = load_or_build_index(data_dir, index_dir, embed_fn=counting_embed)
    assert index.ntotal == len(chunks) > 0
    assert counting_embed.calls == 1

    load_or_build_index(data_dir, index_dir, embed_fn=counting_embed)
    assert counting_embed.calls == 1  # loaded from disk

    notes = data_dir / "notes.txt"
    notes.write_text("The dividend declared was 8 rupees per share. Updated.", encoding="utf-8")
    future = time.time() + 10
    os.utime(notes, (future, future))
    _, chunks = load_or_build_index(data_dir, index_dir, embed_fn=counting_embed)
    assert counting_embed.calls == 2
    assert any("8 rupees" in c["text"] for c in chunks)

    load_or_build_index(data_dir, index_dir, rebuild=True, embed_fn=counting_embed)
    assert counting_embed.calls == 3


def test_damaged_cache_is_rebuilt(data_dir, tmp_path, counting_embed):
    index_dir = tmp_path / "index"
    load_or_build_index(data_dir, index_dir, embed_fn=counting_embed)
    (index_dir / "faiss.index").write_bytes(b"damaged")
    index, chunks = load_or_build_index(data_dir, index_dir, embed_fn=counting_embed)
    assert counting_embed.calls == 2 and index.ntotal == len(chunks)


def test_retrieve_finds_relevant_chunk(data_dir, tmp_path):
    index, chunks = load_or_build_index(data_dir, tmp_path / "index", embed_fn=fake_embed)
    hits = retrieve("How many vehicles did Jaguar Land Rover sell?", index, chunks, k=2, embed_fn=fake_embed)
    assert hits[0]["source"] == "report.pdf" and hits[0]["page"] == 2
    assert hits[0]["score"] >= hits[1]["score"]


def test_retrieve_edge_cases(data_dir, tmp_path):
    index, chunks = load_or_build_index(data_dir, tmp_path / "index", embed_fn=fake_embed)
    assert retrieve("   ", index, chunks, embed_fn=fake_embed) == []
    assert retrieve("revenue", index, chunks, k=0, embed_fn=fake_embed) == []
    hits = retrieve("revenue", index, chunks, k=1000, embed_fn=fake_embed)
    assert len(hits) == index.ntotal
