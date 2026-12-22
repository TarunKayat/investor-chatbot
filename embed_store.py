"""Chunking, embeddings and a FAISS index that is cached on disk."""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

import config
from ingest import Page, document_files, load_documents

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str]], np.ndarray]

INDEX_FILE = "faiss.index"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"

# Where a chunk may end, best first.
_BREAKS = ("\n\n", "\n", "。", ". ", "! ", "? ", "！", "？", "、", "; ", ", ", " ")


# --------------------------------------------------------------- chunking --
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `size` characters that overlap by about `overlap`.

    Chunks end at a paragraph, sentence or word boundary when one exists in
    the second half of the window, so words and sentences are rarely cut.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size must be positive and overlap must be between 0 and size")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for mark in _BREAKS:
                cut = window.rfind(mark)
                if cut >= size // 2:
                    end = start + cut + len(mark)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = _next_start(text, max(end - overlap, start + 1), end)
    return chunks


def _next_start(text: str, start: int, end: int) -> int:
    """Move the start of the overlap forward to a word or sentence boundary, if one exists."""
    region = text[start:end]
    for marks in ((" ", "\n"), ("。", "、", "！", "？")):
        positions = [region.find(m) for m in marks if region.find(m) != -1]
        if positions:
            return start + min(positions) + 1
    return start


def make_chunks(pages: list[Page]) -> list[dict]:
    chunks = []
    for page in pages:
        size = config.CHUNK_SIZE.get(page.language, config.CHUNK_SIZE["en"])
        overlap = config.CHUNK_OVERLAP.get(page.language, config.CHUNK_OVERLAP["en"])
        for text in chunk_text(page.text, size, overlap):
            chunks.append(
                {"text": text, "source": page.source, "page": page.page, "language": page.language}
            )
    return chunks


# ------------------------------------------------------------- embeddings --
@lru_cache(maxsize=1)
def get_embedder():
    """Load the embedding model once (it is shared by indexing and search)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length embeddings, so inner product equals cosine similarity."""
    vectors = get_embedder().encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 200,
    )
    return np.asarray(vectors, dtype="float32")


def build_index(chunks: list[dict], embed_fn: EmbedFn | None = None) -> faiss.Index:
    if not chunks:
        raise ValueError("No text chunks to index.")
    vectors = (embed_fn or embed)([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


# ------------------------------------------------------------------ cache --
def manifest_for(data_dir: Path) -> dict:
    """Everything that, if changed, means the saved index is out of date."""
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "files": [
            {"name": p.name, "size": p.stat().st_size, "modified": int(p.stat().st_mtime)}
            for p in document_files(data_dir)
        ],
    }


def _load_cached(index_dir: Path, manifest: dict):
    try:
        saved = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        if saved != manifest:
            return None
        index = faiss.read_index(str(index_dir / INDEX_FILE))
        chunks = json.loads((index_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            return None
        return index, chunks
    except (OSError, ValueError, RuntimeError):  # missing or damaged cache
        return None


def _save(index_dir: Path, index: faiss.Index, chunks: list[dict], manifest: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    # Write the manifest last: a half-written cache is then never treated as valid.
    (index_dir / MANIFEST_FILE).unlink(missing_ok=True)
    faiss.write_index(index, str(index_dir / INDEX_FILE))
    (index_dir / CHUNKS_FILE).write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_or_build_index(
    data_dir: Path = config.DATA_DIR,
    index_dir: Path = config.INDEX_DIR,
    rebuild: bool = False,
    embed_fn: EmbedFn | None = None,
) -> tuple[faiss.Index, list[dict]]:
    """Load the saved index if the documents have not changed; otherwise build and save it."""
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    manifest = manifest_for(data_dir)

    if not rebuild:
        cached = _load_cached(index_dir, manifest)
        if cached:
            log.info("Loaded saved index (%d chunks).", len(cached[1]))
            return cached

    log.info("Reading documents in %s ...", data_dir)
    pages = load_documents(data_dir)
    chunks = make_chunks(pages)
    log.info("Embedding %d chunks from %d pages (first run only) ...", len(chunks), len(pages))
    index = build_index(chunks, embed_fn)
    try:
        _save(index_dir, index, chunks, manifest)
    except OSError as error:
        log.warning("Could not save the index, it will be rebuilt next time: %s", error)
    return index, chunks
