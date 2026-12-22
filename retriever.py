"""Find the chunks most similar to a question."""
from __future__ import annotations

import faiss

import config
from embed_store import EmbedFn, embed


def retrieve(
    query: str,
    index: faiss.Index,
    chunks: list[dict],
    k: int = config.TOP_K,
    embed_fn: EmbedFn | None = None,
) -> list[dict]:
    """Return up to `k` chunks, best first, each with a similarity "score"."""
    if not query.strip() or index.ntotal == 0 or k < 1:
        return []
    k = min(k, index.ntotal)
    scores, ids = index.search((embed_fn or embed)([query]), k)
    return [
        {**chunks[i], "score": float(score)}
        for score, i in zip(scores[0], ids[0])
        if 0 <= i < len(chunks)
    ]
