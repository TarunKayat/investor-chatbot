"""Bilingual (English / Japanese) investor relations chatbot.

Usage:
    python chatbot.py              # chat with the reports in data/
    python chatbot.py --rebuild    # re-read the reports and rebuild the index
"""
import argparse
import logging
import sys
from pathlib import Path

import config
from embed_store import load_or_build_index
from gemini_client import LLMError, generate, get_client
from ingest import IngestError
from language import detect_language
from retriever import retrieve

NO_ANSWER = {
    "en": "I couldn't find anything about that in the documents.",
    "ja": "資料の中に該当する情報が見つかりませんでした。",
}


def build_prompt(question: str, hits: list[dict], language: str) -> str:
    context = "\n\n".join(
        f"[{n}] ({hit['source']}, page {hit['page']})\n{hit['text']}" for n, hit in enumerate(hits, 1)
    )
    answer_language = "Japanese" if language == "ja" else "English"
    return f"""You are an investor relations assistant. Answer the question using only the numbered context excerpts below.

Rules:
- If the excerpts do not contain the answer, say that the documents do not include this information. Do not guess.
- Quote figures exactly as written, with their units, currency and period.
- After each fact, cite the excerpt it came from, like [1] or [2].
- Answer in {answer_language}, even if the excerpts are in another language.

Context:
{context}

Question: {question}
Answer:"""


def search_queries(question: str, language: str, generate_fn=generate) -> list[str]:
    """Queries to search with. Japanese questions are also searched in English,
    because the reports are mostly in English and cross-language search alone
    misses many financial terms. If translation fails, the original is used."""
    queries = [question]
    if language == "ja":
        try:
            english = generate_fn(
                "Translate this investor relations question into English. "
                f"Reply with the translation only.\n\n{question}"
            ).strip()
        except LLMError:
            english = ""
        if english and english != question:
            queries.append(english)
    return queries


def search(queries, index, chunks, top_k, embed_fn=None) -> list[dict]:
    """Search with every query and keep the best-scoring unique chunks."""
    best: dict[tuple, dict] = {}
    for query in queries:
        for hit in retrieve(query, index, chunks, k=top_k, embed_fn=embed_fn):
            key = (hit["source"], hit["page"], hit["text"])
            if key not in best or hit["score"] > best[key]["score"]:
                best[key] = hit
    return sorted(best.values(), key=lambda h: h["score"], reverse=True)[:top_k]


def answer_question(question, index, chunks, top_k=config.TOP_K, generate_fn=generate, embed_fn=None):
    """Return (answer, sources). Never raises for Gemini errors: they become the answer text."""
    language = detect_language(question)
    queries = search_queries(question, language, generate_fn)
    hits = search(queries, index, chunks, top_k, embed_fn=embed_fn)
    if not hits:
        return NO_ANSWER[language], []
    try:
        answer = generate_fn(build_prompt(question, hits, language))
    except LLMError as error:
        return f"Sorry, I could not get an answer: {error}", []
    return answer, hits


def format_sources(hits: list[dict]) -> str:
    seen = []
    for hit in hits:
        label = f"{hit['source']} p.{hit['page']}"
        if label not in seen:
            seen.append(label)
    return ", ".join(seen)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions about investor relations reports.")
    parser.add_argument("--data", type=Path, default=config.DATA_DIR, help="folder with PDF/TXT reports")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the search index")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="excerpts sent to Gemini")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("embed_store", "ingest"):
        logging.getLogger(name).setLevel(logging.INFO)

    try:
        get_client()  # fail fast if the API key is missing
        index, chunks = load_or_build_index(args.data, config.INDEX_DIR, rebuild=args.rebuild)
    except (LLMError, IngestError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("\nInvestor Relations Chatbot (English / 日本語)")
    print("Ask a question about the reports. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        answer, sources = answer_question(question, index, chunks, top_k=args.top_k)
        print(f"\nBot: {answer}")
        if sources:
            print(f"Sources: {format_sources(sources)}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
