"""Settings, read from environment variables or a .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE_DIR / ".index"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

# The embedding model reads at most 128 tokens per chunk. About 400 English
# characters or 150 Japanese characters fit in that limit.
CHUNK_SIZE = {"en": _int("CHUNK_SIZE_EN", 400), "ja": _int("CHUNK_SIZE_JA", 150)}
CHUNK_OVERLAP = {"en": _int("CHUNK_OVERLAP_EN", 80), "ja": _int("CHUNK_OVERLAP_JA", 30)}
TOP_K = _int("TOP_K", 5)


def gemini_api_key() -> str | None:
    """GEMINI_API_KEY, or API for .env files made for the first version."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("API")
