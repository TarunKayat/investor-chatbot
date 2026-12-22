"""Load PDF and TXT documents, page by page."""
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from language import detect_language

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".txt"}


class IngestError(Exception):
    """Documents could not be loaded."""


@dataclass
class Page:
    source: str
    page: int
    text: str
    language: str


def read_pdf(path: Path) -> list[tuple[int, str]]:
    with fitz.open(path) as doc:
        if doc.needs_pass:
            raise IngestError(f"{path.name} is password-protected")
        return [(number, page.get_text()) for number, page in enumerate(doc, start=1)]


def read_txt(path: Path) -> list[tuple[int, str]]:
    return [(1, path.read_text(encoding="utf-8", errors="replace"))]


def document_files(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise IngestError(f"Data folder not found: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)


def load_documents(folder: Path) -> list[Page]:
    """Read every PDF and TXT file in `folder`. Unreadable files are skipped with a warning."""
    files = document_files(folder)
    if not files:
        raise IngestError(f"No PDF or TXT files in {folder}. Add your reports there.")

    pages: list[Page] = []
    for path in files:
        try:
            raw = read_pdf(path) if path.suffix.lower() == ".pdf" else read_txt(path)
        except IngestError as error:
            log.warning("Skipping %s", error)
            continue
        except Exception as error:  # corrupt or unreadable file
            log.warning("Skipping %s: could not read it (%s)", path.name, error)
            continue

        found = 0
        for number, text in raw:
            text = text.strip()
            if text:
                pages.append(Page(path.name, number, text, detect_language(text)))
                found += 1
        if not found:
            log.warning("Skipping %s: no text found (it may be a scanned image)", path.name)

    if not pages:
        raise IngestError(f"None of the files in {folder} contain readable text.")
    return pages
