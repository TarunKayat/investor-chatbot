import re
import zlib

import numpy as np
import pytest


def fake_embed(texts):
    """Deterministic bag-of-words vectors: texts sharing words are similar."""
    vectors = np.zeros((len(texts), 256), dtype="float32")
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % 256] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


class CountingEmbed:
    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        return fake_embed(texts)


@pytest.fixture
def counting_embed():
    return CountingEmbed()


def make_pdf(path, pages):
    import pymupdf as fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text)
    doc.save(path)
    doc.close()
