"""English / Japanese language detection."""

_CJK_RANGES = (
    ("\u3040", "\u309f"),  # Hiragana
    ("\u30a0", "\u30ff"),  # Katakana
    ("\u3400", "\u4dbf"),  # CJK Extension A
    ("\u4e00", "\u9fff"),  # CJK Unified Ideographs (Kanji)
    ("\uff66", "\uff9f"),  # Half-width Katakana
)


def is_japanese_char(char: str) -> bool:
    return any(low <= char <= high for low, high in _CJK_RANGES)


def detect_language(text: str, threshold: float = 0.2) -> str:
    """Return "ja" if at least `threshold` of the letters are Japanese, else "en".

    Using a share instead of "any Japanese character" means an English report
    that mentions one Japanese name is still treated as English.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    japanese = sum(1 for c in letters if is_japanese_char(c))
    return "ja" if japanese / len(letters) >= threshold else "en"
