from __future__ import annotations

import unicodedata

# One `|` or line break in a markdown table cell shifts its columns or forges a row.
_UNSAFE = {ord(c): " " for c in "|`"} | {c: " " for c in (*range(32), 127)}


def md_cell(value: str) -> str:
    """Free text made safe for a markdown table cell an LLM reads as a result."""
    return " ".join(value.translate(_UNSAFE).split())


def fold(name: str) -> str:
    """`name` with accents dropped and case folded: "Zürich" and "zurich" agree."""
    text = unicodedata.normalize("NFKD", name)
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def words(text: str) -> list[str]:
    """`text` folded and split into words, anything not a letter or digit a separator."""
    return "".join(c if c.isalnum() else " " for c in fold(text)).split()


def plural(n: int, word: str, many: str | None = None) -> str:
    """`n` and `word`, pluralised: "1 store", "3 stores", "2 people"."""
    return f"{n:,} {word if n == 1 else many or word + 's'}"
