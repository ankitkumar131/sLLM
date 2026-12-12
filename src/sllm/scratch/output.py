"""Console-safe printing for generated character-level samples."""

from __future__ import annotations

import sys


def safe_text(text: str) -> str:
    """Return text that the current stdout encoding can represent.

    Character-level models can emit glyphs that a legacy Windows console code
    page (cp1252/cp437) cannot encode. Replacing them keeps training logs and
    one-shot samples from crashing mid-run.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return text.encode(encoding, errors="replace").decode(
            encoding, errors="replace"
        )
    return text
