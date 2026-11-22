"""Extract the body text of an act from PDF, without page headers and footnotes."""

import math
from pathlib import Path

from pypdf import PdfReader

BODY_FONT_SIZE = 11.0


def effective_size(font_size: float, cm: list[float], tm: list[float]) -> float:
    """Return the printed font size: the nominal size scaled by the text and page matrices.

    >>> effective_size(1.0, [1, 0, 0, 1, 0, 0], [10, 0, 0, 10, 0, 0])
    10.0
    """
    return font_size * math.hypot(tm[0], tm[1]) * math.hypot(cm[0], cm[1])


def pdf_body_text(path: Path, min_font_size: float = BODY_FONT_SIZE) -> str:
    """Return text printed at body size or larger; footnotes and page numbers use smaller fonts."""
    pages: list[str] = []
    for page in PdfReader(path).pages:
        parts: list[str] = []

        def keep(
            text: str, cm: list[float], tm: list[float], font: object, size: float, parts: list[str] = parts
        ) -> None:
            if effective_size(size, cm, tm) >= min_font_size:
                parts.append(text)

        page.extract_text(visitor_text=keep)
        pages.append("".join(parts))
    return "\n".join(pages)
