"""Extract the body text of an act from PDF, without page headers and footnotes."""

from pathlib import Path

from pypdf import PdfReader

BODY_FONT_SIZE = 11.0


def pdf_body_text(path: Path, min_font_size: float = BODY_FONT_SIZE) -> str:
    """Return text written in body-size font; headers and footnotes use smaller fonts."""
    pages: list[str] = []
    for page in PdfReader(path).pages:
        parts: list[str] = []

        def keep(
            text: str, cm: list[float], tm: list[float], font: object, size: float, parts: list[str] = parts
        ) -> None:
            if size >= min_font_size:
                parts.append(text)

        page.extract_text(visitor_text=keep)
        pages.append("".join(parts))
    return "\n".join(pages)
