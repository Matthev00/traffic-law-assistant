"""Split legal units into chunks that keep the source ids of the text they contain."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from traffic_law_assistant.corpus.units import LegalUnit

UNIT_SEPARATOR = "\n"
BREAKS = ("\n", "; ", ". ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    """A piece of text stored in the index together with the places it covers."""

    act_id: str
    chunk_index: int
    text: str
    embedding_text: str
    source_ids: tuple[str, ...]
    legal_path: str
    chunking: str


def join_units(units: Sequence[LegalUnit]) -> tuple[str, list[tuple[int, int, tuple[str, ...]]]]:
    """Join unit texts and remember the character span and ids of each unit."""
    spans: list[tuple[int, int, tuple[str, ...]]] = []
    position = 0
    for unit in units:
        spans.append((position, position + len(unit.text), unit.source_ids))
        position += len(unit.text) + len(UNIT_SEPARATOR)
    return UNIT_SEPARATOR.join(unit.text for unit in units), spans


def find_end(text: str, start: int, size: int) -> int:
    """Return where a piece starting at `start` ends, preferring the strongest break."""
    limit = start + size
    if limit >= len(text):
        return len(text)
    for separator in BREAKS:
        cut = text.rfind(separator, start + size // 2, limit)
        if cut != -1:
            return cut + len(separator)
    return limit


def next_start(text: str, start: int, end: int, overlap: int) -> int:
    """Step back by the overlap, start at a word boundary and always move forward."""
    if end >= len(text):
        return end
    candidate = max(end - overlap, start + 1)
    space = text.find(" ", candidate, end)
    return space + 1 if space != -1 else candidate


def split_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) offsets of pieces of at most `size` characters."""
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be non-negative and smaller than half of size")
    pieces: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = find_end(text, start, size)
        pieces.append((start, end))
        start = next_start(text, start, end, overlap)
    return pieces


def ids_in(spans: list[tuple[int, int, tuple[str, ...]]], start: int, end: int) -> tuple[str, ...]:
    """Return the ids of all units overlapping the range, without duplicates."""
    ids = (source_id for first, last, unit_ids in spans if first < end and last > start for source_id in unit_ids)
    return tuple(dict.fromkeys(ids))


def recursive_chunks(units: Sequence[LegalUnit], size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Baseline: cut the whole text of one act every `size` characters, ignoring structure."""
    if not units:
        return []
    text, spans = join_units(units)
    chunks: list[Chunk] = []
    for start, end in split_spans(text, size, overlap):
        piece = text[start:end].strip()
        first_path = next(unit.legal_path for unit, span in zip(units, spans, strict=True) if span[1] > start)
        chunks.append(
            Chunk(
                act_id=units[0].act_id,
                chunk_index=len(chunks),
                text=piece,
                embedding_text=piece,
                source_ids=ids_in(spans, start, end),
                legal_path=first_path,
                chunking=f"recursive-{size}-{overlap}",
            )
        )
    return chunks


def structural_chunks(units: Sequence[LegalUnit], max_size: int = 1000, overlap: int = 120) -> list[Chunk]:
    """One chunk per paragraph (or short article); long blocks are split inside, never across blocks."""
    chunks: list[Chunk] = []
    for _, group in groupby(units, key=lambda unit: unit.block_id):
        block = list(group)
        text, spans = join_units(block)
        pieces = [(0, len(text))] if len(text) <= max_size else split_spans(text, max_size, overlap)
        for start, end in pieces:
            piece = text[start:end].strip()
            chunks.append(
                Chunk(
                    act_id=block[0].act_id,
                    chunk_index=len(chunks),
                    text=piece,
                    embedding_text=f"{block[0].legal_path}\n{piece}",
                    source_ids=ids_in(spans, start, end),
                    legal_path=block[0].legal_path,
                    chunking=f"structural-{max_size}-{overlap}",
                )
            )
    return chunks
