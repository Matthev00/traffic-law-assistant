"""Tariff rows written as text chunks, for the control run that gives the numbers to RAG instead of to tools."""

from traffic_law_assistant.tariff.offenses import Offense, load_catalog

CHUNKING = "structural_tariff"
LEGAL_PATH = "Rozporządzenie w sprawie ewidencji kierujących > Załącznik nr 1 i taryfikator mandatów"


def fine_text(offense: Offense) -> str:
    """Describe the mandate fine of a code in words."""
    if offense.fine_pln is not None:
        repeat = f", przy recydywie {offense.repeat_fine_pln} zł" if offense.repeat_fine_pln != offense.fine_pln else ""
        return f"Mandat: {offense.fine_pln} zł{repeat}."
    if offense.fine_min_pln is not None:
        return f"Mandat: od {offense.fine_min_pln} do {offense.fine_max_pln} zł."
    return "Taryfikator nie podaje stałej kwoty mandatu."


def points_text(offense: Offense) -> str:
    """Describe the penalty points of a code in words."""
    if offense.points is not None:
        return f"Punkty karne: {offense.points}."
    return f"Punkty karne: tyle, ile za naruszenie {', '.join(offense.points_from)}, z którym zostało popełnione."


def tariff_chunks() -> list[dict]:
    """Return one chunk per catalog code, in the format of `data/chunks/*.jsonl`.

    >>> chunk = next(row for row in tariff_chunks() if row["source_ids"][0] == "ewid#zal1.F08")
    >>> chunk["text"].split(". ")[-2:]
    ['Punkty karne: 15', 'Mandat: 1000 zł, przy recydywie 2000 zł.']
    """
    chunks = []
    for index, offense in enumerate(load_catalog().values()):
        text = f"Kod {offense.code}: {offense.description.rstrip('.')}. {points_text(offense)} {fine_text(offense)}"
        source_ids = [offense.source_id, *([offense.fine_source_id] if offense.fine_source_id else [])]
        chunks.append({
            "act_id": "ewid",
            "chunk_index": index,
            "text": text,
            "embedding_text": f"{LEGAL_PATH} > kod {offense.code}\n{text}",
            "source_ids": source_ids,
            "legal_path": f"{LEGAL_PATH} > kod {offense.code}",
            "chunking": CHUNKING,
        })
    return chunks
