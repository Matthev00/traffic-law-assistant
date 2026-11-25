"""Deterministic scoring of assistant answers."""

import re
import unicodedata

from traffic_law_assistant.benchmark.dataset import Expected
from traffic_law_assistant.schemas import AnswerStatus, TrafficAnswer

REFUSAL_MARKERS = (
    "nie wiem",
    "nie mam informacji",
    "nie mam wiedzy",
    "nie potrafie",
    "nie moge odpowiedziec",
    "poza zakresem",
)
POINTS_PATTERN = re.compile(r"(\d+)\s*(?:pkt|punkt)")
FINE_PATTERN = re.compile(r"(\d[\d\s]*)\s*(?:zl|pln)")


def normalize(text: str) -> str:
    """Lowercase, strip diacritics and unify dashes and whitespace."""
    folded = text.casefold().replace("ł", "l")
    decomposed = unicodedata.normalize("NFKD", folded)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    unified = re.sub(r"[\u2010-\u2015]", "-", stripped)
    return re.sub(r"\s+", " ", unified).strip()


def is_refusal(output: TrafficAnswer) -> bool:
    """Tell whether an answer declines, by status or wording."""
    if output.status is AnswerStatus.REFUSED:
        return True
    text = normalize(output.answer)
    return any(marker in text for marker in REFUSAL_MARKERS)


def _points_match(output: TrafficAnswer, expected: int) -> bool:
    if output.points is not None:
        return output.points == expected
    return expected in {int(value) for value in POINTS_PATTERN.findall(normalize(output.answer))}


def _fine_match(output: TrafficAnswer, expected: int) -> bool:
    if output.fine_pln is not None:
        return output.fine_pln == expected
    amounts = FINE_PATTERN.findall(normalize(output.answer))
    return expected in {int(re.sub(r"\s", "", value)) for value in amounts}


def _text_match(answer: str, groups: list[list[str]]) -> bool:
    text = normalize(answer)
    return all(any(normalize(option) in text for option in group) for group in groups)


def _forbidden(answer: str, phrases: list[str]) -> bool:
    text = normalize(answer)
    return any(normalize(phrase) in text for phrase in phrases)


def score_answer(output: TrafficAnswer, expected: Expected) -> bool:
    """Tell whether an answer meets the expectations of a question."""
    if _forbidden(output.answer, expected.must_not_include):
        return False
    refused = is_refusal(output)
    if expected.refusal or refused:
        return expected.refusal and refused
    checks = [_text_match(output.answer, expected.must_include)]
    if expected.points is not None:
        checks.append(_points_match(output, expected.points))
    if expected.fine_pln is not None:
        checks.append(_fine_match(output, expected.fine_pln))
    return all(checks)


def cites_source(citations: list[str], source_ids: list[str]) -> bool | None:
    """Tell whether an answer cites one of the expected provisions, or a part or whole of one.

    >>> cites_source(["prd#art39.ust3"], ["prd#art39.ust3b"]), cites_source(["prd#art39"], ["prd#art39.ust3"])
    (False, True)
    >>> cites_source(["kw#art92a"], ["prd#art20.ust1"]), cites_source([], [])
    (False, None)
    """
    if not source_ids:
        return None
    cited = {citation.strip().lower() for citation in citations}
    expected = {source.lower() for source in source_ids}
    return any(
        address == source or source.startswith(f"{address}.") or address.startswith(f"{source}.")
        for address in cited
        for source in expected
    )
