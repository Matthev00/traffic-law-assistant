"""Tests of deterministic scoring."""

import pytest

from tests.conftest import make_answer
from traffic_law_assistant.benchmark.dataset import Expected
from traffic_law_assistant.benchmark.scoring import normalize, score_answer
from traffic_law_assistant.schemas import AnswerStatus


def test_normalize_strips_polish_diacritics_and_dashes() -> None:
    assert normalize("Żółć  ŁĄKA\u2013B") == "zolc laka-b"


def test_structured_numbers_decide_over_text() -> None:
    answer = make_answer("9 punktów i 800 zł", points=10, fine_pln=800)
    assert not score_answer(answer, Expected(points=9, fine_pln=800))


def test_numbers_are_extracted_from_text_when_fields_are_empty() -> None:
    answer = make_answer("Dostaniesz 9 punktów karnych i mandat 1 500 zł.")
    assert score_answer(answer, Expected(points=9, fine_pln=1500))


def test_must_include_requires_every_group() -> None:
    expected = Expected(must_include=[["odstęp"], ["połowa", "polow"]])
    assert score_answer(make_answer("Odstęp to połowa prędkości."), expected)
    assert not score_answer(make_answer("Chodzi o odstęp."), expected)


@pytest.mark.parametrize(
    ("answer", "expected", "passed"),
    [
        (make_answer("Nie.", status=AnswerStatus.REFUSED), Expected(refusal=True), True),
        (make_answer("Nie wiem tego."), Expected(refusal=True), True),
        (make_answer("Znak oznacza zakaz."), Expected(refusal=True), False),
        (make_answer("Nie.", status=AnswerStatus.REFUSED), Expected(points=9), False),
    ],
)
def test_refusals(answer, expected, passed) -> None:
    assert score_answer(answer, expected) is passed
