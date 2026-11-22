"""Tests of combining offenses from one act; expected values come from the golden set and § 3."""

import pytest

from traffic_law_assistant.tariff.combine import combine_offenses


@pytest.mark.parametrize(
    ("question", "codes", "points", "fine"),
    [
        ("q028", ["B02", "F08"], 15, None),
        ("q031", ["H07", "H09"], 17, None),
        ("q032", ["F08"], 15, 1000),
        ("q033", ["B03"], 15, 1500),
        ("q034", ["A10"], 10, None),
    ],
)
def test_golden_offense_questions(question: str, codes: list[str], points: int, fine: int | None) -> None:
    result = combine_offenses(codes)

    assert (result.points, result.fine_pln) == (points, fine), question


def test_overtaking_keeps_the_most_points_then_the_smaller_letter() -> None:
    result = combine_offenses(["F08", "B02"])

    counted = [row.code for row in result.offenses if row.counted]
    assert counted == ["B02"]
    assert result.rules_applied == ["§ 3 ust. 4"]
    assert "ewid#par3.ust4" in result.source_ids


@pytest.mark.parametrize(
    ("codes", "points", "rule"),
    [
        (["C12", "C06"], 8, "§ 3 ust. 3 pkt 1"),
        (["G03", "G01"], 6, "§ 3 ust. 3 pkt 2"),
        (["C19", "H18"], 5, "§ 3 ust. 3 pkt 3"),
        (["A01", "H09"], 15, "§ 3 ust. 5"),
        (["A06", "D01"], 10, "§ 3 ust. 6"),
        (["D01"], 0, "§ 3 ust. 9"),
    ],
)
def test_paragraph_three_rules(codes: list[str], points: int, rule: str) -> None:
    result = combine_offenses(codes)

    assert result.points == points
    assert rule in result.rules_applied


def test_hazard_code_wins_a_tie_with_its_cause() -> None:
    result = combine_offenses(["D01", "A06"])

    assert [row.code for row in result.offenses if row.counted] == ["A06"]


def test_unrelated_offenses_add_up() -> None:
    result = combine_offenses(["H07", "H09", "E05"])

    assert result.points == 26
    assert result.rules_applied == []
    assert result.fine_pln is None
    assert result.fine_note is not None


def test_repeat_offense_uses_the_higher_fine() -> None:
    assert combine_offenses(["F08"], repeat_offense=True).fine_pln == 2000


@pytest.mark.parametrize(
    ("first_year", "already", "possible"),
    [(False, 0, False), (False, 10, True), (True, 4, True), (True, 3, False)],
)
def test_points_limit(first_year: bool, already: int, possible: bool) -> None:
    result = combine_offenses(["H09", "H07"], first_year_driver=first_year, points_already=already)

    assert result.license_withdrawal_possible is possible
    assert result.points_limit == (20 if first_year else 24)


def test_unknown_codes_are_reported_not_raised() -> None:
    result = combine_offenses(["XX1", "b 2"])

    assert result.unknown_codes == ["XX1"]
    assert result.points == 15
