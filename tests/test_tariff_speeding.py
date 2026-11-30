"""Tests of the speeding calculator; expected values come from the golden set and the tariff."""

import pytest

from traffic_law_assistant.tariff.speeding import Area, calculate_speeding


@pytest.mark.parametrize(
    ("question", "actual", "limit", "area", "repeat", "points", "fine"),
    [
        ("q026", 87, None, "built_up", False, 9, 800),
        ("q027", 62, None, "built_up", False, 2, 100),
        ("q029", 78, 50, "other", False, 7, 400),
        ("q030", 95, 50, "built_up", True, 11, 2000),
        ("q035", 70, 40, "other", False, 7, 400),
    ],
)
def test_golden_speeding_questions(
    question: str, actual: int, limit: int | None, area: Area, repeat: bool, points: int, fine: int
) -> None:
    result = calculate_speeding(actual, limit, area, repeat)

    assert (result.points, result.fine_pln) == (points, fine), question


@pytest.mark.parametrize(
    ("excess", "code", "points"),
    [(1, "E10", 1), (10, "E10", 1), (11, "E09", 2), (30, "E06", 7), (31, "E05", 9), (70, "E02", 14), (71, "E01", 15)],
)
def test_bracket_boundaries(excess: int, code: str, points: int) -> None:
    result = calculate_speeding(50 + excess, 50)

    assert (result.code, result.points) == (code, points)


def test_repeat_offense_doubles_fine_only_from_31_kmh() -> None:
    below = calculate_speeding(80, 50, repeat_offense=True)
    above = calculate_speeding(81, 50, repeat_offense=True)

    assert (below.fine_pln, below.repeat_offense_applied) == (400, False)
    assert (above.fine_pln, above.repeat_offense_applied) == (1600, True)


def test_no_speeding_gives_nothing() -> None:
    result = calculate_speeding(48, area="built_up")

    assert (result.points, result.fine_pln, result.code, result.excess_kmh) == (0, 0, None, -2)


def test_default_limits_follow_article_20() -> None:
    assert calculate_speeding(30, area="residential_zone").excess_kmh == 10
    assert calculate_speeding(150, area="motorway").excess_kmh == 10
    assert calculate_speeding(100, area="other").excess_kmh == 10


def test_posted_limit_overrides_area_default() -> None:
    assert calculate_speeding(70, 40, area="other").limit_kmh == 40


def test_licence_suspension_above_50_kmh_except_motorways_and_dual_expressways() -> None:
    assert calculate_speeding(101, area="built_up").license_suspension_possible
    assert calculate_speeding(141, area="other").license_suspension_possible
    assert not calculate_speeding(100, area="built_up").license_suspension_possible
    assert not calculate_speeding(191, area="motorway").license_suspension_possible


def test_result_points_to_the_annex_row() -> None:
    result = calculate_speeding(87, area="built_up")

    assert result.source_ids == ["ewid#zal1.E05"]
    assert "E05" in result.legal_basis
