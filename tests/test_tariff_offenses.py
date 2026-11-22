"""Tests of the offense catalog built from annex 1 of Dz.U. 2026 poz. 724."""

import re

import pytest

from traffic_law_assistant.tariff.offenses import get_offense, load_catalog, normalize_code, search_offenses


def test_catalog_has_every_code_once_in_order() -> None:
    codes = list(load_catalog())

    assert len(codes) == 133
    assert codes == sorted(codes)
    assert all(re.fullmatch(r"[A-K]\d{2}", code) for code in codes)


@pytest.mark.parametrize(
    ("code", "points"),
    [
        ("A01", 15),
        ("A10", 10),
        ("B02", 15),
        ("B03", 15),
        ("C12", 5),
        ("C19", 1),
        ("E01", 15),
        ("E10", 1),
        ("F01", 8),
        ("F06", 10),
        ("F08", 15),
        ("H07", 5),
        ("H09", 12),
        ("J19", 15),
        ("J24", 10),
    ],
)
def test_points_match_the_annex(code: str, points: int) -> None:
    offense = get_offense(code)

    assert offense is not None
    assert offense.points == points


def test_codes_without_points_take_them_from_hazard_codes() -> None:
    offense = get_offense("D01")

    assert offense is not None
    assert (offense.points, offense.points_from) == (None, ["A02", "A06", "A08"])


def test_dash_items_carry_their_group_text() -> None:
    offense = get_offense("F06")

    assert offense is not None
    assert offense.description.startswith("Naruszenie zakazu wyprzedzania pojazdu: na przejeździe kolejowym")


def test_fines_are_attached_where_the_tariff_has_them() -> None:
    overtaking = get_offense("F08")
    drift = get_offense("A10")

    assert overtaking is not None
    assert drift is not None
    assert (overtaking.fine_pln, overtaking.repeat_fine_pln) == (1000, 2000)
    assert overtaking.fine_basis == "Dz.U. 2021 poz. 2484, lp. 101"
    assert drift.fine_pln is None


@pytest.mark.parametrize(("raw", "code"), [("b 02", "B02"), ("F-8", "F08"), ("h09", "H09"), ("E 1", "E01")])
def test_codes_are_normalized(raw: str, code: str) -> None:
    assert normalize_code(raw) == code
    assert get_offense(raw) is not None


def test_unknown_code_gives_none() -> None:
    assert get_offense("Z99") is None


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("wyprzedzanie na przejściu dla pieszych", "B02"),
        ("znak B-25 zakaz wyprzedzania", "F08"),
        ("telefon trzymany w ręku", "H09"),
        ("pasy bezpieczeństwa kierującego", "H07"),
        ("poślizg", "A10"),
        ("nieustąpienie pierwszeństwa pieszemu na przejściu", "B03"),
    ],
)
def test_search_finds_the_code_among_the_first_results(query: str, code: str) -> None:
    found = [offense.code for offense in search_offenses(query)]

    assert code in found[:3]


def test_search_without_shared_words_is_empty() -> None:
    assert search_offenses("ciasto drożdżowe z rodzynkami") == []
