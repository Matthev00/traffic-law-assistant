"""Tests of the fine tariff rows (Dz.U. 2021 poz. 2484 and 2023 poz. 1256) and of their link to offense codes."""

import pytest

from traffic_law_assistant.tariff.fines import OFFENSE_FINE_ROWS, fine_for, load_tariff
from traffic_law_assistant.tariff.offenses import load_catalog


@pytest.mark.parametrize(
    ("lp", "fine_min", "fine_max", "repeat"),
    [
        ("34", 1500, 1500, 3000),
        ("41", 1500, 1500, 3000),
        ("55", 500, 2500, None),
        ("63", 100, 100, None),
        ("67", 500, 500, None),
        ("72", 50, 50, None),
        ("77", 800, 800, 1600),
        ("81", 2500, 2500, 5000),
        ("85", 200, 400, None),
        ("101", 1000, 1000, 2000),
        ("101a", 1000, 1000, 2000),
        ("105", 2000, 2000, 4000),
        ("277", 200, 200, None),
        ("296", 500, 500, None),
    ],
)
def test_rows_match_the_tariff(lp: str, fine_min: int, fine_max: int, repeat: int | None) -> None:
    row = load_tariff()[lp]

    assert (row.fine_min, row.fine_max, row.repeat_fine) == (fine_min, fine_max, repeat)


def test_every_linked_code_and_row_exists() -> None:
    tariff = load_tariff()
    catalog = load_catalog()

    assert [code for code in OFFENSE_FINE_ROWS if code not in catalog] == []
    assert [lp for lp in OFFENSE_FINE_ROWS.values() if tariff[lp].fine_min is None] == []


def test_speeding_rows_agree_with_the_speeding_calculator() -> None:
    for code in ("E01", "E05", "E10"):
        offense = load_catalog()[code]
        fine = fine_for(code)

        assert fine is not None
        assert offense.fine_pln == fine.fine_pln


def test_a_range_has_no_single_amount() -> None:
    fine = fine_for("H18")

    assert fine is not None
    assert (fine.fine_pln, fine.fine_min_pln, fine.fine_max_pln) == (None, 100, 300)


def test_codes_without_a_row_have_no_fine() -> None:
    assert fine_for("A10") is None
    assert fine_for("A01") is None
