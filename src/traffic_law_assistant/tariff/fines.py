"""Mandate fines from table B of the fine tariff (Dz.U. 2021 poz. 2484, changed by Dz.U. 2023 poz. 1256).

`scripts/build_fine_tariff.py` reads the rows into `fines_tariff.json`. `OFFENSE_FINE_ROWS` says which row fits
which code of the points catalog; codes without a fitting row, or whose fine depends on another offense, have no fine.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TARIFF_PATH = Path(__file__).with_name("fines_tariff.json")

OFFENSE_FINE_ROWS: dict[str, str] = {
    "A09": "195",
    "B01": "42",
    "B02": "41",
    "B03": "34",
    "B04": "40",
    "B05": "35",
    "B06": "38",
    "B07": "43",
    "B08": "36",
    "B09": "37",
    "B10": "39",
    "B12": "44",
    "C02": "296",
    "C09": "269",
    "C10": "284",
    "C12": "277",
    "C13": "263",
    "C14": "256",
    "C16": "282",
    "C17": "287",
    "C18": "288",
    "C19": "266",
    "D04": "154",
    "D05": "87",
    "E01": "81",
    "E02": "80",
    "E03": "79",
    "E04": "78",
    "E05": "77",
    "E06": "76",
    "E07": "75",
    "E08": "74",
    "E09": "73",
    "E10": "72",
    "E11": "153",
    "F01": "102",
    "F02": "98",
    "F03": "94",
    "F04": "95",
    "F05": "96",
    "F06": "99",
    "F07": "100",
    "F08": "101",
    "F09": "97",
    "F10": "92",
    "F11": "91",
    "F12": "101a",
    "G01": "182",
    "G03": "183",
    "G04": "185",
    "G05": "188",
    "G06": "115",
    "G07": "186",
    "G08": "187",
    "H01": "155",
    "H02": "90",
    "H03": "89",
    "H07": "63",
    "H08": "65",
    "H09": "67",
    "H10": "104",
    "H11": "105",
    "H12": "106",
    "H13": "103",
    "H14": "196",
    "H15": "199",
    "H16": "210",
    "H17": "207",
    "H18": "166",
    "H19": "165",
    "H20": "167",
    "H22": "55",
    "H23": "154",
    "H26": "109",
    "H27": "69",
    "H29": "154a",
    "J01": "58",
    "J04": "64",
    "J22": "228",
    "J23": "227",
    "J24": "68",
}


@dataclass(frozen=True)
class TariffRow:
    """One row of table B."""

    lp: str
    fine_min: int | None
    fine_max: int | None
    repeat_fine: int | None
    source: str


@dataclass(frozen=True)
class MandateFine:
    """Fine for one offense code; a range when the tariff leaves the amount to the officer."""

    fine_min_pln: int
    fine_max_pln: int
    repeat_fine_pln: int | None
    basis: str
    source_id: str

    @property
    def fine_pln(self) -> int | None:
        """The amount when the tariff gives one, None for a range."""
        return self.fine_min_pln if self.fine_min_pln == self.fine_max_pln else None


@lru_cache(maxsize=1)
def load_tariff(path: Path = TARIFF_PATH) -> dict[str, TariffRow]:
    """Read the rows built by `scripts/build_fine_tariff.py`."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        row["lp"]: TariffRow(row["lp"], row["fine_min"], row["fine_max"], row["repeat_fine"], row["source"])
        for row in rows
    }


def fine_for(code: str) -> MandateFine | None:
    """Return the fine for a catalog code, or None when the tariff has no fitting row.

    >>> fine_for("F08").fine_pln, fine_for("F08").repeat_fine_pln, fine_for("F08").source_id
    (1000, 2000, 'grz#lp101')
    >>> fine_for("H18").fine_pln, fine_for("H18").fine_max_pln, fine_for("A10")
    (None, 300, None)
    """
    row = load_tariff().get(OFFENSE_FINE_ROWS.get(code, ""))
    if row is None or row.fine_min is None or row.fine_max is None:
        return None
    single = row.fine_min if row.fine_min == row.fine_max else None
    return MandateFine(
        fine_min_pln=row.fine_min,
        fine_max_pln=row.fine_max,
        repeat_fine_pln=row.repeat_fine or single,
        basis=f"{row.source}, lp. {row.lp}",
        source_id=f"grz#lp{row.lp}",
    )
