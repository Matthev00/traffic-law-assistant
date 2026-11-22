"""Mandate fines for selected offense codes, from the fine tariff (Dz.U. 2021 poz. 2484, table of art. 92a-97 k.w.).

Only codes whose fine is a fixed amount in the tariff are listed. The repeat amount applies under art. 38 § 2 k.w.;
where the tariff has no repeat amount it equals the base amount.
"""

from dataclasses import dataclass

from traffic_law_assistant.tariff.speeding import SPEEDING_BRACKETS

FINE_TARIFF = "Dz.U. 2021 poz. 2484"


@dataclass(frozen=True)
class MandateFine:
    """Fine for one offense code and the tariff row it comes from."""

    fine_pln: int
    repeat_fine_pln: int
    row: str

    @property
    def basis(self) -> str:
        """Readable reference to the tariff row."""
        return f"{FINE_TARIFF}, {self.row}"


OFFENSE_FINES: dict[str, MandateFine] = {
    "B01": MandateFine(1500, 3000, "lp. 42"),
    "B02": MandateFine(1500, 3000, "lp. 41"),
    "B03": MandateFine(1500, 3000, "lp. 34"),
    "C02": MandateFine(500, 500, "lp. 296"),
    "C12": MandateFine(200, 200, "lp. 277"),
    "C16": MandateFine(300, 300, "lp. 282"),
    "F01": MandateFine(1000, 2000, "lp. 102"),
    "F02": MandateFine(1000, 2000, "lp. 98"),
    "F03": MandateFine(1000, 2000, "lp. 94"),
    "F04": MandateFine(1000, 2000, "lp. 95"),
    "F05": MandateFine(1000, 2000, "lp. 96"),
    "F06": MandateFine(1000, 2000, "lp. 99"),
    "F07": MandateFine(1000, 2000, "lp. 100"),
    "F08": MandateFine(1000, 2000, "lp. 101"),
    "F09": MandateFine(1000, 2000, "lp. 97"),
    "F10": MandateFine(350, 350, "lp. 92"),
    "F11": MandateFine(300, 300, "lp. 91"),
    "H07": MandateFine(100, 100, "lp. 63"),
    "H09": MandateFine(500, 500, "lp. 67"),
    "H11": MandateFine(2000, 4000, "lp. 105"),
    "J01": MandateFine(300, 300, "lp. 58-62"),
    "J04": MandateFine(100, 100, "lp. 64"),
    **{
        bracket.code: MandateFine(bracket.fine_pln, bracket.repeat_fine_pln, bracket.article)
        for bracket in SPEEDING_BRACKETS
    },
}
