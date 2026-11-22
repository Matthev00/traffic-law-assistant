"""Speeding penalties: points from Dz.U. 2026 poz. 724 (annex 1, codes E01-E10) and mandate fines."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

Area = Literal[
    "built_up",
    "residential_zone",
    "motorway",
    "expressway_dual",
    "expressway_single",
    "dual_carriageway",
    "other",
]

DEFAULT_LIMITS_KMH: dict[Area, int] = {
    "built_up": 50,
    "residential_zone": 20,
    "motorway": 140,
    "expressway_dual": 120,
    "expressway_single": 100,
    "dual_carriageway": 100,
    "other": 90,
}
REPEAT_OFFENSE_FROM_KMH = 31
SUSPENSION_ABOVE_KMH = 50
SUSPENSION_AREAS: frozenset[Area] = frozenset({"built_up", "residential_zone", "expressway_single", "other"})


@dataclass(frozen=True)
class SpeedingBracket:
    """One row of the speeding tariff."""

    code: str
    min_excess_kmh: int
    max_excess_kmh: int | None
    points: int
    fine_pln: int
    repeat_fine_pln: int
    article: str


SPEEDING_BRACKETS: tuple[SpeedingBracket, ...] = (
    SpeedingBracket("E10", 1, 10, 1, 50, 50, "art. 92a § 1 k.w."),
    SpeedingBracket("E09", 11, 15, 2, 100, 100, "art. 92a § 1 k.w."),
    SpeedingBracket("E08", 16, 20, 3, 200, 200, "art. 92a § 1 k.w."),
    SpeedingBracket("E07", 21, 25, 5, 300, 300, "art. 92a § 1 k.w."),
    SpeedingBracket("E06", 26, 30, 7, 400, 400, "art. 92a § 1 k.w."),
    SpeedingBracket("E05", 31, 40, 9, 800, 1600, "art. 92a § 2 k.w."),
    SpeedingBracket("E04", 41, 50, 11, 1000, 2000, "art. 92a § 2 k.w."),
    SpeedingBracket("E03", 51, 60, 13, 1500, 3000, "art. 92a § 2 k.w."),
    SpeedingBracket("E02", 61, 70, 14, 2000, 4000, "art. 92a § 2 k.w."),
    SpeedingBracket("E01", 71, None, 15, 2500, 5000, "art. 92a § 2 k.w."),
)


class SpeedingPenalty(BaseModel):
    """Result of the speeding calculation, returned to the model as JSON."""

    limit_kmh: int
    actual_kmh: int
    excess_kmh: int
    code: str | None
    points: int
    fine_pln: int
    repeat_offense_applied: bool
    license_suspension_possible: bool
    legal_basis: str
    source_ids: list[str]


def speed_limit(area: Area, limit_kmh: int | None = None) -> int:
    """Return the posted limit if known, otherwise the default limit for a passenger car (art. 20 p.r.d.).

    >>> speed_limit("built_up"), speed_limit("motorway"), speed_limit("other", 40)
    (50, 140, 40)
    """
    return limit_kmh if limit_kmh is not None else DEFAULT_LIMITS_KMH[area]


def find_bracket(excess_kmh: int) -> SpeedingBracket | None:
    """Return the tariff row for a positive excess, or None when there is no speeding.

    >>> find_bracket(37).code, find_bracket(10).code, find_bracket(71).code, find_bracket(0)
    ('E05', 'E10', 'E01', None)
    """
    for bracket in SPEEDING_BRACKETS:
        upper = bracket.max_excess_kmh if bracket.max_excess_kmh is not None else excess_kmh
        if bracket.min_excess_kmh <= excess_kmh <= upper:
            return bracket
    return None


def calculate_speeding(
    actual_kmh: int,
    limit_kmh: int | None = None,
    area: Area = "other",
    repeat_offense: bool = False,
) -> SpeedingPenalty:
    """Compute points, fine and possible licence suspension for driving `actual_kmh` where the limit applies."""
    limit = speed_limit(area, limit_kmh)
    excess = actual_kmh - limit
    bracket = find_bracket(excess)
    if bracket is None:
        return SpeedingPenalty(
            limit_kmh=limit,
            actual_kmh=actual_kmh,
            excess_kmh=excess,
            code=None,
            points=0,
            fine_pln=0,
            repeat_offense_applied=False,
            license_suspension_possible=False,
            legal_basis="Brak przekroczenia prędkości dopuszczalnej.",
            source_ids=[],
        )
    doubled = repeat_offense and excess >= REPEAT_OFFENSE_FROM_KMH
    legal_basis = (
        f"Punkty: załącznik nr 1 do rozporządzenia MSWiA z 29 maja 2026 r. (Dz.U. poz. 724), kod {bracket.code}. "
        f"Grzywna: {bracket.article}" + (" w zw. z art. 38 § 2 k.w. (recydywa)." if doubled else ".")
    )
    return SpeedingPenalty(
        limit_kmh=limit,
        actual_kmh=actual_kmh,
        excess_kmh=excess,
        code=bracket.code,
        points=bracket.points,
        fine_pln=bracket.repeat_fine_pln if doubled else bracket.fine_pln,
        repeat_offense_applied=doubled,
        license_suspension_possible=excess > SUSPENSION_ABOVE_KMH and area in SUSPENSION_AREAS,
        legal_basis=legal_basis,
        source_ids=[f"ewid#zal1.{bracket.code}"],
    )
