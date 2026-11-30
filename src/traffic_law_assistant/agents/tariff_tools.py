"""Tariff tools for the agent: the model picks the arguments, the code computes points and fines."""

from typing import Annotated, Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from traffic_law_assistant.tariff.combine import CombinedPenalty, combine_offenses, fine_range
from traffic_law_assistant.tariff.offenses import search_offenses
from traffic_law_assistant.tariff.speeding import Area, SpeedingPenalty, calculate_speeding


class OffenseMatch(BaseModel):
    """A catalog code that may describe what the driver did."""

    code: str
    description: str
    points: int | None
    fine_pln: int | None
    fine_range_pln: list[int] | None


Speed = Annotated[int, Field(ge=0, le=400)]
Limit = Annotated[int, Field(ge=5, le=200)]
Codes = Annotated[list[str], Field(min_length=1, max_length=10)]
Points = Annotated[int, Field(ge=0, le=100)]
Query = Annotated[str, Field(min_length=2, max_length=200)]


def speeding_penalty(
    actual_kmh: Speed, limit_kmh: Limit | None = None, area: Area = "other", repeat_offense: bool = False
) -> SpeedingPenalty:
    """Compute penalty points and the fine for speeding in Poland.

    Use it for every question about driving too fast. If the question names a speed limit sign
    (for example B-33 with 40), pass that limit; otherwise pass the area and the default limit is used.

    Args:
        actual_kmh: Speed the driver was going, in km/h.
        limit_kmh: Limit from a road sign, only if the question mentions one.
        area: Type of road: built_up (teren zabudowany), residential_zone (strefa zamieszkania), motorway,
            expressway_dual, expressway_single, dual_carriageway or other.
        repeat_offense: True if the question says the higher repeat-offense fine applies (recydywa).
    """
    return calculate_speeding(actual_kmh, limit_kmh, area, repeat_offense)


def find_offenses(description: Query) -> list[OffenseMatch]:
    """Find offense codes in the official points catalog that match what the driver did.

    Call it first for any offense other than speeding, then pass the chosen codes to offense_points.
    Search for each thing the driver did separately, in Polish, with the words of the law.

    Args:
        description: Short Polish description, for example "wyprzedzanie na przejściu dla pieszych",
            "znak B-25 zakaz wyprzedzania" or "telefon w ręku".
    """
    return [
        OffenseMatch(
            code=offense.code,
            description=offense.description,
            points=offense.points,
            fine_pln=offense.fine_pln,
            fine_range_pln=fine_range(offense),
        )
        for offense in search_offenses(description)
    ]


def offense_points(
    codes: Codes, repeat_offense: bool = False, first_year_driver: bool = False, points_already: Points = 0
) -> CombinedPenalty:
    """Count penalty points for offenses committed in one act and give the fine when it is a single offense.

    The rules of § 3 are applied: for example, when overtaking one vehicle breaks several rules, only the
    offense with the most points counts. Codes passed together with A02, A06 or A08 are treated as its cause.

    Args:
        codes: Catalog codes chosen with find_offenses, for example ["B02", "F08"].
        repeat_offense: True if the question says the higher repeat-offense fine applies (recydywa).
        first_year_driver: True if the driver got the licence for the first time less than a year ago.
        points_already: Points the driver already has, if the question says so.
    """
    return combine_offenses(codes, repeat_offense, first_year_driver, points_already)


TOOL_NAMES = ("speeding_penalty", "find_offenses", "offense_points")


def register_tariff_tools(agent: Agent[Any, Any]) -> None:
    """Give the agent the three tariff tools."""
    agent.tool_plain(speeding_penalty)
    agent.tool_plain(find_offenses)
    agent.tool_plain(offense_points)
