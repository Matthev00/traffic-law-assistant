"""Points for several offenses committed in one act, following § 3 of Dz.U. 2026 poz. 724."""

from collections.abc import Callable, Iterable

from pydantic import BaseModel

from traffic_law_assistant.tariff.offenses import Offense, get_offense, normalize_code

POINTS_LIMIT = 24
FIRST_YEAR_POINTS_LIMIT = 20
CRIME_CODE = "A01"
HAZARD_CODES = ("A02", "A06", "A08")
WITH_HAZARD_ONLY = ("D01", "D06")
LOWER_NUMBER_GROUP = tuple(f"C{number:02d}" for number in range(6, 13))
MOST_POINTS_GROUPS = (
    ("§ 3 ust. 3 pkt 2", ("G01", "G02", "G03", "G04")),
    ("§ 3 ust. 3 pkt 3", ("C19", "H18", "H19", "H20", "H28")),
)
OVERTAKING_GROUP = ("B02", "C12", *(f"F{number:02d}" for number in range(1, 9)), "F12")


class CountedOffense(BaseModel):
    """One offense of the act and whether its points count."""

    code: str
    description: str
    points: int
    counted: bool
    rule: str | None
    fine_pln: int | None
    fine_range_pln: list[int] | None
    source_id: str
    fine_source_id: str | None


class CombinedPenalty(BaseModel):
    """Result of combining offenses, returned to the model as JSON."""

    offenses: list[CountedOffense]
    unknown_codes: list[str]
    points: int
    fine_pln: int | None
    fine_note: str | None
    total_points: int
    points_limit: int
    license_withdrawal_possible: bool
    rules_applied: list[str]
    source_ids: list[str]


def own_points(offense: Offense, present: set[str]) -> int:
    """Return the points of a code; codes without points take those of the hazard code recorded with them."""
    if offense.points is not None:
        return offense.points
    sources = [get_offense(code) for code in offense.points_from if code in present]
    return max((source.points or 0 for source in sources if source is not None), default=0)


def keep_one(
    codes: list[str], group: Iterable[str], key: Callable[[str], tuple], rule: str, dropped: dict[str, str]
) -> None:
    """Within one group, keep the code with the smallest key and mark the others as not counted."""
    members = [code for code in codes if code in group and code not in dropped]
    if len(members) < 2:
        return
    winner = min(members, key=key)
    for code in members:
        if code != winner:
            dropped[code] = rule


def apply_rules(offenses: dict[str, Offense], points: dict[str, int]) -> dict[str, str]:
    """Return the codes whose points do not count, with the paragraph that says so."""
    codes = list(offenses)
    present = set(codes)
    dropped: dict[str, str] = {}
    if CRIME_CODE in present:
        return {code: "§ 3 ust. 5" for code in codes if code != CRIME_CODE}
    for code in WITH_HAZARD_ONLY:
        if code in present and not present & set(HAZARD_CODES):
            dropped[code] = "§ 3 ust. 9"
    keep_one(codes, LOWER_NUMBER_GROUP, lambda code: (code,), "§ 3 ust. 3 pkt 1", dropped)
    for rule, group in MOST_POINTS_GROUPS:
        keep_one(codes, group, lambda code: (-points[code], code), rule, dropped)
    keep_one(codes, OVERTAKING_GROUP, lambda code: (-points[code], code), "§ 3 ust. 4", dropped)
    hazards = [code for code in HAZARD_CODES if code in present]
    if hazards:
        rule = "§ 3 ust. 7" if hazards == ["A08"] else "§ 3 ust. 6"
        keep_one(codes, codes, lambda code: (-points[code], code not in HAZARD_CODES, code), rule, dropped)
    return dropped


def combine_offenses(
    codes: Iterable[str], repeat_offense: bool = False, first_year_driver: bool = False, points_already: int = 0
) -> CombinedPenalty:
    """Count the points of offenses committed in one act and compare the total with the points limit.

    >>> combine_offenses(["B02", "F08"]).points
    15
    >>> combine_offenses(["H07", "H09"]).points
    17
    """
    offenses: dict[str, Offense] = {}
    unknown: list[str] = []
    for raw in codes:
        offense = get_offense(raw)
        if offense is None:
            unknown.append(normalize_code(raw))
        else:
            offenses[offense.code] = offense
    present = set(offenses)
    points = {code: own_points(offense, present) for code, offense in offenses.items()}
    dropped = apply_rules(offenses, points)
    rows = [
        CountedOffense(
            code=code,
            description=offense.description,
            points=points[code],
            counted=code not in dropped,
            rule=dropped.get(code),
            fine_pln=offense.repeat_fine_pln if repeat_offense else offense.fine_pln,
            fine_range_pln=fine_range(offense),
            source_id=offense.source_id,
            fine_source_id=offense.fine_source_id,
        )
        for code, offense in offenses.items()
    ]
    total = sum(row.points for row in rows if row.counted)
    fines = [row.fine_pln for row in rows]
    single_fine = fines[0] if len(rows) == 1 else None
    limit = FIRST_YEAR_POINTS_LIMIT if first_year_driver else POINTS_LIMIT
    return CombinedPenalty(
        offenses=rows,
        unknown_codes=unknown,
        points=total,
        fine_pln=single_fine,
        fine_note=fine_note(rows),
        total_points=points_already + total,
        points_limit=limit,
        license_withdrawal_possible=points_already + total > limit,
        rules_applied=sorted(set(dropped.values())),
        source_ids=sorted(
            {row.source_id for row in rows}
            | {row.fine_source_id for row in rows if row.fine_source_id}
            | {f"ewid#par3.{rule_id(rule)}" for rule in dropped.values()}
        ),
    )


def fine_range(offense: Offense) -> list[int] | None:
    """Return [min, max] when the tariff lets the officer choose the amount."""
    if offense.fine_min_pln is None or offense.fine_max_pln is None or offense.fine_min_pln == offense.fine_max_pln:
        return None
    return [offense.fine_min_pln, offense.fine_max_pln]


def fine_note(rows: list[CountedOffense]) -> str | None:
    """Explain why the fine is missing, so the model does not make one up."""
    if not rows:
        return None
    if len(rows) > 1:
        return "Several offenses in one act: the officer sets one fine; the amounts of each offense are listed."
    if rows[0].fine_range_pln is not None:
        low, high = rows[0].fine_range_pln
        return f"The tariff gives a range of {low}-{high} PLN; the officer chooses the amount."
    if rows[0].fine_pln is None:
        return "The tariff has no fixed mandate fine for this code; it may depend on another offense or a court."
    return None


def rule_id(rule: str) -> str:
    """Turn "§ 3 ust. 3 pkt 1" into the address part "ust3.pkt1".

    >>> rule_id("§ 3 ust. 3 pkt 1"), rule_id("§ 3 ust. 4")
    ('ust3.pkt1', 'ust4')
    """
    parts = rule.removeprefix("§ 3 ").replace(".", "").split()
    return ".".join(f"{parts[index]}{parts[index + 1]}" for index in range(0, len(parts), 2))
