"""Legal units produced by parsers and their source identifiers."""

import re
from dataclasses import dataclass, field
from enum import StrEnum

MISREAD_NUMBER = re.compile(r"([0-9l]+)(.*)")


class UnitType(StrEnum):
    """Kind of legal unit."""

    ARTICLE = "article"
    SECTION = "section"
    PARAGRAPH = "paragraph"
    POINT = "point"
    LETTER = "letter"


ID_PREFIXES: dict[UnitType, str] = {
    UnitType.ARTICLE: "art",
    UnitType.SECTION: "par",
    UnitType.PARAGRAPH: "ust",
    UnitType.POINT: "pkt",
    UnitType.LETTER: "lit",
}


@dataclass(frozen=True)
class LegalUnit:
    """The smallest addressable piece of an act, with its place in the act."""

    act_id: str
    source_id: str
    unit_type: UnitType
    text: str
    block_id: str
    legal_path: str
    sign_ids: tuple[str, ...] = field(default=())

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Return the structural id followed by the ids of signs defined in the unit."""
        return (self.source_id, *self.sign_ids)


def unit_source_id(act_id: str, path: list[tuple[UnitType, str]]) -> str:
    """Build an id such as `prd#art45.ust2.pkt1` from the unit path.

    >>> unit_source_id("prd", [(UnitType.ARTICLE, "45"), (UnitType.PARAGRAPH, "2"), (UnitType.POINT, "1")])
    'prd#art45.ust2.pkt1'
    >>> unit_source_id("zsd", [(UnitType.SECTION, "23"), (UnitType.PARAGRAPH, "1")])
    'zsd#par23.ust1'
    """
    return f"{act_id}#{'.'.join(f'{ID_PREFIXES[kind]}{number.lower()}' for kind, number in path)}"


def sign_source_id(act_id: str, code: str) -> str:
    """Build an id such as `zsd#B-25`.

    >>> sign_source_id("zsd", "b-25")
    'zsd#B-25'
    >>> sign_source_id("zsd", "T-23E")
    'zsd#T-23e'
    """
    letters, _, rest = code.strip().partition("-")
    return f"{act_id}#{letters.upper()}-{rest.lower()}"


def fix_misread_one(code: str) -> str:
    """Write the digit 1 where the published text has the letter l in a sign number.

    >>> fix_misread_one("D-l2"), fix_misread_one("T-lb"), fix_misread_one("A-l"), fix_misread_one("B-25")
    ('D-12', 'T-1b', 'A-1', 'B-25')
    """
    letters, _, rest = code.partition("-")
    number = MISREAD_NUMBER.match(rest)
    if number is None:
        return code
    return f"{letters}-{number.group(1).replace('l', '1')}{number.group(2)}"
