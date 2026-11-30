"""Parse the plain text of an act (e.g. extracted from PDF) into legal units."""

import re
from collections import Counter
from dataclasses import dataclass, field

from traffic_law_assistant.corpus.parser import REPEALED, defined_signs, place_label
from traffic_law_assistant.corpus.units import LegalUnit, UnitType, sign_source_id, unit_source_id

GROUP = re.compile(r"^(DZIAŁ|Dział|Rozdział|Oddział)\s+([0-9IVXLC]+[a-z]*)\s*$")
GROUP_LEVELS = {"DZIAŁ": 0, "Dział": 0, "Rozdział": 1, "Oddział": 2}
NUMBER = r"(\d+[a-z]*)(?:[\u2013-](\d+[a-z]*))?"
ARTICLE = re.compile(rf"^Art\.\s+{NUMBER}\.\s*(.*)$")
SECTION = re.compile(rf"^§\s+{NUMBER}\.\s*(.*)$")
PARAGRAPH = re.compile(rf"^\[?{NUMBER}\.\s+(.*)$")
POINT = re.compile(rf"^\[?{NUMBER}\)\s+(.*)$")
LETTER = re.compile(r"^\[?([a-z]{1,2})\)\s+(.*)$")
END_MARKERS = ("Załączniki do", "Załącznik nr", "Załącznik do")
PAGE_HEADER = re.compile(r"^Dziennik Ustaw\s*[\u2013-]\s*\d+\s*[\u2013-]\s*Poz\.\s*\d+")
SIGNATURE = re.compile(
    r"(?:Minister|Prezes Rady Ministrów|Prezydent Rzeczypospolitej Polskiej)[^:\n]{0,100}:\s*(?:wz\.\s*)?[A-ZŁŚŻ]\."
)
HYPHENATION = re.compile(r"(\w) ?-\n(\w)")
WORD = re.compile(r"\w+")


def number_parts(number: str) -> tuple[int, str]:
    """Split `33a` into (33, "a")."""
    match = re.match(r"(\d+)([a-z]*)$", number)
    if match is None:
        return 0, number
    return int(match.group(1)), match.group(2)


def follows(previous: str | None, candidate: str) -> bool:
    """Tell whether `candidate` can be the next number after `previous` (e.g. 1, 1a, 1b, 2).

    >>> follows("1a", "1b"), follows("1b", "2"), follows("2", "4"), follows(None, "1")
    (True, True, False, True)
    """
    number, suffix = number_parts(candidate)
    if previous is None:
        return number == 1 and suffix == ""
    previous_number, previous_suffix = number_parts(previous)
    return number == previous_number + 1 or (number == previous_number and suffix > previous_suffix)


def is_after(previous: str | None, candidate: str) -> bool:
    """Tell whether an article number comes later than `previous`; whole repealed chapters may be skipped.

    >>> is_after("86a", "100a"), is_after("33", "33a"), is_after("33a", "33")
    (True, True, False)
    """
    if previous is None:
        return True
    return number_parts(candidate) > number_parts(previous)


def letter_follows(previous: str | None, candidate: str) -> bool:
    """Tell whether a letter is the next one in a list (a, b, c... or ba after b).

    >>> letter_follows(None, "a"), letter_follows("a", "b"), letter_follows("a", "c")
    (True, True, False)
    """
    if previous is None:
        return candidate == "a"
    if len(candidate) == len(previous):
        return candidate[:-1] == previous[:-1] and ord(candidate[-1]) == ord(previous[-1]) + 1
    return candidate.startswith(previous)


def repair_split_words(text: str) -> str:
    """Join words broken by line hyphenation or by stray spaces from PDF extraction.

    >>> repair_split_words("kasku ochro nnego. Kask ochronnego wzoru. właś -\\nciwy")
    'kasku ochronnego. Kask ochronnego wzoru. właściwy'
    """
    text = HYPHENATION.sub(r"\1\2", text)
    vocabulary = Counter(word.lower() for word in WORD.findall(text))
    parts = re.split(r"(\w+)", text)
    output = [parts[0]]
    index = 1
    while index < len(parts):
        word = parts[index]
        while index + 2 < len(parts) and parts[index + 1] == " " and parts[index + 2]:
            joined = word + parts[index + 2]
            rare = min(vocabulary[word.lower()], vocabulary[parts[index + 2].lower()]) <= 2
            if vocabulary[joined.lower()] > 0 and rare:
                word = joined
                index += 2
            else:
                break
        output.append(word)
        if index + 1 < len(parts):
            output.append(parts[index + 1])
        index += 2
    return "".join(output)


@dataclass
class OpenUnit:
    """A unit being read line by line."""

    path: list[tuple[UnitType, str]]
    label: str
    lines: list[str] = field(default_factory=list)


@dataclass
class TextState:
    """Numbers seen so far and the unit being read."""

    act_id: str
    act_title: str
    with_signs: bool
    groups: list[str] = field(default_factory=list)
    pending_group: int | None = None
    top: str | None = None
    top_kind: UnitType = UnitType.ARTICLE
    paragraph: str | None = None
    point: str | None = None
    letter: str | None = None
    current: OpenUnit | None = None
    raw: list[tuple[OpenUnit, str]] = field(default_factory=list)


def clean_line(line: str) -> str:
    """Collapse whitespace and drop brackets that mark changed provisions."""
    return re.sub(r"\s+", " ", line.replace("[", "").replace("]", "")).strip()


def flush(state: TextState) -> None:
    """Store the unit being read, together with the chapter path at that moment."""
    if state.current is not None:
        state.raw.append((state.current, " > ".join([state.act_title, *state.groups])))
    state.current = None


def start(state: TextState, path: list[tuple[UnitType, str]], label: str, rest: str) -> OpenUnit:
    """Begin a new unit and return it."""
    flush(state)
    state.pending_group = None
    state.current = OpenUnit(path=path, label=label, lines=[rest] if rest else [])
    return state.current


def read_markers(state: TextState, line: str) -> bool:
    """Handle a line that starts a new article, paragraph, point or letter; return False for plain text."""
    top_match = ARTICLE.match(line) if state.top_kind is UnitType.ARTICLE else SECTION.match(line)
    if top_match and is_after(state.top, top_match.group(1)):
        first, last, rest = top_match.groups()
        number = last or first
        state.top, state.paragraph, state.point, state.letter = number, None, None, None
        label = f"Art. {number}." if state.top_kind is UnitType.ARTICLE else f"§ {number}."
        opened = start(state, [(state.top_kind, number)], label, "")
        if rest and not read_markers(state, rest):
            opened.lines.append(rest)
        return True
    if state.top is None:
        return False
    base = [(state.top_kind, state.top)]
    paragraph_match = PARAGRAPH.match(line)
    if paragraph_match and follows(state.paragraph, paragraph_match.group(1)):
        first, last, rest = paragraph_match.groups()
        number = last or first
        state.paragraph, state.point, state.letter = number, None, None
        start(state, [*base, (UnitType.PARAGRAPH, number)], f"{number}.", rest)
        return True
    if state.paragraph is not None:
        base = [*base, (UnitType.PARAGRAPH, state.paragraph)]
    point_match = POINT.match(line)
    if point_match and follows(state.point, point_match.group(1)):
        first, last, rest = point_match.groups()
        number = last or first
        state.point, state.letter = number, None
        start(state, [*base, (UnitType.POINT, number)], f"{number})", rest)
        return True
    letter_match = LETTER.match(line)
    if letter_match and state.point is not None and letter_follows(state.letter, letter_match.group(1)):
        letter, rest = letter_match.groups()
        state.letter = letter
        start(state, [*base, (UnitType.POINT, state.point), (UnitType.LETTER, letter)], f"{letter})", rest)
        return True
    return False


def read_group(state: TextState, line: str) -> bool:
    """Handle `DZIAŁ II`, `Rozdział 3` and `Oddział 1` headers."""
    match = GROUP.match(line)
    if match is None:
        return False
    flush(state)
    level = GROUP_LEVELS[match.group(1)]
    state.groups = [*state.groups[:level], f"{match.group(1).capitalize()} {match.group(2)}"]
    state.pending_group = level
    return True


def read_group_title(state: TextState, line: str) -> bool:
    """Add a title line to the last group header, until the first unit after it."""
    if state.pending_group is None or state.current is not None or not state.groups:
        return False
    state.groups[-1] = f"{state.groups[-1]} {line}"
    return True


def block_of(path: list[tuple[UnitType, str]], has_paragraphs: bool) -> list[tuple[UnitType, str]]:
    """Return the block path: the paragraph, or the article when it has no paragraphs."""
    return path[:2] if has_paragraphs and len(path) >= 2 else path[:1]


def build_units(state: TextState) -> list[LegalUnit]:
    """Turn the units read from text into LegalUnits with blocks, paths and signs."""
    with_paragraphs = {
        open_unit.path[0] for open_unit, _ in state.raw if any(kind is UnitType.PARAGRAPH for kind, _ in open_unit.path)
    }
    units: list[LegalUnit] = []
    shown_tops: set[tuple[UnitType, str]] = set()
    for open_unit, groups_path in state.raw:
        text = " ".join(open_unit.lines).strip()
        top = open_unit.path[0]
        top_label = ("Art. " if top[0] is UnitType.ARTICLE else "§ ") + f"{top[1]}."
        is_top = len(open_unit.path) == 1
        prefix = "" if is_top else open_unit.label
        if top not in shown_tops and text:
            prefix = f"{top_label} {prefix}".strip()
        if not text or text in REPEALED:
            continue
        shown_tops.add(top)
        block_path = block_of(open_unit.path, top in with_paragraphs)
        signs = tuple(sign_source_id(state.act_id, code) for code in defined_signs(text)) if state.with_signs else ()
        units.append(
            LegalUnit(
                act_id=state.act_id,
                source_id=unit_source_id(state.act_id, open_unit.path),
                unit_type=open_unit.path[-1][0],
                text=f"{prefix} {text}".strip(),
                block_id=unit_source_id(state.act_id, block_path),
                legal_path=f"{groups_path} > {place_label(block_path)}",
                sign_ids=signs,
            )
        )
    return units


def parse_act_text(
    text: str,
    act_id: str,
    act_title: str,
    with_signs: bool = False,
    top_kind: UnitType = UnitType.ARTICLE,
) -> list[LegalUnit]:
    """Parse act text where each article, paragraph, point and letter starts a new line."""
    state = TextState(act_id=act_id, act_title=act_title, with_signs=with_signs, top_kind=top_kind)
    started = False
    for raw_line in repair_split_words(text).splitlines():
        line = clean_line(raw_line)
        if not line or PAGE_HEADER.match(line):
            continue
        if started and line.startswith(END_MARKERS):
            break
        signature = SIGNATURE.search(line) if started else None
        if signature is not None:
            line = line[: signature.start()].strip()
            if line and not read_markers(state, line) and state.current is not None:
                state.current.lines.append(line)
            break
        if read_group(state, line) or read_markers(state, line):
            started = True
            continue
        if read_group_title(state, line):
            continue
        if started and state.current is not None:
            state.current.lines.append(line)
    flush(state)
    return build_units(state)
