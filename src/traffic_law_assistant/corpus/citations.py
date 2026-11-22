"""Readable names for source ids such as `prd#art33.ust1b`."""

import re

from traffic_law_assistant.corpus.fetch import ACTS

ACT_TITLES = {act.act_id: act.title for act in ACTS}
PART_LABELS = {"art": "art.", "par": "§", "ust": "ust.", "pkt": "pkt", "lit": "lit.", "zal": "załącznik nr"}
PART = re.compile(r"(art|par|ust|pkt|lit|zal)([0-9a-z_]+)")
OFFENSE_CODE = re.compile(r"[A-K]\d{2}")
SIGN = re.compile(r"[A-Z]{1,2}-\d+[a-z]?")


def describe_source_id(source_id: str) -> str:
    """Return a citation a person can read; unknown ids are returned unchanged.

    >>> describe_source_id("prd#art33.ust1b")
    'art. 33 ust. 1b (Prawo o ruchu drogowym)'
    >>> describe_source_id("zsd#B-25")
    'znak B-25 (Rozporządzenie w sprawie znaków i sygnałów drogowych)'
    >>> describe_source_id("zsd#par23.ust1")
    '§ 23 ust. 1 (Rozporządzenie w sprawie znaków i sygnałów drogowych)'
    >>> describe_source_id("ewid#zal1.B02")
    'załącznik nr 1 kod B02 (Rozporządzenie w sprawie ewidencji kierujących)'
    >>> describe_source_id("art. 5 kodeksu")
    'art. 5 kodeksu'
    """
    act_id, _, place = source_id.partition("#")
    title = ACT_TITLES.get(act_id)
    if title is None or not place:
        return source_id
    if SIGN.fullmatch(place):
        return f"znak {place} ({title})"
    words = []
    for part in place.split("."):
        if OFFENSE_CODE.fullmatch(part):
            words.append(f"kod {part}")
            continue
        match = PART.fullmatch(part)
        if match is None:
            return source_id
        words.append(f"{PART_LABELS[match.group(1)]} {match.group(2)}")
    return f"{' '.join(words)} ({title})"
