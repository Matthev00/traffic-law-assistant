"""Offense catalog: penalty points from annex 1 of Dz.U. 2026 poz. 724, joined with the mandate fines we know."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from traffic_law_assistant.retrieval.polish import polish_lemma
from traffic_law_assistant.tariff.fines import fine_for

CATALOG_PATH = Path(__file__).with_name("offenses_ewid.json")
CODE_PATTERN = re.compile(r"^([A-K])0?(\d{1,2})$")
WORD = re.compile(r"[a-z]-?\d+[a-z]?|[a-ząćęłńóśźż]+")
SIGN = re.compile(r"^([a-z])-?(\d+[a-z]?)$")
STOPWORDS = frozenset({
    "i",
    "w",
    "na",
    "z",
    "do",
    "po",
    "od",
    "lub",
    "albo",
    "oraz",
    "się",
    "nie",
    "przez",
    "przy",
    "o",
    "a",
    "za",
})


class Offense(BaseModel):
    """One code of the catalog, with points and, when known, the fine."""

    code: str
    section: str
    description: str
    points: int | None = Field(description="Penalty points; None when the code takes the points of another code.")
    points_from: list[str] = Field(default_factory=list, description="Codes whose points this code takes.")
    fine_pln: int | None = Field(default=None, description="Mandate fine when the tariff gives one amount.")
    fine_min_pln: int | None = None
    fine_max_pln: int | None = None
    repeat_fine_pln: int | None = None
    fine_basis: str | None = None
    fine_source_id: str | None = None

    @property
    def source_id(self) -> str:
        """Address of the code in the corpus."""
        return f"ewid#zal1.{self.code}"


def normalize_code(code: str) -> str:
    """Write a code the way the catalog does.

    >>> normalize_code("b 02"), normalize_code("F-8"), normalize_code("H09")
    ('B02', 'F08', 'H09')
    """
    compact = re.sub(r"[\s\-_.]", "", code).upper()
    match = CODE_PATTERN.match(compact)
    return f"{match.group(1)}{int(match.group(2)):02d}" if match else compact


@lru_cache(maxsize=1)
def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Offense]:
    """Read the catalog built by `scripts/build_offense_catalog.py` and attach the fines."""
    catalog: dict[str, Offense] = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        fine = fine_for(row["code"])
        if fine is not None:
            row |= {
                "fine_pln": fine.fine_pln,
                "fine_min_pln": fine.fine_min_pln,
                "fine_max_pln": fine.fine_max_pln,
                "repeat_fine_pln": fine.repeat_fine_pln,
                "fine_basis": fine.basis,
                "fine_source_id": fine.source_id,
            }
        catalog[row["code"]] = Offense.model_validate(row)
    return catalog


def get_offense(code: str) -> Offense | None:
    """Return the offense with this code, written in any common way, or None."""
    return load_catalog().get(normalize_code(code))


def search_terms(text: str, lemma: Callable[[str], str] = polish_lemma) -> set[str]:
    """Turn text into dictionary forms, keeping road sign codes such as `b-25` whole.

    >>> sorted(search_terms("Wyprzedzanie mimo znaku B25", str.lower))
    ['b-25', 'mimo', 'wyprzedzanie', 'znaku']
    """
    terms = set()
    for word in WORD.findall(text.lower()):
        if sign := SIGN.match(word):
            terms.add(f"{sign.group(1)}-{sign.group(2)}")
        elif word not in STOPWORDS:
            terms.add(lemma(word))
    return terms


@lru_cache(maxsize=4)
def description_terms(lemma: Callable[[str], str] = polish_lemma) -> dict[str, set[str]]:
    """Return the search terms of every description, computed once."""
    return {code: search_terms(offense.description, lemma) for code, offense in load_catalog().items()}


def search_offenses(query: str, limit: int = 8, lemma: Callable[[str], str] = polish_lemma) -> list[Offense]:
    """Return the offenses whose description best matches the query, best first.

    A shared word counts more when few descriptions contain it, so "telefon" weighs more than "pojazd".
    """
    catalog = load_catalog()
    return [catalog[code] for code in rank_by_shared_terms(description_terms(lemma), search_terms(query, lemma), limit)]


def rank_by_shared_terms(terms: dict[str, set[str]], wanted: set[str], limit: int) -> list[str]:
    """Return the keys whose terms share the most with the wanted terms, rarer terms weighing more.

    >>> rank_by_shared_terms({"a": {"telefon", "pojazd"}, "b": {"pojazd"}, "c": {"pas"}}, {"telefon", "pojazd"}, 5)
    ['a', 'b']
    """
    frequency = Counter(term for found in terms.values() for term in found)
    scored = []
    for key, found in terms.items():
        score = sum(math.log(len(terms) / frequency[term]) for term in wanted & found)
        if score > 0:
            scored.append((score, key))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [key for _, key in scored[:limit]]
