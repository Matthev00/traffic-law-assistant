"""Sign catalog built from the signs regulation, searched by words such as "trójkąt z dziećmi"."""

import json
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from traffic_law_assistant.retrieval.polish import polish_lemma
from traffic_law_assistant.tariff.offenses import rank_by_shared_terms, search_terms

CATALOG_PATH = Path(__file__).with_name("signs_zsd.json")
GROUP = re.compile(r"^[A-Z]+")
GROUP_LOOKS = {
    "A": "znak ostrzegawczy: trójkąt wierzchołkiem do góry, żółte tło, czerwona obwódka, czarny symbol",
    "B": "znak zakazu: okrągły, białe tło, czerwona obwódka, czarny symbol",
    "C": "znak nakazu: okrągły, niebieskie tło, biały symbol lub strzałka",
    "D": "znak informacyjny: kwadrat lub prostokąt, niebieskie tło, biały symbol",
    "E": "znak kierunku i miejscowości: prostokątna tablica z nazwą, kierunkiem, odległością lub numerem drogi",
    "F": "znak uzupełniający: prostokątna tablica z dodatkową informacją, np. o pasach ruchu lub objeździe",
    "G": "znak przy przejeździe kolejowym: słupek z czerwonymi kreskami lub krzyż św. Andrzeja",
    "P": "znak poziomy: linia, strzałka, napis lub symbol namalowany na jezdni",
}
LOOK_OVERRIDES = {
    "A-7": "trójkąt odwrócony wierzchołkiem w dół, czerwona obwódka, bez symbolu",
    "B-1": "okrągły, białe tło, czerwona obwódka, pusty w środku",
    "B-20": "ośmiokąt, czerwone tło, biały napis STOP",
    "D-1": "kwadrat postawiony na rogu (romb), żółty środek, biała obwódka",
}


class Sign(BaseModel):
    """One sign: its code, the name in quotes in the regulation and the provision that describes it."""

    code: str
    name: str
    meaning: str
    source_id: str

    @property
    def looks(self) -> str | None:
        """How the sign looks, from its own description or from its group."""
        group = GROUP.match(self.code)
        return LOOK_OVERRIDES.get(self.code) or GROUP_LOOKS.get(group.group() if group else "")


@lru_cache(maxsize=1)
def load_signs(path: Path = CATALOG_PATH) -> dict[str, Sign]:
    """Read the catalog built by `scripts/build_sign_catalog.py`."""
    return {row["code"]: Sign.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))}


@lru_cache(maxsize=4)
def sign_terms(lemma: Callable[[str], str] = polish_lemma) -> dict[str, set[str]]:
    """Return the search terms of every sign: code, name, meaning and looks."""
    return {
        code: search_terms(f"{code} {sign.name} {sign.meaning} {sign.looks or ''}", lemma)
        for code, sign in load_signs().items()
    }


def search_signs(description: str, limit: int = 5, lemma: Callable[[str], str] = polish_lemma) -> list[Sign]:
    """Return the signs that best match a description in words, best first."""
    signs = load_signs()
    return [signs[code] for code in rank_by_shared_terms(sign_terms(lemma), search_terms(description, lemma), limit)]
