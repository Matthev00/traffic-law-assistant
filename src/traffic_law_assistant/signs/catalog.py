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

SYMBOLS = {
    "A-1": "zakręt w prawo, wygięta linia w prawo",
    "A-2": "zakręt w lewo, wygięta linia w lewo",
    "A-3": "dwa zakręty, pierwszy w prawo, linia wężyk",
    "A-4": "dwa zakręty, pierwszy w lewo, linia wężyk",
    "A-11": "nierówna droga, garby, wybrzuszenia",
    "A-11a": "próg zwalniający",
    "A-12a": "zwężenie jezdni, dwie linie zbliżające się",
    "A-14": "roboty drogowe, robotnik z łopatą",
    "A-15": "śliska jezdnia, samochód i kręte ślady opon",
    "A-16": "przejście dla pieszych, pieszy na pasach",
    "A-17": "dzieci, dwoje dzieci idących",
    "A-18a": "zwierzęta gospodarskie, krowa",
    "A-18b": "zwierzęta dzikie, jeleń, sarna",
    "A-20": "ruch dwukierunkowy, dwie strzałki w przeciwne strony",
    "A-21": "tramwaj",
    "A-24": "rowerzyści, rower",
    "A-29": "sygnały świetlne, sygnalizator, trzy światła czerwone żółte zielone",
    "A-30": "inne niebezpieczeństwo, wykrzyknik",
    "A-32": "oszronienie jezdni, śnieg, płatek śniegu",
    "B-2": "zakaz wjazdu, czerwone koło z białym poziomym paskiem",
    "B-3": "samochód i motocykl",
    "B-5": "ciężarówka, samochód ciężarowy",
    "B-9": "rower",
    "B-21": "przekreślona strzałka skrętu w lewo",
    "B-22": "przekreślona strzałka skrętu w prawo",
    "B-23": "przekreślona strzałka zawracania",
    "B-25": "dwa samochody osobowe obok siebie, lewy czerwony, prawy czarny",
    "B-26": "ciężarówka czerwona i samochód osobowy czarny",
    "B-27": "dwa szare samochody przekreślone ukośnie",
    "B-28": "szara ciężarówka i samochód przekreślone ukośnie",
    "B-33": "liczba, cyfry, ograniczenie prędkości km/h",
    "B-34": "przekreślona liczba, koniec ograniczenia prędkości",
    "B-35": "niebieskie tło, jedna czerwona ukośna kreska",
    "B-36": "niebieskie tło, dwie czerwone kreski na krzyż, czerwony iks",
    "B-41": "pieszy",
    "B-42": "białe tło, szare ukośne kreski",
    "C-2": "strzałka zagięta w prawo",
    "C-4": "strzałka zagięta w lewo",
    "C-5": "strzałka prosto w górę",
    "C-6": "dwie strzałki, prosto i w prawo",
    "C-7": "dwie strzałki, prosto i w lewo",
    "C-9": "ukośna strzałka w dół w prawo",
    "C-10": "ukośna strzałka w dół w lewo",
    "C-12": "rondo, trzy strzałki krążące w kole",
    "C-13": "rower",
    "C-16": "pieszy",
    "D-2": "romb przekreślony",
    "D-3": "biała strzałka w górę, jednokierunkowa",
    "D-6": "pieszy na pasach w białym trójkącie",
    "D-18": "duża biała litera P",
    "D-40": "domek, dziecko z piłką, pieszy",
    "D-42": "białe tło, czarne sylwetki domów, nazwa miejscowości",
    "D-43": "przekreślone sylwetki domów",
    "G-3": "biało-czerwony krzyż w kształcie litery X, krzyż św. Andrzeja",
    "G-4": "podwójny biało-czerwony krzyż w kształcie litery X",
    "P-4": "dwie ciągłe linie obok siebie",
}


class Sign(BaseModel):
    """One sign: its code, the name in quotes in the regulation and the provision that describes it."""

    code: str
    name: str
    meaning: str
    source_id: str

    @property
    def looks(self) -> str | None:
        """How the sign looks: its shape and colours, from its own description or its group, and its symbol."""
        group = GROUP.match(self.code)
        shape = LOOK_OVERRIDES.get(self.code) or GROUP_LOOKS.get(group.group() if group else "")
        parts = [part for part in (shape, SYMBOLS.get(self.code)) if part]
        return "; ".join(parts) or None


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
