"""Extract the offense catalog (annex 1 of Dz.U. 2026 poz. 724) from ewid.pdf into a JSON file for the tariff tools."""

import json
import re
from pathlib import Path
from typing import Annotated

import typer
from pypdf import PdfReader
from rich.console import Console

from traffic_law_assistant.tariff.offenses import CATALOG_PATH

TABLE_START = "Naruszenia o charakterze szczególnym"
TABLE_END = "Użyte w tabeli skróty"
CODE_LINE = re.compile(r"^(\s{0,12})([A-K]) ?(\d{2})(\s+)(\S.*)?$")
PLAIN_CODE = re.compile(r"^([A-K]) ?(\d{2})(?=\s|$)\s*(.*)$")
SECTION_LINE = re.compile(r"^\s*([A-K])\.\s+\S")
TRAILING_POINTS = re.compile(r"\s{3,}(\d{1,2})\s*$")
LEGAL_BASIS = re.compile(r"^(art\.|art |§|\d{1,2}\s*$|k\.w\.|k\.k\.|p\.r\.d\.|z\.s\.d\.|Liczba|lub \d|pkt|ust\.|lit\.)")
BASIS_TAIL = re.compile(r"\s+(art\.|§|ust\.|lit\.|\d{1,2}$).*$")
DERIVED_FROM = ("A02", "A06", "A08")
DESCRIPTION_OVERRIDES = {
    "A01": "Naruszenie, w wyniku którego czyn został zakwalifikowany jako przestępstwo (art. 173, 174, 177, 178b, "
    "178c, 178d, 180a, 244 lub 355 k.k.)",
    "A02": "Naruszenie powodujące zagrożenie bezpieczeństwa w ruchu drogowym, którego następstwem było naruszenie "
    "czynności narządu ciała lub rozstrój zdrowia",
    "A04": "Nieudzielenie pomocy ofiarom wypadku",
    "B11": "Naruszenie zakazu rozdzielania kolumny pieszych",
    "H06": "Naruszenie obowiązku „jazdy prawostronnej”",
    "H27": "Wjeżdżanie na pas między jezdniami",
    "A11": "Spowodowanie zagrożenia bezpieczeństwa w ruchu drogowym, w następstwie naruszenia określonego kodem A 10",
    "H28": "Naruszenie przepisów określających warunki oraz zakazy zatrzymywania lub postoju, z wyjątkiem naruszenia "
    "określonego kodami H 18 \u2013 H 20",
    "J19": "10 osób lub więcej",
}
GROUP_HEADERS = (
    ("C02", "C04", "Niezastosowanie się do"),
    ("C06", "C15", "Niestosowanie się do znaków"),
    ("C17", "C19", "Niestosowanie się do znaków"),
    ("E01", "E10", "Przekroczenie dopuszczalnej prędkości"),
    ("F02", "F07", "Naruszenie zakazu wyprzedzania pojazdu"),
    ("G01", "G04", "Niestosowanie się podczas jazdy do obowiązku używania wymaganych przepisami świateł"),
    ("G05", "G06", "Naruszenie warunków dopuszczalności używania świateł przeciwmgłowych"),
    ("H01", "H02", "Naruszenie zakazu cofania"),
    ("H10", "H13", "Naruszenie zakazu"),
    ("H18", "H20", "Zatrzymanie pojazdu"),
    ("J06", "J07", "Naruszenie przepisów dotyczących przewozu dzieci lub młodzieży przez"),
    ("J08", "J09", "Naruszenie przepisów dotyczących przewozu osób niepełnosprawnych przez"),
    (
        "J10",
        "J19",
        "Przewóz osób pojazdem nieprzeznaczonym lub nieprzystosowanym do tego celu bądź w liczbie przekraczającej "
        "liczbę miejsc określonych w dowodzie rejestracyjnym, jeżeli liczba osób przewożonych w niewłaściwy sposób wynosi",
    ),
    (
        "J20",
        "J21",
        "Naruszenie warunków przewozu konwojentów, drużyn roboczych lub osób wykonujących czynności ładunkowe "
        "w przyczepie ciągniętej przez ciągnik rolniczy, jeżeli",
    ),
)

console = Console()


def layout_entries(lines: list[str]) -> dict[str, dict]:
    """Read codes, sections and points from the layout text, where the points column keeps its position."""
    entries: dict[str, dict] = {}
    current: dict | None = None
    section = ""
    inside = False
    for line in lines:
        inside = inside or TABLE_START in line
        if not inside:
            continue
        if TABLE_END in line:
            break
        match = CODE_LINE.match(line)
        if SECTION_LINE.match(line) and not match:
            section = line.strip()[0]
            continue
        points = TRAILING_POINTS.search(line) if len(line) > 150 else None
        if match:
            current = {"section": section, "points": int(points.group(1)) if points else None, "derived": False}
            entries[match.group(2) + match.group(3)] = current
            continue
        if current is None:
            continue
        if current["points"] is None and points:
            current["points"] = int(points.group(1))
        if "Liczba" in line or "przypisana" in line:
            current["derived"] = True
    return entries


def plain_descriptions(text: str) -> dict[str, str]:
    """Read descriptions from the plain text, where words are not broken by column spacing."""
    body = text[text.index(TABLE_START) : text.index(TABLE_END)].split("\n")
    found: dict[str, list[str]] = {}
    code = ""
    stopped = True
    for raw in body:
        line = raw.strip()
        if not line or line.startswith(("Dziennik Ustaw", "Kod")):
            continue
        if re.match(r"^[A-K]\.\s", line):
            code, stopped = "", True
            continue
        if match := PLAIN_CODE.match(line):
            code = match.group(1) + match.group(2)
            rest = match.group(3).strip()
            stopped = bool(rest) and bool(LEGAL_BASIS.match(rest))
            found[code] = [] if not rest or stopped else [rest]
            continue
        if not code or stopped:
            continue
        if LEGAL_BASIS.match(line) or line.endswith(":"):
            stopped = True
            continue
        found[code].append(line)
    return {key: clean(" ".join(parts)).lstrip("\u2013- ") for key, parts in found.items()}


def group_header(code: str) -> str:
    """Return the text that the annex prints above a dash item, such as "Naruszenie zakazu wyprzedzania pojazdu"."""
    for first, last, header in GROUP_HEADERS:
        if first <= code <= last:
            return header
    return ""


def clean(text: str) -> str:
    """Join hyphenated words, unify dashes and drop the legal basis that leaked from the next column."""
    text = re.sub(r"([a-ząćęłńóśźż])-\s+([a-ząćęłńóśźż])", r"\1\2", text).replace("\u2212", "\u2013")
    text = re.sub(r"\b([A-Z])-\s+(\d)", r"\1-\2", text)
    text = re.sub(r"\s+", " ", BASIS_TAIL.sub("", text)).strip()
    return text.rstrip(" :")


def build_catalog(pdf: Path) -> list[dict]:
    """Return one record per offense code, in the order of the annex."""
    reader = PdfReader(pdf)
    layout = "\n".join(page.extract_text(extraction_mode="layout") for page in reader.pages).split("\n")
    plain = "\n".join(page.extract_text() for page in reader.pages)
    entries = layout_entries(layout)
    descriptions = plain_descriptions(plain)
    catalog = []
    for code, entry in entries.items():
        description = DESCRIPTION_OVERRIDES.get(code, descriptions.get(code, ""))
        if header := group_header(code):
            description = f"{header}: {description}"
        catalog.append({
            "code": code,
            "section": entry["section"],
            "description": description,
            "points": None if entry["derived"] else entry["points"],
            "points_from": list(DERIVED_FROM) if entry["derived"] else [],
        })
    return catalog


def main(
    pdf: Annotated[Path, typer.Option(help="Downloaded Dz.U. 2026 poz. 724.")] = Path("data/corpus/ewid.pdf"),
    output: Annotated[Path, typer.Option(help="Where to write the catalog.")] = CATALOG_PATH,
) -> None:
    """Build the offense catalog and print how many codes have points."""
    catalog = build_catalog(pdf)
    output.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    scored = sum(1 for row in catalog if row["points"] is not None)
    console.print(f"{len(catalog)} codes, {scored} with points, written to {output}")


if __name__ == "__main__":
    typer.run(main)
