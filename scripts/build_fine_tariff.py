"""Extract table B of the fine tariff (Dz.U. 2021 poz. 2484 with Dz.U. 2023 poz. 1256) into JSON for the tariff tools.

The table is printed rotated, so the text comes from `pdftotext -layout` (poppler-utils), which keeps the columns.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from traffic_law_assistant.tariff.fines import TARIFF_PATH

CELL = re.compile(r"\S(?:.*?\S)?(?=\s{2,}|$)")
AMOUNT = re.compile(r"^(\d{2,5})(?:\s*[\u2212\u2013-]\s*(\d{2,5}))?(?:\s*/\s*(\d{2,5}))?$")
ROW_NUMBER = re.compile(r"^\d{1,3}[a-z]?$")
PAGE_NOISE = re.compile(r"\s{5,}(Dziennik Ustaw|Poz\. 2484|[\u2013-]\s*\d+\s*[\u2013-])\s*$")
PROVISION_START = re.compile(r"^(art|§|w zw|\[|lub|ust|pkt|z §|i §)")
LATER_ROWS = (
    {
        "lp": "101a",
        "kw": "art. 92b",
        "description": "Naruszenie przez kierującego pojazdem kategorii N2 lub N3 zakazu wyprzedzania pojazdu samochodowego "
        "na autostradzie i drodze ekspresowej o wyłącznie dwóch pasach ruchu przeznaczonych dla danego kierunku jazdy",
        "fine_min": 1000,
        "fine_max": 1000,
        "repeat_fine": 2000,
        "provisions": "art. 24 ust. 13",
        "source": "Dz.U. 2023 poz. 1256",
    },
    {
        "lp": "154a",
        "kw": "art. 97",
        "description": "Naruszenie przez kierującego pojazdem kategorii N2 lub N3 lub zespołem pojazdów o długości ponad 7 m "
        "na autostradzie lub drodze ekspresowej o trzech lub więcej pasach ruchu obowiązku korzystania z dwóch prawych pasów",
        "fine_min": 500,
        "fine_max": 500,
        "repeat_fine": None,
        "provisions": "art. 16 ust. 2a",
        "source": "Dz.U. 2023 poz. 1256",
    },
)

console = Console()


def layout_text(pdf: Path) -> str:
    """Return the PDF text with columns kept in place."""
    binary = shutil.which("pdftotext")
    if binary is None:
        raise typer.BadParameter("pdftotext not found; install poppler-utils")
    return subprocess.run([binary, "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout


def table_lines(text: str) -> list[list[tuple[int, str]]]:
    """Split each line into cells with their start column, skipping page headers."""
    lines = []
    for raw in text.split("\n"):
        line = PAGE_NOISE.sub("", raw)
        if "Dziennik Ustaw" in line and len(line.strip()) < 20:
            continue
        cells = [(match.start(), match.group(0)) for match in CELL.finditer(line)]
        if cells:
            lines.append(cells)
    return lines


def has_amount(cells: list[tuple[int, str]]) -> bool:
    """Tell whether a line holds a fine amount."""
    return any(position > 100 and AMOUNT.match(text) for position, text in cells)


def group_rows(lines: list[list[tuple[int, str]]]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Give every line to the nearest row number; on a tie the row whose own line lacks an amount wins."""
    anchors = [index for index, cells in enumerate(lines) if cells[0][0] < 4 and ROW_NUMBER.match(cells[0][1])]
    grouped: dict[int, list[tuple[int, str]]] = {anchor: [] for anchor in anchors}
    for index, cells in enumerate(lines):
        if not anchors:
            break
        anchor = min(anchors, key=lambda candidate: (abs(candidate - index), has_amount(lines[candidate]), -candidate))
        grouped[anchor].extend(cells if index != anchor else cells[1:])
    return [(lines[anchor][0][1], grouped[anchor]) for anchor in anchors]


def parse_row(number: str, cells: list[tuple[int, str]]) -> dict:
    """Read the offence article, description, amounts and violated provisions of one row."""
    offence, description, provisions = [], [], []
    amount = None
    for position, text in cells:
        if position < 4 and re.match(r"^[A-Z]{1,3}\. ", text):
            continue
        if position < 24 and text.startswith("art."):
            offence.append(text)
        elif position > 100 and (match := AMOUNT.match(text)):
            amount = match
        elif position > 120 and PROVISION_START.match(text):
            provisions.append(text)
        else:
            description.append(text)
    return {
        "lp": number,
        "kw": " ".join(offence),
        "description": re.sub(r"\s+", " ", " ".join(description)).replace("﻿", "").strip(),
        "fine_min": int(amount.group(1)) if amount else None,
        "fine_max": int(amount.group(2) or amount.group(1)) if amount else None,
        "repeat_fine": int(amount.group(3)) if amount and amount.group(3) else None,
        "provisions": " ".join(provisions),
        "source": "Dz.U. 2021 poz. 2484",
    }


def build_tariff(pdf: Path) -> list[dict]:
    """Return the rows of table B, with the rows added later."""
    rows = [parse_row(number, cells) for number, cells in group_rows(table_lines(layout_text(pdf)))]
    return rows + list(LATER_ROWS)


def main(
    pdf: Annotated[Path, typer.Option(help="Downloaded Dz.U. 2021 poz. 2484.")] = Path("data/corpus/grz_2021_2484.pdf"),
    output: Annotated[Path, typer.Option(help="Where to write the rows.")] = TARIFF_PATH,
) -> None:
    """Build the fine tariff and print how many rows have a fixed amount."""
    rows = build_tariff(pdf)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fixed = sum(1 for row in rows if row["fine_min"] is not None)
    console.print(f"{len(rows)} rows, {fixed} with an amount, written to {output}")


if __name__ == "__main__":
    typer.run(main)
