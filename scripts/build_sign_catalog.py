"""Extract road sign codes and names from the parsed signs regulation into a JSON file for the sign tool."""

import json
import re
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from traffic_law_assistant.corpus.units import fix_misread_one
from traffic_law_assistant.signs.catalog import CATALOG_PATH

SIGN_NAME = re.compile(r"\b([A-Z]{1,2}-[\dl]+[a-z]?)\s*„([^”]+)”")
NUMBERING = re.compile(r"^(?:§\s*\d+[a-z]?\.\s*)?(?:\d+[a-z]?\.\s*)?(?:\d+\)\s*)?")

console = Console()


def extract_signs(units: list[dict]) -> list[dict]:
    """Return each sign once, from the first provision that gives its name in quotes.

    >>> unit = {"act_id": "zsd", "source_id": "zsd#par8.ust2", "text": "2. Znak A-17 „dzieci” ostrzega o dzieciach."}
    >>> extract_signs([unit])
    [{'code': 'A-17', 'name': 'dzieci', 'meaning': 'Znak A-17 „dzieci” ostrzega o dzieciach.', 'source_id': 'zsd#par8.ust2'}]

    The text sometimes has the letter l instead of the digit 1, as in `D-l2`; such codes are written with the digit.
    """
    signs: dict[str, dict] = {}
    for unit in units:
        if unit["act_id"] != "zsd":
            continue
        meaning = NUMBERING.sub("", unit["text"]).strip()
        for found, name in SIGN_NAME.findall(unit["text"]):
            code = fix_misread_one(found)
            signs.setdefault(code, {"code": code, "name": name, "meaning": meaning, "source_id": unit["source_id"]})
    return list(signs.values())


def main(
    units_path: Annotated[Path, typer.Argument(help="Parsed units written together with the chunks.")] = Path(
        "data/chunks/units.jsonl"
    ),
    output: Annotated[Path, typer.Option(help="Where to write the catalog.")] = CATALOG_PATH,
) -> None:
    """Write the sign catalog."""
    units = [json.loads(line) for line in units_path.read_text(encoding="utf-8").splitlines() if line]
    signs = extract_signs(units)
    output.write_text(json.dumps(signs, indent=2) + "\n", encoding="utf-8")
    console.print(f"Saved {len(signs)} signs to {output}")


if __name__ == "__main__":
    typer.run(main)
