"""Measure how often the right sign code is read from photos named after the sign (`B-25.jpg`).

Two readings are compared for every photo: the code the model writes, and the code the sign catalog finds
from the model's own words about the sign (shape, colour, symbol, meaning).
"""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated

import typer
from pydantic_ai.exceptions import AgentRunError
from rich.console import Console
from rich.table import Table

from traffic_law_assistant.agents.vision import (
    IMAGE_SUFFIXES,
    SignReader,
    expected_sign,
    normalize_sign,
    sign_from_description,
)
from traffic_law_assistant.config import get_settings

console = Console()


async def read_all(reader: SignReader, images: list[Path]) -> list[dict]:
    """Read every photo and compare the code with the file name."""
    rows = []
    for path in images:
        started = perf_counter()
        try:
            reading = await reader.read_file(path)
            seen, description, meaning, error = normalize_sign(reading.code), reading.description, reading.meaning, None
            candidates = sign_from_description(reading)
        except AgentRunError as failure:
            seen, description, meaning, error, candidates = None, "", "", str(failure), []
        expected = expected_sign(path)
        by_description = candidates[0] if candidates else None
        rows.append({
            "file": path.name,
            "expected": expected,
            "seen": seen,
            "passed": seen == expected,
            "by_description": by_description,
            "by_description_top3": candidates,
            "passed_by_description": by_description == expected,
            "description": description,
            "meaning": meaning,
            "error": error,
            "latency_s": round(perf_counter() - started, 1),
        })
        console.print(f"{path.name}: code {seen}, from description {by_description}, expected {expected}")
    return rows


def main(
    images_dir: Annotated[Path, typer.Argument(help="Folder with photos named after the sign, e.g. B-25_2.jpg.")],
    model: Annotated[str | None, typer.Option("--model", "-m", help="Model profile that reads images.")] = None,
    results_dir: Annotated[Path, typer.Option(help="Where to save the result.")] = Path("benchmark/results"),
) -> None:
    """Print a table of recognized signs and save the run as `x-vision`."""
    settings = get_settings()
    reader = SignReader(settings, model)
    images = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    rows = asyncio.run(read_all(reader, images))
    table = Table("File", "Expected", "Code", "From description")
    for row in rows:
        table.add_row(row["file"], str(row["expected"]), str(row["seen"]), str(row["by_description"]))
    console.print(table)
    total = max(len(rows), 1)
    passed = sum(row["passed"] for row in rows)
    by_description = sum(row["passed_by_description"] for row in rows)
    in_top3 = sum(row["expected"] in row["by_description_top3"] for row in rows)
    console.print(f"x-vision {reader.profile_name}: code accuracy {passed / total:.3f} ({passed}/{len(rows)})")
    console.print(
        f"from description: accuracy {by_description / total:.3f} ({by_description}/{len(rows)}), "
        f"top 3 {in_top3 / total:.3f} ({in_top3}/{len(rows)})"
    )
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    output = results_dir / f"{stamp}__x-vision__{reader.profile_name}.json"
    record = {
        "stage": "x-vision",
        "profile": reader.profile_name,
        "prompt": reader.prompt_ref.model_dump(),
        "matcher": "search_signs",
        "rows": rows,
    }
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"Saved: {output}")


if __name__ == "__main__":
    typer.run(main)
