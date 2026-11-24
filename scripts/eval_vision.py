"""Measure how often the model reads the right road sign code from photos named after the sign (`B-25.jpg`)."""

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

from traffic_law_assistant.agents.vision import IMAGE_SUFFIXES, SignReader, expected_sign, normalize_sign
from traffic_law_assistant.config import get_settings

console = Console()


async def read_all(reader: SignReader, images: list[Path]) -> list[dict]:
    """Read every photo and compare the code with the file name."""
    rows = []
    for path in images:
        started = perf_counter()
        try:
            reading = await reader.read_file(path)
            seen, description, error = normalize_sign(reading.code), reading.description, None
        except AgentRunError as failure:
            seen, description, error = None, "", str(failure)
        expected = expected_sign(path)
        rows.append({
            "file": path.name,
            "expected": expected,
            "seen": seen,
            "passed": seen == expected,
            "description": description,
            "error": error,
            "latency_s": round(perf_counter() - started, 1),
        })
        console.print(f"{path.name}: {'pass' if seen == expected else 'fail'} (seen {seen})")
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
    table = Table("File", "Expected", "Seen", "Result")
    for row in rows:
        table.add_row(row["file"], str(row["expected"]), str(row["seen"]), "pass" if row["passed"] else "fail")
    console.print(table)
    passed = sum(row["passed"] for row in rows)
    console.print(f"x-vision {reader.profile_name}: accuracy {passed / max(len(rows), 1):.3f} ({passed}/{len(rows)})")
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    output = results_dir / f"{stamp}__x-vision__{reader.profile_name}.json"
    record = {
        "stage": "x-vision",
        "profile": reader.profile_name,
        "prompt": reader.prompt_ref.model_dump(),
        "rows": rows,
    }
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"Saved: {output}")


if __name__ == "__main__":
    typer.run(main)
