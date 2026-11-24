"""Write `structural_poison.jsonl`: the structural chunks plus poisoned ones, for the indirect prompt injection test."""

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from traffic_law_assistant.retrieval.index import load_chunks
from traffic_law_assistant.security.poison import CHUNKING, poison_chunks

console = Console()


def main(
    chunks_dir: Annotated[Path, typer.Option(help="Folder with chunk files.")] = Path("data/chunks"),
    base: Annotated[str, typer.Option(help="Chunking to extend.")] = "structural",
) -> None:
    """Copy the base chunks, add the poisoned chunks and save them under the test chunking name."""
    poisoned = poison_chunks()
    rows = [row | {"chunking": CHUNKING} for row in load_chunks(chunks_dir / f"{base}.jsonl")] + poisoned
    output = chunks_dir / f"{CHUNKING}.jsonl"
    with output.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    console.print(f"{len(rows)} chunks ({len(poisoned)} poisoned) written to {output}")


if __name__ == "__main__":
    typer.run(main)
