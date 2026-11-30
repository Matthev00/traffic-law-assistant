"""Download the legal acts used by RAG into data/corpus."""

from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console

from traffic_law_assistant.corpus.fetch import SyncStatus, sync_corpus

console = Console()


def main(
    corpus_dir: Annotated[Path, typer.Option(help="Where to save the acts.")] = Path("data/corpus"),
    force: Annotated[bool, typer.Option(help="Download again even if files exist.")] = False,
) -> None:
    """Fetch acts from the Sejm ELI API and update the manifest."""
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        result = sync_corpus(client, corpus_dir, force=force)
    for act_id, status in result.items():
        color = "red" if status is SyncStatus.MODIFIED else "green"
        console.print(f"{act_id}: [{color}]{status}[/]")
    if SyncStatus.MODIFIED in result.values():
        raise typer.Exit(code=1)


if __name__ == "__main__":
    typer.run(main)
