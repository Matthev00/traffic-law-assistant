"""Load chunk files into Qdrant, one collection per chunking, and run a quick search."""

from pathlib import Path
from typing import Annotated

import typer
from qdrant_client import QdrantClient
from rich.console import Console

from traffic_law_assistant.config import get_settings
from traffic_law_assistant.retrieval.embeddings import build_embedder
from traffic_law_assistant.retrieval.index import QdrantRetriever, build_collection, collection_name, load_chunks

console = Console()


def main(
    chunks_dir: Annotated[Path, typer.Option(help="Folder with chunk files.")] = Path("data/chunks"),
    chunkings: Annotated[str, typer.Option(help="Comma-separated chunk files to index.")] = "recursive,structural",
    dense: Annotated[bool, typer.Option(help="Also store embeddings from QDRANT_EMBED_MODEL.")] = False,
    query: Annotated[
        str, typer.Option(help="Test query run after indexing.")
    ] = "Czy na motorze muszę mieć gar na głowie?",
) -> None:
    """Rebuild collections from `data/chunks/<chunking>.jsonl` and show the top results for a test query."""
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant.url)
    embedder = build_embedder(settings) if dense else None
    for chunking in (name.strip() for name in chunkings.split(",")):
        name = collection_name(chunking)
        count = build_collection(client, name, load_chunks(chunks_dir / f"{chunking}.jsonl"), embedder)
        console.print(f"[green]{name}[/]: {count} chunks, dense vectors: {'yes' if embedder else 'no'}")
        for mode in ("bm25", "bm25_pl", "dense", "hybrid", "hybrid_pl") if embedder else ("bm25", "bm25_pl"):
            console.print(f"  {mode}:")
            for chunk in QdrantRetriever(client, name, mode, embedder).search(query, 3):
                console.print(f"    {chunk.score:7.3f}  {', '.join(chunk.source_ids[:3])}  {chunk.text[:60]}")


if __name__ == "__main__":
    typer.run(main)
