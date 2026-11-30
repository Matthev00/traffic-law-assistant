"""Compare chunkings and search modes by search quality alone: recall@k and MRR on the golden set, without the LLM."""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, cast

import typer
import wandb
from rich.console import Console
from rich.table import Table

from traffic_law_assistant.benchmark.dataset import load_golden
from traffic_law_assistant.benchmark.retrieval import RetrievalCase, is_hit, summarize_retrieval
from traffic_law_assistant.config import SearchMode, get_settings
from traffic_law_assistant.retrieval.embeddings import build_embedder
from traffic_law_assistant.retrieval.index import (
    QdrantRetriever,
    collection_name,
    load_chunks,
    qdrant_client,
    uses_dense,
)

console = Console()


def main(
    chunkings: Annotated[str, typer.Option(help="Comma-separated chunkings to compare.")] = "recursive,structural",
    searches: Annotated[
        str, typer.Option(help="Comma-separated search modes: bm25, bm25_pl, dense, hybrid, hybrid_pl.")
    ] = "bm25,bm25_pl",
    ks: Annotated[str, typer.Option(help="Comma-separated k values.")] = "1,3,5,10",
    chunks_dir: Annotated[Path, typer.Option(help="Folder with chunk files (to know which acts are indexed).")] = Path(
        "data/chunks"
    ),
    golden: Annotated[Path, typer.Option(help="Golden set file.")] = Path("benchmark/golden_v1.jsonl"),
    show_misses: Annotated[bool, typer.Option(help="List questions whose expected place is not in the top 5.")] = False,
    filters: Annotated[str, typer.Option(help="Sign filter settings to compare: off, on or off,on.")] = "off",
    log_wandb: Annotated[bool, typer.Option("--wandb", help="Also send the table to W&B as one run.")] = False,
) -> None:
    """Search every golden question for each chunking and search mode and print a comparison table."""
    settings = get_settings()
    client = qdrant_client(settings.qdrant.url)
    modes = [cast(SearchMode, mode.strip()) for mode in searches.split(",")]
    embedder = build_embedder(settings) if any(uses_dense(mode) for mode in modes) else None
    questions = load_golden(golden)
    k_values = [int(value) for value in ks.split(",")]
    columns = [
        "Chunking",
        "Search",
        "Sign filter",
        "Questions",
        *[f"recall@{k}" for k in k_values],
        "MRR",
        "chars@5",
        "chars@10",
    ]
    table = Table(*columns)
    rows: list[Iterable[Any]] = []
    for chunking in (name.strip() for name in chunkings.split(",")):
        indexed_ids = {
            source_id for chunk in load_chunks(chunks_dir / f"{chunking}.jsonl") for source_id in chunk["source_ids"]
        }
        for mode, sign_filter in ((mode, flag == "on") for mode in modes for flag in filters.split(",")):
            retriever = QdrantRetriever(client, collection_name(chunking), mode, embedder, sign_filter)
            cases: list[RetrievalCase] = []
            context_5: list[int] = []
            context_10: list[int] = []
            for question in questions:
                found = retriever.search(question.question, max(k_values))
                expected = [place for place in question.source_ids if is_hit(indexed_ids, place)]
                case = RetrievalCase(expected, [c.source_ids for c in found])
                cases.append(case)
                context_5.append(sum(len(chunk.text) for chunk in found[:5]))
                context_10.append(sum(len(chunk.text) for chunk in found[:10]))
                missed = [place for place in case.expected if not any(is_hit(ids, place) for ids in case.ranked[:5])]
                if show_misses and missed:
                    console.print(
                        f"[yellow]{chunking}/{mode} {question.id}[/] missing {', '.join(missed)}: {question.question}"
                    )
            summary = summarize_retrieval(cases, k_values)
            row: list[str | float | int] = [
                chunking,
                mode,
                "on" if sign_filter else "off",
                int(summary["retrieval_n"]),
                *[round(summary[f"recall@{k}"], 3) for k in k_values],
                round(summary["mrr"], 3),
                sum(context_5) // len(context_5),
                sum(context_10) // len(context_10),
            ]
            rows.append(row)
            table.add_row(*(f"{value:.2f}" if isinstance(value, float) else str(value) for value in row))
    console.print(table)
    if log_wandb:
        with wandb.init(
            entity=settings.wandb.entity,
            project=settings.wandb.project,
            name=f"e2-retrieval__{golden.stem.removeprefix('golden_')}",
            group="e2-retrieval",
            job_type="retrieval",
            config={"golden": str(golden), "chunkings": chunkings, "searches": searches, "filters": filters, "ks": ks},
            mode=settings.wandb.mode,
        ) as tracker:
            wandb_columns: list[str | int] = [*columns]
            tracker.log({"retrieval": wandb.Table(columns=wandb_columns, data=rows)})
            console.print(f"W&B: {tracker.url}")


if __name__ == "__main__":
    typer.run(main)
