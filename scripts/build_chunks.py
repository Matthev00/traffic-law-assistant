"""Parse the downloaded acts, chunk them and check that golden source ids are covered."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from traffic_law_assistant.benchmark.dataset import load_golden
from traffic_law_assistant.benchmark.retrieval import covers
from traffic_law_assistant.corpus.chunking import Chunk, recursive_chunks, structural_chunks
from traffic_law_assistant.corpus.fetch import ACTS, ActSource, load_manifest
from traffic_law_assistant.corpus.parser import parse_act_html
from traffic_law_assistant.corpus.pdf import pdf_body_text
from traffic_law_assistant.corpus.text_parser import parse_act_text
from traffic_law_assistant.corpus.units import LegalUnit, UnitType

console = Console()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def parse_act(path: Path, act: ActSource) -> list[LegalUnit]:
    """Parse one downloaded act with the parser that fits its file type."""
    if path.suffix == ".html":
        return parse_act_html(path.read_text(encoding="utf-8"), act.act_id, act.title, act.with_signs)
    top_kind = UnitType.SECTION if act.uses_sections else UnitType.ARTICLE
    return parse_act_text(pdf_body_text(path, act.min_font_size), act.act_id, act.title, act.with_signs, top_kind)


def missing_ids(expected: list[str], chunks: list[Chunk]) -> list[str]:
    """Return expected ids that no chunk covers."""
    chunk_ids = {source_id for chunk in chunks for source_id in chunk.source_ids}
    return [source_id for source_id in expected if not any(covers(chunk_id, source_id) for chunk_id in chunk_ids)]


def main(
    corpus_dir: Annotated[Path, typer.Option(help="Folder with downloaded acts.")] = Path("data/corpus"),
    out_dir: Annotated[Path, typer.Option(help="Where to write units and chunks.")] = Path("data/chunks"),
    golden: Annotated[Path, typer.Option(help="Golden set file.")] = Path("benchmark/golden_v1.jsonl"),
) -> None:
    """Parse downloaded acts into units, build both chunkings and report golden coverage."""
    manifest = load_manifest(corpus_dir)
    units: list[LegalUnit] = []
    for act in ACTS:
        entry = manifest.get(act.act_id)
        if entry is None or not (corpus_dir / entry["file"]).exists():
            console.print(f"{act.act_id}: [yellow]not downloaded, run scripts/fetch_corpus.py[/]")
            continue
        act_units = parse_act(corpus_dir / entry["file"], act)
        console.print(
            f"{act.act_id}: {len(act_units)} units from {entry['file']} ({entry.get('text_kind', 'official')})"
        )
        units.extend(act_units)
    acts = sorted({unit.act_id for unit in units})
    chunkings = {
        "recursive": [chunk for act_id in acts for chunk in recursive_chunks([u for u in units if u.act_id == act_id])],
        "structural": [
            chunk for act_id in acts for chunk in structural_chunks([u for u in units if u.act_id == act_id])
        ],
    }
    write_jsonl(out_dir / "units.jsonl", [asdict(unit) | {"source_ids": unit.source_ids} for unit in units])
    for name, chunks in chunkings.items():
        write_jsonl(out_dir / f"{name}.jsonl", [asdict(chunk) for chunk in chunks])
    expected = sorted({
        source_id
        for question in load_golden(golden)
        for source_id in question.source_ids
        if source_id.split("#")[0] in acts
    })
    table = Table("Chunking", "Chunks", "Mean chars", "Max chars", "Golden ids covered", "Missing")
    for name, chunks in chunkings.items():
        lengths = [len(chunk.text) for chunk in chunks]
        missing = missing_ids(expected, chunks)
        table.add_row(
            name,
            str(len(chunks)),
            str(sum(lengths) // max(len(lengths), 1)),
            str(max(lengths, default=0)),
            f"{len(expected) - len(missing)}/{len(expected)}",
            ", ".join(missing) or "-",
        )
    console.print(f"units: {len(units)} from {', '.join(acts)}; files in {out_dir}")
    console.print(table)


if __name__ == "__main__":
    typer.run(main)
