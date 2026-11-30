"""Ask again only the questions that ended with an error in a saved run, and save the merged run as `<stage>-retry`.

Questions without an error keep their result: the retry code changes nothing for them, because the first model
call is the same as before. Retrieval settings must match the saved run, otherwise the merge would mix setups.
"""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from traffic_law_assistant.agents.factory import build_assistant
from traffic_law_assistant.benchmark.dataset import golden_hash, load_golden
from traffic_law_assistant.benchmark.report import BenchmarkRun, load_run, print_summary, save_run, summarize
from traffic_law_assistant.benchmark.runner import build_config, score_question
from traffic_law_assistant.config import AssistantMode, get_settings

console = Console()


def mode_of(run: BenchmarkRun) -> AssistantMode:
    """Read which assistant made a run from its config."""
    if "tools" in run.config:
        return "e3"
    if "retrieval" in run.config:
        return "e2"
    return "e1"


async def rerun(run_path: Path, results_dir: Path) -> Path:
    """Repeat the failed questions of a run and save the merged result."""
    settings = get_settings()
    run = load_run(run_path)
    golden = Path(run.config["golden"]["path"])
    if golden_hash(golden) != run.config["golden"]["sha256"]:
        raise typer.BadParameter(f"{golden} changed since the run")
    assistant = build_assistant(settings, mode_of(run), run.profile)
    if getattr(assistant, "retrieval_settings", None) != run.config.get("retrieval"):
        raise typer.BadParameter("Retrieval settings differ from the run; set the same QDRANT_* variables")
    questions = {question.id: question for question in load_golden(golden)}
    failed = [row.id for row in run.rows if row.error is not None]
    console.print(f"{run.name}: repeating {len(failed)} questions: {', '.join(failed)}")
    rows = []
    for row in run.rows:
        if row.error is None:
            rows.append(row)
            continue
        result = await score_question(assistant, questions[row.id])
        console.print(f"{row.id} {'pass' if result.passed else 'fail'}{' (error)' if result.error else ''}")
        rows.append(result)
    stage = f"{run.stage}-retry"
    config = build_config(assistant, settings, stage, golden) | {"rerun_of": run.name, "rerun_ids": failed}
    merged = BenchmarkRun(
        name=run.name.replace(run.stage, stage, 1),
        stage=stage,
        profile=run.profile,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        config=config,
        summary=summarize(rows),
        rows=rows,
    )
    print_summary(merged, console)
    return save_run(merged, results_dir)


def main(
    run_path: Annotated[Path, typer.Argument(help="Saved run JSON from benchmark/results.")],
    results_dir: Annotated[Path, typer.Option(help="Where to save the merged run.")] = Path("benchmark/results"),
) -> None:
    """Repeat the questions that failed with an error and save the merged run."""
    console.print(f"Saved: {asyncio.run(rerun(run_path, results_dir))}")


if __name__ == "__main__":
    typer.run(main)
