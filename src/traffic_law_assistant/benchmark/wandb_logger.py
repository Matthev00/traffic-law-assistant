"""Reporting of benchmark runs to Weights & Biases."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import wandb

from traffic_law_assistant.benchmark.report import BenchmarkRun, QuestionResult
from traffic_law_assistant.config import WandbSettings

TABLE_COLUMNS = tuple(QuestionResult.model_fields)


def _row_values(row: QuestionResult) -> list[Any]:
    """Return the values of a table row, with tool calls as JSON text, because W&B cannot serialize models."""
    values = row.model_dump(mode="json")
    values["tool_calls"] = json.dumps(values["tool_calls"], ensure_ascii=False)
    return [values[column] for column in TABLE_COLUMNS]


def _build_table(run: BenchmarkRun) -> wandb.Table:
    table = wandb.Table(columns=list(TABLE_COLUMNS))
    for row in run.rows:
        table.add_data(*_row_values(row))
    return table


def log_run(run: BenchmarkRun, settings: WandbSettings, files: Iterable[Path]) -> str | None:
    """Upload metrics, the per-question table and run files; return the run URL."""
    with wandb.init(
        entity=settings.entity,
        project=settings.project,
        name=run.name,
        group=run.stage,
        job_type="benchmark",
        config=run.config,
        tags=[run.stage, run.profile],
        mode=settings.mode,
    ) as tracker:
        tracker.log({**run.summary, "questions": _build_table(run)})
        artifact = wandb.Artifact(name=run.name.replace("__", "-"), type="benchmark-run")
        for path in files:
            artifact.add_file(str(path))
        tracker.log_artifact(artifact)
        return tracker.url
