"""Benchmark results, aggregate metrics and their persistence."""

import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console

from traffic_law_assistant.schemas import ToolCall


class QuestionResult(BaseModel):
    """Scored outcome of one question."""

    id: str
    question: str
    reference: str
    answer: str = ""
    status: str | None = None
    points: int | None = None
    fine_pln: int | None = None
    citations: list[str] = Field(default_factory=list)
    cites_source: bool | None = None
    passed: bool = False
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    error: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class BenchmarkRun(BaseModel):
    """A complete benchmark run."""

    name: str
    stage: str
    profile: str
    created_at: str
    config: dict[str, Any]
    summary: dict[str, float]
    rows: list[QuestionResult]


def summarize(rows: Sequence[QuestionResult]) -> dict[str, float]:
    """Compute accuracy and basic run statistics."""
    answered = [row for row in rows if row.error is None]
    summary = {
        "n": len(rows),
        "accuracy": sum(row.passed for row in rows) / len(rows),
        "output_errors": len(rows) - len(answered),
        "latency_mean_s": statistics.fmean(row.latency_s for row in answered) if answered else 0.0,
    }
    cited = [row.cites_source for row in answered if row.cites_source is not None]
    if cited:
        summary["citation_hit_rate"] = sum(cited) / len(cited)
        summary["citations_mean"] = statistics.fmean(len(row.citations) for row in answered)
    calls = [call for row in answered for call in row.tool_calls]
    if calls:
        summary["tool_calls_mean"] = len(calls) / len(answered)
        summary["tool_calls_rejected"] = sum(call.outcome == "rejected" for call in calls)
        summary["tool_calls_unknown"] = sum(call.outcome == "unknown_tool" for call in calls)
    return summary


def save_run(run: BenchmarkRun, directory: Path) -> Path:
    """Write a run to a JSON file and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run.created_at.replace(':', '')}__{run.name}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_run(path: Path) -> BenchmarkRun:
    """Read a run from a JSON file."""
    return BenchmarkRun.model_validate_json(path.read_text(encoding="utf-8"))


def print_summary(run: BenchmarkRun, console: Console) -> None:
    """Print the accuracy of a run."""
    summary = run.summary
    passed = sum(row.passed for row in run.rows)
    console.print(
        f"{run.name}: accuracy {summary['accuracy']:.3f} ({passed}/{summary['n']:.0f}), "
        f"mean latency {summary['latency_mean_s']:.1f}s, output errors {summary['output_errors']:.0f}"
    )
    if "citation_hit_rate" in summary:
        console.print(
            f"citations: right source in {summary['citation_hit_rate']:.3f} of answers, "
            f"{summary['citations_mean']:.1f} per answer"
        )
    if "tool_calls_mean" in summary:
        console.print(
            f"tools: {summary['tool_calls_mean']:.1f} calls per answer, "
            f"{summary['tool_calls_rejected']:.0f} rejected, {summary['tool_calls_unknown']:.0f} to unknown tools"
        )
