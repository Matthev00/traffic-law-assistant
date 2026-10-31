"""Paired comparison of two benchmark runs."""

from dataclasses import dataclass

from rich.console import Console
from rich.table import Table

from traffic_law_assistant.benchmark.report import BenchmarkRun, QuestionResult


@dataclass(frozen=True)
class Comparison:
    """Questions that changed between two runs on the same set."""

    improved: list[QuestionResult]
    regressed: list[QuestionResult]
    shared: int


def compare_runs(before: BenchmarkRun, after: BenchmarkRun) -> Comparison:
    """Pair rows by question id and list the questions that flipped."""
    after_rows = {row.id: row for row in after.rows}
    pairs = [(row, after_rows[row.id]) for row in before.rows if row.id in after_rows]
    return Comparison(
        improved=[new for old, new in pairs if new.passed and not old.passed],
        regressed=[new for old, new in pairs if old.passed and not new.passed],
        shared=len(pairs),
    )


def print_comparison(comparison: Comparison, console: Console) -> None:
    """Print improved and regressed questions."""
    table = Table("Direction", "Id", "Question", title=f"Changes across {comparison.shared} shared questions")
    for label, rows in (("improved", comparison.improved), ("regressed", comparison.regressed)):
        for row in rows:
            table.add_row(label, row.id, row.question)
    console.print(table)
    console.print(f"improved: {len(comparison.improved)}, regressed: {len(comparison.regressed)}")
