"""Command line interface."""

import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from pydantic_ai.exceptions import AgentRunError
from rich.console import Console
from rich.table import Table

from traffic_law_assistant.agents.factory import DEFAULT_STAGES, build_assistant, mode_for_stage
from traffic_law_assistant.agents.vision import SignReader, normalize_sign, question_with_sign
from traffic_law_assistant.benchmark.compare import compare_runs, print_comparison
from traffic_law_assistant.benchmark.dataset import GoldenQuestion, load_golden
from traffic_law_assistant.benchmark.report import QuestionResult, load_run, print_summary, save_run
from traffic_law_assistant.benchmark.runner import run_benchmark
from traffic_law_assistant.benchmark.wandb_logger import log_run
from traffic_law_assistant.config import MODEL_PROFILES, AssistantMode, Settings, get_settings
from traffic_law_assistant.corpus.citations import describe_source_id
from traffic_law_assistant.doctor import run_checks
from traffic_law_assistant.prompts.registry import register_new_prompts
from traffic_law_assistant.schemas import DISCLAIMER
from traffic_law_assistant.tracing import configure_tracing

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Run and compare benchmarks.")
prompts_app = typer.Typer(no_args_is_help=True, help="Prompt versioning.")
app.add_typer(eval_app, name="eval")
app.add_typer(prompts_app, name="prompts")
console = Console()

ProfileOption = Annotated[str | None, typer.Option("--model", "-m", help="Model profile.")]
ModeOption = Annotated[
    str | None,
    typer.Option(
        "--mode", help="e1 model alone, e2 with retrieval, e3 with retrieval and tools. Default: ASSISTANT_MODE."
    ),
]
MODES: tuple[AssistantMode, ...] = ("e1", "e2", "e3")
IMAGE_QUESTION = "Co oznacza ten znak i co grozi za niestosowanie się do niego?"


def parse_mode(value: str | None) -> AssistantMode | None:
    """Check the --mode value.

    >>> parse_mode("e2"), parse_mode(None)
    ('e2', None)
    """
    for mode in MODES:
        if value == mode:
            return mode
    if value is None:
        return None
    raise typer.BadParameter(f"Mode must be one of: {', '.join(MODES)}")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question; with --image it may be left out.")] = IMAGE_QUESTION,
    model: ProfileOption = None,
    mode: ModeOption = None,
    image: Annotated[Path | None, typer.Option(help="Photo of a road sign to recognize first.")] = None,
) -> None:
    """Ask the assistant a question, optionally about a photo of a road sign."""
    settings = get_settings()
    configure_tracing(settings.wandb)
    try:
        if image is not None:
            reading = asyncio.run(SignReader(settings, model).read_file(image))
            console.print(f"[cyan]Sign in the photo:[/] {normalize_sign(reading.code) or '?'} ({reading.description})")
            question = question_with_sign(question, reading)
        response = asyncio.run(
            build_assistant(settings, parse_mode(mode) or settings.assistant.mode, model).answer(question)
        )
    except AgentRunError as error:
        console.print(f"[red]The model returned no valid answer or the model server failed:[/] {error}")
        raise typer.Exit(code=1) from error
    console.print(response.output.answer)
    if response.output.points is not None:
        console.print(f"Points: {response.output.points}")
    if response.output.fine_pln is not None:
        console.print(f"Fine: {response.output.fine_pln} PLN")
    if response.output.citations:
        console.print(f"Citations: {'; '.join(describe_source_id(item) for item in response.output.citations)}")
    console.print(f"[dim]{response.model_profile} · {response.prompt.version} · {response.latency_s:.1f}s[/]")
    console.print(f"[dim]{DISCLAIMER}[/]")


@app.command()
def models() -> None:
    """List available model profiles."""
    table = Table("Profile", "Model", "Context", "Output")
    for name, profile in MODEL_PROFILES.items():
        table.add_row(name, profile.model, str(profile.context_window), profile.output_mode)
    console.print(table)


@app.command()
def doctor() -> None:
    """Check the environment."""
    results = run_checks(get_settings())
    table = Table("Check", "Result", "Details")
    for result in results:
        table.add_row(result.name, "[green]OK[/]" if result.ok else "[red]FAIL[/]", result.detail)
    console.print(table)
    if not all(result.ok for result in results):
        raise typer.Exit(code=1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API."""
    uvicorn.run("traffic_law_assistant.api:app", host=host, port=port)


def _show_progress(result: QuestionResult) -> None:
    outcome = "pass" if result.passed else "fail"
    console.print(f"[dim]{result.id}[/] {outcome} ({result.latency_s:.1f}s)")


def _run_profile(
    settings: Settings, profile: str, mode: AssistantMode, stage: str, golden: Path, questions: list[GoldenQuestion]
) -> None:
    assistant = build_assistant(settings, mode, profile)
    run = asyncio.run(run_benchmark(assistant, questions, settings, stage, golden, _show_progress))
    path = save_run(run, settings.benchmark.results_dir)
    print_summary(run, console)
    console.print(f"Saved: {path}")
    if settings.wandb.mode != "disabled":
        url = log_run(run, settings.wandb, [path, golden, assistant.prompt_path])
        console.print(f"W&B: {url}")


@eval_app.command("run")
def eval_run(
    models: Annotated[str | None, typer.Option(help="Comma-separated profiles.")] = None,
    stage: Annotated[
        str | None, typer.Option(help="Stage name, for example e2-structural; its prefix picks the mode.")
    ] = None,
    mode: ModeOption = None,
    limit: Annotated[int | None, typer.Option(help="Limit the number of questions.")] = None,
    golden: Annotated[Path | None, typer.Option(help="Golden set file.")] = None,
) -> None:
    """Run the benchmark on one or more profiles."""
    settings = get_settings()
    configure_tracing(settings.wandb)
    path = golden or settings.benchmark.golden_path
    questions = load_golden(path)[:limit]
    chosen = parse_mode(mode) or mode_for_stage(stage, settings.assistant.mode)
    name = stage or DEFAULT_STAGES[chosen]
    console.print(f"[dim]Mode {chosen}, stage {name}[/]")
    for profile in (models or settings.llm.profile).split(","):
        _run_profile(settings, profile.strip(), chosen, name, path, questions)


@eval_app.command("compare")
def eval_compare(before: Path, after: Path) -> None:
    """Show questions whose outcome changed between two runs."""
    print_comparison(compare_runs(load_run(before), load_run(after)), console)


@prompts_app.command("register")
def prompts_register() -> None:
    """Register new prompt versions."""
    added = register_new_prompts()
    console.print(", ".join(added) or "No new versions.")
