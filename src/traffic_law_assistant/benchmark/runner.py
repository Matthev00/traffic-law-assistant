"""Benchmark execution."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai.exceptions import AgentRunError

from traffic_law_assistant.agents.base import Assistant
from traffic_law_assistant.benchmark.dataset import GoldenQuestion, golden_hash, golden_label
from traffic_law_assistant.benchmark.provenance import git_commit, model_digest
from traffic_law_assistant.benchmark.report import BenchmarkRun, QuestionResult, summarize
from traffic_law_assistant.benchmark.scoring import cites_source, score_answer
from traffic_law_assistant.config import Settings

ProgressCallback = Callable[[QuestionResult], None]


def run_name(stage: str, profile: str, prompt_version: str, golden_path: Path) -> str:
    """Build a run name such as `e0-bare__bielik-q4__p1__g1`."""
    prompt = prompt_version.replace("v", "p")
    return f"{stage}__{profile}__{prompt}__{golden_label(golden_path)}"


def build_config(assistant: Assistant, settings: Settings, stage: str, golden_path: Path) -> dict[str, Any]:
    """Collect everything needed to reproduce a run."""
    base_url = settings.base_url(assistant.profile)
    config: dict[str, Any] = {
        "stage": stage,
        "profile": assistant.profile_name,
        "model": assistant.profile.model_dump(),
        "model_digest": model_digest(base_url, assistant.profile.model),
        "temperature": settings.llm.temperature,
        "seed": settings.llm.seed,
        "output_retries": settings.llm.output_retries,
        "prompt": assistant.prompt_ref.model_dump(),
        "golden": {"path": str(golden_path), "sha256": golden_hash(golden_path)},
        "git_commit": git_commit(),
    }
    retrieval = getattr(assistant, "retrieval_settings", None)
    if retrieval is not None:
        config["retrieval"] = retrieval
    tools = getattr(assistant, "tool_names", None)
    if tools is not None:
        config["tools"] = tools
        config["output_mode"] = getattr(assistant, "output_mode", assistant.profile.output_mode)
        config["run_limits"] = getattr(assistant, "run_limits", None)
    return config


async def score_question(assistant: Assistant, question: GoldenQuestion) -> QuestionResult:
    """Ask one question and score the answer."""
    result = QuestionResult(id=question.id, question=question.question, reference=question.answer)
    try:
        response = await assistant.answer(question.question)
    except AgentRunError as error:
        return result.model_copy(update={"error": str(error)})
    return result.model_copy(
        update={
            "answer": response.output.answer,
            "status": response.output.status,
            "points": response.output.points,
            "fine_pln": response.output.fine_pln,
            "citations": response.output.citations,
            "cites_source": cites_source(response.output.citations, question.source_ids),
            "passed": score_answer(response.output, question.expected),
            "latency_s": response.latency_s,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "requests": response.usage.requests,
            "tool_calls": response.tool_calls,
        }
    )


async def run_benchmark(
    assistant: Assistant,
    questions: Sequence[GoldenQuestion],
    settings: Settings,
    stage: str,
    golden_path: Path,
    on_result: ProgressCallback | None = None,
) -> BenchmarkRun:
    """Run all questions sequentially and aggregate the results."""
    rows: list[QuestionResult] = []
    for question in questions:
        result = await score_question(assistant, question)
        rows.append(result)
        if on_result:
            on_result(result)
    return BenchmarkRun(
        name=run_name(stage, assistant.profile_name, assistant.prompt_ref.version, golden_path),
        stage=stage,
        profile=assistant.profile_name,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        config=build_config(assistant, settings, stage, golden_path),
        summary=summarize(rows),
        rows=rows,
    )
