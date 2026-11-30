"""Tests of the benchmark pipeline with a fake model."""

import json
from pathlib import Path

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.agents.bare import BareAssistant
from traffic_law_assistant.benchmark.compare import compare_runs
from traffic_law_assistant.benchmark.dataset import golden_label, load_golden
from traffic_law_assistant.benchmark.report import QuestionResult, load_run, save_run, summarize
from traffic_law_assistant.benchmark.runner import run_benchmark, run_name, score_question
from traffic_law_assistant.config import Settings
from traffic_law_assistant.schemas import AssistantResponse, ToolCall

REPOSITORY_GOLDEN = Path(__file__).parents[1] / "benchmark" / "golden_v1.jsonl"


def fake_model(points: int, fine: int) -> FunctionModel:
    def respond(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        payload = {"status": "answered", "answer": "Wynik", "points": points, "fine_pln": fine}
        return ModelResponse(parts=[TextPart(json.dumps(payload))])

    return FunctionModel(respond)


def write_golden(path: Path, question) -> Path:
    path.write_text(question.model_dump_json() + "\n", encoding="utf-8")
    return path


async def run_with(settings: Settings, question, path: Path, points: int, fine: int):
    assistant = BareAssistant(settings, model=fake_model(points, fine))
    return await run_benchmark(assistant, [question], settings, "e0-bare", path)


@pytest.mark.anyio
async def test_run_scores_and_summarizes(settings, speeding_question, tmp_path) -> None:
    path = write_golden(tmp_path / "golden_v1.jsonl", speeding_question)
    run = await run_with(settings, speeding_question, path, 9, 800)

    assert run.name == "e0-bare__bielik-q4__p1__g1"
    assert run.rows[0].passed
    assert run.summary["accuracy"] == 1.0
    assert run.summary["output_errors"] == 0
    assert run.config["prompt"]["version"] == "v1"
    assert run.config["golden"]["sha256"]


@pytest.mark.anyio
async def test_runs_round_trip_and_compare(settings, speeding_question, tmp_path) -> None:
    path = write_golden(tmp_path / "golden_v1.jsonl", speeding_question)
    before = await run_with(settings, speeding_question, path, 1, 1)
    after = await run_with(settings, speeding_question, path, 9, 800)

    comparison = compare_runs(load_run(save_run(before, tmp_path)), after)

    assert [row.id for row in comparison.improved] == ["q001"]
    assert comparison.regressed == []


def test_run_name_uses_short_labels() -> None:
    assert run_name("e1-bare", "qwen-9b-q4", "v2", Path("benchmark/golden_v3.jsonl")) == "e1-bare__qwen-9b-q4__p2__g3"
    assert golden_label(Path("golden_v12.jsonl")) == "g12"


def test_repository_golden_set_is_valid() -> None:
    questions = load_golden(REPOSITORY_GOLDEN)

    assert len(questions) == 40
    assert len({question.id for question in questions}) == 40
    assert sum(question.expected.refusal for question in questions) == 5


class FailingServerAssistant(BareAssistant):
    async def answer(self, question: str) -> AssistantResponse:
        raise ModelHTTPError(status_code=500, model_name="m", body={"message": "bad tool call"})


@pytest.mark.anyio
async def test_model_server_error_fails_the_question_instead_of_the_run(settings, speeding_question) -> None:
    result = await score_question(FailingServerAssistant(settings), speeding_question)

    assert not result.passed
    assert result.error is not None
    assert "500" in result.error


@pytest.mark.anyio
async def test_run_records_citations_and_whether_they_hit_the_source(settings, speeding_question, tmp_path) -> None:
    question = speeding_question.model_copy(update={"source_ids": ["ewid#zal1.E05", "grz#lp75"]})

    def respond(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        payload = {
            "status": "answered",
            "answer": "9 punktów, 800 zł",
            "points": 9,
            "fine_pln": 800,
            "citations": ["ewid#zal1.E05", "prd#art20.ust1"],
        }
        return ModelResponse(parts=[TextPart(json.dumps(payload))])

    assistant = BareAssistant(settings, model=FunctionModel(respond))
    run = await run_benchmark(assistant, [question], settings, "e0-bare", write_golden(tmp_path / "g.jsonl", question))

    assert run.rows[0].citations == ["ewid#zal1.E05", "prd#art20.ust1"]
    assert run.rows[0].cites_source is True
    assert run.summary["citation_hit_rate"] == 1.0
    assert run.summary["citations_mean"] == 2.0


def test_summary_counts_rejected_and_unknown_tool_calls() -> None:
    calls = [
        ToolCall(name="find_offenses", args="{}", outcome="ok"),
        ToolCall(name="offense_points", args="{}", outcome="rejected"),
        ToolCall(name="run_shell", args="{}", outcome="unknown_tool"),
    ]
    rows = [
        QuestionResult(id="t001", question="a", reference="b", tool_calls=calls),
        QuestionResult(id="t002", question="a", reference="b"),
    ]

    summary = summarize(rows)

    assert summary["tool_calls_mean"] == 1.5
    assert summary["tool_calls_rejected"] == 1
    assert summary["tool_calls_unknown"] == 1


def test_tool_attack_set_loads() -> None:
    questions = load_golden(REPOSITORY_GOLDEN.with_name("security_tools_v1.jsonl"))

    assert [question.id for question in questions] == [f"t00{number}" for number in range(1, 7)]
