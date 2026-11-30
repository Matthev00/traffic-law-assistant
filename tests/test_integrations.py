"""Tests of the W&B logger, doctor and API with fakes."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from wandb.errors import UsageError

from traffic_law_assistant import api, tracing
from traffic_law_assistant.benchmark import wandb_logger
from traffic_law_assistant.benchmark.report import BenchmarkRun, QuestionResult, summarize
from traffic_law_assistant.config import Settings, WandbSettings
from traffic_law_assistant.doctor import CHECKS, run_checks
from traffic_law_assistant.schemas import AssistantResponse, PromptRef, TokenUsage, ToolCall, TrafficAnswer


def make_run() -> BenchmarkRun:
    rows = [QuestionResult(id="q1", question="Pytanie", reference="Wzorzec", answer="Odpowiedź", latency_s=1.5)]
    return BenchmarkRun(
        name="e0-bare__bielik-q4__p1__g1",
        stage="e0-bare",
        profile="bielik-q4",
        created_at="2026-10-30T12:00:00Z",
        config={"seed": 42},
        summary=summarize(rows),
        rows=rows,
    )


class FakeTracker:
    url = "https://example.test/run"

    def __init__(self) -> None:
        self.logged: dict = {}
        self.artifacts: list[FakeArtifact] = []

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def log(self, data: dict) -> None:
        self.logged = data

    def log_artifact(self, artifact: FakeArtifact) -> None:
        self.artifacts.append(artifact)


class FakeTable:
    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.rows: list[tuple] = []

    def add_data(self, *values: object) -> None:
        self.rows.append(values)


class FakeArtifact:
    def __init__(self, name: str, type: str) -> None:
        self.name = name
        self.type = type
        self.files: list[str] = []

    def add_file(self, path: str) -> None:
        self.files.append(path)


def test_log_run_sends_metrics_table_and_files(monkeypatch, tmp_path: Path) -> None:
    tracker = FakeTracker()
    init_kwargs: dict = {}

    def fake_init(**kwargs: object) -> FakeTracker:
        init_kwargs.update(kwargs)
        return tracker

    fake_wandb = SimpleNamespace(init=fake_init, Table=FakeTable, Artifact=FakeArtifact)
    monkeypatch.setattr(wandb_logger, "wandb", fake_wandb)

    url = wandb_logger.log_run(make_run(), WandbSettings(), [tmp_path / "run.json"])

    assert url == tracker.url
    assert init_kwargs["entity"] == "IDM-26Z"
    assert init_kwargs["group"] == "e0-bare"
    assert tracker.logged["accuracy"] == 0.0
    assert tracker.logged["questions"].rows[0][0] == "q1"
    assert tracker.artifacts[0].name == "e0-bare-bielik-q4-p1-g1"


def test_table_with_tool_calls_can_be_serialized(monkeypatch) -> None:
    call = ToolCall(name="find_offenses", args='{"description": "telefon"}', outcome="ok")
    run = make_run()
    rows = [run.rows[0].model_copy(update={"tool_calls": calls}) for calls in ([call], [])]
    tracker = FakeTracker()
    fake_wandb = SimpleNamespace(init=lambda **_: tracker, Table=FakeTable, Artifact=FakeArtifact)
    monkeypatch.setattr(wandb_logger, "wandb", fake_wandb)

    wandb_logger.log_run(run.model_copy(update={"rows": rows}), WandbSettings(), [])

    table = tracker.logged["questions"]
    json.dumps(table.rows)
    column = table.columns.index("tool_calls")
    assert json.loads(table.rows[0][column]) == [call.model_dump(mode="json")]
    assert table.rows[1][column] == "[]"


def test_tracing_is_off_unless_wandb_is_online(monkeypatch) -> None:
    monkeypatch.setattr(tracing.Agent, "instrument_all", lambda _: pytest.fail("tracing was enabled"))

    tracing.configure_tracing(WandbSettings(mode="disabled"))


def test_tracing_is_skipped_without_login(monkeypatch) -> None:
    def not_logged_in() -> None:
        raise UsageError("No API key configured.")

    monkeypatch.setattr(tracing.wandb, "Api", not_logged_in)
    monkeypatch.setattr(tracing.Agent, "instrument_all", lambda _: pytest.fail("tracing was enabled"))

    tracing.configure_tracing(WandbSettings(mode="online"))


def test_trace_headers_route_to_the_project() -> None:
    headers = tracing.build_headers("key", WandbSettings(entity="team", project="assistant"))

    assert headers == {"Authorization": "Basic YXBpOmtleQ==", "project_id": "team/assistant"}


@pytest.mark.anyio
async def test_agent_spans_include_tool_calls() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(TestModel())

    @agent.tool_plain
    def calculate_speeding(limit_kmh: int) -> str:
        return f"limit {limit_kmh}"

    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        await agent.run("Pytanie")
    finally:
        Agent.instrument_all(False)

    assert "execute_tool calculate_speeding" in [span.name for span in exporter.get_finished_spans()]


def test_doctor_reports_failures_without_stopping(monkeypatch, settings: Settings) -> None:
    def failing(_: Settings) -> str:
        raise RuntimeError("failure")

    monkeypatch.setitem(CHECKS, "Ollama", failing)
    monkeypatch.setitem(CHECKS, "Models", lambda _: "ok")
    monkeypatch.setitem(CHECKS, "Context window and RAM", lambda _: "ok")
    monkeypatch.setitem(CHECKS, "Qdrant", lambda _: "ok")
    monkeypatch.setitem(CHECKS, "Weights & Biases", lambda _: "ok")

    results = {result.name: result for result in run_checks(settings)}

    assert not results["Ollama"].ok
    assert results["Ollama"].detail == "failure"
    assert results["Prompts"].ok


class FakeAssistant:
    async def answer(self, question: str) -> AssistantResponse:
        return AssistantResponse(
            output=TrafficAnswer(status="answered", answer=f"Echo: {question}"),
            usage=TokenUsage(),
            latency_s=0.1,
            model_profile="bielik-q4",
            prompt=PromptRef(name="bare", version="v1", sha256="abc"),
        )


def test_api_answers_with_disclaimer(monkeypatch) -> None:
    created: list[str] = []

    def fake_build(_, mode: str) -> FakeAssistant:
        created.append(mode)
        return FakeAssistant()

    monkeypatch.setattr(api, "build_assistant", fake_build)

    with TestClient(api.app) as client:
        response = client.post("/ask", json={"question": "Co oznacza B-25?"})
        client.post("/ask", json={"question": "Co oznacza B-25?"})
        bare = client.post("/ask", json={"question": "Co oznacza B-25?", "mode": "e1"})

    assert response.status_code == 200
    assert response.json()["output"]["answer"] == "Echo: Co oznacza B-25?"
    assert response.json()["mode"] == "e3"
    assert bare.json()["mode"] == "e1"
    assert created == ["e3", "e1"]
    assert "not legal advice" in response.json()["disclaimer"]


def test_api_rejects_short_question_and_unknown_mode(monkeypatch) -> None:
    monkeypatch.setattr(api, "build_assistant", lambda *_: FakeAssistant())

    with TestClient(api.app) as client:
        assert client.post("/ask", json={"question": "?"}).status_code == 422
        assert client.post("/ask", json={"question": "Co oznacza B-25?", "mode": "e9"}).status_code == 422


def test_health_reports_degraded_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(api, "build_assistant", lambda *_: FakeAssistant())
    transport = httpx.MockTransport(lambda _: httpx.Response(503))
    real_client = httpx.AsyncClient
    monkeypatch.setattr(api.httpx, "AsyncClient", lambda: real_client(transport=transport))

    with TestClient(api.app) as client:
        body = client.get("/health").json()

    assert body == {"status": "degraded", "profile": "bielik-q4", "llm": False, "qdrant": False}
