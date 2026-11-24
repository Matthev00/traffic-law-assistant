"""Shared test fixtures."""

import os

import pytest

from traffic_law_assistant.benchmark.dataset import Expected, GoldenQuestion
from traffic_law_assistant.config import Settings
from traffic_law_assistant.schemas import AnswerStatus, TrafficAnswer

SETTINGS_PREFIXES = ("LLM_", "QDRANT_", "BENCHMARK_", "PROMPT_", "ASSISTANT_", "RAG_")


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep tests independent from the developer's `.env`, exported variables and W&B account."""
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
    for name in [name for name in os.environ if name.startswith(SETTINGS_PREFIXES)]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def settings() -> Settings:
    """Return default settings."""
    return Settings()


@pytest.fixture
def speeding_question() -> GoldenQuestion:
    """Return a numeric benchmark question."""
    return GoldenQuestion(
        id="q001",
        question="Jechałem 87 km/h w terenie zabudowanym. Ile punktów i jaki mandat?",
        answer="9 punktów, 800 zł",
        expected=Expected(points=9, fine_pln=800),
    )


def make_answer(
    text: str = "Odpowiedź",
    status: AnswerStatus = AnswerStatus.ANSWERED,
    points: int | None = None,
    fine_pln: int | None = None,
) -> TrafficAnswer:
    """Build a model answer for tests."""
    return TrafficAnswer(status=status, answer=text, points=points, fine_pln=fine_pln)
