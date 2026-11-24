"""Tests of settings and model profiles."""

from pathlib import Path

import pytest
from pydantic_ai import NativeOutput, PromptedOutput, ToolOutput

from traffic_law_assistant.agents.models import build_model_settings, build_output_spec
from traffic_law_assistant.config import (
    MODEL_PROFILES,
    AssistantSettings,
    BenchmarkSettings,
    LLMSettings,
    ModelProfile,
    PromptSettings,
    QdrantSettings,
    RagSettings,
    Settings,
    WandbSettings,
)

README = Path(__file__).parents[1] / "README.md"
SETTINGS_GROUPS = (
    LLMSettings,
    QdrantSettings,
    WandbSettings,
    BenchmarkSettings,
    PromptSettings,
    AssistantSettings,
    RagSettings,
)


def test_environment_selects_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROFILE", "qwen-9b-q4")

    settings = Settings()

    assert settings.profile().model == "qwen3.5:9b-q4_K_M"


def test_unknown_profile_is_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError, match="Unknown model profile"):
        settings.profile("gpt")


def test_secret_is_hidden_in_dump(settings: Settings) -> None:
    assert "ollama" not in str(settings.llm.model_dump())


def test_every_setting_is_documented_in_readme() -> None:
    readme = README.read_text(encoding="utf-8")
    names = [
        f"{group.model_config['env_prefix']}{field}".upper()
        for group in SETTINGS_GROUPS
        for field in group.model_fields
    ]
    assert [name for name in names if f"`{name}`" not in readme] == []


def test_every_profile_is_documented_in_readme() -> None:
    readme = README.read_text(encoding="utf-8")
    assert [name for name in MODEL_PROFILES if f"`{name}`" not in readme] == []


@pytest.mark.parametrize(
    ("mode", "spec_type"), [("tool", ToolOutput), ("native", NativeOutput), ("prompted", PromptedOutput)]
)
def test_output_mode_selects_spec(mode, spec_type) -> None:
    assert isinstance(build_output_spec(ModelProfile(model="m", output_mode=mode)), spec_type)


def test_reasoning_effort_is_sent_only_when_configured(settings: Settings) -> None:
    assert "openai_reasoning_effort" not in build_model_settings(ModelProfile(model="m"), settings)
    configured = build_model_settings(ModelProfile(model="m", reasoning_effort="none"), settings)
    assert configured["openai_reasoning_effort"] == "none"
