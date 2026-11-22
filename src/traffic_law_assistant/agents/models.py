"""Translate model profiles into Pydantic AI objects."""

from pydantic_ai import NativeOutput, PromptedOutput, ToolOutput
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from traffic_law_assistant.config import ModelProfile, Settings
from traffic_law_assistant.schemas import TrafficAnswer

OUTPUT_TOOL_NAME = "final_result"
OutputSpec = ToolOutput[TrafficAnswer] | NativeOutput[TrafficAnswer] | PromptedOutput[TrafficAnswer]


def build_model(profile: ModelProfile, settings: Settings) -> OpenAIChatModel:
    """Create a chat model for a profile."""
    provider = OpenAIProvider(
        base_url=settings.base_url(profile),
        api_key=settings.llm.api_key.get_secret_value(),
    )
    return OpenAIChatModel(profile.model, provider=provider)


def build_model_settings(profile: ModelProfile, settings: Settings) -> OpenAIChatModelSettings:
    """Create generation settings for a profile."""
    model_settings = OpenAIChatModelSettings(
        temperature=settings.llm.temperature,
        seed=settings.llm.seed,
        timeout=settings.llm.timeout_s,
    )
    if profile.reasoning_effort is not None:
        model_settings["openai_reasoning_effort"] = profile.reasoning_effort
    return model_settings


def build_output_spec(profile: ModelProfile) -> OutputSpec:
    """Select how structured output is obtained from a profile."""
    match profile.output_mode:
        case "tool":
            return ToolOutput(TrafficAnswer, name=OUTPUT_TOOL_NAME)
        case "native":
            return NativeOutput(TrafficAnswer)
        case "prompted":
            return PromptedOutput(TrafficAnswer)
