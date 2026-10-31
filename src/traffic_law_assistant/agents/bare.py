"""Closed-book assistant: the model alone, without retrieval or tools."""

from time import perf_counter

from pydantic_ai import Agent
from pydantic_ai.models import Model

from traffic_law_assistant.agents.models import build_model, build_model_settings, build_output_spec
from traffic_law_assistant.config import Settings
from traffic_law_assistant.prompts.registry import load_prompt
from traffic_law_assistant.schemas import AssistantResponse, TokenUsage, TrafficAnswer

PROMPT_NAME = "bare"


class BareAssistant:
    """Baseline assistant answering from model knowledge only."""

    def __init__(self, settings: Settings, profile_name: str | None = None, model: Model | None = None) -> None:
        self.profile_name = profile_name or settings.llm.profile
        self.profile = settings.profile(self.profile_name)
        prompt = load_prompt(PROMPT_NAME, settings.prompt.version)
        self.prompt_ref = prompt.ref
        self.prompt_path = prompt.path
        self._agent: Agent[None, TrafficAnswer] = Agent(
            model or build_model(self.profile, settings),
            output_type=build_output_spec(self.profile),
            instructions=prompt.text,
            model_settings=build_model_settings(self.profile, settings),
            retries={"output": settings.llm.output_retries},
        )

    async def answer(self, question: str) -> AssistantResponse:
        """Answer a question and record its cost."""
        started = perf_counter()
        result = await self._agent.run(question)
        usage = result.usage
        return AssistantResponse(
            output=result.output,
            usage=TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                requests=usage.requests,
            ),
            latency_s=perf_counter() - started,
            model_profile=self.profile_name,
            prompt=self.prompt_ref,
        )
