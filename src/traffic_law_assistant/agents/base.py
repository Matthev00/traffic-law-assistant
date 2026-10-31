"""Interface implemented by every assistant variant."""

from typing import Protocol

from traffic_law_assistant.config import ModelProfile
from traffic_law_assistant.schemas import AssistantResponse, PromptRef


class Assistant(Protocol):
    """Answers a traffic law question."""

    profile_name: str
    profile: ModelProfile
    prompt_ref: PromptRef

    async def answer(self, question: str) -> AssistantResponse:
        """Answer a single question."""
        ...
