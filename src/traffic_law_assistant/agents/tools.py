"""Stage E3 assistant: retrieval like E2, plus tariff tools that compute points and fines."""

from pydantic_ai.models import Model

from traffic_law_assistant.agents.rag import RagAssistant
from traffic_law_assistant.agents.tariff_tools import TOOL_NAMES, register_tariff_tools
from traffic_law_assistant.config import Settings
from traffic_law_assistant.retrieval.index import Retriever

PROMPT_NAME = "rag_tools"


class ToolAssistant(RagAssistant):
    """Assistant that reads the retrieved fragments and asks the tariff tools for every number."""

    prompt_name = PROMPT_NAME

    def __init__(
        self,
        settings: Settings,
        profile_name: str | None = None,
        model: Model | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        super().__init__(settings, profile_name, model, retriever)
        register_tariff_tools(self._agent)
        self.tool_names = list(TOOL_NAMES)
