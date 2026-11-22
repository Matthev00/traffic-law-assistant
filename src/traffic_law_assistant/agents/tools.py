"""Stage E3 assistant: retrieval like E2, plus tariff tools that compute points and fines."""

from pydantic_ai import ToolOutput
from pydantic_ai.models import Model

from traffic_law_assistant.agents.models import OUTPUT_TOOL_NAME, OutputSpec
from traffic_law_assistant.agents.rag import RagAssistant
from traffic_law_assistant.agents.tariff_tools import TOOL_NAMES, register_tariff_tools
from traffic_law_assistant.config import ModelProfile, Settings
from traffic_law_assistant.retrieval.index import Retriever
from traffic_law_assistant.schemas import TrafficAnswer

PROMPT_NAME = "rag_tools"


class ToolAssistant(RagAssistant):
    """Assistant that reads the retrieved fragments and asks the tariff tools for every number.

    The answer always comes through the `final_result` tool, whatever the profile says: with an answer written
    as JSON text the model tends to write it at once and skip the tariff tools.
    """

    prompt_name = PROMPT_NAME
    output_mode = "tool"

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

    def output_spec(self, profile: ModelProfile) -> OutputSpec:
        """Take the answer through a tool, so that it is one more tool next to the tariff tools."""
        return ToolOutput(TrafficAnswer, name=OUTPUT_TOOL_NAME)
