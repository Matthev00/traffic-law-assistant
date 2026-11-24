"""Stage E3 assistant: retrieval like E2, plus tariff tools that compute points and fines."""

from pydantic_ai import AgentRunResult, ToolOutput
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from traffic_law_assistant.agents.models import OUTPUT_TOOL_NAME, OutputSpec
from traffic_law_assistant.agents.rag import RagAssistant
from traffic_law_assistant.agents.tariff_tools import TOOL_NAMES, register_tariff_tools
from traffic_law_assistant.config import ModelProfile, Settings
from traffic_law_assistant.retrieval.index import Retriever
from traffic_law_assistant.schemas import TrafficAnswer

PROMPT_NAME = "rag_tools"
REQUEST_LIMIT = 8
SERVER_ERROR_RETRIES = 2
SERVER_ERROR_STATUS = 500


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
        self.seed = settings.llm.seed
        self.run_limits = {"request_limit": REQUEST_LIMIT, "server_error_retries": SERVER_ERROR_RETRIES}

    async def run_agent(self, prompt: str) -> AgentRunResult[TrafficAnswer]:
        """Ask the model, with at most `REQUEST_LIMIT` model calls per question.

        A local server sometimes fails to read a tool call the model wrote (HTTP 500). With a fixed seed the
        model would write the same call again, so each retry uses the next seed.
        """
        limits = UsageLimits(request_limit=REQUEST_LIMIT)
        for attempt in range(SERVER_ERROR_RETRIES + 1):
            try:
                if attempt == 0:
                    return await self._agent.run(prompt, usage_limits=limits)
                return await self._agent.run(prompt, usage_limits=limits, model_settings={"seed": self.seed + attempt})
            except ModelHTTPError as error:
                if error.status_code < SERVER_ERROR_STATUS or attempt == SERVER_ERROR_RETRIES:
                    raise
        raise AssertionError

    def output_spec(self, profile: ModelProfile) -> OutputSpec:
        """Take the answer through a tool, so that it is one more tool next to the tariff tools."""
        return ToolOutput(TrafficAnswer, name=OUTPUT_TOOL_NAME)
