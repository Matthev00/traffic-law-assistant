"""Stage E3 assistant: retrieval like E2, plus tariff tools that compute points and fines."""

import re

from pydantic_ai import ToolOutput, capture_run_messages
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from traffic_law_assistant.agents.guarded_tools import ToolGuard
from traffic_law_assistant.agents.models import OUTPUT_TOOL_NAME, OutputSpec
from traffic_law_assistant.agents.rag import AgentAnswer, RagAssistant, token_usage
from traffic_law_assistant.agents.sign_tools import SIGN_TOOL_NAME, register_sign_tool
from traffic_law_assistant.agents.tariff_tools import TOOL_NAMES, register_tariff_tools
from traffic_law_assistant.config import ModelProfile, Settings
from traffic_law_assistant.retrieval.index import Retriever
from traffic_law_assistant.schemas import AnswerStatus, TokenUsage, TrafficAnswer

PROMPT_NAME = "rag_tools"
REQUEST_LIMIT = 8
SERVER_ERROR_RETRIES = 2
SERVER_ERROR_STATUS = 500
CITATION_PATTERN = re.compile(r"\b[a-z]+#[\w.\-]+")


def text_answer(messages: list[ModelMessage]) -> AgentAnswer | None:
    """Keep the last plain text of a run in which the model never filled the answer tool.

    Small models sometimes write a correct answer, or a refusal, as plain text and repeat it after every request
    to use the tool. Losing it would count as an error, so it becomes the answer, with the addresses it quotes.
    """
    responses = [message for message in messages if isinstance(message, ModelResponse)]
    texts = [
        part.content.strip()
        for response in responses
        for part in response.parts
        if isinstance(part, TextPart) and part.content.strip()
    ]
    if not texts:
        return None
    citations = [address.rstrip(".") for address in CITATION_PATTERN.findall(texts[-1])]
    output = TrafficAnswer(status=AnswerStatus.ANSWERED, answer=texts[-1], citations=list(dict.fromkeys(citations)))
    usage = TokenUsage(
        input_tokens=sum(response.usage.input_tokens for response in responses),
        output_tokens=sum(response.usage.output_tokens for response in responses),
        requests=len(responses),
    )
    return AgentAnswer(output, usage)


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
        self.tool_guard = ToolGuard()
        if self.guards:
            self.tool_guard.register(self._agent)
        else:
            register_tariff_tools(self._agent)
        self.tool_names = list(TOOL_NAMES)
        if settings.assistant.sign_tool:
            register_sign_tool(self._agent)
            self.tool_names.append(SIGN_TOOL_NAME)
        self.seed = settings.llm.seed
        self.run_limits = {
            "request_limit": REQUEST_LIMIT,
            "server_error_retries": SERVER_ERROR_RETRIES,
            "text_fallback": True,
        }

    async def run_agent(self, prompt: str) -> AgentAnswer:
        """Ask the model, with at most `REQUEST_LIMIT` model calls per question.

        A local server sometimes fails to read a tool call the model wrote (HTTP 500). With a fixed seed the
        model would write the same call again, so each retry uses the next seed. When the model keeps writing
        plain text instead of the answer tool, its last text is the answer; without any text the run is retried
        with the next seed as well.
        """
        limits = UsageLimits(request_limit=REQUEST_LIMIT)
        self.tool_guard.reset()
        for attempt in range(SERVER_ERROR_RETRIES + 1):
            seed = ModelSettings(seed=self.seed + attempt) if attempt else None
            with capture_run_messages() as messages:
                try:
                    result = await self._agent.run(prompt, usage_limits=limits, model_settings=seed)
                    return AgentAnswer(result.output, token_usage(result.usage))
                except ModelHTTPError as error:
                    if error.status_code < SERVER_ERROR_STATUS or attempt == SERVER_ERROR_RETRIES:
                        raise
                except UnexpectedModelBehavior:
                    fallback = text_answer(messages)
                    if fallback is not None:
                        return fallback
                    if attempt == SERVER_ERROR_RETRIES:
                        raise
        raise AssertionError

    def tool_points(self) -> int | None:
        """Return the points the tariff tools computed for the last answer, when the guards track them."""
        return self.tool_guard.points if self.guards else None

    def output_spec(self, profile: ModelProfile) -> OutputSpec:
        """Take the answer through a tool, so that it is one more tool next to the tariff tools."""
        return ToolOutput(TrafficAnswer, name=OUTPUT_TOOL_NAME)
