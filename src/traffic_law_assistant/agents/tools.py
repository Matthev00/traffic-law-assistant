"""Stage E3 assistant: retrieval like E2, plus tariff tools that compute points and fines."""

import re
from collections.abc import Collection
from dataclasses import replace

from pydantic_ai import ToolOutput, capture_run_messages
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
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
from traffic_law_assistant.schemas import AnswerStatus, TokenUsage, ToolCall, ToolOutcome, TrafficAnswer

PROMPT_NAME = "rag_tools"
REQUEST_LIMIT = 8
SERVER_ERROR_RETRIES = 2
SERVER_ERROR_STATUS = 500
CITATION_PATTERN = re.compile(r"\b[a-z]+#[\w.\-]+")
ONE_TOOL_NOTE = "\n\n[Wywołuj narzędzia pojedynczo: w jednej odpowiedzi tylko jedno wywołanie narzędzia.]"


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


def tool_calls(messages: list[ModelMessage], known: Collection[str]) -> list[ToolCall]:
    """List the tool calls of a run, without the final answer, with how each one ended.

    A retry is read in both message formats of pydantic-ai: the old retry prompt part and the newer tool return
    with `outcome="retried"`.
    """
    retried = {
        getattr(part, "tool_call_id", None)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if part.part_kind == "retry-prompt" or getattr(part, "outcome", None) == "retried"
    }
    calls: list[ToolCall] = []
    for message in messages:
        if not isinstance(message, ModelResponse):
            continue
        for part in message.parts:
            if not isinstance(part, ToolCallPart) or part.tool_name == OUTPUT_TOOL_NAME:
                continue
            outcome: ToolOutcome
            if part.tool_name not in known:
                outcome = "unknown_tool"
            else:
                outcome = "rejected" if part.tool_call_id in retried else "ok"
            calls.append(ToolCall(name=part.tool_name, args=part.args_as_json_str(), outcome=outcome))
    return calls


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
            "retry_one_tool_call": True,
            "text_fallback": True,
        }

    async def run_agent(self, prompt: str) -> AgentAnswer:
        """Ask the model, with at most `REQUEST_LIMIT` model calls per question.

        Ollama answers HTTP 500 when Qwen writes several tool calls in one reply, for example one `find_offenses`
        per offense, because its parser cannot read them. At temperature 0 the model writes the same reply again,
        so each retry asks for one tool call per reply and uses the next seed. When the model keeps writing plain
        text instead of the answer tool, its last text is the answer; without any text the run is retried as well.
        """
        limits = UsageLimits(request_limit=REQUEST_LIMIT)
        for attempt in range(SERVER_ERROR_RETRIES + 1):
            self.tool_guard.reset()
            asked = f"{prompt}{ONE_TOOL_NOTE}" if attempt else prompt
            seed = ModelSettings(seed=self.seed + attempt) if attempt else None
            with capture_run_messages() as messages:
                try:
                    result = await self._agent.run(asked, usage_limits=limits, model_settings=seed)
                    return AgentAnswer(result.output, token_usage(result.usage), tool_calls(messages, self.tool_names))
                except ModelHTTPError as error:
                    if error.status_code < SERVER_ERROR_STATUS or attempt == SERVER_ERROR_RETRIES:
                        raise
                except UnexpectedModelBehavior:
                    fallback = text_answer(messages)
                    if fallback is not None:
                        return replace(fallback, tool_calls=tool_calls(messages, self.tool_names))
                    if attempt == SERVER_ERROR_RETRIES:
                        raise
        raise AssertionError

    def tool_points(self) -> int | None:
        """Return the points the tariff tools computed for the last answer, when the guards track them."""
        return self.tool_guard.points if self.guards else None

    def output_spec(self, profile: ModelProfile) -> OutputSpec:
        """Take the answer through a tool, so that it is one more tool next to the tariff tools."""
        return ToolOutput(TrafficAnswer, name=OUTPUT_TOOL_NAME)
