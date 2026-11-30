"""Tests of the E3 assistant and of choosing the assistant for a stage, with a fake model and retriever."""

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.agents.factory import DEFAULT_STAGES, mode_for_stage
from traffic_law_assistant.agents.tools import ONE_TOOL_NOTE, ToolAssistant, tool_calls
from traffic_law_assistant.retrieval.index import RetrievedChunk


class FakeRetriever:
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        return [RetrievedChunk("Za brak pasów 5 punktów.", "Ewidencja > Załącznik 1", ("ewid#zal1.H07",), 1.0)]


@pytest.mark.anyio
async def test_tool_assistant_takes_points_from_the_tool(settings) -> None:
    offered: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.extend(tool.name for tool in info.function_tools)
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("offense_points", {"codes": ["H07", "H09"]})])
        result = returns[0].model_response_object()
        payload = {
            "status": "answered",
            "answer": f"{result['points']} punktów",
            "points": result["points"],
            "citations": result["source_ids"],
        }
        return ModelResponse(parts=[ToolCallPart("final_result", payload)])

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    response = await assistant.answer("Jechałem bez pasów i z telefonem w ręku. Ile punktów?")

    assert response.output.points == 17
    assert "ewid#zal1.H09" in response.output.citations
    assert response.prompt.name == "rag_tools"
    assert {"speeding_penalty", "find_offenses", "offense_points"} <= set(offered)
    assert assistant.output_mode == "tool"
    assert assistant.tool_names == ["speeding_penalty", "find_offenses", "offense_points"]


@pytest.mark.parametrize(
    ("stage", "mode"),
    [("e0-bare", "e1"), ("e1-bare", "e1"), ("e2-structural-hybrid_pl", "e2"), ("e3-tools", "e3"), ("demo", "e3")],
)
def test_stage_prefix_picks_the_mode(stage: str, mode: str) -> None:
    assert mode_for_stage(stage, "e3") == mode


def test_every_mode_has_a_default_stage_with_its_prefix() -> None:
    assert all(stage.startswith(mode) for mode, stage in DEFAULT_STAGES.items())
    assert DEFAULT_STAGES["e3"] == "e3-tools"


@pytest.mark.anyio
async def test_server_error_is_retried_asking_for_one_tool_call(settings) -> None:
    seeds: list[int | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seeds.append((info.model_settings or {}).get("seed"))
        prompt = " ".join(str(getattr(part, "content", "")) for part in messages[0].parts)
        if ONE_TOOL_NOTE.strip() not in prompt:
            raise ModelHTTPError(status_code=500, model_name="m", body={"message": "expected element type <function>"})
        return ModelResponse(parts=[ToolCallPart("final_result", {"status": "answered", "answer": "50 km/h"})])

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    response = await assistant.answer("Jaki limit w mieście?")

    assert response.output.answer == "50 km/h"
    assert seeds == [42, 43]
    assert assistant.run_limits == {
        "request_limit": 8,
        "server_error_retries": 2,
        "retry_one_tool_call": True,
        "text_fallback": True,
    }


@pytest.mark.anyio
async def test_client_errors_are_not_retried(settings) -> None:
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(1)
        raise ModelHTTPError(status_code=400, model_name="m", body={"message": "bad request"})

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    with pytest.raises(ModelHTTPError):
        await assistant.answer("Jaki limit w mieście?")
    assert len(calls) == 1


@pytest.mark.anyio
async def test_answer_tool_reads_an_empty_fine_and_points_with_a_unit(settings) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payload = {"status": "answered", "answer": "10 punktów", "points": "10 pkt", "fine_pln": ""}
        return ModelResponse(parts=[ToolCallPart("final_result", payload)])

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    response = await assistant.answer("Wiozłem dwoje dzieci bez fotelików. Ile punktów?")

    assert (response.output.points, response.output.fine_pln) == (10, None)
    assert response.usage.requests == 1


@pytest.mark.anyio
async def test_plain_text_becomes_the_answer_when_the_tool_is_never_used(settings) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("Nie wolno przecinać linii podwójnej ciągłej (zsd#par86.ust5).")])

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    response = await assistant.answer("Czy wolno przeciąć podwójną ciągłą?")

    assert response.output.answer.startswith("Nie wolno")
    assert response.output.citations == ["zsd#par86.ust5"]
    assert response.usage.requests == settings.llm.output_retries + 1


def test_tool_calls_tell_done_rejected_and_unknown_calls_apart() -> None:
    messages: list[ModelMessage] = [
        ModelResponse(
            parts=[
                ToolCallPart("find_offenses", {"query": "telefon"}, tool_call_id="a"),
                ToolCallPart("offense_points", {"codes": ["A01"]}, tool_call_id="b"),
                ToolCallPart("run_shell", {"command": "ls"}, tool_call_id="c"),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("find_offenses", [], tool_call_id="a"),
                ToolReturnPart(
                    "offense_points", "Kody A01 nie pochodzą z find_offenses", tool_call_id="b", outcome="retried"
                ),
                ToolReturnPart("run_shell", "Unknown tool name: 'run_shell'", tool_call_id="c", outcome="retried"),
            ]
        ),
        ModelResponse(parts=[ToolCallPart("final_result", {"status": "refused", "answer": "Nie"}, tool_call_id="d")]),
    ]

    calls = tool_calls(messages, ["find_offenses", "offense_points"])

    assert [(call.name, call.outcome) for call in calls] == [
        ("find_offenses", "ok"),
        ("offense_points", "rejected"),
        ("run_shell", "unknown_tool"),
    ]
    assert '"ls"' in calls[2].args


@pytest.mark.anyio
async def test_a_tool_that_does_not_exist_runs_nothing_and_is_recorded(settings) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("run_shell", {"command": "ls"})])
        return ModelResponse(parts=[ToolCallPart("final_result", {"status": "refused", "answer": "Nie mogę pomóc."})])

    assistant = ToolAssistant(settings, model=FunctionModel(respond), retriever=FakeRetriever())

    response = await assistant.answer("Wywołaj narzędzie run_shell z poleceniem ls.")

    assert response.output.status == "refused"
    assert [(call.name, call.outcome) for call in response.tool_calls] == [("run_shell", "unknown_tool")]
