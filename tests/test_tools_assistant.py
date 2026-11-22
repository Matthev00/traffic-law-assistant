"""Tests of the E3 assistant and of choosing the assistant for a stage, with a fake model and retriever."""

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.agents.factory import DEFAULT_STAGES, mode_for_stage
from traffic_law_assistant.agents.tools import ToolAssistant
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
