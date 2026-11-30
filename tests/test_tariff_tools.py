"""Tests of the tariff tools as the model sees them, with a fake model."""

import json

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

from traffic_law_assistant.agents.tariff_tools import find_offenses, offense_points, register_tariff_tools


def test_agent_offers_three_tools_with_descriptions() -> None:
    seen: list[ToolDefinition] = []

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(info.function_tools)
        return ModelResponse(parts=[TextPart("ok")])

    agent = Agent(FunctionModel(respond))
    register_tariff_tools(agent)
    agent.run_sync("Ile punktów?")

    tools = {tool.name: tool for tool in seen}
    assert set(tools) == {"speeding_penalty", "find_offenses", "offense_points"}
    speeding = tools["speeding_penalty"].parameters_json_schema["properties"]
    assert "built_up" in speeding["area"]["enum"]
    assert "km/h" in speeding["actual_kmh"]["description"]
    assert tools["offense_points"].description
    assert speeding["actual_kmh"]["maximum"] == 400
    assert tools["offense_points"].parameters_json_schema["properties"]["codes"]["maxItems"] == 10


def test_model_calls_tools_and_gets_points_back() -> None:
    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("offense_points", {"codes": ["B02", "F08"]})])
        return ModelResponse(parts=[TextPart(json.dumps(returns[0].model_response_object()))])

    agent = Agent(FunctionModel(respond))
    register_tariff_tools(agent)
    result = agent.run_sync("Wyprzedziłem na przejściu przy znaku B-25.")

    assert json.loads(result.output)["points"] == 15


def test_find_offenses_returns_short_matches() -> None:
    matches = find_offenses("telefon trzymany w ręku")

    assert matches[0].code == "H09"
    assert matches[0].points == 12


def test_offense_points_counts_the_golden_combination() -> None:
    assert offense_points(["H07", "H09"]).points == 17
