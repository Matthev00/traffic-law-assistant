"""Tests of the sign catalog, the sign tool and reading a sign code from the model's description of a photo."""

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.agents.sign_tools import find_sign
from traffic_law_assistant.agents.tools import ToolAssistant
from traffic_law_assistant.agents.vision import SignReading, sign_from_description
from traffic_law_assistant.config import AssistantSettings, Settings
from traffic_law_assistant.retrieval.index import RetrievedChunk
from traffic_law_assistant.signs.catalog import load_signs, search_signs


class FakeRetriever:
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        return [RetrievedChunk("Znak A-17 ostrzega o dzieciach.", "Znaki > § 8 ust. 2", ("zsd#par8.ust2",), 1.0)]


def test_catalog_has_the_signs_of_every_group_with_their_provision() -> None:
    signs = load_signs()

    assert len(signs) > 250
    assert signs["B-25"].name == "zakaz wyprzedzania"
    assert signs["B-25"].source_id == "zsd#par23.ust1"
    assert signs["D-1"].name == "droga z pierwszeństwem"
    assert signs["B-20"].looks is not None
    assert "ośmiokąt" in signs["B-20"].looks


@pytest.mark.parametrize(
    ("description", "code"),
    [
        ("trójkąt z dzieci", "A-17"),
        ("zakaz wyprzedzania", "B-25"),
        ("ośmiokąt stop", "B-20"),
        ("linia podwójna ciągła", "P-4"),
        ("ruch okrężny", "C-12"),
        ("czerwony ośmiokąt z białym napisem STOP", "B-20"),
        ("okrągły znak z czerwoną obwódką i liczbą 30", "B-33"),
        ("niebieskie koło trzy strzałki krążące", "C-12"),
        ("niebieski kwadrat z dużą białą literą P", "D-18"),
        ("czerwone koło z białym poziomym paskiem", "B-2"),
    ],
)
def test_search_finds_the_sign_from_words(description: str, code: str) -> None:
    assert search_signs(description, lemma=str.lower)[0].code == code


def test_find_sign_gives_code_name_looks_and_address() -> None:
    match = find_sign("zakaz wyprzedzania")[0]

    assert (match.code, match.source_id) == ("B-25", "zsd#par23.ust1")
    assert match.looks is not None


def test_code_from_the_description_of_a_photo() -> None:
    reading = SignReading(code=None, description="okrągły, czerwona obwódka", meaning="zakaz wyprzedzania")

    assert "B-25" in sign_from_description(reading)


@pytest.mark.anyio
async def test_sign_tool_is_offered_only_when_switched_on() -> None:
    offered: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.extend(tool.name for tool in info.function_tools)
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("find_sign", {"description": "trójkąt z dziećmi"})])
        answer = "To znak A-17." if "A-17" in returns[0].model_response_str() else "Nie wiem."
        return ModelResponse(parts=[ToolCallPart("final_result", {"status": "answered", "answer": answer})])

    plain = ToolAssistant(Settings(), model=FunctionModel(respond), retriever=FakeRetriever())
    with_signs = ToolAssistant(
        Settings(assistant=AssistantSettings(sign_tool=True)), model=FunctionModel(respond), retriever=FakeRetriever()
    )

    response = await with_signs.answer("Co oznacza trójkątny znak z dziećmi?")

    assert "find_sign" not in plain.tool_names
    assert with_signs.tool_names[-1] == "find_sign"
    assert "find_sign" in offered
    assert response.output.answer == "To znak A-17."
