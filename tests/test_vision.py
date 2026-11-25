"""Tests of sign recognition from photos, with a fake model."""

from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.agents.vision import (
    SignReader,
    SignReading,
    expected_sign,
    normalize_sign,
    question_with_sign,
)


@pytest.mark.parametrize(
    ("raw", "code"),
    [("B-25", "B-25"), ("b25", "B-25"), ("T 23 A", "T-23a"), ("A-07", "A-7"), ("", None), ("znak", None)],
)
def test_sign_codes_are_normalized(raw: str, code: str | None) -> None:
    assert normalize_sign(raw) == code


def test_expected_sign_comes_from_the_file_name() -> None:
    assert expected_sign(Path("photos/D-40_2.jpg")) == "D-40"


def test_question_gets_the_sign_code() -> None:
    reading = SignReading(
        code="b-25", description="czerwone koło z dwoma autami", meaning="zakaz wyprzedzania", confidence="high"
    )

    assert "znak B-25" in question_with_sign("Co to znaczy?", reading)


@pytest.mark.anyio
async def test_reader_sends_the_image_and_returns_the_code(settings) -> None:
    images: list[BinaryContent] = []

    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                        images.extend(item for item in part.content if isinstance(item, BinaryContent))
        payload = {
            "code": "B25",
            "description": "czerwone koło, dwa auta",
            "meaning": "zakaz wyprzedzania",
            "confidence": "high",
        }
        return ModelResponse(parts=[ToolCallPart("sign_reading", payload)])

    reader = SignReader(settings, model=FunctionModel(respond))

    reading = await reader.read(b"\x89PNG fake", "image/png")

    assert normalize_sign(reading.code) == "B-25"
    assert images[0].media_type == "image/png"


def test_profile_without_images_is_refused(settings) -> None:
    with pytest.raises(ValueError, match="does not read images"):
        SignReader(settings, "bielik-q4")
