"""Recognizing a Polish road sign in a photo, so that a question about the photo can go to the normal assistant."""

import mimetypes
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent, ToolOutput
from pydantic_ai.models import Model

from traffic_law_assistant.agents.models import build_model, build_model_settings
from traffic_law_assistant.config import Settings
from traffic_law_assistant.prompts.registry import load_prompt
from traffic_law_assistant.signs.catalog import search_signs

PROMPT_NAME = "vision"
SIGN_CODE = re.compile(r"^([A-Za-z])\s*-?\s*(\d{1,2})\s*([a-zA-Z]?)$")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


class SignReading(BaseModel):
    """What the model saw in the photo."""

    code: str | None = Field(description="Sign code such as B-25, or empty when no sign can be recognized.")
    description: str = Field(description="Short description of the sign: shape, colour, symbol, number.")
    meaning: str = Field(description="What the sign tells the driver, in a few Polish words, e.g. zakaz wyprzedzania.")
    confidence: Literal["high", "low"] = "low"


def normalize_sign(code: str | None) -> str | None:
    """Write a sign code the way the regulation does.

    >>> normalize_sign("b25"), normalize_sign("T 23 A"), normalize_sign("d-40"), normalize_sign("stop")
    ('B-25', 'T-23a', 'D-40', None)
    """
    match = SIGN_CODE.match((code or "").strip())
    if match is None:
        return None
    letter, number, suffix = match.groups()
    return f"{letter.upper()}-{int(number)}{suffix.lower()}"


def expected_sign(path: Path) -> str | None:
    """Read the expected code from a file name such as `B-25.jpg` or `D-40_2.png`.

    >>> expected_sign(Path("zdjecia/B-25_3.jpg")), expected_sign(Path("A-7.png"))
    ('B-25', 'A-7')
    """
    return normalize_sign(path.stem.split("_")[0])


def question_with_sign(question: str, reading: SignReading) -> str:
    """Add the recognized sign to the question, so that retrieval and the sign filter can use it."""
    code = normalize_sign(reading.code)
    if code is None:
        return f"{question}\n(Na zdjęciu nie udało się rozpoznać znaku. Opis: {reading.description})"
    return f"{question}\n(Na zdjęciu jest znak {code}: {reading.description})"


def sign_from_description(reading: SignReading, limit: int = 3) -> list[str]:
    """Return the codes whose catalog entries best match what the model wrote about the sign, best first."""
    return [sign.code for sign in search_signs(f"{reading.description} {reading.meaning}", limit)]


def media_type(path: Path) -> str:
    """Return the image type of a file."""
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "image/jpeg"


class SignReader:
    """Asks a model that sees images which sign is in the photo."""

    def __init__(self, settings: Settings, profile_name: str | None = None, model: Model | None = None) -> None:
        self.profile_name = profile_name or settings.llm.profile
        self.profile = settings.profile(self.profile_name)
        if model is None and not self.profile.vision:
            raise ValueError(f"Model profile {self.profile_name!r} does not read images")
        prompt = load_prompt(PROMPT_NAME, settings.prompt.version)
        self.prompt_ref = prompt.ref
        self._agent: Agent[None, SignReading] = Agent(
            model or build_model(self.profile, settings),
            output_type=ToolOutput(SignReading, name="sign_reading"),
            instructions=prompt.text,
            model_settings=build_model_settings(self.profile, settings),
        )

    async def read(self, image: bytes, image_type: str) -> SignReading:
        """Return the sign seen in the image."""
        result = await self._agent.run([
            "Jaki znak drogowy jest na zdjęciu?",
            BinaryContent(image, media_type=image_type),
        ])
        return result.output

    async def read_file(self, path: Path) -> SignReading:
        """Return the sign seen in an image file."""
        return await self.read(path.read_bytes(), media_type(path))
