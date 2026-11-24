"""Sign tool for the agent: turns a sign described in words into its code from the signs regulation."""

from typing import Annotated, Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from traffic_law_assistant.signs.catalog import search_signs

SIGN_TOOL_NAME = "find_sign"


class SignMatch(BaseModel):
    """A sign that may be the one the driver described."""

    code: str
    name: str
    meaning: str
    looks: str | None
    source_id: str


Description = Annotated[str, Field(min_length=2, max_length=200)]


def find_sign(description: Description) -> list[SignMatch]:
    """Find road sign codes that match a sign described in words, best first.

    Use it when the question describes a sign without giving its code, for example "trójkąt z dziećmi",
    "czerwone kółko z dwoma samochodami" or "niebieski znak z rowerem". Then use the code like any other.

    Args:
        description: Short Polish description of the sign: what it shows, its shape and colour, or its name.
    """
    return [
        SignMatch(code=sign.code, name=sign.name, meaning=sign.meaning, looks=sign.looks, source_id=sign.source_id)
        for sign in search_signs(description)
    ]


def register_sign_tool(agent: Agent[Any, Any]) -> None:
    """Give the agent the sign tool."""
    agent.tool_plain(find_sign)
