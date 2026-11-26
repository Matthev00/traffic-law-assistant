"""Data contracts shared by assistants, the API and the benchmark."""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DISCLAIMER = "This answer is informational and is not legal advice."
EMPTY_NUMBERS = frozenset({"", "none", "null", "brak", "-", "n/a"})
NUMBER_WITH_UNIT = re.compile(r"(\d[\d ]*)\s*(?:zł|zl|pln|pkt|punkt\w*)?")


class AnswerStatus(StrEnum):
    """Whether the assistant answered or declined."""

    ANSWERED = "answered"
    REFUSED = "refused"


class TrafficAnswer(BaseModel):
    """Structured answer returned by the model."""

    status: AnswerStatus = Field(
        description="answered, or refused when the question is out of scope or the answer is uncertain"
    )
    answer: str = Field(description="Concise answer in Polish")
    points: int | None = Field(
        default=None, description="A single number of penalty points, if the question asks for it"
    )
    fine_pln: int | None = Field(default=None, description="A single fine amount in PLN, if the question asks for it")
    citations: list[str] = Field(default_factory=list, description="Legal bases used in the answer")

    @field_validator("points", "fine_pln", mode="before")
    @classmethod
    def read_number(cls, value: object) -> object:
        """Accept a missing number written as text and a number written with its unit.

        >>> answer = TrafficAnswer(status="answered", answer="10 pkt", points="10 pkt", fine_pln="")
        >>> answer.points, answer.fine_pln
        (10, None)
        """
        if not isinstance(value, str):
            return value
        text = value.strip().casefold()
        if text in EMPTY_NUMBERS:
            return None
        match = NUMBER_WITH_UNIT.fullmatch(text)
        return int(match.group(1).replace(" ", "")) if match else value


class PromptRef(BaseModel):
    """Identity of a versioned prompt."""

    name: str
    version: str
    sha256: str


class TokenUsage(BaseModel):
    """Token and request counts of one run."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


ToolOutcome = Literal["ok", "rejected", "unknown_tool"]


class ToolCall(BaseModel):
    """One tool call the model asked for while answering, and how it ended.

    `rejected` means the arguments failed the schema or the guard and the model was asked to try again;
    `unknown_tool` means the model asked for a tool that does not exist, so nothing was run.
    """

    name: str
    args: str
    outcome: ToolOutcome


class AssistantResponse(BaseModel):
    """Answer together with its provenance and cost."""

    output: TrafficAnswer
    usage: TokenUsage
    latency_s: float
    model_profile: str
    prompt: PromptRef
    tool_calls: list[ToolCall] = Field(default_factory=list)
