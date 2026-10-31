"""Data contracts shared by assistants, the API and the benchmark."""

from enum import StrEnum

from pydantic import BaseModel, Field

DISCLAIMER = "This answer is informational and is not legal advice."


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


class AssistantResponse(BaseModel):
    """Answer together with its provenance and cost."""

    output: TrafficAnswer
    usage: TokenUsage
    latency_s: float
    model_profile: str
    prompt: PromptRef
