"""HTTP interface of the assistant."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Body, FastAPI, Request
from pydantic import BaseModel, Field

from traffic_law_assistant.agents.bare import BareAssistant
from traffic_law_assistant.config import get_settings
from traffic_law_assistant.schemas import DISCLAIMER, AssistantResponse


class AskRequest(BaseModel):
    """A question sent to the assistant."""

    question: str = Field(min_length=3, max_length=2000)


class AskResponse(AssistantResponse):
    """An answer with the legal disclaimer."""

    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    """Service status and reachability of its dependencies."""

    status: str
    profile: str
    llm: bool
    qdrant: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Create the assistant once per process."""
    app.state.assistant = BareAssistant(get_settings())
    yield


app = FastAPI(title="Traffic Law Assistant", lifespan=lifespan)


async def _reachable(client: httpx.AsyncClient, url: str) -> bool:
    try:
        response = await client.get(url, timeout=3)
    except httpx.HTTPError:
        return False
    return response.is_success


@app.get("/health")
async def health() -> HealthResponse:
    """Report whether the model server and Qdrant respond."""
    settings = get_settings()
    async with httpx.AsyncClient() as client:
        llm = await _reachable(client, f"{settings.llm.base_url.rstrip('/')}/models")
        qdrant = await _reachable(client, f"{settings.qdrant.url.rstrip('/')}/healthz")
    return HealthResponse(
        status="ok" if llm and qdrant else "degraded",
        profile=settings.llm.profile,
        llm=llm,
        qdrant=qdrant,
    )


@app.post("/ask")
async def ask(request: Request, payload: Annotated[AskRequest, Body()]) -> AskResponse:
    """Answer a question."""
    response = await request.app.state.assistant.answer(payload.question)
    return AskResponse(**response.model_dump())
