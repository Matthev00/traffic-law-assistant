"""Retrieval-augmented assistant: BM25 search in Qdrant, then the model answers from the fragments."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from traffic_law_assistant.agents.models import OutputSpec, build_model, build_model_settings, build_output_spec
from traffic_law_assistant.config import ModelProfile, Settings
from traffic_law_assistant.prompts.registry import load_prompt
from traffic_law_assistant.retrieval.embeddings import build_embedder
from traffic_law_assistant.retrieval.extras import with_extras
from traffic_law_assistant.retrieval.index import QdrantRetriever, RetrievedChunk, Retriever, qdrant_client, uses_dense
from traffic_law_assistant.schemas import AssistantResponse, TokenUsage, TrafficAnswer

PROMPT_NAME = "rag"


@dataclass(frozen=True)
class AgentAnswer:
    """Answer of one model run with its token usage."""

    output: TrafficAnswer
    usage: TokenUsage


def token_usage(usage: RunUsage) -> TokenUsage:
    """Copy the token counts of a run."""
    return TokenUsage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, requests=usage.requests)


def format_context(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build the user message: numbered fragments with their places, then the question.

    >>> chunk = RetrievedChunk("Znak B-25 zabrania wyprzedzania.", "Znaki > § 23 ust. 1", ("zsd#par23.ust1", "zsd#B-25"), 1.0)
    >>> print(format_context("Co oznacza B-25?", [chunk]))
    Fragmenty przepisów:
    <BLANKLINE>
    [1] Znaki > § 23 ust. 1
    Adresy: zsd#par23.ust1, zsd#B-25
    Znak B-25 zabrania wyprzedzania.
    <BLANKLINE>
    Pytanie: Co oznacza B-25?
    """
    if not chunks:
        return f"Fragmenty przepisów: brak.\n\nPytanie: {question}"
    fragments = "\n\n".join(
        f"[{number}] {chunk.legal_path}\nAdresy: {', '.join(chunk.source_ids)}\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )
    return f"Fragmenty przepisów:\n\n{fragments}\n\nPytanie: {question}"


class RagAssistant:
    """Assistant that answers from the top-k chunks found by BM25."""

    prompt_name = PROMPT_NAME

    def __init__(
        self,
        settings: Settings,
        profile_name: str | None = None,
        model: Model | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.profile_name = profile_name or settings.llm.profile
        self.profile = settings.profile(self.profile_name)
        prompt = load_prompt(self.prompt_name, settings.prompt.version)
        self.prompt_ref = prompt.ref
        self.prompt_path = prompt.path
        self.top_k = settings.qdrant.top_k
        self.collection = settings.qdrant.collection
        self.search_mode = settings.qdrant.search
        self.retrieval_settings = {
            "collection": self.collection,
            "top_k": self.top_k,
            "search": self.search_mode,
            "embed_model": settings.qdrant.embed_model if uses_dense(self.search_mode) else None,
            "sign_filter": settings.qdrant.sign_filter,
        }
        if settings.rag.query_rewrite:
            self.retrieval_settings["query_rewrite"] = True
        if settings.rag.rerank != "none":
            self.retrieval_settings |= {
                "rerank": settings.rag.rerank,
                "rerank_candidates": settings.rag.rerank_candidates,
            }
        self.retriever = retriever or with_extras(
            QdrantRetriever(
                qdrant_client(settings.qdrant.url),
                self.collection,
                self.search_mode,
                build_embedder(settings) if uses_dense(self.search_mode) else None,
                settings.qdrant.sign_filter,
            ),
            settings,
            self.profile_name,
        )
        self._agent: Agent[None, TrafficAnswer] = Agent(
            model or build_model(self.profile, settings),
            output_type=self.output_spec(self.profile),
            instructions=prompt.text,
            model_settings=build_model_settings(self.profile, settings),
            retries={"output": settings.llm.output_retries},
        )

    def output_spec(self, profile: ModelProfile) -> OutputSpec:
        """Return how the structured answer is obtained; the profile decides by default."""
        return build_output_spec(profile)

    async def run_agent(self, prompt: str) -> AgentAnswer:
        """Ask the model once."""
        result = await self._agent.run(prompt)
        return AgentAnswer(result.output, token_usage(result.usage))

    async def answer(self, question: str) -> AssistantResponse:
        """Search, answer from the fragments and record the cost."""
        started = perf_counter()
        chunks = await asyncio.to_thread(self.retriever.search, question, self.top_k)
        result = await self.run_agent(format_context(question, chunks))
        return AssistantResponse(
            output=result.output,
            usage=result.usage,
            latency_s=perf_counter() - started,
            model_profile=self.profile_name,
            prompt=self.prompt_ref,
        )
