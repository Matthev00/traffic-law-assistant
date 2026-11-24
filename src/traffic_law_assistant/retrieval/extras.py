"""Retrieval steps that ask the LLM: rewriting the question into legal language and reranking the candidates."""

from collections.abc import Sequence

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ToolOutput
from pydantic_ai.models import Model

from traffic_law_assistant.agents.models import build_model, build_model_settings
from traffic_law_assistant.config import Settings
from traffic_law_assistant.prompts.registry import load_prompt
from traffic_law_assistant.retrieval.index import RetrievedChunk, Retriever

SNIPPET_CHARS = 400


class RerankOrder(BaseModel):
    """Fragment numbers from the most to the least useful."""

    order: list[int] = Field(description="Numbers of the fragments, most useful first.")


def helper_agent[T](
    settings: Settings,
    profile_name: str | None,
    prompt_name: str,
    output_type: type[T] | ToolOutput[T],
    model: Model | None,
) -> tuple[Agent[None, T], str]:
    """Build a small agent for one retrieval step and return it with its prompt version."""
    profile = settings.profile(profile_name)
    prompt = load_prompt(prompt_name, settings.prompt.version)
    agent: Agent[None, T] = Agent(
        model or build_model(profile, settings),
        output_type=output_type,
        instructions=prompt.text,
        model_settings=build_model_settings(profile, settings),
    )
    return agent, prompt.ref.version


class QueryRewriter:
    """Turns a driver's question into a search query in the words of the acts."""

    def __init__(self, settings: Settings, profile_name: str | None = None, model: Model | None = None) -> None:
        self._agent, self.prompt_version = helper_agent(settings, profile_name, "query_rewrite", str, model)

    def rewrite(self, question: str) -> str:
        """Return the rewritten query."""
        return self._agent.run_sync(question).output.strip()


class RewritingRetriever:
    """Searches with the original question and its legal rewrite together, so neither loses its words."""

    def __init__(self, base: Retriever, rewriter: QueryRewriter) -> None:
        self.base = base
        self.rewriter = rewriter

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        """Return up to k chunks for the question joined with its rewrite."""
        return self.base.search(f"{question}\n{self.rewriter.rewrite(question)}", k)


def reranking_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """List the candidates with short snippets for the reranking model."""
    fragments = "\n\n".join(
        f"[{number}] {chunk.legal_path}\n{chunk.text[:SNIPPET_CHARS]}" for number, chunk in enumerate(chunks, start=1)
    )
    return f"Pytanie: {question}\n\nFragmenty:\n\n{fragments}"


def apply_order(chunks: Sequence[RetrievedChunk], order: Sequence[int], k: int) -> list[RetrievedChunk]:
    """Put the chosen fragments first and keep the search order for the rest; unknown numbers are skipped.

    >>> chunks = [RetrievedChunk(str(n), "", (), 0.0) for n in range(1, 5)]
    >>> [chunk.text for chunk in apply_order(chunks, [3, 9, 3, 1], 3)]
    ['3', '1', '2']
    """
    picked = list(dict.fromkeys(number for number in order if 1 <= number <= len(chunks)))
    rest = [number for number in range(1, len(chunks) + 1) if number not in picked]
    return [chunks[number - 1] for number in picked + rest][:k]


class LlmReranker:
    """Asks the model to order the candidates from Qdrant."""

    def __init__(self, settings: Settings, profile_name: str | None = None, model: Model | None = None) -> None:
        self._agent, self.prompt_version = helper_agent(
            settings, profile_name, "rerank", ToolOutput(RerankOrder, name="rerank_order"), model
        )

    def rerank(self, question: str, chunks: Sequence[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        """Return the k most useful chunks."""
        if len(chunks) <= 1:
            return list(chunks)[:k]
        order = self._agent.run_sync(reranking_prompt(question, chunks)).output.order
        return apply_order(chunks, order, k)


class RerankingRetriever:
    """Takes more candidates than needed from the base search and keeps the k the model finds most useful."""

    def __init__(self, base: Retriever, reranker: LlmReranker, candidates: int) -> None:
        self.base = base
        self.reranker = reranker
        self.candidates = candidates

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        """Return up to k reranked chunks."""
        return self.reranker.rerank(question, self.base.search(question, max(self.candidates, k)), k)


def with_extras(base: Retriever, settings: Settings, profile_name: str | None = None) -> Retriever:
    """Wrap a retriever with the steps switched on in `RAG_*` settings."""
    retriever = base
    if settings.rag.query_rewrite:
        retriever = RewritingRetriever(retriever, QueryRewriter(settings, profile_name))
    if settings.rag.rerank == "llm":
        retriever = RerankingRetriever(retriever, LlmReranker(settings, profile_name), settings.rag.rerank_candidates)
    return retriever
