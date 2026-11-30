"""Tests of query rewriting and reranking, with a fake model and a fake retriever."""

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traffic_law_assistant.config import RagSettings
from traffic_law_assistant.retrieval.extras import (
    LlmReranker,
    QueryRewriter,
    RerankingRetriever,
    RewritingRetriever,
    with_extras,
)
from traffic_law_assistant.retrieval.index import RetrievedChunk


class RecordingRetriever:
    def __init__(self) -> None:
        self.queries: list[tuple[str, int]] = []

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        self.queries.append((question, k))
        return [
            RetrievedChunk(f"fragment {number}", f"art. {number}", (f"prd#art{number}",), 1.0)
            for number in range(1, k + 1)
        ]


def test_rewritten_query_is_searched_together_with_the_question(settings) -> None:
    model = FunctionModel(
        lambda _messages, _info: ModelResponse(parts=[TextPart("obowiązek używania kasku ochronnego")])
    )
    base = RecordingRetriever()

    RewritingRetriever(base, QueryRewriter(settings, model=model)).search("gar na głowie na motorze?", 3)

    assert base.queries == [("gar na głowie na motorze?\nobowiązek używania kasku ochronnego", 3)]


def test_reranker_puts_the_chosen_fragments_first(settings) -> None:
    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("rerank_order", {"order": [4, 2]})])

    base = RecordingRetriever()
    retriever = RerankingRetriever(base, LlmReranker(settings, model=FunctionModel(respond)), candidates=5)

    chunks = retriever.search("pytanie", 3)

    assert base.queries == [("pytanie", 5)]
    assert [chunk.text for chunk in chunks] == ["fragment 4", "fragment 2", "fragment 1"]


def test_extras_are_off_by_default(settings) -> None:
    base = RecordingRetriever()

    assert with_extras(base, settings) is base


def test_switched_on_extras_wrap_the_retriever(settings) -> None:
    switched = settings.model_copy(update={"rag": RagSettings(query_rewrite=True, rerank="llm", rerank_candidates=20)})

    retriever = with_extras(RecordingRetriever(), switched)

    assert isinstance(retriever, RerankingRetriever)
    assert retriever.candidates == 20
    assert isinstance(retriever.base, RewritingRetriever)
