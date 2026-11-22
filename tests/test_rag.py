"""Tests of the Qdrant index and the RAG assistant, with in-memory Qdrant and a fake model."""

import json

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from qdrant_client import QdrantClient

from traffic_law_assistant.agents.rag import RagAssistant, format_context
from traffic_law_assistant.retrieval.index import QdrantRetriever, RetrievedChunk, build_collection

CHUNKS = [
    {
        "text": "1. Znak B-25 „zakaz wyprzedzania” zabrania wyprzedzania pojazdów silnikowych.",
        "embedding_text": "Znaki > § 23 ust. 1\n1. Znak B-25 „zakaz wyprzedzania” zabrania wyprzedzania.",
        "legal_path": "Znaki > § 23 ust. 1",
        "source_ids": ["zsd#par23.ust1", "zsd#B-25"],
    },
    {
        "text": "1b. Kierujący rowerem, który nie ukończył 16 roku życia, używa kasku ochronnego.",
        "embedding_text": "Prawo o ruchu drogowym > Art. 33 ust. 1b\n1b. Kierujący rowerem używa kasku ochronnego.",
        "legal_path": "Prawo o ruchu drogowym > Art. 33 ust. 1b",
        "source_ids": ["prd#art33.ust1b"],
    },
    {
        "text": "Kierujący pojazdem jest obowiązany zachować szczególną ostrożność.",
        "embedding_text": "Prawo o ruchu drogowym > Art. 3\nKierujący pojazdem jest obowiązany zachować ostrożność.",
        "legal_path": "Prawo o ruchu drogowym > Art. 3",
        "source_ids": ["prd#art3"],
    },
]


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int]] = []

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        self.calls.append((question, k))
        return self.chunks[:k]


def test_bm25_search_in_memory_qdrant_finds_the_sign() -> None:
    client = QdrantClient(":memory:")

    count = build_collection(client, "chunks_test", CHUNKS)
    results = QdrantRetriever(client, "chunks_test").search("Co oznacza znak B-25?", 2)

    assert count == 3
    assert results[0].source_ids == ("zsd#par23.ust1", "zsd#B-25")


def test_rebuilding_a_collection_replaces_old_points() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", CHUNKS)

    assert build_collection(client, "chunks_test", CHUNKS[:1]) == 1


def test_empty_query_returns_nothing() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", CHUNKS)

    assert QdrantRetriever(client, "chunks_test").search("?!", 3) == []


def test_context_without_chunks_says_so() -> None:
    assert format_context("Pytanie?", []).startswith("Fragmenty przepisów: brak.")


@pytest.mark.anyio
async def test_rag_assistant_sends_fragments_to_the_model(settings) -> None:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        seen.extend(str(part.content) for part in request.parts if isinstance(part, UserPromptPart))
        payload = {"status": "answered", "answer": "Zakaz wyprzedzania", "citations": ["zsd#B-25"]}
        return ModelResponse(parts=[TextPart(json.dumps(payload))])

    chunk = RetrievedChunk(
        "Znak B-25 zabrania wyprzedzania.", "Znaki > § 23 ust. 1", ("zsd#par23.ust1", "zsd#B-25"), 3.2
    )
    retriever = FakeRetriever([chunk])
    assistant = RagAssistant(settings, model=FunctionModel(respond), retriever=retriever)

    response = await assistant.answer("Co oznacza znak B-25?")

    assert retriever.calls == [("Co oznacza znak B-25?", settings.qdrant.top_k)]
    assert "Adresy: zsd#par23.ust1, zsd#B-25" in seen[0]
    assert response.output.citations == ["zsd#B-25"]
    assert response.prompt.name == "rag"


CONCEPTS = {"kask": 0, "kasku": 0, "gar": 0, "głowie": 0, "wyprzedzania": 1, "wyprzedzać": 1, "ostrożność": 2}


class ConceptEmbedder:
    """Fake embedder: words with the same meaning get the same direction, like a real embedding model."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0, 0.0, 0.0, 0.01]
            for word in text.lower().replace(",", " ").replace("?", " ").replace(".", " ").split():
                if word in CONCEPTS:
                    vector[CONCEPTS[word]] += 1.0
            vectors.append(vector)
        return vectors


def test_dense_search_finds_meaning_that_bm25_misses() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", CHUNKS, ConceptEmbedder())
    question = "Czy muszę mieć gar na głowie?"

    bm25 = QdrantRetriever(client, "chunks_test", "bm25").search(question, 1)
    dense = QdrantRetriever(client, "chunks_test", "dense", ConceptEmbedder()).search(question, 1)

    assert not bm25 or bm25[0].source_ids != ("prd#art33.ust1b",)
    assert dense[0].source_ids == ("prd#art33.ust1b",)


def test_hybrid_search_returns_results_from_both_lists() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", CHUNKS, ConceptEmbedder())

    results = QdrantRetriever(client, "chunks_test", "hybrid", ConceptEmbedder()).search("znak B-25 a kask", 3)

    found = {source_id for chunk in results for source_id in chunk.source_ids}
    assert {"zsd#B-25", "prd#art33.ust1b"} <= found


def test_dense_mode_without_embedder_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs an embedder"):
        QdrantRetriever(QdrantClient(":memory:"), "chunks_test", "dense")


def test_lemmatized_bm25_matches_other_word_forms() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", CHUNKS)
    question = "Czy dziecko na rowerze musi mieć kask?"

    plain = QdrantRetriever(client, "chunks_test", "bm25").search(question, 3)
    polish = QdrantRetriever(client, "chunks_test", "bm25_pl").search(question, 1)

    assert "prd#art33.ust1b" not in {source_id for chunk in plain for source_id in chunk.source_ids}
    assert polish[0].source_ids == ("prd#art33.ust1b",)


SIGN_CHUNKS = [
    {
        "text": "Znak B-25 „zakaz wyprzedzania” zabrania wyprzedzania pojazdów silnikowych.",
        "embedding_text": "Znak B-25 zakaz wyprzedzania zabrania wyprzedzania pojazdów silnikowych.",
        "legal_path": "Znaki > § 23 ust. 1",
        "source_ids": ["zsd#par23.ust1", "zsd#B-25"],
    },
    {
        "text": "Znak B-23 „zakaz zawracania” zabrania zawracania; znak oznacza zakaz.",
        "embedding_text": "Znak B-23 zakaz zawracania zabrania zawracania; znak oznacza zakaz.",
        "legal_path": "Znaki > § 22 ust. 1",
        "source_ids": ["zsd#par22.ust1", "zsd#B-23"],
    },
    *CHUNKS[1:],
]


def test_sign_filter_puts_the_named_sign_first() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", SIGN_CHUNKS)
    question = "Co oznacza znak B25?"

    plain = QdrantRetriever(client, "chunks_test", "bm25").search(question, 2)
    filtered = QdrantRetriever(client, "chunks_test", "bm25", sign_filter=True).search(question, 2)

    assert plain[0].source_ids[-1] == "zsd#B-23"
    assert filtered[0].source_ids[-1] == "zsd#B-25"
    assert len(filtered) == 2


def test_unknown_sign_falls_back_to_normal_search() -> None:
    client = QdrantClient(":memory:")
    build_collection(client, "chunks_test", SIGN_CHUNKS)

    results = QdrantRetriever(client, "chunks_test", "bm25", sign_filter=True).search("Co oznacza znak B-99?", 2)

    assert len(results) == 2
