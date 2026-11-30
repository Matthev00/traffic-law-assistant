"""Tests of BM25 sparse vectors."""

import math

from traffic_law_assistant.retrieval.bm25 import document_vector, query_vector, term_id, tokenize


def bm25_score(query: str, document: str, documents: list[str]) -> float:
    """Score like Qdrant does: query weight times document weight times IDF."""
    average = sum(len(tokenize(text)) for text in documents) / len(documents)
    doc_indices, doc_values = document_vector(document, average)
    weights = dict(zip(doc_indices, doc_values, strict=True))
    total = 0.0
    for index, query_weight in zip(*query_vector(query), strict=True):
        containing = sum(index in document_vector(text, average)[0] for text in documents)
        idf = math.log((len(documents) - containing + 0.5) / (containing + 0.5) + 1)
        total += query_weight * weights.get(index, 0.0) * idf
    return total


DOCUMENTS = [
    "Znak B-25 zakaz wyprzedzania zabrania wyprzedzania pojazdów silnikowych.",
    "Kierujący rowerem, który nie ukończył 16 roku życia, używa kasku ochronnego.",
    "Kierujący pojazdem jest obowiązany zachować ostrożność.",
]


def test_sign_codes_stay_one_token() -> None:
    assert "b-25" in tokenize("Co oznacza znak B-25?")
    assert term_id("b-25") != term_id("b-2")


def test_matching_document_scores_highest() -> None:
    scores = [bm25_score("zakaz wyprzedzania", text, DOCUMENTS) for text in DOCUMENTS]

    assert scores.index(max(scores)) == 0
    assert scores[2] == 0.0


def test_rare_term_beats_common_term() -> None:
    common = bm25_score("kierujący", DOCUMENTS[1], DOCUMENTS)
    rare = bm25_score("kasku", DOCUMENTS[1], DOCUMENTS)

    assert rare > common


def test_vectors_have_sorted_unique_indices() -> None:
    indices, values = document_vector(DOCUMENTS[0], average_length=8.0)

    assert indices == sorted(set(indices))
    assert all(value > 0 for value in values)
