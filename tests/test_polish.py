"""Tests of Polish lemmatization used by BM25."""

from traffic_law_assistant.retrieval.bm25 import tokenize
from traffic_law_assistant.retrieval.polish import polish_lemma


def test_word_forms_share_a_lemma() -> None:
    assert polish_lemma("kasku") == polish_lemma("kask")
    assert polish_lemma("rowerem") == polish_lemma("rower")


def test_sign_codes_and_numbers_are_not_lemmatized() -> None:
    assert tokenize("znak B-25 i 16 lat", polish_lemma)[1:3] == ["b-25", "i"]
    assert "16" in tokenize("znak B-25 i 16 lat", polish_lemma)
