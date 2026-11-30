"""Tests of retrieval metrics."""

import pytest

from traffic_law_assistant.benchmark.retrieval import (
    RetrievalCase,
    covers,
    indexed_expectations,
    recall_at_k,
    reciprocal_rank,
    summarize_retrieval,
)

DESIGN_EXAMPLE = RetrievalCase(
    expected=["zsd#B-25"],
    ranked=[["zsd#B-23"], ["zsd#B-25"], ["prd#art24.ust1"]],
)


def test_design_document_example() -> None:
    assert recall_at_k(DESIGN_EXAMPLE, 1) == 0.0
    assert recall_at_k(DESIGN_EXAMPLE, 3) == 1.0
    assert reciprocal_rank(DESIGN_EXAMPLE) == 0.5


@pytest.mark.parametrize(
    ("chunk_id", "expected_id", "hit"),
    [
        ("prd#art49.ust1.pkt2", "prd#art49.ust1.pkt2", True),
        ("prd#art49.ust1", "prd#art49.ust1.pkt2", True),
        ("prd#art49", "prd#art49.ust1.pkt2", True),
        ("prd#art49.ust1.pkt2", "prd#art49.ust1", False),
        ("prd#art4", "prd#art49.ust1", False),
        ("prd#art19.ust3", "prd#art19.ust3a", False),
        ("zsd#B-2", "zsd#B-25", False),
    ],
)
def test_chunk_covers_only_its_own_and_nested_places(chunk_id, expected_id, hit) -> None:
    assert covers(chunk_id, expected_id) is hit


def test_recall_is_the_fraction_of_expected_places() -> None:
    case = RetrievalCase(
        expected=["zsd#B-35", "zsd#B-36"],
        ranked=[["zsd#B-35"], ["zsd#B-33"], ["zsd#B-36"]],
    )

    assert recall_at_k(case, 1) == 0.5
    assert recall_at_k(case, 3) == 1.0


def test_chunk_spanning_two_places_counts_for_both() -> None:
    case = RetrievalCase(expected=["prd#art20.ust1", "prd#art20.ust2"], ranked=[["prd#art20.ust1", "prd#art20.ust2"]])

    assert recall_at_k(case, 1) == 1.0


def test_missing_place_gives_zero() -> None:
    case = RetrievalCase(expected=["zsd#D-40"], ranked=[["zsd#B-25"], []])

    assert recall_at_k(case, 5) == 0.0
    assert reciprocal_rank(case) == 0.0


def test_expectations_outside_the_index_are_dropped() -> None:
    expected = ["zsd#B-25", "ewid#zal1.F08", "grz#lp101"]

    assert indexed_expectations(expected, {"prd", "zsd"}) == ["zsd#B-25"]


def test_summary_skips_questions_without_expected_places() -> None:
    refusal = RetrievalCase(expected=[], ranked=[["zsd#B-25"]])
    miss = RetrievalCase(expected=["zsd#D-40"], ranked=[["zsd#B-25"]])

    summary = summarize_retrieval([DESIGN_EXAMPLE, refusal, miss])

    assert summary == {"retrieval_n": 2, "recall@1": 0.0, "recall@3": 0.5, "recall@5": 0.5, "mrr": 0.25}
    assert summarize_retrieval([refusal]) == {"retrieval_n": 0}
