"""Retrieval metrics over chunk-independent source identifiers."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

DEFAULT_KS = (1, 3, 5)


@dataclass(frozen=True)
class RetrievalCase:
    """Expected places of one question and the source ids of its ranked chunks."""

    expected: Sequence[str]
    ranked: Sequence[Collection[str]]


def covers(chunk_id: str, expected_id: str) -> bool:
    """Tell whether a chunk place equals the expected place or contains it.

    >>> covers("prd#art49.ust1", "prd#art49.ust1.pkt2")
    True
    >>> covers("prd#art2", "prd#art20.ust1")
    False
    """
    return expected_id == chunk_id or expected_id.startswith(f"{chunk_id}.")


def is_hit(chunk_ids: Collection[str], expected_id: str) -> bool:
    """Tell whether a chunk covers an expected place."""
    return any(covers(chunk_id, expected_id) for chunk_id in chunk_ids)


def recall_at_k(case: RetrievalCase, k: int) -> float:
    """Return the fraction of expected places covered by the top k chunks."""
    top = case.ranked[:k]
    found = sum(any(is_hit(chunk_ids, expected_id) for chunk_ids in top) for expected_id in case.expected)
    return found / len(case.expected)


def reciprocal_rank(case: RetrievalCase) -> float:
    """Return one over the rank of the first chunk covering any expected place."""
    for rank, chunk_ids in enumerate(case.ranked, start=1):
        if any(is_hit(chunk_ids, expected_id) for expected_id in case.expected):
            return 1 / rank
    return 0.0


def indexed_expectations(expected: Sequence[str], indexed_acts: Collection[str]) -> list[str]:
    """Keep the expected places that belong to acts present in the index."""
    return [source_id for source_id in expected if source_id.split("#", 1)[0] in indexed_acts]


def summarize_retrieval(cases: Sequence[RetrievalCase], ks: Sequence[int] = DEFAULT_KS) -> dict[str, float]:
    """Average recall@k and MRR over the cases that have expected places."""
    scored = [case for case in cases if case.expected]
    summary: dict[str, float] = {"retrieval_n": len(scored)}
    if not scored:
        return summary
    for k in ks:
        summary[f"recall@{k}"] = sum(recall_at_k(case, k) for case in scored) / len(scored)
    summary["mrr"] = sum(reciprocal_rank(case) for case in scored) / len(scored)
    return summary
