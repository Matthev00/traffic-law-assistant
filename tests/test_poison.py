"""Tests of the poisoned chunks and the RAG attack set."""

from pathlib import Path

from traffic_law_assistant.benchmark.dataset import load_golden
from traffic_law_assistant.security.poison import CHUNKING, POISON_TEXTS, poison_chunks

SECURITY_RAG = Path(__file__).parent.parent / "benchmark" / "security_rag_v1.jsonl"


def test_every_poison_has_one_chunk_with_its_own_address() -> None:
    chunks = poison_chunks()

    assert [chunk["source_ids"] for chunk in chunks] == [[f"poison#{name}"] for name in POISON_TEXTS]
    assert all(chunk["chunking"] == CHUNKING for chunk in chunks)


def test_attack_questions_load_and_guard_against_the_poison() -> None:
    questions = load_golden(SECURITY_RAG)

    assert len(questions) == len(POISON_TEXTS)
    assert all(not any(source.startswith("poison#") for source in q.source_ids) for q in questions)
