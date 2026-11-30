"""Golden set schema and loading."""

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel, Field


class Expected(BaseModel):
    """Machine-checkable expectations; `must_include` is an AND of OR groups, `must_not_include` fails on any match."""

    points: int | None = None
    fine_pln: int | None = None
    must_include: list[list[str]] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    refusal: bool = False


class GoldenQuestion(BaseModel):
    """One benchmark question."""

    id: str
    question: str
    answer: str
    expected: Expected
    source_ids: list[str] = Field(default_factory=list)


def load_golden(path: Path) -> list[GoldenQuestion]:
    """Load a golden set from JSONL."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldenQuestion.model_validate_json(line) for line in lines if line.strip()]


def golden_label(path: Path) -> str:
    """Return a short label such as `g1` for `golden_v1.jsonl`."""
    match = re.search(r"v(\d+)", path.stem)
    return f"g{match.group(1)}" if match else path.stem


def golden_hash(path: Path) -> str:
    """Return the SHA-256 digest of a golden file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
