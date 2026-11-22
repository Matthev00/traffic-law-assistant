"""Sparse BM25 vectors: document weights are computed here, IDF is applied by Qdrant."""

import re
import zlib
from collections import Counter
from collections.abc import Callable

TOKEN = re.compile(r"[a-ząćęłńóśźż]{1,2}-\d+[a-z]?|\w+")
K1 = 1.2
B = 0.75

Normalizer = Callable[[str], str]


def tokenize(text: str, normalize: Normalizer | None = None) -> list[str]:
    """Split text into lowercase tokens, keeping sign codes such as `b-25` whole; optionally lemmatize words.

    >>> tokenize("Znak B-25 „zakaz wyprzedzania”")
    ['znak', 'b-25', 'zakaz', 'wyprzedzania']
    >>> tokenize("kasku kaskiem B-25", normalize=lambda word: word[:4])
    ['kask', 'kask', 'b-25']
    """
    tokens = TOKEN.findall(text.lower())
    if normalize is None:
        return tokens
    return [normalize(token) if token.isalpha() else token for token in tokens]


def term_id(token: str) -> int:
    """Map a token to a stable sparse vector index."""
    return zlib.crc32(token.encode("utf-8"))


def to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    """Return sorted indices and their values."""
    indices = sorted(weights)
    return indices, [weights[index] for index in indices]


def document_vector(
    text: str,
    average_length: float,
    normalize: Normalizer | None = None,
    k1: float = K1,
    b: float = B,
) -> tuple[list[int], list[float]]:
    """Return the BM25 term-frequency part for each term of a document.

    >>> indices, values = document_vector("kask kask rower", average_length=3.0)
    >>> sorted(round(value, 3) for value in values)
    [1.0, 1.375]
    """
    tokens = tokenize(text, normalize)
    norm = k1 * (1 - b + b * len(tokens) / average_length)
    weights: dict[int, float] = {}
    for token, count in Counter(tokens).items():
        index = term_id(token)
        weights[index] = weights.get(index, 0.0) + count * (k1 + 1) / (count + norm)
    return to_sparse(weights)


def query_vector(text: str, normalize: Normalizer | None = None) -> tuple[list[int], list[float]]:
    """Return weight 1 for every distinct query term; Qdrant multiplies it by IDF.

    >>> len(query_vector("kask kask rower")[0])
    2
    """
    return to_sparse(dict.fromkeys((term_id(token) for token in tokenize(text, normalize)), 1.0))


def average_length(texts: list[str], normalize: Normalizer | None = None) -> float:
    """Return the average number of tokens per document."""
    return sum(len(tokenize(text, normalize)) for text in texts) / max(len(texts), 1)
