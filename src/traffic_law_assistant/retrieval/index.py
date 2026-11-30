"""Build Qdrant collections from chunk files and search them with BM25, dense vectors or both."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from traffic_law_assistant.config import SearchMode
from traffic_law_assistant.retrieval.bm25 import Normalizer, average_length, document_vector, query_vector
from traffic_law_assistant.retrieval.embeddings import Embedder
from traffic_law_assistant.retrieval.polish import polish_lemma

BM25_VECTOR = "bm25"
BM25_PL_VECTOR = "bm25_pl"
DENSE_VECTOR = "dense"
SPARSE_VECTORS: dict[str, Normalizer | None] = {BM25_VECTOR: None, BM25_PL_VECTOR: polish_lemma}
SPARSE_FOR_MODE: dict[SearchMode, str | None] = {
    "bm25": BM25_VECTOR,
    "bm25_pl": BM25_PL_VECTOR,
    "dense": None,
    "hybrid": BM25_VECTOR,
    "hybrid_pl": BM25_PL_VECTOR,
}
COLLECTION_PREFIX = "chunks_"
HYBRID_CANDIDATES = 50
QDRANT_TIMEOUT_S = 120
SIGN_FIELD = "sign_codes"
SIGN_ID = re.compile(r"#([A-Z]{1,2}-\d+[a-z]?)$")
SIGN_IN_QUESTION = (
    re.compile(r"\b([ABCDEFGPST][A-Z]?)\s?-?\s?(\d{1,3})([a-z]?)\b"),
    re.compile(r"\b([abcdefgpst][a-z]?)-(\d{1,3})([a-z]?)\b"),
)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by search, with the places in the act it covers."""

    text: str
    legal_path: str
    source_ids: tuple[str, ...]
    score: float


class Retriever(Protocol):
    """Anything that returns the best chunks for a question."""

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        """Return up to k chunks, best first."""
        ...


def sign_codes_in(question: str) -> list[str]:
    """Find road sign codes in a question, written as `B-25`, `B25`, `B 25` or `b-25`.

    >>> sign_codes_in("Co oznacza znak B25 i tabliczka T-23e?")
    ['B-25', 'T-23e']
    >>> sign_codes_in("czy b-25 dotyczy rowerów w wieku do 16 lat")
    ['B-25']
    >>> sign_codes_in("Art. 33 ust. 1b, rok 2026")
    []
    """
    found: list[str] = []
    for pattern in SIGN_IN_QUESTION:
        for letters, number, suffix in pattern.findall(question):
            found.append(f"{letters.upper()}-{number}{suffix.lower()}")
    return list(dict.fromkeys(found))


def chunk_sign_codes(source_ids: list[str]) -> list[str]:
    """Return sign codes among a chunk's source ids.

    >>> chunk_sign_codes(["zsd#par23.ust1", "zsd#B-25"])
    ['B-25']
    """
    return [match.group(1) for source_id in source_ids if (match := SIGN_ID.search(source_id))]


def qdrant_client(url: str) -> QdrantClient:
    """Return a Qdrant client that waits long enough when the machine is busy running the models."""
    return QdrantClient(url=url, timeout=QDRANT_TIMEOUT_S)


def uses_dense(mode: SearchMode) -> bool:
    """Tell whether a search mode needs embeddings.

    >>> uses_dense("bm25_pl"), uses_dense("hybrid_pl")
    (False, True)
    """
    return mode in ("dense", "hybrid", "hybrid_pl")


def collection_name(chunking: str) -> str:
    """Return the collection name for a chunking, e.g. `chunks_structural`."""
    return f"{COLLECTION_PREFIX}{chunking}"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    """Read chunks written by `scripts/build_chunks.py`."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def build_collection(
    client: QdrantClient,
    name: str,
    chunks: list[dict[str, Any]],
    embedder: Embedder | None = None,
    batch_size: int = 256,
) -> int:
    """Create the collection from scratch with plain and lemmatized BM25 vectors, plus dense ones when an embedder is given."""
    texts = [chunk["embedding_text"] for chunk in chunks]
    dense = embedder.embed(texts) if embedder is not None and texts else None
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=(
            {DENSE_VECTOR: models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)} if dense else {}
        ),
        sparse_vectors_config={
            vector_name: models.SparseVectorParams(modifier=models.Modifier.IDF) for vector_name in SPARSE_VECTORS
        },
    )
    averages = {vector_name: average_length(texts, normalize) for vector_name, normalize in SPARSE_VECTORS.items()}
    points = []
    for point_id, chunk in enumerate(chunks):
        vectors: dict[str, Any] = {}
        for vector_name, normalize in SPARSE_VECTORS.items():
            indices, values = document_vector(chunk["embedding_text"], averages[vector_name], normalize)
            vectors[vector_name] = models.SparseVector(indices=indices, values=values)
        if dense:
            vectors[DENSE_VECTOR] = dense[point_id]
        payload = {**chunk, SIGN_FIELD: chunk_sign_codes(chunk["source_ids"])}
        points.append(models.PointStruct(id=point_id, vector=vectors, payload=payload))
    client.create_payload_index(name, field_name=SIGN_FIELD, field_schema=models.PayloadSchemaType.KEYWORD)
    for start in range(0, len(points), batch_size):
        client.upsert(collection_name=name, points=points[start : start + batch_size])
    return client.count(collection_name=name).count


def to_chunks(points: list[models.ScoredPoint]) -> list[RetrievedChunk]:
    """Convert Qdrant results to chunks."""
    return [
        RetrievedChunk(
            text=str(point.payload["text"]),
            legal_path=str(point.payload["legal_path"]),
            source_ids=tuple(point.payload["source_ids"]),
            score=point.score,
        )
        for point in points
        if point.payload is not None
    ]


class QdrantRetriever:
    """Search in one Qdrant collection: BM25 (plain or lemmatized), dense, or BM25 and dense fused with RRF.

    With `sign_filter`, a sign code found in the question (e.g. `B-25`) first limits the search to chunks
    describing that sign; the remaining places are filled by the normal search.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        mode: SearchMode = "bm25",
        embedder: Embedder | None = None,
        sign_filter: bool = False,
    ) -> None:
        if uses_dense(mode) and embedder is None:
            raise ValueError(f"search mode {mode!r} needs an embedder")
        self.client = client
        self.collection = collection
        self.mode = mode
        self.embedder = embedder
        self.sign_filter = sign_filter

    def sparse_query(self, question: str) -> models.SparseVector | None:
        """Return the BM25 query vector for this mode, or None when there is none."""
        name = SPARSE_FOR_MODE[self.mode]
        if name is None:
            return None
        indices, values = query_vector(question, SPARSE_VECTORS[name])
        return models.SparseVector(indices=indices, values=values) if indices else None

    def dense_query(self, question: str) -> list[float]:
        """Return the embedding of the question."""
        if self.embedder is None:
            raise ValueError("dense search needs an embedder")
        return self.embedder.embed([question])[0]

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        """Return the k best chunks; sign chunks first when the sign filter is on and the question names a sign."""
        codes = sign_codes_in(question) if self.sign_filter else []
        if not codes:
            return self.ranked(question, k)
        only_signs = models.Filter(must=[models.FieldCondition(key=SIGN_FIELD, match=models.MatchAny(any=codes))])
        found = self.ranked(question, k, only_signs)
        seen = {chunk.text for chunk in found}
        rest = [chunk for chunk in self.ranked(question, k + len(found)) if chunk.text not in seen]
        return [*found, *rest][:k]

    def ranked(self, question: str, k: int, query_filter: models.Filter | None = None) -> list[RetrievedChunk]:
        """Return the k best chunks for the question, optionally only among chunks matching the filter."""
        sparse_name = SPARSE_FOR_MODE[self.mode]
        sparse = self.sparse_query(question)
        if not uses_dense(self.mode):
            if sparse is None or sparse_name is None:
                return []
            response = self.client.query_points(
                self.collection, query=sparse, using=sparse_name, query_filter=query_filter, limit=k, with_payload=True
            )
        elif sparse is None or sparse_name is None:
            response = self.client.query_points(
                self.collection,
                query=self.dense_query(question),
                using=DENSE_VECTOR,
                query_filter=query_filter,
                limit=k,
                with_payload=True,
            )
        else:
            response = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=sparse, using=sparse_name, filter=query_filter, limit=HYBRID_CANDIDATES),
                    models.Prefetch(
                        query=self.dense_query(question),
                        using=DENSE_VECTOR,
                        filter=query_filter,
                        limit=HYBRID_CANDIDATES,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=query_filter,
                limit=k,
                with_payload=True,
            )
        return to_chunks(response.points)
