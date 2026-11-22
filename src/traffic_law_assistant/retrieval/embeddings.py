"""Text embeddings from an OpenAI-compatible endpoint; Ollama serves them at `/v1/embeddings`."""

from typing import Protocol

import httpx

from traffic_law_assistant.config import Settings


class Embedder(Protocol):
    """Anything that turns texts into vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        ...


class HttpEmbedder:
    """Embedder calling `POST {base_url}/embeddings` in batches."""

    def __init__(self, client: httpx.Client, base_url: str, model: str, batch_size: int = 32) -> None:
        self.client = client
        self.url = f"{base_url.rstrip('/')}/embeddings"
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            data = self.client.post(self.url, json={"model": self.model, "input": batch}).raise_for_status().json()
            vectors.extend(item["embedding"] for item in sorted(data["data"], key=lambda item: item["index"]))
        return vectors


def build_embedder(settings: Settings) -> HttpEmbedder:
    """Return an embedder for the model in `QDRANT_EMBED_MODEL`, served by the LLM endpoint."""
    headers = {"Authorization": f"Bearer {settings.llm.api_key.get_secret_value()}"}
    client = httpx.Client(timeout=settings.llm.timeout_s, headers=headers)
    return HttpEmbedder(client, settings.llm.base_url, settings.qdrant.embed_model)
