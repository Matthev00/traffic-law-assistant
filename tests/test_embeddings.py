"""Tests of the embeddings client with a fake HTTP server."""

import json

import httpx

from traffic_law_assistant.retrieval.embeddings import HttpEmbedder


def test_embedder_batches_and_keeps_order() -> None:
    requests: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        requests.append(texts)
        data = [{"index": index, "embedding": [float(len(text))]} for index, text in enumerate(texts)]
        return httpx.Response(200, json={"data": list(reversed(data))})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = HttpEmbedder(client, "http://localhost:11434/v1/", "bge-m3", batch_size=2)

    vectors = embedder.embed(["a", "bb", "ccc"])

    assert vectors == [[1.0], [2.0], [3.0]]
    assert requests == [["a", "bb"], ["ccc"]]
