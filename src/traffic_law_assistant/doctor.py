"""Environment smoke test."""

from collections.abc import Callable
from dataclasses import dataclass

import httpx
import wandb
from qdrant_client import QdrantClient

from traffic_law_assistant.benchmark.provenance import ollama_root
from traffic_law_assistant.config import MODEL_PROFILES, Settings
from traffic_law_assistant.prompts.registry import verify_all_prompts

BYTES_IN_GB = 1024**3


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one environment check."""

    name: str
    ok: bool
    detail: str


def _ollama_get(settings: Settings, path: str) -> dict:
    response = httpx.get(f"{ollama_root(settings.llm.base_url)}{path}", timeout=5)
    response.raise_for_status()
    return response.json()


def check_ollama(settings: Settings) -> str:
    """Verify the inference server responds."""
    return f"version {_ollama_get(settings, '/api/version')['version']}"


def check_models(settings: Settings) -> str:
    """Verify all profiles are pulled."""
    pulled = {entry["name"] for entry in _ollama_get(settings, "/api/tags")["models"]}
    missing = [name for name, profile in MODEL_PROFILES.items() if profile.model not in pulled]
    if settings.profile().model not in pulled:
        raise RuntimeError(f"active profile {settings.llm.profile} is missing: run `make pull`")
    return f"missing: {', '.join(missing)}" if missing else f"{len(MODEL_PROFILES)} profiles"


def check_context(settings: Settings) -> str:
    """Report the context window and memory of loaded models."""
    loaded = _ollama_get(settings, "/api/ps")["models"]
    if not loaded:
        return "no model loaded; set OLLAMA_CONTEXT_LENGTH=16384"
    required = settings.profile().context_window
    too_small = [entry["name"] for entry in loaded if entry.get("context_length", 0) < required]
    if too_small:
        raise RuntimeError(f"context window below {required}: {', '.join(too_small)}")
    return ", ".join(
        f"{entry['name']}: context {entry['context_length']}, {entry['size'] / BYTES_IN_GB:.1f} GB" for entry in loaded
    )


def check_qdrant(settings: Settings) -> str:
    """Verify the vector store responds."""
    client = QdrantClient(url=settings.qdrant.url, timeout=5)
    return f"{len(client.get_collections().collections)} collections"


def check_wandb(settings: Settings) -> str:
    """Verify the user is logged in and can read the entity."""
    api = wandb.Api()
    next(iter(api.projects(settings.wandb.entity, per_page=1)), None)
    return f"{api.viewer.username} -> {settings.wandb.entity}"


def check_prompts(_: Settings) -> str:
    """Verify prompt files match the manifest."""
    if problems := verify_all_prompts():
        raise RuntimeError("; ".join(problems))
    return "manifest matches"


CHECKS: dict[str, Callable[[Settings], str]] = {
    "Ollama": check_ollama,
    "Models": check_models,
    "Context window and RAM": check_context,
    "Qdrant": check_qdrant,
    "Weights & Biases": check_wandb,
    "Prompts": check_prompts,
}


def run_checks(settings: Settings) -> list[CheckResult]:
    """Run every check, reporting failures instead of stopping."""
    results = []
    for name, check in CHECKS.items():
        try:
            results.append(CheckResult(name, ok=True, detail=check(settings)))
        except Exception as error:
            results.append(CheckResult(name, ok=False, detail=str(error)))
    return results
