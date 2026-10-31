"""Reproducibility metadata for benchmark runs."""

import subprocess

import httpx


def git_commit() -> str:
    """Return the current commit, marked when the tree is dirty."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError:
        return "uncommitted"
    return f"{commit}-dirty" if dirty.strip() else commit


def ollama_root(base_url: str) -> str:
    """Return the native Ollama address behind an OpenAI-compatible URL."""
    return base_url.rstrip("/").removesuffix("/v1")


def model_digest(base_url: str, model: str) -> str | None:
    """Return the digest of a model served by Ollama."""
    try:
        response = httpx.get(f"{ollama_root(base_url)}/api/tags", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    return next((entry["digest"] for entry in response.json()["models"] if entry["name"] == model), None)
