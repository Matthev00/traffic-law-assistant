"""Immutable, versioned prompts tracked by a hash manifest."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from traffic_law_assistant.schemas import PromptRef

PROMPTS_DIR = Path(__file__).parent
MANIFEST_PATH = PROMPTS_DIR / "manifest.json"


class PromptIntegrityError(RuntimeError):
    """A prompt file does not match its registered hash."""


@dataclass(frozen=True)
class Prompt:
    """Prompt text with its identity."""

    text: str
    ref: PromptRef
    path: Path


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of a text."""
    return hashlib.sha256(text.encode()).hexdigest()


def read_manifest() -> dict[str, dict[str, str]]:
    """Return registered hashes as `{name: {version: sha256}}`."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _version_key(version: str) -> int:
    return int(version.removeprefix("v"))


def load_prompt(name: str, version: str | None = None) -> Prompt:
    """Load a registered prompt, verifying its hash."""
    versions = read_manifest().get(name)
    if not versions:
        raise KeyError(f"Prompt {name!r} is not registered")
    selected = version or max(versions, key=_version_key)
    if selected not in versions:
        raise KeyError(f"Prompt {name!r} has no version {selected!r}")

    path = PROMPTS_DIR / name / f"{selected}.md"
    text = path.read_text(encoding="utf-8")
    digest = sha256_text(text)
    if digest != versions[selected]:
        raise PromptIntegrityError(f"{path} changed after registration; create a new version instead")
    return Prompt(text=text, ref=PromptRef(name=name, version=selected, sha256=digest), path=path)


def verify_all_prompts() -> list[str]:
    """Return problems found across prompt files and the manifest."""
    manifest = read_manifest()
    problems: list[str] = []
    for path in sorted(PROMPTS_DIR.glob("*/v*.md")):
        registered = manifest.get(path.parent.name, {}).get(path.stem)
        if registered is None:
            problems.append(f"{path.parent.name}/{path.name} is not registered")
        elif registered != sha256_text(path.read_text(encoding="utf-8")):
            problems.append(f"{path.parent.name}/{path.name} changed after registration")
    return problems


def register_new_prompts() -> list[str]:
    """Add unregistered prompt files to the manifest without touching existing entries."""
    manifest = read_manifest()
    added: list[str] = []
    for path in sorted(PROMPTS_DIR.glob("*/v*.md")):
        versions = manifest.setdefault(path.parent.name, {})
        if path.stem not in versions:
            versions[path.stem] = sha256_text(path.read_text(encoding="utf-8"))
            added.append(f"{path.parent.name}/{path.stem}")
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return added
