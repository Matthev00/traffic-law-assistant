"""Pull every model profile into the local Ollama."""

import subprocess

from traffic_law_assistant.config import MODEL_PROFILES


def main() -> None:
    """Run `ollama pull` for each profile."""
    for profile in MODEL_PROFILES.values():
        subprocess.run(["ollama", "pull", profile.model], check=True)


if __name__ == "__main__":
    main()
