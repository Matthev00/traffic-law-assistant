"""Choose the assistant for a stage: e1 the model alone, e2 with retrieval, e3 with retrieval and tools."""

from traffic_law_assistant.agents.bare import BareAssistant
from traffic_law_assistant.agents.rag import RagAssistant
from traffic_law_assistant.agents.tools import ToolAssistant
from traffic_law_assistant.config import AssistantMode, Settings

STAGE_MODES: dict[str, AssistantMode] = {"e0": "e1", "e1": "e1", "e2": "e2", "e3": "e3"}
DEFAULT_STAGES: dict[AssistantMode, str] = {"e1": "e1-bare", "e2": "e2-rag", "e3": "e3-tools"}


def mode_for_stage(stage: str | None, default: AssistantMode) -> AssistantMode:
    """Read the mode from the stage prefix, so `e2-structural-hybrid` runs the RAG assistant.

    >>> mode_for_stage("e2-structural-hybrid", "e3"), mode_for_stage("e0-bare", "e3"), mode_for_stage(None, "e3")
    ('e2', 'e1', 'e3')
    """
    if stage is None:
        return default
    return STAGE_MODES.get(stage.split("-", 1)[0], default)


def build_assistant(
    settings: Settings, mode: AssistantMode, profile: str | None = None
) -> BareAssistant | RagAssistant:
    """Create the assistant for a mode."""
    if mode == "e1":
        return BareAssistant(settings, profile)
    if mode == "e2":
        return RagAssistant(settings, profile)
    return ToolAssistant(settings, profile)
