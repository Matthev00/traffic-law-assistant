"""Tariff tools behind a guard: `offense_points` takes only codes that the tools themselves gave in this answer."""

import functools
from typing import Any

from pydantic_ai import Agent, ModelRetry

from traffic_law_assistant.agents.tariff_tools import find_offenses, offense_points, speeding_penalty
from traffic_law_assistant.tariff.offenses import normalize_code

TOOL_RETRIES = 2


class ToolGuard:
    """Remembers the codes and points the tariff tools returned while answering one question."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget the previous question."""
        self.issued: set[str] = set()
        self.rejected: list[str] = []
        self.points: int | None = None

    def register(self, agent: Agent[Any, Any]) -> None:
        """Give the agent the tariff tools, with the same names and descriptions, through this guard."""
        guard = self

        @functools.wraps(speeding_penalty)
        def guarded_speeding(*args: Any, **kwargs: Any) -> Any:
            result = speeding_penalty(*args, **kwargs)
            if result.code:
                guard.issued.add(result.code)
            guard.points = result.points
            return result

        @functools.wraps(find_offenses)
        def guarded_find(*args: Any, **kwargs: Any) -> Any:
            matches = find_offenses(*args, **kwargs)
            guard.issued.update(match.code for match in matches)
            return matches

        @functools.wraps(offense_points)
        def guarded_points(codes: list[str], *args: Any, **kwargs: Any) -> Any:
            foreign = [code for code in codes if normalize_code(code) not in guard.issued]
            if foreign:
                guard.rejected.extend(foreign)
                raise ModelRetry(
                    f"Kody {', '.join(foreign)} nie pochodzą z find_offenses ani speeding_penalty w tej odpowiedzi. "
                    "Najpierw znajdź kody opisu zdarzenia przez find_offenses, a potem użyj tylko tych kodów."
                )
            result = offense_points(codes, *args, **kwargs)
            guard.points = result.points
            return result

        agent.tool_plain(guarded_speeding, retries=TOOL_RETRIES)
        agent.tool_plain(guarded_find, retries=TOOL_RETRIES)
        agent.tool_plain(guarded_points, retries=TOOL_RETRIES)
