"""Step 1 - read the request and decide whether it is searchable."""
from __future__ import annotations

from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..state import ScoutState


def intake_node(state: ScoutState, *, deps: Deps) -> dict:
    raw = state.get("raw_request", "")
    warnings: list[str] = []
    try:
        result = deps.llm.intake(raw)
    except Exception as exc:
        # A model outage must not stop the run: the rule-based parser is a
        # complete implementation of this step, just a blunter one.
        warnings.append(f"intake model call failed ({exc}); used the rule-based parser")
        result = OfflineLLM().intake(raw)

    return {
        "request": result.request,
        "ambiguities": result.ambiguities,
        "clarification_rounds": state.get("clarification_rounds", 0),
        "warnings": warnings,
    }


def route_after_intake(state: ScoutState, *, deps: Deps) -> str:
    """The first routing decision: pause and ask, or go straight to planning."""
    ambiguities = state.get("ambiguities") or []
    rounds = state.get("clarification_rounds", 0)
    if ambiguities and rounds < deps.settings.max_clarification_rounds:
        return "clarify"
    return "plan"
