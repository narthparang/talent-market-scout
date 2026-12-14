"""Step 3a - turn the request into a search plan.

Also where the optional second pause lives (approve or edit the plan before any
API budget is spent), and where long-term memory is read: a currency the user
settled on in an earlier run is reused when this request does not name one.
"""
from __future__ import annotations

import re

from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..state import ScoutState

CURRENCY_HINTS = re.compile(
    r"\b(inr|usd|eur|gbp|aud|cad|sgd|aed|rupees?|dollars?|euros?|pounds?)\b|[₹$€£]",
    re.IGNORECASE,
)
PROFILE_NAMESPACE = ("prefs",)
PROFILE_KEY = "profile"


def mentions_currency(text: str) -> bool:
    return bool(CURRENCY_HINTS.search(text or ""))


def _remembered_currency(store: BaseStore) -> str | None:
    try:
        item = store.get(PROFILE_NAMESPACE, PROFILE_KEY)
    except Exception:
        return None
    if not item or not isinstance(item.value, dict):
        return None
    value = item.value.get("currency")
    return value.upper() if isinstance(value, str) else None


def plan_node(state: ScoutState, store: BaseStore, *, deps: Deps) -> dict:
    request = state["request"]
    settings = deps.settings
    warnings: list[str] = []
    assumptions: list[str] = []

    remembered = _remembered_currency(store)
    if remembered and not mentions_currency(request.raw or "") and remembered != request.currency:
        assumptions.append(
            f"used the currency you picked in an earlier run ({remembered}); say the currency if you want another"
        )
        request = request.model_copy(update={"currency": remembered})

    try:
        plan = deps.llm.plan(
            request, days_back=settings.default_days_back, target=settings.target_postings
        )
    except Exception as exc:
        warnings.append(f"planning model call failed ({exc}); used the rule-based planner")
        plan = OfflineLLM().plan(
            request, days_back=settings.default_days_back, target=settings.target_postings
        )

    if not plan.query_terms:
        plan = plan.model_copy(update={"query_terms": list(plan.title_variants) or [request.role]})
    if not plan.location_aliases:
        plan = plan.model_copy(update={"location_aliases": [plan.location] if plan.location else []})

    # --- optional second pause: approve or edit the plan ------------------
    if settings.require_plan_approval:
        decision = interrupt(
            {
                "type": "plan_approval",
                "plan": plan.model_dump(),
                "request": request.model_dump(),
                "instructions": "approve the plan, or send edits as text",
            }
        )
        approved = True
        edits = ""
        if isinstance(decision, dict):
            approved = bool(decision.get("approved", True))
            edits = str(decision.get("edits") or "").strip()
        elif isinstance(decision, str):
            edits = decision.strip()
        if edits:
            plan = plan.model_copy(update={"query_terms": [*plan.query_terms, edits]})
            assumptions.append(f"you edited the search plan: {edits}")
        if not approved and not edits:
            assumptions.append("plan was not approved and no edits were given; continued with the original plan")

    return {
        "request": request,
        "plan": plan,
        "plan_approved": True,
        "assumptions": assumptions,
        "warnings": warnings,
    }
