"""Step 3b - gather postings, then decide whether to broaden.

The fetch node hands the model a LangChain tool and lets it choose the queries.
The tool writes every posting it saw into a recorder, so the graph keeps the full
dataset even though the model only gets a summary back. Deduplication happens in
the recorder (across pages and across providers) and again structurally in the
`postings` state channel, which merges by dedupe key.
"""
from __future__ import annotations

from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..state import ScoutState
from ..tools.search_tool import SearchRecorder, build_search_tool


def fetch_node(state: ScoutState, *, deps: Deps) -> dict:
    plan = state["plan"]
    request = state["request"]
    warnings: list[str] = []
    recorder = SearchRecorder()
    tool = build_search_tool(deps.provider, recorder)

    try:
        deps.llm.tool_loop(
            request=request, plan=plan, tool=tool, max_turns=deps.settings.max_tool_turns
        )
    except Exception as exc:
        warnings.append(f"model tool loop failed ({exc}); ran the plan's queries directly")
        OfflineLLM().tool_loop(
            request=request, plan=plan, tool=tool, max_turns=deps.settings.max_tool_turns
        )

    failed = [q for q in recorder.queries if not q.ok]
    if failed:
        warnings.append(
            f"{len(failed)} of {len(recorder.queries)} jobs-API calls failed "
            f"(last error: {failed[-1].error})"
        )
    if not recorder.postings:
        warnings.append("the jobs API returned no postings for this plan")

    return {
        "postings": recorder.postings,
        "queries": recorder.queries,
        "fetch_attempts": state.get("fetch_attempts", 0) + 1,
        "duplicates_removed": state.get("duplicates_removed", 0) + recorder.duplicates,
        "warnings": warnings,
    }


def route_after_fetch(state: ScoutState, *, deps: Deps) -> str:
    """The second routing decision: enough postings, or broaden and fetch again."""
    from ..analysis.filters import filter_postings

    postings = list((state.get("postings") or {}).values())
    relevant = filter_postings(postings, state["request"], state["plan"])
    enough = len(relevant) >= deps.settings.min_postings
    if not enough and state.get("broadens", 0) < deps.settings.max_broadens:
        return "broaden"
    return "prepare_analysis"


def broaden_node(state: ScoutState, *, deps: Deps) -> dict:
    """Widen the search, at most twice, and say what was widened."""
    plan = state["plan"].model_copy(deep=True)
    request = state["request"]
    plan.broadens += 1
    assumptions: list[str] = []

    if plan.broadens == 1:
        plan.days_back = min(plan.days_back * 2, 90)
        head = request.role.split()[-1] if request.role.split() else ""
        if head and head.lower() not in [v.lower() for v in plan.title_variants]:
            plan.title_variants.append(head)
            plan.query_terms.append(head)
        assumptions.append(
            f"broadened the search (attempt {plan.broadens}): window extended to {plan.days_back} days "
            f"and the title match widened"
        )
    else:
        plan.location = ""
        plan.location_aliases = sorted(set([*plan.location_aliases, "remote", "worldwide", "anywhere"]))
        assumptions.append(
            f"broadened the search again (attempt {plan.broadens}): dropped the location filter"
        )

    return {"plan": plan, "broadens": plan.broadens, "assumptions": assumptions}
