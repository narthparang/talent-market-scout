"""Step 5 - write the brief, then close the run.

The model drafts prose from the computed statistics; this module is the gate it
has to pass: support counts are capped at the number of postings analysed,
confidence is clamped to the published thresholds, and the outlook is reconciled
with the rule table. If the model is unavailable or malformed, the deterministic
drafter produces the same structure, so the run always ends with a brief.
"""
from __future__ import annotations

import json
from pathlib import Path

from langgraph.store.base import BaseStore

from ..analysis.confidence import CONFIDENCE_RULES, clamp_insight, reconcile_outlook
from ..analysis.stats import format_money
from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..models import MarketBrief, RunNotes
from ..state import ScoutState


def describe_sources(deps: Deps) -> list[str]:
    provider = deps.provider
    if getattr(provider, "name", "") == "fixture":
        meta: dict = {}
        try:
            meta = json.loads(Path(provider.path).read_text())
        except Exception:
            meta = {}
        source = meta.get("source", "captured posting snapshot")
        when = meta.get("captured_at", "unknown date")
        url = meta.get("source_url", "")
        return [f"{source} snapshot captured {when}" + (f" ({url})" if url else "")]
    return [f"Adzuna jobs API (country={deps.settings.adzuna_country})"]


def build_run_notes(state: ScoutState, deps: Deps, stats) -> RunNotes:
    salary = stats.salary
    fx_note = None
    if salary and salary.converted_currencies:
        fx_note = deps.fx.note(
            [f"{c}->{salary.currency}" for c in salary.converted_currencies], salary.currency
        )
    return RunNotes(
        mode="offline" if deps.settings.offline else "live",
        provider=deps.settings.provider,
        thread_id=state.get("thread_id", ""),
        started_at=state.get("started_at"),
        questions_asked=list(state.get("qa") or []),
        postings_fetched=len(state.get("postings") or {}),
        postings_analysed=stats.postings_analysed,
        duplicates_removed=state.get("duplicates_removed", 0),
        search_attempts=state.get("fetch_attempts", 0),
        broadens=state.get("broadens", 0),
        queries=list(state.get("queries") or []),
        assumptions=list(state.get("assumptions") or []),
        warnings=list(state.get("warnings") or []),
        currency=state["request"].currency,
        fx_note=fx_note,
    )


def _fallback_insights(stats, request) -> list:
    """Last-resort insights so a brief is never empty."""
    from ..models import Insight

    money = lambda v: format_money(v, stats.salary.currency) if stats.salary else "n/a"
    out = [
        Insight(
            text=f"{stats.postings_analysed} relevant postings from {stats.distinct_employers} employers.",
            confidence="Low",
            support=stats.postings_analysed,
            basis="postings analysed",
        )
    ]
    if stats.salary and stats.salary.n_disclosed:
        out.append(
            Insight(
                text=f"Median advertised pay is {money(stats.salary.median)} across "
                f"{stats.salary.n_disclosed} postings that state it.",
                confidence="Low",
                support=stats.salary.n_disclosed,
                basis="disclosed pay only",
            )
        )
    return out


def write_brief(state: ScoutState, *, deps: Deps) -> dict:
    request = state["request"]
    stats = state["stats"]
    findings = list(state.get("findings") or [])
    warnings: list[str] = []

    try:
        draft = deps.llm.draft_brief(
            request=request, stats=stats, findings=findings, rules=CONFIDENCE_RULES
        )
    except Exception as exc:
        warnings.append(f"brief writer failed ({exc}); used the deterministic writer")
        draft = OfflineLLM().draft_brief(
            request=request, stats=stats, findings=findings, rules=CONFIDENCE_RULES
        )

    insights = []
    for insight in draft.insights:
        if not insight.text.strip():
            continue
        capped = insight.model_copy(update={"support": min(insight.support, stats.postings_analysed)})
        insights.append(clamp_insight(capped, stats.postings_analysed))
    if not insights:
        insights = _fallback_insights(stats, request)
        warnings.append("no usable insights came back from the model; used the deterministic ones")

    outlook, reason, outlook_warning = reconcile_outlook(draft.outlook, stats)
    if outlook_warning:
        warnings.append(outlook_warning)

    brief = MarketBrief(
        role=request.role,
        location=request.location,
        currency=request.currency,
        generated_at=deps.clock(),
        summary=draft.summary.strip(),
        insights=insights,
        recommendation=draft.recommendation,
        outlook=outlook,
        outlook_reason=reason,
        confidence_rules=CONFIDENCE_RULES,
        stats=stats,
        run_notes=build_run_notes(state, deps, stats),
        data_sources=describe_sources(deps),
    )
    return {"brief": brief, "warnings": warnings}


def finalize_node(state: ScoutState, store: BaseStore, *, deps: Deps) -> dict:
    brief = state["brief"]
    notes = brief.run_notes.model_copy(
        update={
            "finished_at": deps.clock(),
            "llm_calls": int(getattr(deps.llm, "calls", 0) or 0),
            "llm_fallbacks": int(getattr(deps.llm, "fallbacks_used", 0) or 0),
        }
    )
    brief = brief.model_copy(update={"run_notes": notes})

    # Long-term memory: remember the currency this run settled on.
    try:
        store.put(
            ("prefs",),
            "profile",
            {
                "currency": brief.currency,
                "last_role": brief.role,
                "last_location": brief.location,
            },
        )
    except Exception:
        pass  # memory is a bonus, never a reason to fail a run

    return {"brief": brief, "status": "done"}
