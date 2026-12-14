"""Step 4 - read the postings in parallel batches, then compute the numbers.

Fan-out uses LangGraph's `Send` API: one `analyse_batch` node per batch of
`batch_size` postings, all running at once, each returning its own extraction into
the `batch_facts` channel (an append reducer). `compute_stats` runs once, after
every batch has reported, and turns the extractions into statistics in Python.
"""
from __future__ import annotations

from datetime import date

from langgraph.types import Send

from ..analysis.filters import filter_postings, location_match_kind
from ..analysis.stats import build_stats
from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..models import BatchExtraction, Posting
from ..state import BatchState, ScoutState


def analysis_set(state: ScoutState, deps: Deps) -> list[Posting]:
    """The exact postings the statistics will be computed over."""
    postings = list((state.get("postings") or {}).values())
    relevant = filter_postings(postings, state["request"], state["plan"])
    relevant.sort(key=lambda p: (p.posted_at or date.min, p.id), reverse=True)
    return relevant[: deps.settings.max_postings]


def chunk(items: list[Posting], size: int) -> list[list[Posting]]:
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]


def prepare_analysis(state: ScoutState, *, deps: Deps) -> dict:
    """Pass-through node: it exists so the fan-out has one clear parent edge."""
    return {}


def route_batches(state: ScoutState, *, deps: Deps) -> list[Send]:
    postings = analysis_set(state, deps)
    batches = chunk(postings, deps.settings.batch_size) or [[]]
    return [
        Send(
            "analyse_batch",
            {"batch": batch, "batch_index": index, "request": state["request"]},
        )
        for index, batch in enumerate(batches)
    ]


def analyse_batch(state: BatchState, *, deps: Deps) -> dict:
    batch = state.get("batch") or []
    index = state.get("batch_index", 0)
    if not batch:
        return {
            "batch_facts": [BatchExtraction(batch_index=index, notes=["nothing to analyse"])],
        }
    try:
        extraction = deps.llm.extract_batch(
            request=state["request"], postings=batch, batch_index=index
        )
        return {"batch_facts": [extraction]}
    except Exception as exc:
        fallback = OfflineLLM().extract_batch(
            request=state["request"], postings=batch, batch_index=index
        )
        return {
            "batch_facts": [fallback],
            "warnings": [
                f"batch {index} extraction fell back to the rule-based reader ({exc})"
            ],
        }


def compute_stats(state: ScoutState, *, deps: Deps) -> dict:
    postings = analysis_set(state, deps)
    extractions = sorted(state.get("batch_facts") or [], key=lambda b: b.batch_index)
    facts = [fact for extraction in extractions for fact in extraction.facts]
    findings = [finding for extraction in extractions for finding in extraction.findings]

    stats, warnings, converted = build_stats(
        postings,
        facts,
        currency=state["request"].currency,
        fx=deps.fx,
        now=deps.clock(),
    )
    country_only = sum(
        1
        for posting in postings
        if location_match_kind(posting, state["plan"], state["request"]) == "country"
    )
    if country_only:
        warnings.append(
            f"{country_only} of {len(postings)} postings are remote roles open to the country, "
            f"not roles based in {state['request'].location}; treat the location as an eligibility "
            "filter rather than a local market"
        )
    if state.get("postings") and len(postings) < len(state["postings"]):
        warnings.append(
            f"{len(state['postings']) - len(postings)} posting(s) were fetched but did not match the "
            "request closely enough to analyse"
        )
    update: dict = {"stats": stats, "warnings": warnings, "findings": findings}
    if converted:
        update["fx_converted"] = converted
    return update
