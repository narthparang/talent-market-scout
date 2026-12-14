"""The graph.

    START -> intake -> [clarify] -> plan -> fetch -> {broaden -> fetch} -> prepare_analysis
                                                              -> analyse_batch (xN, parallel)
                                                              -> compute_stats -> write_brief -> finalize -> END

Two conditional edges are the decisions the assessment asks for:
  intake/clarify -> pause and ask, or plan straight away
  fetch          -> broaden and fetch again, or move on with what we have

The pause is `interrupt()` inside the clarify node (and optionally inside plan for
plan approval). `MemorySaver` keeps the thread alive between the two invocations,
so `Command(resume=...)` continues from the same node with the same state.
"""
from __future__ import annotations

import uuid
from functools import partial

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from .deps import Deps
from .nodes.analyse import analyse_batch, compute_stats, prepare_analysis, route_batches
from .nodes.brief import finalize_node, write_brief
from .nodes.clarify import clarify_node, route_after_clarify
from .nodes.fetch import broaden_node, fetch_node, route_after_fetch
from .nodes.intake import intake_node, route_after_intake
from .nodes.plan import plan_node
from .state import ScoutState


#: state values are Pydantic models, so the checkpointer must know them by name.
#: Listing them explicitly (rather than relying on pickle fallback) keeps resumed
#: runs working after LangGraph tightens deserialisation.
SERIALISED_MODELS = [
    ("scout.models", "HiringRequest"),
    ("scout.models", "Ambiguity"),
    ("scout.models", "SearchPlan"),
    ("scout.models", "Posting"),
    ("scout.models", "QueryLog"),
    ("scout.models", "ClarificationQA"),
    ("scout.models", "BatchExtraction"),
    ("scout.models", "PostingFacts"),
    ("scout.models", "MarketStats"),
    ("scout.models", "SalaryStats"),
    ("scout.models", "EmployerCount"),
    ("scout.models", "SkillCount"),
    ("scout.models", "MarketBrief"),
    ("scout.models", "Insight"),
    ("scout.models", "Recommendation"),
    ("scout.models", "RunNotes"),
]


def default_checkpointer() -> MemorySaver:
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=SERIALISED_MODELS))


def build_graph(deps: Deps, *, checkpointer=None, store=None):
    graph = StateGraph(ScoutState)

    graph.add_node("intake", partial(intake_node, deps=deps))
    graph.add_node("clarify", partial(clarify_node, deps=deps))
    graph.add_node("plan", partial(plan_node, deps=deps))
    graph.add_node("fetch", partial(fetch_node, deps=deps))
    graph.add_node("broaden", partial(broaden_node, deps=deps))
    graph.add_node("prepare_analysis", partial(prepare_analysis, deps=deps))
    graph.add_node("analyse_batch", partial(analyse_batch, deps=deps))
    graph.add_node("compute_stats", partial(compute_stats, deps=deps))
    graph.add_node("write_brief", partial(write_brief, deps=deps))
    graph.add_node("finalize", partial(finalize_node, deps=deps))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        partial(route_after_intake, deps=deps),
        {"clarify": "clarify", "plan": "plan"},
    )
    graph.add_conditional_edges(
        "clarify",
        partial(route_after_clarify, deps=deps),
        {"clarify": "clarify", "plan": "plan"},
    )
    graph.add_edge("plan", "fetch")
    graph.add_conditional_edges(
        "fetch",
        partial(route_after_fetch, deps=deps),
        {"broaden": "broaden", "prepare_analysis": "prepare_analysis"},
    )
    graph.add_edge("broaden", "fetch")
    graph.add_conditional_edges("prepare_analysis", partial(route_batches, deps=deps), ["analyse_batch"])
    graph.add_edge("analyse_batch", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", "finalize")
    graph.add_edge("finalize", END)

    # `or` would be wrong here: an empty store is falsy, so `store or InMemoryStore()`
    # would quietly hand every run a fresh store and long-term memory would never
    # survive between runs.
    return graph.compile(
        checkpointer=checkpointer if checkpointer is not None else default_checkpointer(),
        store=store if store is not None else InMemoryStore(),
    )


def new_thread_id(prefix: str = "scout") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def mermaid(deps: Deps) -> str:
    """Printable graph shape, handy for the write-up and the demo."""
    return build_graph(deps).get_graph().draw_mermaid()
