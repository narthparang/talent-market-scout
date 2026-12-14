"""The graph state.

`ScoutState` is a TypedDict, not a Pydantic model, because LangGraph merges node
return values into it key by key and needs to know *how* to merge each key. The
typed artifacts inside it (HiringRequest, SearchPlan, Posting, MarketBrief...) are
Pydantic models, so every field is still validated and every node gets
autocompletion on the objects it reads.

Field by field:

conversation
  raw_request           the user's request, verbatim, never overwritten
  thread_id             checkpoint thread; a paused run resumes on this id
  request               HiringRequest after intake (+clarification)
  ambiguities           what intake judged unclear, and whether it blocks
  questions             1-3 questions shown to the user at the pause
  qa                    every question/answer pair, accumulated (reducer: append)
  clarification_rounds  how many times we have paused (capped)
  assumptions           anything we filled in ourselves, surfaced in run notes

planning
  plan                  SearchPlan: title variants, location, window, target
  plan_approved         result of the optional second pause
  broadens              how many times the search was widened (capped at 2)

gathering
  postings              deduped postings keyed by dedupe_key (reducer: merge)
  queries               every jobs-API call, with ok/error/latency (append)
  fetch_attempts        number of fetch node executions

analysis
  batch_facts           per-batch extractions (append; merged deterministically)
  stats                 MarketStats computed in Python from postings+facts
  brief                 final MarketBrief (JSON and Markdown come from this)

bookkeeping
  warnings              soft failures worth telling the user about (append)
  errors                hard failures (append)
  status                running | awaiting_user | done | failed
"""
from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Literal, TypedDict

from .models import (
    Ambiguity,
    BatchExtraction,
    ClarificationQA,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    QueryLog,
    SearchPlan,
)


def merge_postings(
    left: dict[str, Posting] | None, right: dict[str, Posting] | None
) -> dict[str, Posting]:
    """Reducer for `postings`: union by dedupe key, first writer wins."""
    merged: dict[str, Posting] = dict(left or {})
    for key, posting in (right or {}).items():
        merged.setdefault(key, posting)
    return merged


class ScoutState(TypedDict, total=False):
    # conversation
    raw_request: str
    thread_id: str
    started_at: datetime
    request: HiringRequest
    ambiguities: list[Ambiguity]
    questions: list[str]
    qa: Annotated[list[ClarificationQA], operator.add]
    clarification_rounds: int
    assumptions: Annotated[list[str], operator.add]
    # planning
    plan: SearchPlan
    plan_approved: bool
    broadens: int
    # gathering
    postings: Annotated[dict[str, Posting], merge_postings]
    queries: Annotated[list[QueryLog], operator.add]
    fetch_attempts: int
    duplicates_removed: int
    # analysis
    batch_facts: Annotated[list[BatchExtraction], operator.add]
    findings: Annotated[list[str], operator.add]
    fx_converted: Annotated[list[str], operator.add]
    stats: MarketStats
    brief: MarketBrief
    # bookkeeping
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    status: Literal["running", "awaiting_user", "done", "failed"]


class BatchState(TypedDict):
    """Payload handed to one parallel `analyse_batch` node via Send."""

    batch: list[Posting]
    batch_index: int
    request: HiringRequest
