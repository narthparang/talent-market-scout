"""Real-provider implementation of the model seam.

Three things here are worth reading in the interview:

1. `_structured` wraps `with_structured_output` with one retry on the primary
   model and one attempt on a fallback model. Malformed or refused structured
   output is the single most common live failure, and it must not kill a run.
2. `tool_loop` is a plain tool-calling loop: the model chooses the arguments, the
   graph executes the tool, results go back as ToolMessages. The loop is bounded
   so a model that keeps searching cannot burn the budget.
3. Nothing here computes a statistic. The model reads postings and writes prose.
"""
from __future__ import annotations

import json
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from . import prompts
from .config import Settings
from .llm import LLMError, ToolLoopResult
from .models import (
    BatchExtraction,
    BriefDraft,
    HiringRequest,
    IntakeResult,
    MarketStats,
    Posting,
    SearchPlan,
)

T = TypeVar("T", bound=BaseModel)


class LangChainLLM:
    name = "langchain"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.primary = self._build(settings.model)
        self.fallback = self._build(settings.fallback_model) if settings.fallback_model else None
        self.calls = 0
        self.fallbacks_used = 0

    # ------------------------------------------------------------------ setup
    def _build(self, model_id: str):
        try:
            from langchain.chat_models import init_chat_model
        except ImportError as exc:  # pragma: no cover - depends on install
            raise LLMError(
                "langchain is not installed; `pip install -r requirements.txt` "
                "or run with SCOUT_LLM=offline"
            ) from exc
        try:
            return init_chat_model(model_id, temperature=self.settings.temperature)
        except Exception as exc:
            raise LLMError(
                f"could not initialise model '{model_id}' ({exc}). Install the provider package "
                "(e.g. pip install langchain-openai), set SCOUT_MODEL, or run offline with "
                "SCOUT_LLM=offline / --offline"
            ) from exc

    # --------------------------------------------------------------- helpers
    def _structured(self, schema: type[T], system: str, human: str) -> T:
        attempts: list[Any] = [self.primary]
        if self.fallback is not None:
            attempts.append(self.fallback)
        last_error: Exception | None = None
        for index, model in enumerate(attempts):
            for _ in range(2):  # one retry per model
                try:
                    self.calls += 1
                    runnable = model.with_structured_output(schema)
                    result = runnable.invoke(
                        [SystemMessage(content=system), HumanMessage(content=human)]
                    )
                    if index > 0:
                        self.fallbacks_used += 1
                    return result  # type: ignore[return-value]
                except Exception as exc:  # provider errors, validation errors, refusals
                    last_error = exc
        raise LLMError(f"structured call to {schema.__name__} failed: {last_error}")

    # ------------------------------------------------------------------ nodes
    def intake(self, raw_request: str) -> IntakeResult:
        return self._structured(IntakeResult, prompts.INTAKE_SYSTEM, raw_request)

    def revise(
        self, request: HiringRequest, qa: list[dict], assumptions: list[str]
    ) -> tuple[HiringRequest, list[str]]:
        payload = json.dumps(
            {"request": request.model_dump(), "answers": qa, "assumptions": assumptions}, default=str
        )
        updated = self._structured(
            HiringRequest,
            prompts.REVISE_SYSTEM,
            "Update this hiring request from the answers. Return the full request.\n" + payload,
        )
        assumptions_added: list[str] = []
        if not updated.location and request.location:
            updated = updated.model_copy(update={"location": request.location})
            assumptions_added.append("no usable location in the answers; kept the original request")
        return updated, assumptions_added

    def plan(self, request: HiringRequest, *, days_back: int, target: int) -> SearchPlan:
        human = (
            f"Hiring request: {request.model_dump_json()}\n"
            f"Default lookback: {days_back} days. Default target: {target} postings."
        )
        return self._structured(SearchPlan, prompts.PLAN_SYSTEM, human)

    def tool_loop(self, *, request: HiringRequest, plan: SearchPlan, tool, max_turns: int) -> ToolLoopResult:
        model = self.primary.bind_tools([tool])
        messages = [
            SystemMessage(
                content=(
                    "You are gathering job postings. Use the search_jobs tool. Run one query per title "
                    "variant in the plan, and page deeper only if the results look thin. Do not repeat a "
                    "query you already ran. When you have enough postings, stop calling tools and reply "
                    "with a one-line summary."
                )
            ),
            HumanMessage(
                content=(
                    f"Request: {request.model_dump_json()}\n"
                    f"Plan: {plan.model_dump_json()}"
                )
            ),
        ]
        tool_calls = 0
        for turn in range(1, max_turns + 1):
            ai = model.invoke(messages)
            messages.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                return ToolLoopResult(
                    tool_calls=tool_calls, turns=turn, final_text=str(ai.content)[:500]
                )
            for call in calls:
                tool_calls += 1
                try:
                    output = tool.invoke(call["args"])
                except Exception as exc:  # the tool itself reports provider errors as JSON
                    output = json.dumps({"ok": False, "error": str(exc)})
                messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        return ToolLoopResult(tool_calls=tool_calls, turns=max_turns, final_text="tool budget reached")

    def extract_batch(
        self, *, request: HiringRequest, postings: list[Posting], batch_index: int
    ) -> BatchExtraction:
        payload = [
            {
                "posting_id": p.id,
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "salary_raw": p.salary_raw,
                "tags": p.tags,
                "description": p.description[:1500],
            }
            for p in postings
        ]
        human = (
            f"Role: {request.role}. Location: {request.location}. Batch {batch_index} "
            f"of {len(postings)} postings.\n" + json.dumps(payload)
        )
        extraction = self._structured(BatchExtraction, prompts.EXTRACT_SYSTEM, human)
        extraction.batch_index = batch_index
        return extraction

    def draft_brief(
        self, *, request: HiringRequest, stats: MarketStats, findings: list[str], rules: dict[str, str]
    ) -> BriefDraft:
        human = json.dumps(
            {
                "request": request.model_dump(),
                "stats": stats.model_dump(mode="json"),
                "findings": findings[:40],
                "confidence_thresholds": rules,
            },
            default=str,
        )
        return self._structured(BriefDraft, prompts.DRAFT_SYSTEM, human)
