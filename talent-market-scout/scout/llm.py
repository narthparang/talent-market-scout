"""The model seam.

The graph never talks to a provider directly. It talks to `LLMClient`, which has
five methods, one per place a model is genuinely useful:

    intake        request text -> HiringRequest + ambiguities
    revise        answers -> updated HiringRequest
    plan          request -> SearchPlan
    tool_loop     plan -> tool calls against the jobs API
    extract_batch postings -> PostingFacts (skills, pay, seniority)
    draft_brief   stats -> BriefDraft (prose only)

Two implementations satisfy it: `LangChainLLM` (real provider, structured output,
tool binding, fallback model) and `OfflineLLM` (deterministic, no network, used by
the tests and the committed sample runs). Because the seam is this narrow, the
whole graph can be exercised end to end without an API key - and swapping models
is a one-line change in config, not a refactor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .config import Settings
from .models import (
    BatchExtraction,
    BriefDraft,
    HiringRequest,
    IntakeResult,
    MarketStats,
    Posting,
    SearchPlan,
)


class LLMError(RuntimeError):
    """Raised when a structured call cannot be completed by any configured model."""


@dataclass
class ToolLoopResult:
    tool_calls: int = 0
    turns: int = 0
    final_text: str = ""
    used_fallback: bool = False


class LLMClient(Protocol):
    name: str

    def intake(self, raw_request: str) -> IntakeResult: ...

    def revise(
        self, request: HiringRequest, qa: list[dict], assumptions: list[str]
    ) -> tuple[HiringRequest, list[str]]: ...

    def plan(self, request: HiringRequest, *, days_back: int, target: int) -> SearchPlan: ...

    def tool_loop(self, *, request: HiringRequest, plan: SearchPlan, tool, max_turns: int) -> ToolLoopResult: ...

    def extract_batch(
        self, *, request: HiringRequest, postings: list[Posting], batch_index: int
    ) -> BatchExtraction: ...

    def draft_brief(
        self, *, request: HiringRequest, stats: MarketStats, findings: list[str], rules: dict[str, str]
    ) -> BriefDraft: ...


def build_llm(settings: Settings) -> LLMClient:
    """Pick the implementation. Offline unless a model is configured for a live run."""
    if settings.use_offline_llm:
        from .llm_offline import OfflineLLM

        return OfflineLLM()
    from .llm_langchain import LangChainLLM

    return LangChainLLM(settings)
