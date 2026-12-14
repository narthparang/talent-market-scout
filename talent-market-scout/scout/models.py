"""Pydantic models: every artifact that moves through the graph.

Two kinds of model live here:

* conversation artifacts - what the user asked (`HiringRequest`), what the agent
  had to ask back (`Question`, `ClarificationQA`), what it decided to search
  (`SearchPlan`);
* analysis artifacts - the raw posting (`Posting`), what the LLM extracted from
  a batch (`PostingFacts`), the numbers computed in Python (`MarketStats`), and
  the final `MarketBrief`.

Keeping the brief as a Pydantic model (rather than markdown parsed out of a
completion) is what makes "structured output" a hard guarantee: the JSON file and
the Markdown file are rendered from the same object.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Period = Literal["year", "month", "day", "hour", "unknown"]


# --------------------------------------------------------------------------- #
# Conversation artifacts
# --------------------------------------------------------------------------- #
class HiringRequest(BaseModel):
    """What we are hiring for. Filled by intake, refined by clarification."""

    role: str = Field(description="Job title or role family, e.g. 'Data Analyst'")
    location: str = Field(description="City, region or country, e.g. 'Bangalore'")
    seniority: str | None = Field(default=None, description="junior/mid/senior/lead if known")
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = "any"
    currency: str = Field(default="USD", description="ISO-4217 code for reported pay")
    must_have: list[str] = Field(default_factory=list)
    raw: str | None = Field(default=None, description="The request exactly as the user wrote it")


class Ambiguity(BaseModel):
    field: Literal["role", "location", "seniority", "work_mode", "currency"]
    reason: str
    blocking: bool = True


class IntakeResult(BaseModel):
    """Structured output of the intake node."""

    request: HiringRequest
    ambiguities: list[Ambiguity] = Field(default_factory=list)


class Question(BaseModel):
    id: str
    text: str
    field: str
    options: list[str] = Field(default_factory=list)


class ClarificationQA(BaseModel):
    question_id: str
    question: str
    answer: str


class SearchPlan(BaseModel):
    """What the fetch node is allowed to ask the jobs API for."""

    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    location_aliases: list[str] = Field(default_factory=list)
    days_back: int = 30
    target_postings: int = 60
    query_terms: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    broadens: int = 0


class PlanApproval(BaseModel):
    approved: bool = True
    edits: str | None = None


# --------------------------------------------------------------------------- #
# Postings and extraction
# --------------------------------------------------------------------------- #
class Posting(BaseModel):
    id: str
    source: str
    title: str
    company: str = ""
    location: str = ""
    url: str = ""
    posted_at: date | None = None
    description: str = ""
    salary_raw: str = ""
    tags: list[str] = Field(default_factory=list)
    remote: bool | None = None


class QueryLog(BaseModel):
    """One call to the jobs API. Kept so the brief can show exactly what ran."""

    provider: str
    what: str
    where: str = ""
    page: int = 1
    results: int = 0
    ok: bool = True
    error: str | None = None
    elapsed_ms: int = 0
    attempt: int = 0


class PostingFacts(BaseModel):
    """What the LLM (or the offline extractor) read off one posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)
    salary_annual: float | None = None
    salary_currency: str | None = None
    salary_period: Period = "unknown"
    salary_disclosed: bool = False
    seniority: str | None = None
    remote: bool | None = None


class BatchExtraction(BaseModel):
    batch_index: int
    facts: list[PostingFacts] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Computed statistics (Python, never the LLM)
# --------------------------------------------------------------------------- #
class SalaryStats(BaseModel):
    currency: str
    n_disclosed: int = 0
    n_eligible: int = 0
    share_disclosed: float = 0.0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    low: float | None = None
    high: float | None = None
    converted_currencies: list[str] = Field(default_factory=list)
    hourly_postings: int = 0


class EmployerCount(BaseModel):
    name: str
    count: int


class SkillCount(BaseModel):
    name: str
    count: int
    share: float
    variants: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    postings_analysed: int = 0
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary: SalaryStats | None = None
    top_skills: list[SkillCount] = Field(default_factory=list)
    seniority_mix: dict[str, int] = Field(default_factory=dict)
    remote_share: float | None = None
    date_min: date | None = None
    date_max: date | None = None
    postings_last_14_days: int = 0
    median_age_days: float | None = None


# --------------------------------------------------------------------------- #
# The brief
# --------------------------------------------------------------------------- #
class Insight(BaseModel):
    text: str
    confidence: Confidence = "Low"
    support: int = 0
    basis: str = ""


class Recommendation(BaseModel):
    suggested_title: str
    salary_band: str
    lead_skills: list[str] = Field(default_factory=list)
    rationale: str = ""


class BriefDraft(BaseModel):
    """The only free-text-ish LLM output: validated and clamped before it is
    allowed into the final brief."""

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendation: Recommendation
    outlook: Outlook = "Competitive"
    outlook_reason: str = ""


class RunNotes(BaseModel):
    mode: Literal["live", "offline"] = "live"
    provider: str = ""
    thread_id: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None
    questions_asked: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    duplicates_removed: int = 0
    search_attempts: int = 0
    broadens: int = 0
    queries: list[QueryLog] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    currency: str = "USD"
    fx_note: str | None = None
    llm_calls: int = 0
    llm_fallbacks: int = 0


class MarketBrief(BaseModel):
    role: str
    location: str
    currency: str
    generated_at: datetime
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendation: Recommendation
    outlook: Outlook
    outlook_reason: str
    confidence_rules: dict[str, str] = Field(default_factory=dict)
    stats: MarketStats = Field(default_factory=MarketStats)
    run_notes: RunNotes = Field(default_factory=RunNotes)
    data_sources: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slug(text: str) -> str:
    return _SLUG_RE.sub(" ", (text or "").lower()).strip()


def dedupe_key(posting: Posting) -> str:
    """Dedupe across pages and across providers.

    Company + title + first location token is stable enough for real postings and
    collapses the same job syndicated by two sources, which is exactly what the
    assignment asks for ("remove duplicates"). Falling back to the URL keeps
    distinct roles at the same company apart.
    """
    city = slug(posting.location).split(" ")[0] if posting.location else ""
    key = f"{slug(posting.company)}|{slug(posting.title)}|{city}"
    if key == "||":  # nothing usable, fall back to the URL/id
        key = posting.url or posting.id
    return key
