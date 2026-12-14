"""Deterministic stand-in for the model.

Why it exists: the graph's logic (routing, the pause, retries, batching, the
degradation paths) is the part being assessed, and it should be testable and
demoable without an API key, a network or a bill. This class implements the same
five methods as the real client with rules instead of a model:

* intake/plan: parse "Role, Location" and a small ambiguity vocabulary;
* extract: the curated skill vocabulary plus the salary parser;
* draft: sentences built from the computed statistics.

Every number it emits comes from `MarketStats`, exactly like the live path. The
prose is duller than a model's, and the sample runs are labelled as offline for
that reason. Swap SCOUT_LLM=langchain and the same graph writes it with a model.
"""
from __future__ import annotations

import json
import re

from .analysis.ambiguity import BARE_REGIONS, BROAD_ROLES, detect as detect_ambiguities
from .analysis.confidence import CONFIDENCE_RULES, grade, hiring_outlook
from .analysis.geo import COUNTRY_OF_PLACE
from .analysis.salary import parse_salary
from .analysis.skills import extract_skills, normalise_one
from .analysis.stats import describe_window, format_money
from .llm import ToolLoopResult
from .models import (
    Ambiguity,
    BatchExtraction,
    BriefDraft,
    HiringRequest,
    Insight,
    IntakeResult,
    MarketStats,
    Posting,
    PostingFacts,
    Recommendation,
    SearchPlan,
)

LOCATION_ALIASES = {
    "bangalore": ["bangalore", "bengaluru", "india"],
    "bengaluru": ["bengaluru", "bangalore", "india"],
    "hyderabad": ["hyderabad", "india"],
    "pune": ["pune", "india"],
    "mumbai": ["mumbai", "india"],
    "delhi": ["delhi", "new delhi", "ncr", "india"],
    "gurgaon": ["gurgaon", "gurugram", "india"],
    "noida": ["noida", "india"],
    "chennai": ["chennai", "india"],
    "india": ["india", "bangalore", "bengaluru", "hyderabad", "pune", "mumbai", "delhi", "chennai"],
    "texas": ["texas", "tx", "austin", "dallas", "houston", "san antonio", "fort worth"],
    "austin": ["austin", "texas", "tx"],
    "dallas": ["dallas", "texas", "tx"],
    "houston": ["houston", "texas", "tx"],
    "usa": ["usa", "us", "united states", "america"],
    "us": ["usa", "us", "united states", "america"],
    "united states": ["usa", "us", "united states", "america"],
    "uk": ["uk", "united kingdom", "london", "england"],
    "london": ["london", "uk", "united kingdom"],
    "europe": ["europe", "emea", "germany", "netherlands", "spain", "poland"],
    "remote": ["remote", "worldwide", "anywhere", "global"],
}

VAGUE_ANSWERS = {
    "any", "anywhere", "not sure", "nope", "no", "whatever", "you pick", "you decide",
    "doesn't matter", "does not matter", "dont know", "don't know", "idk", "any is fine",
    "no preference", "all", "open", "either", "fine",
}

SENIORITY_WORDS = {
    "intern": "intern", "entry": "junior", "junior": "junior", "jr": "junior", "graduate": "junior",
    "mid": "mid", "senior": "senior", "sr": "senior", "lead": "lead", "staff": "lead",
    "principal": "lead", "head": "lead",
}

CURRENCY_WORDS = {"inr": "INR", "₹": "INR", "rupee": "INR", "rupees": "INR", "usd": "USD",
                  "$": "USD", "dollar": "USD", "dollars": "USD", "eur": "EUR", "€": "EUR",
                  "euro": "EUR", "gbp": "GBP", "£": "GBP", "pound": "GBP"}


class OfflineLLM:
    name = "offline"

    def __init__(self) -> None:
        self.calls = 0
        self.fallbacks_used = 0

    # ---------------------------------------------------------------- intake
    def intake(self, raw_request: str) -> IntakeResult:
        self.calls += 1
        text = (raw_request or "").strip()
        role, location = self._split_role_location(text)
        request = HiringRequest(
            role=role or text,
            location=location,
            seniority=self._seniority(text),
            work_mode=self._work_mode(text),
            currency=self._currency(text, location),
            raw=text,
        )
        ambiguities = detect_ambiguities(request.role, request.location)
        return IntakeResult(request=request, ambiguities=ambiguities)

    def revise(
        self, request: HiringRequest, qa: list[dict], assumptions: list[str]
    ) -> tuple[HiringRequest, list[str]]:
        self.calls += 1
        updated = request.model_copy(deep=True)
        new_assumptions: list[str] = []
        for item in qa:
            field = (item.get("field") or "").lower()
            answer = str(item.get("answer") or "").strip()
            if not answer:
                continue
            if self._is_vague(answer):
                new_assumptions.append(
                    f"answer '{answer}' to the {field or 'clarifying'} question was vague; "
                    f"kept '{getattr(updated, field, '') or request.role}'"
                )
                continue
            if field == "role":
                updated.role = self._clean_role(answer)
            elif field == "location":
                cleaned = self._clean_location(answer)
                if cleaned:
                    updated.location = cleaned
                else:
                    mode = self._work_mode(answer)
                    if mode != "any":
                        updated.work_mode = mode
                        new_assumptions.append(
                            f"'{answer}' read as a work-mode answer; kept the location '{updated.location}'"
                        )
                    else:
                        new_assumptions.append(
                            f"could not find a place in '{answer}'; kept the location '{updated.location}'"
                        )
            elif field == "seniority":
                updated.seniority = SENIORITY_WORDS.get(answer.lower(), answer.lower())
            elif field == "work_mode":
                updated.work_mode = self._work_mode(answer)
            elif field == "currency":
                updated.currency = self._currency(answer)
        if not updated.location:
            updated.location = request.location
            new_assumptions.append("no usable location in the answers; reused the original request")
        return updated, new_assumptions

    # ------------------------------------------------------------------ plan
    def plan(self, request: HiringRequest, *, days_back: int, target: int) -> SearchPlan:
        self.calls += 1
        role = request.role.strip()
        variants = [role]
        if request.seniority and request.seniority not in role.lower():
            variants.append(f"{request.seniority.title()} {role}")
        aliases = list(LOCATION_ALIASES.get(request.location.strip().lower(), [request.location]))
        if request.work_mode in {"remote", "any"}:
            aliases += ["remote", "worldwide", "anywhere"]
        return SearchPlan(
            title_variants=variants,
            location=request.location,
            location_aliases=sorted(set(a for a in aliases if a)),
            days_back=days_back,
            target_postings=target,
            query_terms=variants,
            exclude_terms=["intern", "unpaid"],
        )

    # ------------------------------------------------------------ tool loop
    def tool_loop(self, *, request: HiringRequest, plan: SearchPlan, tool, max_turns: int) -> ToolLoopResult:
        """Run one query per title variant, paging until the plan's target is met."""
        calls = 0
        collected = 0
        where = plan.location if request.work_mode not in {"remote"} else ""
        seen: set[str] = set()
        target = max(plan.target_postings, 1)
        for term in plan.query_terms[: max(1, max_turns - 1)]:
            key = term.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            page = 1
            while calls < max_turns and page <= 10 and collected < target:
                raw = tool.invoke(
                    {
                        "what": term,
                        "where": where,
                        "page": page,
                        "results_per_page": 50,
                        "max_days_old": plan.days_back,
                    }
                )
                calls += 1
                try:
                    payload = json.loads(str(raw))
                except (TypeError, ValueError):
                    payload = {}
                returned = int(payload.get("returned") or 0)
                new = int(payload.get("new_after_dedupe") or 0)
                collected += new
                if returned < 50 or new == 0:
                    break
                page += 1
        return ToolLoopResult(tool_calls=calls, turns=calls, final_text="searched the planned variants")

    # -------------------------------------------------------------- extract
    def extract_batch(
        self, *, request: HiringRequest, postings: list[Posting], batch_index: int
    ) -> BatchExtraction:
        self.calls += 1
        facts: list[PostingFacts] = []
        for posting in postings:
            salary_raw = posting.salary_raw or ""
            parsed = parse_salary(salary_raw, default_currency=request.currency)
            predicted = "predicted" in salary_raw.lower()
            disclosed = parsed.disclosed and not predicted
            skills = [normalise_one(s) or s for s in extract_skills(
                posting.title, posting.description, tags=posting.tags
            )]
            facts.append(
                PostingFacts(
                    posting_id=posting.id,
                    skills=[s for s in skills if s],
                    salary_annual=parsed.annual_high if disclosed else None,
                    salary_currency=parsed.currency if disclosed else None,
                    salary_period=parsed.period,
                    salary_disclosed=disclosed,
                    seniority=self._seniority(posting.title) or "unspecified",
                    remote=self._remote(posting),
                )
            )
        notes = ["offline extractor: skills from the curated vocabulary, pay from the salary parser"]
        return BatchExtraction(batch_index=batch_index, facts=facts, findings=[], notes=notes)

    # ---------------------------------------------------------------- draft
    def draft_brief(
        self, *, request: HiringRequest, stats: MarketStats, findings: list[str], rules: dict[str, str]
    ) -> BriefDraft:
        self.calls += 1
        total = stats.postings_analysed
        salary = stats.salary
        money = lambda v: format_money(v, salary.currency) if salary else "n/a"
        top_skills = stats.top_skills[:5]
        skills_phrase = ", ".join(f"{s.name} ({s.count})" for s in top_skills) or "no clear skill signal"

        window = (
            f"posted between {stats.date_min.isoformat()} and {stats.date_max.isoformat()}"
            if stats.date_min and stats.date_max
            else "posting dates unavailable"
        )
        summary_bits = [
            f"{total} relevant {request.role} postings from {stats.distinct_employers} employers "
            f"were analysed for {request.location}, {window}",
        ]
        if salary and salary.n_disclosed:
            summary_bits.append(
                f"median advertised pay is {money(salary.median)} across the {salary.n_disclosed} "
                f"postings that state it ({salary.share_disclosed:.0%} of the set)"
            )
        else:
            summary_bits.append("too few postings state pay to quote a median")
        summary_bits.append(f"the most requested skills are {skills_phrase}")
        summary = ". ".join(b[0].upper() + b[1:] for b in summary_bits if b) + "."

        insights: list[Insight] = []

        def add(text: str, support: int, basis: str) -> None:
            insights.append(
                Insight(
                    text=text,
                    confidence=grade(support, total),  # type: ignore[arg-type]
                    support=support,
                    basis=basis,
                )
            )

        add(
            f"{total} relevant postings from {stats.distinct_employers} employers, "
            f"{stats.postings_last_14_days} of them posted in the last 14 days.",
            total,
            f"postings analysed = {total}",
        )
        if salary and salary.n_disclosed >= 3:
            add(
                f"Median advertised pay is {money(salary.median)}, with the middle 50% between "
                f"{money(salary.p25)} and {money(salary.p75)}.",
                salary.n_disclosed,
                f"pay stated in {salary.n_disclosed} of {total} postings",
            )
        if salary:
            add(
                f"{salary.share_disclosed:.0%} of postings ({salary.n_disclosed} of {total}) state pay; "
                f"the rest leave it blank or say 'competitive'.",
                salary.n_disclosed,
                f"pay disclosure coverage = {salary.share_disclosed:.0%}",
            )
        if top_skills:
            add(
                f"Most requested skills: {skills_phrase}.",
                top_skills[0].count,
                f"{top_skills[0].name} appears in {top_skills[0].count} of {total} postings",
            )
        if stats.top_employers:
            lead = stats.top_employers[0]
            if lead.count > 1:
                add(
                    f"{lead.name} is the most active employer with {lead.count} postings; "
                    f"{stats.distinct_employers} employers are hiring for this profile.",
                    lead.count,
                    f"{lead.name} postings = {lead.count}",
                )
            else:
                add(
                    f"{stats.distinct_employers} employers are hiring, none of them for more than "
                    "one of these postings: demand is broad rather than concentrated.",
                    stats.distinct_employers,
                    f"distinct employers = {stats.distinct_employers}",
                )
        senior = stats.seniority_mix.get("senior", 0) + stats.seniority_mix.get("lead", 0)
        if senior:
            add(
                f"{senior} of {total} postings ({senior / total:.0%}) are senior or lead level.",
                senior,
                f"seniority tagged from titles in {senior} of {total} postings",
            )

        if salary and salary.n_disclosed >= 3:
            band = f"{money(salary.p25)} - {money(salary.p75)}"
        else:
            band = "not enough disclosed pay to set a band"
        recommendation = Recommendation(
            suggested_title=request.role,
            salary_band=band,
            lead_skills=[s.name for s in top_skills],
            rationale=(
                f"Band is the middle 50% of the {salary.n_disclosed if salary else 0} postings that "
                f"state pay; the lead skills are the five most requested in the set."
            ),
        )
        outlook, reason = hiring_outlook(stats)
        return BriefDraft(
            summary=summary,
            insights=insights,
            recommendation=recommendation,
            outlook=outlook,  # type: ignore[arg-type]
            outlook_reason=reason,
        )

    # --------------------------------------------------------------- parsing
    @staticmethod
    def _split_role_location(text: str) -> tuple[str, str]:
        cleaned = re.sub(
            r"\b(please|can you|could you|find|search|look for|i need|hiring|hire|me|a|an|the)\b",
            " ",
            text,
            flags=re.I,
        )
        # a trailing currency ("Berlin, EUR" / "Bangalore in INR") is not a location
        cleaned = re.sub(
            r"[,\s]+(?:in\s+)?(inr|usd|eur|gbp|rupees?|dollars?|euros?|pounds?|₹|\$|€|£)\b",
            "",
            cleaned,
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
        if "," in cleaned:
            role, _, location = cleaned.partition(",")
            return role.strip(" ."), location.strip(" .")
        match = re.search(r"\b(?:in|at|for)\b", cleaned, flags=re.I)
        if match:
            return cleaned[: match.start()].strip(" ."), cleaned[match.end():].strip(" .")
        return cleaned, ""

    @staticmethod
    def _is_broad_role(role: str) -> bool:
        words = [w for w in re.split(r"[^a-z]+", role.lower()) if w]
        if not words:
            return True
        if len(words) == 1 and words[0] in BROAD_ROLES:
            return True
        return all(w in BROAD_ROLES for w in words)

    @staticmethod
    def _seniority(text: str) -> str | None:
        for word, level in SENIORITY_WORDS.items():
            if re.search(rf"\b{re.escape(word)}\b", text.lower()):
                return level
        return None

    @staticmethod
    def _work_mode(text: str) -> str:
        lowered = text.lower()
        if "hybrid" in lowered:
            return "hybrid"
        if re.search(r"\bremote|work from home|wfh\b", lowered):
            return "remote"
        if re.search(r"on-?site|in office|in-office", lowered):
            return "onsite"
        return "any"

    @staticmethod
    def _currency(text: str, location: str = "") -> str:
        lowered = text.lower()
        for word, code in CURRENCY_WORDS.items():
            if word in lowered:
                return code
        # No currency stated: report in the local currency of the market asked about.
        place = (location or "").lower()
        if any(w in place for w in ("india", "bangalore", "bengaluru", "hyderabad", "pune",
                                    "mumbai", "delhi", "chennai", "noida", "gurgaon")):
            return "INR"
        if any(w in place for w in ("uk", "united kingdom", "london", "england")):
            return "GBP"
        if any(w in place for w in ("germany", "berlin", "france", "paris", "netherlands",
                                    "amsterdam", "spain", "madrid", "ireland", "dublin",
                                    "portugal", "italy", "europe", "emea")):
            return "EUR"
        return "USD"

    @staticmethod
    def _clean_role(answer: str) -> str:
        cleaned = re.sub(r"\b(please|thanks|the|a|an|kind of|type of|sort of)\b", " ", answer, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
        cleaned = cleaned or answer.strip()
        if cleaned.islower():  # "software engineer" -> "Software Engineer"
            cleaned = cleaned.title()
        return cleaned

    @staticmethod
    def _clean_location(answer: str) -> str:
        """Find the place in a free-text answer, or return "" if there is none."""
        text = (answer or "").strip()
        lowered = text.lower()
        for place in sorted(COUNTRY_OF_PLACE, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(place)}(?![a-z])", lowered):
                return " ".join(word.capitalize() for word in place.split())
        segment = re.split(r"[,;.]", text)[0]
        cleaned = re.sub(
            r"\b(anywhere|all of|the whole|whole|state of|country of|please|thanks|in|is fine|works|too)\b",
            " ",
            segment,
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
        return cleaned if len(cleaned) > 1 else ""

    @staticmethod
    def _is_vague(answer: str) -> bool:
        normalized = re.sub(r"[^a-z ]", "", answer.lower()).strip()
        return normalized in VAGUE_ANSWERS or len(normalized) < 3

    @staticmethod
    def _remote(posting: Posting) -> bool | None:
        if posting.remote is not None:
            return posting.remote
        location = (posting.location or "").lower()
        if any(word in location for word in ("remote", "worldwide", "anywhere", "global")):
            return True
        if location:
            return False
        return None
