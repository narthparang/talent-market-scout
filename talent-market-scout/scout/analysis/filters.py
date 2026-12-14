"""Relevance filtering: what counts as "a posting for this request".

This runs twice on purpose - once to decide whether the search was good enough
(and so whether to broaden), once again when the statistics are computed - and it
is a pure function of the postings, the request and the plan, so both passes see
the same set.
"""
from __future__ import annotations

import re

from ..models import HiringRequest, Posting, SearchPlan
from .geo import country_of, is_remote_anywhere, posting_country

STOPWORDS = {
    "the", "and", "for", "with", "job", "jobs", "role", "hiring", "remote", "any",
    "senior", "junior", "lead", "staff", "principal", "mid", "intern", "entry",
}
REMOTE_WORDS = ("remote", "worldwide", "anywhere", "global", "distributed")


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9+#.]+", (text or "").lower()) if t and t not in STOPWORDS]


def core_role_tokens(request: HiringRequest) -> list[str]:
    tokens = [t for t in _tokens(request.role) if len(t) > 1]
    return tokens or _tokens(request.role)


def location_match_kind(posting: Posting, plan: SearchPlan, request: HiringRequest) -> str:
    """How a posting matched the requested market, or "" if it did not.

    "location" - the posting names the place (or an alias of it)
    "remote"   - the posting is open anywhere
    "country"  - the posting is remote but restricted to the country asked about
                 ("US Only" for a Texas request); worth calling out in the notes
    "unknown"  - the posting has no location at all
    """
    location = (posting.location or "").lower()
    if not plan.location:
        return "location"
    if request.work_mode in {"remote", "any"} and is_remote_anywhere(location):
        return "remote"
    # "Remote" as the market means location-agnostic: every remote posting qualifies.
    if request.work_mode in {"remote", "any"} and is_remote_anywhere(plan.location):
        if posting.remote is True or is_remote_anywhere(location) or not location:
            return "remote"
    aliases = [a.lower() for a in plan.location_aliases] or [plan.location.lower()]
    if any(alias and alias in location for alias in aliases):
        return "location"
    if request.work_mode in {"remote", "any"}:
        wanted = country_of(plan.location)
        posted = posting_country(location)
        if wanted and posted and wanted == posted:
            return "country"
    if not location:
        # A posting with no location cannot be claimed for a specific city. It only
        # counts when the request itself is location-agnostic.
        return "unknown" if (not plan.location or is_remote_anywhere(plan.location)) else ""
    return ""


def location_matches(posting: Posting, plan: SearchPlan, request: HiringRequest) -> bool:
    return bool(location_match_kind(posting, plan, request))


def is_relevant(posting: Posting, request: HiringRequest, plan: SearchPlan) -> bool:
    title = (posting.title or "").lower()
    description = (posting.description or "").lower()
    if any(term.lower() in title for term in plan.exclude_terms if term):
        return False
    tokens = core_role_tokens(request)
    if tokens:
        in_title = any(token in title for token in tokens)
        in_description = all(token in description for token in tokens)
        if not (in_title or in_description):
            return False
    return location_matches(posting, plan, request)


def filter_postings(postings: list[Posting], request: HiringRequest, plan: SearchPlan) -> list[Posting]:
    return [p for p in postings if is_relevant(p, request, plan)]
