"""Confidence grading and the hiring outlook.

Both are rules in code, not vibes from the model:

* confidence is a function of how many postings support a finding and what share
  of the analysed set that is, with the thresholds published in the brief itself;
* the outlook is a decision table over the computed statistics, so two runs on the
  same data agree, and the one-line reason can quote the numbers that drove it.

The model may propose either, but `clamp_insight` and `reconcile_outlook` only
ever let it be *more* cautious than the rules allow, never bolder.
"""
from __future__ import annotations

from ..models import Insight, MarketStats, Outlook

HIGH_MIN_SUPPORT = 25
HIGH_MIN_COVERAGE = 0.50
MEDIUM_MIN_SUPPORT = 10
MEDIUM_MIN_COVERAGE = 0.20

CONFIDENCE_RULES = {
    "High": f"{HIGH_MIN_SUPPORT}+ postings and {int(HIGH_MIN_COVERAGE * 100)}%+ of the analysed set support it",
    "Medium": f"{MEDIUM_MIN_SUPPORT}+ postings and {int(MEDIUM_MIN_COVERAGE * 100)}%+ of the analysed set support it",
    "Low": "anything thinner: directional only, say so when sharing",
}

_RANK = {"Low": 0, "Medium": 1, "High": 2}


def grade(support: int, total: int) -> str:
    if total <= 0:
        return "Low"
    coverage = support / total
    if support >= HIGH_MIN_SUPPORT and coverage >= HIGH_MIN_COVERAGE:
        return "High"
    if support >= MEDIUM_MIN_SUPPORT and coverage >= MEDIUM_MIN_COVERAGE:
        return "Medium"
    return "Low"


def clamp_insight(insight: Insight, total: int) -> Insight:
    """Never let a claim be more confident than its support allows."""
    allowed = grade(max(insight.support, 0), total)
    if _RANK[insight.confidence] > _RANK[allowed]:
        insight = insight.model_copy(
            update={
                "confidence": allowed,
                "basis": (insight.basis + "; " if insight.basis else "")
                + f"capped to {allowed} by the published thresholds",
            }
        )
    return insight


def hiring_outlook(stats: MarketStats) -> tuple[Outlook, str]:
    n = stats.postings_analysed
    employers = stats.distinct_employers
    if n == 0:
        return (
            "Competitive",
            "no usable postings were analysed, so this is a default and should be re-checked on a live run",
        )

    salary = stats.salary
    spread = None
    if salary and salary.p25 and salary.p75:
        spread = salary.p75 / salary.p25
    senior = stats.seniority_mix.get("senior", 0) + stats.seniority_mix.get("lead", 0)
    senior_share = senior / n if n else 0.0
    band = (
        f"{salary.currency} {salary.p25:,.0f}-{salary.p75:,.0f}"
        if salary and salary.p25 and salary.p75
        else "a pay band that few postings disclose"
    )

    if n <= 8:
        return (
            "Hard to fill",
            f"only {n} relevant postings from {employers} employer(s) in the window, so supply looks thin",
        )
    if senior_share >= 0.5 and spread is not None and spread >= 1.8:
        return (
            "Hard to fill",
            f"{senior_share:.0%} of postings are senior+ and advertised pay spans a wide {band} band",
        )
    if n >= 40 and employers >= 15 and (spread is None or spread <= 1.7):
        return (
            "Favourable",
            f"{n} postings from {employers} employers with a tight {band} middle-50% band",
        )
    return (
        "Competitive",
        f"{n} postings from {employers} employers competing for the same profile around {band}",
    )


def reconcile_outlook(proposed: str, stats: MarketStats) -> tuple[Outlook, str, str | None]:
    """Return (outlook, reason, warning)."""
    computed, reason = hiring_outlook(stats)
    if proposed == computed:
        return computed, reason, None
    warning = (
        f"model proposed a '{proposed}' outlook; overridden to '{computed}' because the computed "
        "statistics point the other way"
    )
    return computed, reason, warning
