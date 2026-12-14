"""Market statistics, computed in Python from real postings.

Design decision worth defending in the interview: the LLM reads postings and
extracts facts (skills, pay, seniority); it never computes the numbers that end
up in the brief. Medians, shares and counts are arithmetic over the extracted
facts, so every figure is reproducible and can be traced to specific postings.
That is what "every number traces back to real postings" requires.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta

from ..models import (
    EmployerCount,
    MarketStats,
    Posting,
    PostingFacts,
    SalaryStats,
    SkillCount,
)
from .fx import FxTable
from .salary import midpoint
from .skills import variants_for

TOP_EMPLOYERS = 8
TOP_SKILLS = 12


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (same method as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _display_companies(postings: list[Posting]) -> Counter[str]:
    names: Counter[str] = Counter()
    for p in postings:
        name = (p.company or "").strip()
        if name:
            names[name] += 1
    return names


def _matched_variants(canonical: str, corpus: str) -> list[str]:
    lowered = corpus.lower()
    found = [alias for alias in variants_for(canonical) if alias in lowered]
    return sorted(set(found))


def build_stats(
    postings: list[Posting],
    facts: list[PostingFacts],
    *,
    currency: str,
    fx: FxTable,
    now: datetime,
) -> tuple[MarketStats, list[str], list[str]]:
    """Return (stats, warnings, converted_currency_pairs)."""
    warnings: list[str] = []
    converted: list[str] = []
    total = len(postings)
    if total == 0:
        return MarketStats(postings_analysed=0), ["no postings survived filtering"], []

    by_id = {p.id: p for p in postings}
    salary_points: list[float] = []
    hourly = 0
    missing_salary_data = 0

    for fact in facts:
        posting = by_id.get(fact.posting_id)
        if posting is None:
            continue
        if fact.salary_period == "hour":
            hourly += 1
        if not fact.salary_disclosed:
            continue
        src = (fact.salary_currency or currency).upper()
        mid = midpoint(fact.salary_annual, fact.salary_annual)
        if mid is None:
            missing_salary_data += 1
            continue
        if src != currency.upper():
            converted_value = fx.convert(mid, src, currency)
            if converted_value is None:
                missing_salary_data += 1
                continue
            converted.append(f"{src}->{currency.upper()}")
            mid = converted_value
        salary_points.append(mid)

    if missing_salary_data:
        warnings.append(
            f"{missing_salary_data} posting(s) disclosed pay we could not normalise or convert; excluded from pay statistics"
        )

    salary = SalaryStats(
        currency=currency.upper(),
        n_disclosed=len(salary_points),
        n_eligible=total,
        share_disclosed=round(len(salary_points) / total, 3) if total else 0.0,
        median=percentile(salary_points, 0.5),
        p25=percentile(salary_points, 0.25),
        p75=percentile(salary_points, 0.75),
        low=min(salary_points) if salary_points else None,
        high=max(salary_points) if salary_points else None,
        converted_currencies=sorted(set(p.split("->")[0] for p in converted)),
        hourly_postings=hourly,
    )

    companies = _display_companies(postings)
    top_employers = [EmployerCount(name=n, count=c) for n, c in companies.most_common(TOP_EMPLOYERS)]

    skill_counter: Counter[str] = Counter()
    for fact in facts:
        for skill in set(fact.skills):
            skill_counter[skill] += 1
    corpus = " ".join(f"{p.title} {p.description} {' '.join(p.tags)}" for p in postings)
    top_skills = [
        SkillCount(
            name=name,
            count=count,
            share=round(count / total, 3),
            variants=_matched_variants(name, corpus),
        )
        for name, count in skill_counter.most_common(TOP_SKILLS)
    ]

    seniority: Counter[str] = Counter()
    remote_flags: list[bool] = []
    for fact in facts:
        seniority[(fact.seniority or "unspecified").lower()] += 1
        if fact.remote is not None:
            remote_flags.append(bool(fact.remote))

    dates = sorted(p.posted_at for p in postings if p.posted_at)
    age_days = [(now.date() - d).days for d in dates]
    recent_cutoff = now.date() - timedelta(days=14)

    stats = MarketStats(
        postings_analysed=total,
        distinct_employers=len(companies),
        top_employers=top_employers,
        salary=salary,
        top_skills=top_skills,
        seniority_mix=dict(seniority),
        remote_share=round(sum(remote_flags) / len(remote_flags), 3) if remote_flags else None,
        date_min=dates[0] if dates else None,
        date_max=dates[-1] if dates else None,
        postings_last_14_days=sum(1 for d in dates if d >= recent_cutoff),
        median_age_days=percentile([float(a) for a in age_days], 0.5) if age_days else None,
    )
    return stats, warnings, converted


def describe_window(stats: MarketStats) -> str:
    if not stats.date_min or not stats.date_max:
        return "posting dates unavailable"
    return f"{stats.date_min.isoformat()} to {stats.date_max.isoformat()}"


def format_money(value: float | None, currency: str) -> str:
    if value is None:
        return "n/a"
    if currency.upper() in {"INR", "JPY", "KRW"}:
        return f"{currency.upper()} {value:,.0f}"
    return f"{currency.upper()} {value:,.0f}"
