from datetime import datetime, timezone

from scout.analysis.confidence import clamp_insight, grade, hiring_outlook, reconcile_outlook
from scout.analysis.fx import FxTable
from scout.analysis.stats import build_stats, percentile
from scout.models import Insight, MarketStats, Posting, PostingFacts, SalaryStats


def _posting(i: int, company: str = "Acme", salary: str = "") -> Posting:
    return Posting(
        id=f"p{i}",
        source="test",
        title="Data Analyst",
        company=company,
        location="Bangalore",
        salary_raw=salary,
        description="SQL and Python",
    )


def _fact(i: int, **kwargs) -> PostingFacts:
    base = dict(posting_id=f"p{i}", skills=["SQL"], salary_disclosed=False, seniority="mid")
    base.update(kwargs)
    return PostingFacts(**base)


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.9) == 10


def test_build_stats_medians_and_coverage():
    postings = [_posting(i) for i in range(4)]
    facts = [
        _fact(0, salary_disclosed=True, salary_annual=100_000, salary_currency="USD"),
        _fact(1, salary_disclosed=True, salary_annual=200_000, salary_currency="USD"),
        _fact(2),
        _fact(3),
    ]
    fx = FxTable(base="USD", date="2026-12-11", source="test", rates={"USD": 1.0})
    stats, warnings, converted = build_stats(
        postings, facts, currency="USD", fx=fx, now=datetime(2026, 12, 13, tzinfo=timezone.utc)
    )
    assert stats.postings_analysed == 4
    assert stats.salary.n_disclosed == 2
    assert stats.salary.share_disclosed == 0.5
    assert stats.salary.median == 150_000
    assert stats.top_skills[0].name == "SQL" and stats.top_skills[0].count == 4
    assert converted == []


def test_currency_conversion_is_recorded():
    postings = [_posting(0)]
    facts = [_fact(0, salary_disclosed=True, salary_annual=1_000_000, salary_currency="INR")]
    fx = FxTable(base="USD", date="2026-12-11", source="test", rates={"USD": 1.0, "INR": 92.42})
    stats, _, converted = build_stats(
        postings, facts, currency="USD", fx=fx, now=datetime(2026, 12, 13, tzinfo=timezone.utc)
    )
    assert stats.salary.median == round(1_000_000 / 92.42, 6) or abs(stats.salary.median - 10_820) < 50
    assert converted == ["INR->USD"]


def test_unconvertible_currency_is_excluded_with_a_warning():
    postings = [_posting(0)]
    facts = [_fact(0, salary_disclosed=True, salary_annual=100_000, salary_currency="XYZ")]
    fx = FxTable(base="USD", date="2026-12-11", source="test", rates={"USD": 1.0})
    stats, warnings, _ = build_stats(
        postings, facts, currency="USD", fx=fx, now=datetime(2026, 12, 13, tzinfo=timezone.utc)
    )
    assert stats.salary.n_disclosed == 0
    assert any("could not normalise or convert" in w for w in warnings)


def test_confidence_thresholds():
    assert grade(30, 50) == "High"
    assert grade(12, 50) == "Medium"
    assert grade(5, 50) == "Low"
    assert grade(30, 100) == "Medium"  # 30% coverage, not High
    assert grade(0, 0) == "Low"


def test_clamp_only_downgrades():
    bold = Insight(text="x", confidence="High", support=3, basis="")
    clamped = clamp_insight(bold, 40)
    assert clamped.confidence == "Low"
    honest = Insight(text="x", confidence="Low", support=30, basis="")
    assert clamp_insight(honest, 40).confidence == "Low"  # never upgraded


def _stats(n=45, employers=20, p25=100_000, p75=140_000, senior=5):
    return MarketStats(
        postings_analysed=n,
        distinct_employers=employers,
        salary=SalaryStats(
            currency="USD", p25=p25, p75=p75, n_disclosed=20, n_eligible=n, share_disclosed=0.44
        ),
        seniority_mix={"senior": senior, "mid": max(0, n - senior)},
    )


def test_outlook_branches():
    assert hiring_outlook(_stats())[0] == "Favourable"
    assert hiring_outlook(_stats(n=20, employers=8))[0] == "Competitive"
    assert hiring_outlook(_stats(n=6, employers=4))[0] == "Hard to fill"
    assert hiring_outlook(MarketStats(postings_analysed=0))[0] == "Competitive"


def test_outlook_override_is_reported():
    outlook, reason, warning = reconcile_outlook("Favourable", _stats(n=6, employers=4))
    assert outlook == "Hard to fill" and warning and "overridden" in warning
