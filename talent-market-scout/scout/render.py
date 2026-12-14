"""Render the brief as Markdown.

The Markdown is generated from the same `MarketBrief` object that is written as
JSON, so the two deliverables can never disagree.
"""
from __future__ import annotations

from .analysis.stats import describe_window, format_money
from .models import MarketBrief


def _money(brief: MarketBrief, value: float | None) -> str:
    return format_money(value, brief.currency)


def to_markdown(brief: MarketBrief) -> str:
    s = brief.stats
    salary = s.salary
    lines: list[str] = []
    lines.append(f"# Talent market brief: {brief.role} · {brief.location}")
    lines.append("")
    lines.append(f"*Generated {brief.generated_at.strftime('%Y-%m-%d %H:%M UTC')} · pay in {brief.currency}*")
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Market snapshot")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Postings analysed | {s.postings_analysed} |")
    lines.append(f"| Distinct employers | {s.distinct_employers} |")
    lines.append(f"| Posting window | {describe_window(s)} |")
    if s.median_age_days is not None:
        lines.append(f"| Median posting age | {s.median_age_days:.0f} days |")
    if salary:
        lines.append(f"| Pay disclosed | {salary.n_disclosed} of {salary.n_eligible} ({salary.share_disclosed:.0%}) |")
        if salary.median:
            lines.append(f"| Median pay | {_money(brief, salary.median)} |")
        if salary.p25 and salary.p75:
            lines.append(
                f"| Middle 50% | {_money(brief, salary.p25)} - {_money(brief, salary.p75)} |"
            )
    if s.top_employers:
        lines.append(
            "| Top employers | "
            + ", ".join(f"{e.name} ({e.count})" for e in s.top_employers[:5])
            + " |"
        )
    lines.append("")

    if s.top_skills:
        lines.append("### Most requested skills")
        lines.append("")
        lines.append("| Skill | Postings | Share | Merged spellings |")
        lines.append("| --- | --- | --- | --- |")
        for skill in s.top_skills:
            variants = ", ".join(skill.variants) if skill.variants else "-"
            lines.append(f"| {skill.name} | {skill.count} | {skill.share:.0%} | {variants} |")
        lines.append("")

    lines.append("## Insights")
    lines.append("")
    for insight in brief.insights:
        lines.append(
            f"- **{insight.confidence}** ({insight.support} postings): {insight.text}"
            + (f" *Basis: {insight.basis}.*" if insight.basis else "")
        )
    lines.append("")
    lines.append("Confidence thresholds: " + "; ".join(f"{k} = {v}" for k, v in brief.confidence_rules.items()))
    lines.append("")

    lines.append("## Recommendations")
    lines.append("")
    lines.append(f"- **Suggested job title:** {brief.recommendation.suggested_title}")
    lines.append(f"- **Salary band:** {brief.recommendation.salary_band}")
    if brief.recommendation.lead_skills:
        lines.append(f"- **Lead the job description with:** {', '.join(brief.recommendation.lead_skills)}")
    if brief.recommendation.rationale:
        lines.append(f"- **Why:** {brief.recommendation.rationale}")
    lines.append("")

    lines.append("## Hiring outlook")
    lines.append("")
    lines.append(f"**{brief.outlook}**: {brief.outlook_reason}")
    lines.append("")

    notes = brief.run_notes
    lines.append("## Run notes")
    lines.append("")
    if notes.questions_asked:
        lines.append("**Questions asked**")
        lines.append("")
        for qa in notes.questions_asked:
            lines.append(f"- {qa.question} → *{qa.answer}*")
        lines.append("")
    lines.append(
        f"- Mode: {notes.mode} ({notes.provider}); postings fetched {notes.postings_fetched}, "
        f"analysed {notes.postings_analysed}, duplicates removed {notes.duplicates_removed}"
    )
    lines.append(
        f"- Search attempts: {notes.search_attempts}; broadened {notes.broadens} time(s); "
        f"{len(notes.queries)} API call(s)"
    )
    if notes.fx_note:
        lines.append(f"- Currency: {notes.fx_note}")
    if notes.assumptions:
        lines.append("- Assumptions:")
        for assumption in notes.assumptions:
            lines.append(f"  - {assumption}")
    if notes.warnings:
        lines.append("- Warnings:")
        for warning in notes.warnings:
            lines.append(f"  - {warning}")
    if notes.llm_calls:
        lines.append(f"- Model calls: {notes.llm_calls} (fallbacks used: {notes.llm_fallbacks})")
    lines.append("")
    if brief.data_sources:
        lines.append("**Data sources:** " + "; ".join(brief.data_sources))
        lines.append("")
    return "\n".join(lines)
