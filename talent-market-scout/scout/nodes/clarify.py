"""Step 2 - the human-in-the-loop pause.

The pause is a single `interrupt()` call. Everything before it is pure: the
questions are derived from state, so when the graph replays this node on resume
it rebuilds the same questions and then receives the answers as the interrupt's
return value. The checkpointer is what makes "same thread, same point" work.
"""
from __future__ import annotations

from ..analysis.ambiguity import detect as detect_ambiguities
from ..deps import Deps
from ..llm_offline import OfflineLLM
from ..models import Ambiguity, ClarificationQA, HiringRequest, Question
from ..state import ScoutState
from langgraph.types import interrupt

TEMPLATES = {
    "role": "Which kind of {role} should I search for?",
    "location": "Should I search all of {location}, or a specific city?",
    "seniority": "What seniority level are you hiring for?",
    "work_mode": "Is this remote, hybrid or on-site?",
    "currency": "Which currency should the pay figures be in?",
}

OPTIONS = {
    "role": ["Software", "Data", "Mechanical", "Other (tell me which)"],
    "location": ["The whole region", "A specific city (tell me which)"],
    "seniority": ["Any", "Junior", "Mid", "Senior", "Lead"],
    "work_mode": ["Remote", "Hybrid", "On-site", "Any"],
    "currency": ["INR", "USD", "EUR", "GBP"],
}

MAX_QUESTIONS = 3


def build_questions(
    ambiguities: list[Ambiguity], request: HiringRequest, *, limit: int = MAX_QUESTIONS
) -> list[Question]:
    questions: list[Question] = []
    for index, ambiguity in enumerate(ambiguities[:limit], start=1):
        template = TEMPLATES.get(ambiguity.field, "Can you clarify {field}?")
        questions.append(
            Question(
                id=f"q{index}",
                text=template.format(
                    role=request.role, location=request.location, field=ambiguity.field
                ),
                field=ambiguity.field,
                options=OPTIONS.get(ambiguity.field, []),
            )
        )
    return questions


def _answers_from_resume(payload: object, questions: list[Question]) -> list[dict]:
    """Accept the shapes a UI or a CLI is likely to hand back."""
    if isinstance(payload, dict) and "answers" in payload:
        payload = payload["answers"]
    if isinstance(payload, dict):  # {"q1": "...", "q2": "..."}
        payload = [{"question_id": k, "answer": v} for k, v in payload.items()]
    if not isinstance(payload, list):
        return []
    by_id = {q.id: q for q in questions}
    out: list[dict] = []
    for index, item in enumerate(payload):
        if isinstance(item, str):
            question = questions[index] if index < len(questions) else None
            out.append(
                {
                    "question_id": question.id if question else f"q{index + 1}",
                    "question": question.text if question else "",
                    "field": question.field if question else "",
                    "answer": item,
                }
            )
        elif isinstance(item, dict):
            question = by_id.get(item.get("question_id") or item.get("id") or "")
            answer = item.get("answer") or item.get("value") or ""
            out.append(
                {
                    "question_id": question.id if question else str(item.get("question_id", "")),
                    "question": question.text if question else str(item.get("question", "")),
                    "field": (question.field if question else str(item.get("field", ""))),
                    "answer": answer,
                }
            )
    return [item for item in out if str(item.get("answer", "")).strip()]


def clarify_node(state: ScoutState, *, deps: Deps) -> dict:
    request = state["request"]
    # rebuilt from state every time, so a replay on resume produces the same questions
    questions = build_questions(state.get("ambiguities") or [], request)

    # --- the pause -------------------------------------------------------
    resume_payload = interrupt(
        {
            "type": "clarification",
            "questions": [q.model_dump() for q in questions],
            "request": request.model_dump(),
        }
    )
    # --- resumed: the payload is the user's answers ----------------------
    answers = _answers_from_resume(resume_payload, questions)
    warnings: list[str] = []
    assumptions: list[str] = []

    qa = [
        ClarificationQA(
            question_id=a["question_id"], question=a["question"], answer=str(a["answer"]).strip()
        )
        for a in answers
    ]

    try:
        updated, extra_assumptions = deps.llm.revise(request, answers, list(state.get("assumptions") or []))
        assumptions.extend(extra_assumptions)
    except Exception as exc:
        warnings.append(f"could not apply the answers with the model ({exc}); used the rule-based parser")
        updated, extra_assumptions = OfflineLLM().revise(request, answers, [])
        assumptions.extend(extra_assumptions)

    if not answers:
        assumptions.append("the pause returned no usable answers; kept the original request")

    # Re-check clarity on the updated request with the shared rules, so a second
    # round is only asked when something blocking is genuinely still open.
    residual = detect_ambiguities(updated.role, updated.location)

    return {
        "request": updated,
        "ambiguities": residual,
        "qa": qa,
        "questions": [q.text for q in questions],
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "assumptions": assumptions,
        "warnings": warnings,
    }


def route_after_clarify(state: ScoutState, *, deps: Deps) -> str:
    """Ask again only if something blocking is still open and we have budget."""
    still_blocking = [a for a in (state.get("ambiguities") or []) if a.blocking]
    rounds = state.get("clarification_rounds", 0)
    if still_blocking and rounds < deps.settings.max_clarification_rounds:
        return "clarify"
    return "plan"
