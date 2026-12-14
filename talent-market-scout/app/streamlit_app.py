"""Minimal web UI that handles the pause.

    streamlit run app/streamlit_app.py

The point of this file is not polish; it is to show that the pause is a property of
the graph, not of the command line. The UI keeps one `thread_id` in session state,
renders whatever questions the interrupt carries, and resumes the same thread with
`Command(resume=...)`.
"""
from __future__ import annotations

import json

import streamlit as st
from langgraph.types import Command

from scout.config import Settings
from scout.deps import build_deps
from scout.graph import build_graph, new_thread_id
from scout.render import to_markdown


@st.cache_resource
def get_graph():
    settings = Settings()
    deps = build_deps(settings)
    return build_graph(deps), settings


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
    st.title("Talent Market Scout")
    st.caption("Hiring request in, evidence-backed market brief out.")

    graph, settings = get_graph()
    state = st.session_state
    state.setdefault("thread_id", new_thread_id())
    state.setdefault("result", None)
    state.setdefault("request", "")

    config = {"configurable": {"thread_id": state["thread_id"]}}

    with st.form("request_form"):
        request = st.text_input("Hiring request", value=state["request"], placeholder="Data Analyst, Bangalore")
        submitted = st.form_submit_button("Scout the market")

    if submitted and request.strip():
        state["request"] = request.strip()
        state["thread_id"] = new_thread_id()
        config = {"configurable": {"thread_id": state["thread_id"]}}
        with st.spinner("Reading the request..."):
            state["result"] = graph.invoke(
                {"raw_request": state["request"], "thread_id": state["thread_id"], "status": "running"},
                config,
            )

    result = state["result"]
    if not result:
        st.info("Describe the role and the market, for example: Software Engineer, Remote.")
        return

    interrupts = result.get("__interrupt__") or []
    if interrupts:
        payload = interrupts[0].value
        if payload.get("type") == "clarification":
            st.subheader("A few questions first")
            answers = {}
            for question in payload.get("questions", []):
                if question.get("options"):
                    choice = st.radio(question["text"], question["options"], key=question["id"])
                    answers[question["id"]] = st.text_input(
                        "Your answer", key=f"{question['id']}_free", placeholder=choice
                    ) or choice
                else:
                    answers[question["id"]] = st.text_input(question["text"], key=question["id"])
            if st.button("Send answers"):
                with st.spinner("Searching..."):
                    state["result"] = graph.invoke(Command(resume={"answers": answers}), config)
                st.rerun()
            return

        if payload.get("type") == "plan_approval":
            st.subheader("Approve the search plan")
            st.json(payload.get("plan", {}))
            edits = st.text_input("Edits (optional)")
            if st.button("Approve plan"):
                with st.spinner("Searching..."):
                    state["result"] = graph.invoke(
                        Command(resume={"approved": True, "edits": edits}), config
                    )
                st.rerun()
            return

    brief = result.get("brief")
    if brief is None:
        st.warning("No brief was produced.")
        return

    st.subheader(f"{brief.role} · {brief.location}")
    st.write(brief.summary)
    st.metric("Postings analysed", brief.stats.postings_analysed)
    st.metric("Hiring outlook", brief.outlook)
    st.markdown(to_markdown(brief))
    st.download_button("Download JSON", brief.model_dump_json(indent=2), file_name="brief.json")
    with st.expander("Run state"):
        st.json(
            {
                "thread_id": state["thread_id"],
                "provider": settings.provider,
                "pauses": [q.question for q in brief.run_notes.questions_asked],
                "warnings": brief.run_notes.warnings,
            }
        )


if __name__ == "__main__":
    main()
