"""Command line entry point.

    python -m scout.cli run --request "Software Engineer, Remote"
    python -m scout.cli run --request "Engineer, Texas" --answers-file answers.json
    python -m scout.cli graph          # print the graph as Mermaid

The run loop is the other half of the human-in-the-loop design: the graph stops at
an interrupt, this loop shows the questions, collects the answers, and resumes the
same thread with `Command(resume=...)`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .config import Settings
from .deps import build_deps
from .graph import build_graph, new_thread_id
from .render import to_markdown


def _ask_clarification(payload: dict) -> dict:
    print("\nThe agent needs a little more to go on:\n")
    answers: dict[str, str] = {}
    for question in payload.get("questions", []):
        options = question.get("options") or []
        print(f"  {question['id']}. {question['text']}")
        if options:
            print(f"     options: {', '.join(options)}")
        answers[question["id"]] = input("  > ").strip()
    return {"answers": answers}


def _ask_plan_approval(payload: dict) -> dict:
    print("\nSearch plan:\n")
    print(json.dumps(payload.get("plan", {}), indent=2))
    answer = input("\nApprove? [Y/n] or type edits: ").strip()
    if answer.lower() in {"", "y", "yes"}:
        return {"approved": True, "edits": ""}
    if answer.lower() in {"n", "no"}:
        return {"approved": False, "edits": ""}
    return {"approved": True, "edits": answer}


def _next_answer(payload: dict, queued: list[dict]) -> dict:
    if queued:
        return queued.pop(0)
    if payload.get("type") == "plan_approval":
        return _ask_plan_approval(payload)
    return _ask_clarification(payload)


def run(
    request: str,
    *,
    answers: list[dict] | None = None,
    thread_id: str | None = None,
    out_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run one brief end to end, resuming at each pause. Returns the artifacts."""
    settings = settings or Settings()
    deps = build_deps(settings)
    graph = build_graph(deps)
    thread_id = thread_id or new_thread_id()
    config = {"configurable": {"thread_id": thread_id}}
    transcript: list[dict] = []

    state_in = {
        "raw_request": request,
        "thread_id": thread_id,
        "started_at": deps.clock(),
        "status": "running",
    }
    result = graph.invoke(state_in, config)
    queued = list(answers or [])

    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        transcript.append({"pause": payload})
        answer = _next_answer(payload, queued)
        transcript.append({"answer": answer})
        result = graph.invoke(Command(resume=answer), config)

    brief = result.get("brief")
    artifacts: dict[str, Any] = {
        "thread_id": thread_id,
        "request": request,
        "brief": brief,
        "transcript": transcript,
        "warnings": result.get("warnings", []),
        "status": result.get("status", "done"),
        "paths": {},
    }

    if out_dir is not None and brief is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n")
        (out / "brief.md").write_text(to_markdown(brief) + "\n")
        (out / "questions.json").write_text(
            json.dumps(
                {
                    "asked": [qa.model_dump() for qa in brief.run_notes.questions_asked],
                    "pauses": [t["pause"] for t in transcript if "pause" in t],
                },
                indent=2,
                default=str,
            )
            + "\n"
        )
        (out / "run.json").write_text(
            json.dumps(
                {
                    "thread_id": thread_id,
                    "request": request,
                    "status": artifacts["status"],
                    "pauses": [t["pause"].get("type") for t in transcript if "pause" in t],
                    "answers": [t["answer"] for t in transcript if "answer" in t],
                    "warnings": artifacts["warnings"],
                    "postings_fetched": brief.run_notes.postings_fetched,
                    "postings_analysed": brief.run_notes.postings_analysed,
                    "queries": [q.model_dump() for q in brief.run_notes.queries],
                },
                indent=2,
                default=str,
            )
            + "\n"
        )
        artifacts["paths"] = {
            "brief_json": str(out / "brief.json"),
            "brief_md": str(out / "brief.md"),
            "questions": str(out / "questions.json"),
            "run": str(out / "run.json"),
        }
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent Market Scout")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="produce one market brief")
    run_parser.add_argument("--request", required=True, help='e.g. "Data Analyst, Bangalore"')
    run_parser.add_argument("--answers-file", help="JSON list of answers, one per pause")
    run_parser.add_argument("--out", help="directory to write brief.json / brief.md into")
    run_parser.add_argument("--thread-id", default=None)
    run_parser.add_argument("--offline", action="store_true", help="use the captured snapshot, no API key")
    run_parser.add_argument("--approve-plan", action="store_true", help="pause again to approve the search plan")
    run_parser.add_argument("--json", action="store_true", help="print the brief as JSON")

    graph_parser = sub.add_parser("graph", help="print the graph as Mermaid")
    graph_parser.add_argument("--offline", action="store_true")

    args = parser.parse_args(argv)

    if args.offline:
        os.environ["SCOUT_PROVIDER"] = "fixture"
    if getattr(args, "approve_plan", False):
        os.environ["SCOUT_PLAN_APPROVAL"] = "1"

    settings = Settings()

    if args.command == "graph":
        from .graph import mermaid

        print(mermaid(build_deps(settings)))
        return 0

    answers = None
    if args.answers_file:
        answers = json.loads(Path(args.answers_file).read_text())

    artifacts = run(args.request, answers=answers, thread_id=args.thread_id, out_dir=args.out, settings=settings)
    brief = artifacts["brief"]
    if brief is None:
        print("no brief was produced", file=sys.stderr)
        return 1
    if args.json:
        print(brief.model_dump_json(indent=2))
    else:
        print(to_markdown(brief))
    if artifacts["paths"]:
        print("\nwritten:", ", ".join(artifacts["paths"].values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
