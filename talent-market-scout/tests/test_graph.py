"""End-to-end tests of the graph: routing, the pause, degradation, batching, memory."""
from __future__ import annotations

import math

import pytest
from langgraph.store.memory import InMemoryStore

from scout.cli import run as run_cli
from scout.config import Settings
from scout.deps import build_deps
from scout.graph import build_graph, new_thread_id
from scout.llm_offline import OfflineLLM
from tests.conftest import make_postings, write_fixture


def _invoke(deps, request: str, store=None):
    graph = build_graph(deps, store=store)
    config = {"configurable": {"thread_id": new_thread_id()}}
    return graph, graph.invoke({"raw_request": request, "thread_id": "t", "status": "running"}, config), config


def test_clear_request_goes_straight_through(deps):
    artifacts = run_cli("Software Engineer, Remote", settings=deps.settings)
    assert artifacts["transcript"] == []  # no pause at all
    brief = artifacts["brief"]
    assert brief.stats.postings_analysed >= 12
    assert brief.outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.run_notes.questions_asked == []
    assert all(i.support <= brief.stats.postings_analysed for i in brief.insights)
    assert brief.summary and brief.recommendation.suggested_title


def test_ambiguous_request_pauses_then_resumes(deps):
    answers = [{"answers": {"q1": "software engineer", "q2": "all of Texas, remote is fine"}}]
    artifacts = run_cli("Engineer, Texas", answers=answers, settings=deps.settings)

    pauses = [t["pause"] for t in artifacts["transcript"] if "pause" in t]
    assert len(pauses) == 1
    assert pauses[0]["type"] == "clarification"
    assert len(pauses[0]["questions"]) == 2

    brief = artifacts["brief"]
    assert brief.role == "Software Engineer"
    assert brief.location == "Texas"
    assert len(brief.run_notes.questions_asked) == 2
    assert brief.run_notes.questions_asked[0].answer == "software engineer"
    assert brief.stats.postings_analysed >= 5


def test_vague_answer_asks_once_more_then_proceeds(deps):
    answers = [
        {"answers": {"q1": "not sure", "q2": "anywhere"}},
        {"answers": {"q1": "data analyst", "q2": "India"}},
    ]
    artifacts = run_cli("Analyst, India", answers=answers, settings=deps.settings)
    pauses = [t["pause"] for t in artifacts["transcript"] if "pause" in t]
    assert len(pauses) == 2  # asked again, because the role was still unresolved
    brief = artifacts["brief"]
    assert brief.role == "Data Analyst"
    assert any("vague" in a for a in brief.run_notes.assumptions)


def test_clarification_rounds_are_capped(settings):
    # max one round: the graph must proceed with the assumption instead of looping
    settings.max_clarification_rounds = 1
    deps = build_deps(settings, llm=OfflineLLM())
    answers = [{"answers": {"q1": "not sure", "q2": "not sure"}}]
    artifacts = run_cli("Engineer, Texas", answers=answers, settings=settings)
    assert len([t for t in artifacts["transcript"] if "pause" in t]) == 1
    assert artifacts["brief"] is not None


def test_thin_market_broadens_twice_and_says_so(deps):
    artifacts = run_cli("Fraud Intelligence Analyst, Remote", settings=deps.settings)
    notes = artifacts["brief"].run_notes
    assert notes.broadens == 2
    assert notes.search_attempts == 3
    assert any("broadened" in a for a in notes.assumptions)
    assert artifacts["brief"].stats.postings_analysed >= 1


def test_more_than_200_postings_are_batched(tmp_path, settings):
    fixture = write_fixture(tmp_path / "big.json", make_postings(250))
    settings.fixture_path = str(fixture)
    settings.target_postings = 300  # fetch the whole snapshot so batching is exercised
    settings.max_tool_turns = 12
    deps = build_deps(settings, llm=OfflineLLM())
    _, result, _ = _invoke(deps, "Data Analyst, Remote")

    expected_batches = math.ceil(250 / settings.batch_size)
    assert len(result["batch_facts"]) == expected_batches
    assert result["stats"].postings_analysed == 250
    assert result["brief"].stats.postings_analysed == 250
    assert sorted(b.batch_index for b in result["batch_facts"]) == list(range(expected_batches))
    assert all(len(b.facts) <= settings.batch_size for b in result["batch_facts"])


def test_missing_fixture_degrades_instead_of_crashing(settings):
    settings.fixture_path = "/nonexistent/postings.json"
    deps = build_deps(settings, llm=OfflineLLM())
    artifacts = run_cli("Software Engineer, Remote", settings=settings)
    brief = artifacts["brief"]
    assert brief is not None
    assert brief.stats.postings_analysed == 0
    assert any("jobs-API calls failed" in w for w in brief.run_notes.warnings)
    assert brief.outlook == "Competitive"  # default, and the reason says so


def test_plan_approval_pause(settings):
    settings.require_plan_approval = True
    answers = [{"approved": True, "edits": "also try 'backend engineer'"}]
    artifacts = run_cli("Software Engineer, Remote", answers=answers, settings=settings)
    pauses = [t["pause"] for t in artifacts["transcript"] if "pause" in t]
    assert pauses and pauses[0]["type"] == "plan_approval"
    assert any("edited the search plan" in a for a in artifacts["brief"].run_notes.assumptions)


def test_memory_remembers_currency_across_runs(settings):
    deps = build_deps(settings, llm=OfflineLLM())
    store = InMemoryStore()

    first, _, cfg = _invoke(deps, "Data Analyst, Bangalore", store=store)
    result_one = first.invoke({"raw_request": "Data Analyst, Bangalore", "thread_id": "a"}, {"configurable": {"thread_id": new_thread_id()}})
    assert result_one["brief"].currency == "INR"

    second, result_two, _ = _invoke(deps, "Software Engineer, Remote", store=store)
    assert result_two["brief"].currency == "INR"
    assert any("currency you picked in an earlier run" in a for a in result_two["brief"].run_notes.assumptions)
