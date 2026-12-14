from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from scout.config import Settings
from scout.deps import Deps, build_deps
from scout.llm_offline import OfflineLLM

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "data" / "fixtures" / "remoteok-2026-12-13.json"


def write_fixture(path: Path, postings: list[dict]) -> Path:
    path.write_text(
        json.dumps(
            {
                "source": "synthetic test snapshot",
                "source_url": "https://example.test/api",
                "captured_at": "2026-12-13T00:00:00Z",
                "postings": postings,
            }
        )
    )
    return path


def make_postings(count: int, title: str = "Data Analyst") -> list[dict]:
    today = date.today()
    return [
        {
            "id": f"test:{i}",
            "source": "test",
            "title": f"{title} {i}",
            "company": f"Company {i % 37}",
            "location": "Worldwide",
            "url": f"https://example.test/jobs/{i}",
            "posted_at": (today - timedelta(days=i % 20)).isoformat(),
            "description": f"We need {title}s with SQL, Python and Excel. Posting {i}.",
            "salary_raw": "USD 90000 - 120000 per year" if i % 2 == 0 else "",
            "tags": ["data"],
            "remote": True,
        }
        for i in range(count)
    ]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        provider="fixture",
        fixture_path=str(FIXTURE),
        llm="offline",
        min_postings=12,
        max_broadens=2,
        batch_size=40,
        max_postings=600,
        require_plan_approval=False,
        fx_path=str(REPO_ROOT / "data" / "fx-rates.json"),
    )


@pytest.fixture
def deps(settings) -> Deps:
    return build_deps(settings, llm=OfflineLLM())


@pytest.fixture
def fixture_path() -> Path:
    return FIXTURE
