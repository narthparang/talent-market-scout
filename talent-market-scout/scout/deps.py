"""Dependency bundle injected into every node.

Nodes are plain functions of `(state, deps)`. The graph is assembled with
`functools.partial`, so the node bodies stay testable in isolation and nothing
reaches for a global or an environment variable at import time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from .analysis.fx import FxTable, load_fx
from .config import Settings
from .llm import LLMClient, build_llm
from .tools.jobs_api import AdzunaProvider, FixtureProvider, JobsProvider


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Deps:
    settings: Settings
    llm: LLMClient
    provider: JobsProvider
    fx: FxTable
    clock: Callable[[], datetime] = field(default=utcnow)


def build_provider(settings: Settings) -> JobsProvider:
    if settings.provider == "fixture":
        return FixtureProvider(path=settings.fixture_path)
    return AdzunaProvider(
        app_id=settings.adzuna_app_id,
        app_key=settings.adzuna_app_key,
        country=settings.adzuna_country,
        timeout=settings.http_timeout,
        retries=settings.http_retries,
    )


def build_deps(settings: Settings | None = None, *, llm: LLMClient | None = None) -> Deps:
    settings = settings or Settings()
    return Deps(
        settings=settings,
        llm=llm or build_llm(settings),
        provider=build_provider(settings),
        fx=load_fx(settings.fx_path),
    )
