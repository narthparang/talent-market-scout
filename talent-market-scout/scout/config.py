"""Runtime settings.

Everything that differs between a live run and a test run is read here, once, so
the graph itself never touches os.environ. `Settings` is injected into the graph
as a dependency, which is what makes the whole agent testable without a network
or an API key.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # --- model -------------------------------------------------------------
    # Any LangChain-supported provider string, e.g. "openai:gpt-4.1-mini",
    # "anthropic:claude-sonnet-4-5", "google_genai:gemini-2.5-flash".
    model: str = field(default_factory=lambda: _env("SCOUT_MODEL", "openai:gpt-4.1-mini"))
    fallback_model: str = field(default_factory=lambda: _env("SCOUT_FALLBACK_MODEL", ""))
    temperature: float = field(default_factory=lambda: float(_env("SCOUT_TEMPERATURE", "0")))
    # "auto" uses the model for a live provider and the deterministic reader for a
    # fixture run; "langchain" / "offline" force one or the other.
    llm: str = field(default_factory=lambda: _env("SCOUT_LLM", "auto").lower())

    # --- jobs data ---------------------------------------------------------
    # "adzuna" (live, needs a free key) or "fixture" (captured snapshot, offline).
    provider: str = field(default_factory=lambda: _env("SCOUT_PROVIDER", "adzuna").lower())
    adzuna_app_id: str = field(default_factory=lambda: _env("ADZUNA_APP_ID"))
    adzuna_app_key: str = field(default_factory=lambda: _env("ADZUNA_APP_KEY"))
    adzuna_country: str = field(default_factory=lambda: _env("ADZUNA_COUNTRY", "in"))
    fixture_path: str = field(
        default_factory=lambda: _env(
            "SCOUT_FIXTURE", str(REPO_ROOT / "data" / "fixtures" / "remoteok-2026-12-13.json")
        )
    )
    fx_path: str = field(
        default_factory=lambda: _env("SCOUT_FX", str(REPO_ROOT / "data" / "fx-rates.json"))
    )
    http_timeout: int = field(default_factory=lambda: _env_int("SCOUT_HTTP_TIMEOUT", 20))
    http_retries: int = field(default_factory=lambda: _env_int("SCOUT_HTTP_RETRIES", 3))

    # --- graph behaviour ---------------------------------------------------
    min_postings: int = field(default_factory=lambda: _env_int("SCOUT_MIN_POSTINGS", 12))
    max_broadens: int = field(default_factory=lambda: _env_int("SCOUT_MAX_BROADENS", 2))
    max_clarification_rounds: int = field(default_factory=lambda: _env_int("SCOUT_MAX_CLARIFY", 2))
    max_tool_turns: int = field(default_factory=lambda: _env_int("SCOUT_MAX_TOOL_TURNS", 6))
    batch_size: int = field(default_factory=lambda: _env_int("SCOUT_BATCH_SIZE", 40))
    max_postings: int = field(default_factory=lambda: _env_int("SCOUT_MAX_POSTINGS", 600))
    require_plan_approval: bool = field(
        default_factory=lambda: _env_bool("SCOUT_PLAN_APPROVAL", False)
    )

    # --- output ------------------------------------------------------------
    default_currency: str = field(default_factory=lambda: _env("SCOUT_CURRENCY", "USD").upper())
    default_days_back: int = field(default_factory=lambda: _env_int("SCOUT_DAYS_BACK", 30))
    target_postings: int = field(default_factory=lambda: _env_int("SCOUT_TARGET_POSTINGS", 60))

    @property
    def offline(self) -> bool:
        return self.provider == "fixture"

    @property
    def use_offline_llm(self) -> bool:
        if self.llm == "offline":
            return True
        if self.llm in {"langchain", "live"}:
            return False
        return self.provider == "fixture"

    def describe(self) -> str:
        if self.provider == "adzuna":
            where = f"adzuna (country={self.adzuna_country})"
        else:
            where = f"fixture ({Path(self.fixture_path).name})"
        return f"provider={where}, model={self.model}, currency={self.default_currency}"
