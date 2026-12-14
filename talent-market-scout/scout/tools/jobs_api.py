"""Jobs API providers.

`AdzunaProvider` is the live path (free key, recommended by the brief).
`FixtureProvider` replays a captured snapshot with the same interface, which is
what makes the whole agent runnable in tests and demos without a key or a network.

Both raise `ProviderError` for anything the caller should know about: rate limits,
timeouts, bad payloads. The tool wrapper turns that into a message the model can
react to instead of a traceback.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import requests

from ..analysis.geo import country_of, is_remote_anywhere, posting_country
from ..models import Posting


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class JobsProvider(Protocol):
    name: str

    def search(
        self,
        *,
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> list[Posting]: ...


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


@dataclass
class AdzunaProvider:
    app_id: str
    app_key: str
    country: str = "in"
    timeout: int = 20
    retries: int = 3
    name: str = "adzuna"

    BASE = "https://api.adzuna.com/v1/api/jobs"

    def __post_init__(self) -> None:
        if not self.app_id or not self.app_key:
            raise ProviderError(
                "Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env",
                retryable=False,
            )

    def search(
        self,
        *,
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> list[Posting]:
        url = f"{self.BASE}/{self.country}/search/{max(1, page)}"
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": what,
            "results_per_page": min(max(1, results_per_page), 50),
            "max_days_old": max(1, max_days_old),
            "content-type": "application/json",
        }
        if where:
            params["where"] = where

        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
                if response.status_code == 429:
                    raise ProviderError("rate limited by Adzuna (429)", status=429)
                if response.status_code >= 500:
                    raise ProviderError(f"Adzuna server error ({response.status_code})", status=response.status_code)
                if response.status_code == 401:
                    raise ProviderError("Adzuna rejected the credentials (401)", retryable=False, status=401)
                response.raise_for_status()
                return self._parse(response.json())
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.retries:
                    raise
            except requests.Timeout as exc:
                last_error = ProviderError(f"Adzuna timed out after {self.timeout}s")
            except (requests.RequestException, ValueError) as exc:
                last_error = ProviderError(f"Adzuna request failed: {exc}")
            # exponential backoff with jitter: 0.5s, 1s, 2s ...
            time.sleep(min(8.0, 0.5 * (2 ** (attempt - 1))) * (0.5 + random.random()))
        raise last_error or ProviderError("Adzuna request failed")

    def _parse(self, payload: dict) -> list[Posting]:
        results = payload.get("results") or []
        out: list[Posting] = []
        for item in results:
            salary_raw = ""
            salary_min, salary_max = item.get("salary_min"), item.get("salary_max")
            predicted = str(item.get("salary_is_predicted", "0")) == "1"
            if salary_min or salary_max:
                currency = (item.get("salary_currency") or self.country).upper()
                low = salary_min or salary_max
                high = salary_max or salary_min
                salary_raw = f"{currency} {low:.0f} - {high:.0f} per year"
                if predicted:
                    # Adzuna estimates this salary; the employer did not disclose it.
                    salary_raw += " (predicted)"
            created = item.get("created")
            posted_at = None
            if created:
                try:
                    posted_at = datetime.fromisoformat(created.replace("Z", "+00:00")).date()
                except ValueError:
                    posted_at = None
            out.append(
                Posting(
                    id=f"adzuna:{item.get('id')}",
                    source="adzuna",
                    title=(item.get("title") or "").strip(),
                    company=((item.get("company") or {}).get("display_name") or "").strip(),
                    location=((item.get("location") or {}).get("display_name") or "").strip(),
                    url=item.get("redirect_url") or "",
                    posted_at=posted_at,
                    description=(item.get("description") or "")[:2000],
                    salary_raw=salary_raw,
                    tags=[((item.get("category") or {}).get("label") or "")],
                    remote=None,
                )
            )
        return out


@dataclass
class FixtureProvider:
    """Replays a captured snapshot of real postings, filtered like a live query."""

    path: str
    name: str = "fixture"

    def _load(self) -> dict:
        try:
            return json.loads(Path(self.path).read_text())
        except FileNotFoundError:
            raise ProviderError(f"fixture not found: {self.path}", retryable=False)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"fixture is not valid JSON: {exc}", retryable=False)

    def search(
        self,
        *,
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> list[Posting]:
        payload = self._load()
        rows = payload.get("postings", [])
        terms = [t for t in re.split(r"[^a-z0-9+#.]+", (what or "").lower()) if len(t) > 2]
        where_tokens = [t for t in re.split(r"[^a-z0-9]+", (where or "").lower()) if len(t) > 2]

        cutoff = date.today() - timedelta(days=max(1, max_days_old))
        matched: list[Posting] = []
        for row in rows:
            posting = Posting(**row)
            haystack = f"{posting.title} {posting.description} {' '.join(posting.tags)}".lower()
            if terms and not any(term in haystack for term in terms):
                continue
            if where_tokens:
                location = posting.location.lower()
                remote_ok = is_remote_anywhere(location) or posting.remote is True
                named = any(tok in location for tok in where_tokens)
                # a snapshot has no geo index, so fall back to the same eligibility
                # rules the graph uses: country-restricted remote roles count
                wanted = country_of(where)
                same_country = bool(wanted) and posting_country(location) == wanted
                anywhere = is_remote_anywhere(where)
                if not (named or same_country or (anywhere and remote_ok)):
                    continue
            if posting.posted_at and posting.posted_at < cutoff:
                continue
            matched.append(posting)

        start = (max(1, page) - 1) * results_per_page
        return matched[start : start + results_per_page]
