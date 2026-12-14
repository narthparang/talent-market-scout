"""The jobs API as a LangChain tool, plus the recorder that keeps the graph's copy.

Why a recorder: a tool result goes back to the model as text, and text in a chat
message is a bad place to keep the dataset. The tool therefore returns a compact
summary to the model (so the context stays small) while writing every posting it
saw into `SearchRecorder`, which the fetch node reads afterwards. The model still
decides *what* to search; the graph keeps the full, unparsed result.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from langchain_core.tools import tool

from ..models import Posting, QueryLog, dedupe_key
from .jobs_api import JobsProvider, ProviderError

MAX_RESULTS_PER_PAGE = 50


@dataclass
class SearchRecorder:
    postings: dict[str, Posting] = field(default_factory=dict)
    queries: list[QueryLog] = field(default_factory=list)
    duplicates: int = 0

    def add(self, postings: list[Posting]) -> int:
        new = 0
        for posting in postings:
            key = dedupe_key(posting)
            if key in self.postings:
                self.duplicates += 1
                continue
            self.postings[key] = posting
            new += 1
        return new


def build_search_tool(provider: JobsProvider, recorder: SearchRecorder):
    """Return an @tool-bound search function for the given provider."""

    @tool("search_jobs")
    def search_jobs(
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> str:
        """Search live job postings for a role and location.

        Args:
            what: keywords to search for, e.g. "Data Analyst" or "software engineer python".
            where: location filter, e.g. "Bangalore" or "Texas". Leave empty for anywhere.
            page: 1-based result page, for paging deeper into the same query.
            results_per_page: how many postings to return, 1-50.
            max_days_old: only postings published within this many days.
        """
        started = time.perf_counter()
        try:
            found = provider.search(
                what=what,
                where=where,
                page=page,
                results_per_page=min(max(1, results_per_page), MAX_RESULTS_PER_PAGE),
                max_days_old=max_days_old,
            )
        except ProviderError as exc:
            recorder.queries.append(
                QueryLog(
                    provider=provider.name,
                    what=what,
                    where=where,
                    page=page,
                    ok=False,
                    error=str(exc),
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            )
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "retryable": exc.retryable,
                    "hint": "try a broader keyword, fewer filters, or a different page",
                }
            )

        new = recorder.add(found)
        recorder.queries.append(
            QueryLog(
                provider=provider.name,
                what=what,
                where=where,
                page=page,
                results=len(found),
                ok=True,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return json.dumps(
            {
                "ok": True,
                "provider": provider.name,
                "returned": len(found),
                "new_after_dedupe": new,
                "sample_titles": [p.title for p in found[:5]],
                "note": "full postings were stored for analysis; do not repeat the same query",
            }
        )

    return search_jobs
