"""Capture a real posting snapshot for offline runs.

    python scripts/capture_fixture.py                 # Remote OK, no key needed
    python scripts/capture_fixture.py --source adzuna # needs ADZUNA_APP_ID/KEY

Why this exists: the committed sample runs must be reproducible without an API
key, and a fixture built from a live public feed is real data, not invented data.
Each posting keeps its own source and URL so any number in a brief can be traced
back to the ad it came from.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "fixtures"


def strip_html(raw: str, limit: int = 2500) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return text[:limit]


def capture_remoteok(limit: int = 120) -> dict:
    response = requests.get(
        "https://remoteok.com/api",
        timeout=30,
        headers={"User-Agent": "talent-market-scout/0.1 (assessment)"},
    )
    response.raise_for_status()
    payload = response.json()
    rows = [row for row in payload if isinstance(row, dict) and row.get("id")]
    postings = []
    for row in rows[:limit]:
        salary_raw = ""
        low, high = row.get("salary_min") or 0, row.get("salary_max") or 0
        if low or high:
            low, high = int(low or high), int(high or low)
            salary_raw = f"USD {low} - {high} per year"
        posted = row.get("date")
        postings.append(
            {
                "id": f"remoteok:{row['id']}",
                "source": "remoteok",
                "title": (row.get("position") or "").strip(),
                "company": (row.get("company") or "").strip(),
                "location": (row.get("location") or "").strip(),
                "url": row.get("url") or "",
                "posted_at": (posted or "")[:10] or None,
                "description": strip_html(row.get("description") or ""),
                "salary_raw": salary_raw,
                "tags": [t for t in (row.get("tags") or []) if t][:8],
                "remote": True,
            }
        )
    return {
        "source": "Remote OK",
        "source_url": "https://remoteok.com/api",
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attribution": "Postings from Remote OK (https://remoteok.com). Remote OK asks that its name "
        "and a link back are shown wherever its postings are displayed.",
        "postings": postings,
    }


def capture_adzuna(country: str, what: str, pages: int = 3) -> dict:
    import os

    app_id, app_key = os.environ.get("ADZUNA_APP_ID"), os.environ.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise SystemExit("set ADZUNA_APP_ID and ADZUNA_APP_KEY to capture from Adzuna")
    postings = []
    for page in range(1, pages + 1):
        response = requests.get(
            f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}",
            params={
                "app_id": app_id,
                "app_key": app_key,
                "what": what,
                "results_per_page": 50,
                "content-type": "application/json",
            },
            timeout=30,
        )
        response.raise_for_status()
        for item in response.json().get("results", []):
            low, high = item.get("salary_min"), item.get("salary_max")
            salary_raw = ""
            if low or high:
                salary_raw = f"{item.get('salary_currency', country.upper())} {low or high:.0f} - {high or low:.0f} per year"
                if str(item.get("salary_is_predicted", "0")) == "1":
                    salary_raw += " (predicted)"
            postings.append(
                {
                    "id": f"adzuna:{item.get('id')}",
                    "source": "adzuna",
                    "title": (item.get("title") or "").strip(),
                    "company": ((item.get("company") or {}).get("display_name") or "").strip(),
                    "location": ((item.get("location") or {}).get("display_name") or "").strip(),
                    "url": item.get("redirect_url") or "",
                    "posted_at": (item.get("created") or "")[:10] or None,
                    "description": strip_html(item.get("description") or ""),
                    "salary_raw": salary_raw,
                    "tags": [((item.get("category") or {}).get("label") or "")],
                    "remote": None,
                }
            )
    return {
        "source": f"Adzuna ({country})",
        "source_url": "https://www.adzuna.com/",
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attribution": "Postings from the Adzuna jobs API.",
        "postings": postings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["remoteok", "adzuna"], default="remoteok")
    parser.add_argument("--what", default="software engineer")
    parser.add_argument("--country", default="in")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.source == "adzuna":
        payload = capture_adzuna(args.country, args.what)
        name = args.out or f"adzuna-{args.country}-{date.today().isoformat()}.json"
    else:
        payload = capture_remoteok()
        name = args.out or f"remoteok-{date.today().isoformat()}.json"

    path = OUT_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path} with {len(payload['postings'])} postings")


if __name__ == "__main__":
    main()
