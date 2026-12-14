"""Regenerate the two committed sample runs.

    python scripts/run_samples.py            # offline: captured snapshot + rule-based reader
    SCOUT_PROVIDER=adzuna SCOUT_LLM=langchain ADZUNA_APP_ID=... ADZUNA_APP_KEY=... \
        python scripts/run_samples.py --live  # real API, real model

Each run writes brief.json, brief.md, questions.json and run.json into samples/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run from a fresh clone without installing

from scout.cli import run  # noqa: E402
from scout.config import Settings  # noqa: E402

SAMPLES = [
    {
        "dir": "01-clear-software-engineer-remote",
        "request": "Software Engineer, Remote",
        "thread_id": "sample-01-clear",
        "answers": [],
    },
    {
        "dir": "02-ambiguous-engineer-texas",
        "request": "Engineer, Texas",
        "thread_id": "sample-02-ambiguous",
        "answers": [
            {"answers": {"q1": "software engineer", "q2": "all of Texas is fine, remote works too"}}
        ],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="use the live provider and model")
    args = parser.parse_args()

    if not args.live:
        os.environ["SCOUT_PROVIDER"] = "fixture"
        os.environ["SCOUT_LLM"] = "offline"

    settings = Settings()
    print(f"running with {settings.describe()}")

    summary = []
    for sample in SAMPLES:
        out = ROOT / "samples" / sample["dir"]
        artifacts = run(
            sample["request"],
            answers=sample["answers"],
            thread_id=sample["thread_id"],
            out_dir=out,
            settings=settings,
        )
        brief = artifacts["brief"]
        summary.append(
            {
                "sample": sample["dir"],
                "request": sample["request"],
                "pauses": [t["pause"].get("type") for t in artifacts["transcript"] if "pause" in t],
                "postings_analysed": brief.run_notes.postings_analysed,
                "outlook": brief.outlook,
                "mode": brief.run_notes.mode,
            }
        )
        print(f"  {sample['dir']}: {brief.run_notes.postings_analysed} postings, {brief.outlook}")

    (ROOT / "samples" / "index.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
