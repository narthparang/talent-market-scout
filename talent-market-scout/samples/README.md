# Sample runs

Two runs of the same agent, one per path the assessment asks for.

| Folder | Request | Path |
| --- | --- | --- |
| `01-clear-software-engineer-remote` | "Software Engineer, Remote" | straight through, no pause |
| `02-ambiguous-engineer-texas` | "Engineer, Texas" | pauses, asks two questions, resumes |

Each folder holds:

* `brief.json` - the `MarketBrief` object, the same one the Markdown is rendered from
* `brief.md` - the readable brief
* `questions.json` - the questions the agent asked, with the answers given
* `run.json` - pauses, answers, every jobs-API call, warnings

## How these were produced

```bash
python scripts/run_samples.py
```

That runs offline: `SCOUT_PROVIDER=fixture` replays a snapshot of real postings captured from the
Remote OK API on 2026-12-13 (`data/fixtures/remoteok-2026-12-13.json`, 100 postings, 25 of which state
pay), and `SCOUT_LLM=offline` uses the deterministic reader instead of a model. No key, no network, no
cost, and the numbers are real postings rather than invented ones.

The briefs say so themselves: `run_notes.mode` is `offline`, and the run notes name the snapshot and
its capture date.

## Regenerating against the live API and a real model

```bash
cp .env.example .env          # ADZUNA_APP_ID, ADZUNA_APP_KEY, SCOUT_MODEL
python scripts/run_samples.py --live
```

The live run replaces the snapshot with Adzuna results and the rule-based reader with your model, so
`run_notes.mode` becomes `live`, the numbers change, and the prose reads like a model wrote it.
