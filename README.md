# Talent Market Scout

A human-in-the-loop agent, built as an explicit LangGraph graph, that turns a hiring request into an
evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers
ask for, and how hard the role will be to hire.

Built for the Joveo AI Enablement Engineer fellowship assessment.

```
python -m scout.cli run --request "Software Engineer, Remote" --offline
```

That command runs with no API key and no network: it replays a captured snapshot of real postings
through the same graph the live path uses. See [Quick start](#quick-start) for the live path.

## What it does

Given `"Engineer, Texas"` the agent pauses and asks which kind of engineer, and whether Texas means
the whole state. Given `"Software Engineer, Remote"` it goes straight through. Either way it ends
with a JSON brief and a Markdown brief built from postings it actually fetched:

* demand and volume: how many relevant postings, how recent, which employers
* compensation: median and middle 50%, and what share of postings state pay at all
* skills: most requested, counted once per posting, spelling variants merged
* a recommendation (title, salary band, skills to lead with)
* one hiring outlook, with the numbers that produced it
* run notes: questions asked and answered, every API call, every assumption and warning

Two real runs are committed in [`samples/`](samples/).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then fill in ADZUNA_APP_ID / ADZUNA_APP_KEY and SCOUT_MODEL

# 1. no key needed: replay the captured snapshot, rule-based reader
python -m scout.cli run --request "Software Engineer, Remote" --offline

# 2. live: Adzuna API + your model
python -m scout.cli run --request "Data Analyst, Bangalore" --out out/data-analyst

# 3. see the graph
python -m scout.cli graph --offline

# 4. tests
python -m pytest tests -q
```

A free Adzuna key comes from <https://developer.adzuna.com/>. Any LangChain chat model works:
`SCOUT_MODEL=anthropic:claude-sonnet-4-5` or `SCOUT_MODEL=google_genai:gemini-2.5-flash`.

Minimal web UI that handles the pause:

```bash
streamlit run app/streamlit_app.py
```

## The graph

```
START → intake → (clarify) → plan → fetch → (broaden → fetch) → prepare_analysis
                                                              → analyse_batch ×N  (Send, parallel)
                                                              → compute_stats → write_brief → finalize → END
```

| Node | What it does | Why it is its own node |
| --- | --- | --- |
| `intake` | Parses the request into a typed `HiringRequest` and lists ambiguities | The only place free text becomes structured |
| `clarify` | Pauses with `interrupt()`, then applies the answers | One pause, one resume point |
| `plan` | Builds a `SearchPlan`; optional second pause to approve it; reads remembered preferences | Search budget is decided before any API call |
| `fetch` | Gives the model a `@tool` and lets it choose the queries | Tool calling, dedupe, per-call error capture |
| `broaden` | Widens window/titles, then drops the location filter | The retry loop, capped at two |
| `prepare_analysis` | Fans out with `Send`, one batch per 40 postings | Exists so the fan-out has one clear parent edge |
| `analyse_batch` | Extracts skills, pay, seniority per posting | Runs in parallel, one LLM call per batch |
| `compute_stats` | Turns extractions into statistics, in Python | Numbers must not come from a model |
| `write_brief` | Drafts prose, then validates it against the stats | The gate between prose and the deliverable |
| `finalize` | Stamps the run notes and writes long-term memory | Bookkeeping and the `Store` write |

### State

`scout/state.py` holds the state schema, field by field. Two channels use reducers:

* `postings: Annotated[dict[str, Posting], merge_postings]` deduplicates structurally, so a posting
  fetched twice (by two queries, or by two pages) exists once no matter which node writes it.
* `batch_facts`, `queries`, `assumptions`, `warnings`, `errors`, `qa` are append-only lists, which is
  what lets parallel branches report into one place.

Everything else is a plain overwrite: `request`, `plan`, `stats`, `brief`.

### The two routing decisions

```python
# scout/nodes/intake.py
def route_after_intake(state, *, deps):
    if state["ambiguities"] and state["clarification_rounds"] < deps.settings.max_clarification_rounds:
        return "clarify"
    return "plan"

# scout/nodes/fetch.py
def route_after_fetch(state, *, deps):
    relevant = filter_postings(...)
    if len(relevant) < deps.settings.min_postings and state["broadens"] < deps.settings.max_broadens:
        return "broaden"
    return "prepare_analysis"
```

## Human-in-the-loop

The pause is one `interrupt()` inside `clarify`, resumed with `Command(resume=...)` on the same
thread. `MemorySaver` keeps the thread alive between the two invocations.

```python
resume_payload = interrupt({"type": "clarification", "questions": [...]})
answers = _answers_from_resume(resume_payload, questions)   # runs only after the resume
```

Everything before `interrupt()` is pure, so the replay on resume rebuilds the same questions and then
receives the answers as the interrupt's return value. The CLI, the Streamlit app and the tests all
drive the same pause; none of them is special.

Set `SCOUT_PLAN_APPROVAL=1` for a second pause before any API budget is spent, where the user can
approve the plan or type edits.

## Design decisions worth a sentence

* **Numbers are computed in Python, never by the model.** The model reads postings and writes prose.
  `scout/analysis/stats.py` computes every median, share and count from the extracted facts, which is
  what makes "every number traces back to real postings" true.
* **The tool returns a summary, the graph keeps the data.** `search_jobs` writes postings into a
  `SearchRecorder` and returns only counts and sample titles to the model, so the context stays small
  and the dataset stays complete.
* **Confidence is a rule, and it is published in the brief.** High needs 25+ postings and 50%+
  coverage; Medium needs 10+ and 20%+; anything thinner is Low. `clamp_insight` only ever downgrades
  what the model claims.
* **The outlook is a decision table.** `hiring_outlook` maps the computed statistics to one of
  Favourable / Competitive / Hard to fill with a one-line reason quoting the numbers.
* **Every node has a deterministic fallback.** Model failure, malformed output, an unreachable API:
  the run still ends with a brief that says what went wrong.

## Configuration

All settings live in `scout/config.py` and are read once from the environment (`.env`). The ones that
change behaviour most:

| Variable | Default | Effect |
| --- | --- | --- |
| `SCOUT_PROVIDER` | `adzuna` | `adzuna` for the live API, `fixture` to replay a snapshot |
| `SCOUT_LLM` | `auto` | `auto` uses the model for a live provider, the rule-based reader for a fixture |
| `SCOUT_MIN_POSTINGS` | 12 | Below this the search is broadened |
| `SCOUT_MAX_BROADENS` | 2 | Hard cap on the widen-and-retry loop |
| `SCOUT_MAX_CLARIFY` | 2 | Hard cap on clarifying rounds |
| `SCOUT_BATCH_SIZE` | 40 | Postings per analysis batch |
| `SCOUT_PLAN_APPROVAL` | 0 | 1 adds the second pause |

## Project layout

```
scout/
  graph.py          graph assembly, checkpointer, Store
  state.py          typed state schema (read this first)
  models.py         every artifact: request, plan, posting, stats, brief
  config.py         settings
  deps.py           the (settings, llm, provider, fx) bundle injected into nodes
  llm.py            the model seam: five methods, two implementations
  llm_langchain.py  real provider: structured output, tool loop, fallback model
  llm_offline.py    deterministic reader used by tests and the committed samples
  prompts.py        prompts
  nodes/            one module per graph step
  analysis/         salary parsing, skill vocabulary, stats, confidence, filters, geo, fx
  tools/            jobs API providers and the LangChain tool
  render.py         Markdown from the same object as the JSON
app/streamlit_app.py
scripts/            capture_fixture.py, run_samples.py
samples/            two committed runs
tests/              32 tests
```

## Tests

```bash
python -m pytest tests -q      # 32 passed
```

They cover the salary parser (hourly, daily, monthly, lakhs, missing pay, implausible values), the
skill vocabulary (variant merging, no substring false positives), the statistics and confidence
rules, and the graph end to end: a clear request with no pause, an ambiguous request that pauses and
resumes, a vague answer that asks once more, the two-round cap, thin markets that broaden twice, 250
postings split into batches, a missing API that degrades instead of crashing, the plan-approval pause,
and currency remembered across runs.

## Sample runs

[`samples/01-clear-software-engineer-remote`](samples/01-clear-software-engineer-remote) goes straight
through. [`samples/02-ambiguous-engineer-texas`](samples/02-ambiguous-engineer-texas) pauses, asks two
questions, and resumes. Each folder has `brief.json`, `brief.md`, `questions.json` and `run.json`.

Both were generated with `python scripts/run_samples.py`, which replays a snapshot of real Remote OK
postings with the rule-based reader. That keeps the samples reproducible with no key and no bill, and
the briefs are honest about it: `run_notes.mode` says `offline`. Regenerate them against the live API
and a real model with `python scripts/run_samples.py --live`.

## Known limitations

* The offline reader is rules, not a model. Its prose is duller than the live path's, and its skill
  counts are limited to the curated vocabulary in `scout/analysis/skills.py`.
* Salary parsing handles the common shapes (annual, monthly, daily, hourly, lakhs, k, m). Anything
  stranger is dropped and reported as "not disclosed" rather than guessed.
* Currency conversion uses a dated ECB snapshot in `data/fx-rates.json`, not live rates. Every
  conversion is disclosed in the run notes.
* `filter_postings` is keyword based. A posting whose title uses a synonym the plan did not think of
  is dropped, which is why the plan asks for several title variants.
* Long-term memory keys everything to one profile (`("prefs",) / "profile"`). A multi-user deployment
  would key by user id from the graph config.
* The Streamlit UI covers the pause and the brief; it has no streaming, no history and no editing of
  a finished brief.

## Data sources

* Live: [Adzuna jobs API](https://developer.adzuna.com/). Predicted salaries (`salary_is_predicted`)
  are excluded from the "states pay" share, because the employer did not state them.
* Snapshot: [Remote OK](https://remoteok.com/api), captured 2026-12-13 in
  `data/fixtures/remoteok-2026-12-13.json`. Remote OK asks that it be named as the source wherever its
  postings appear; every brief built from the snapshot lists it under data sources, and every posting
  keeps its own URL so a figure can be traced back to the ad.
* FX: ECB reference rates via <https://api.frankfurter.dev>, snapshot dated 2026-12-11.
