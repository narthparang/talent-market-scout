# Talent Market Scout: one-page write-up

## Architecture

The agent is an explicit `StateGraph` over one typed state, `ScoutState`. It has ten nodes. `intake` parses the request into a `HiringRequest` and lists ambiguities. `clarify` pauses for the user. `plan` builds a `SearchPlan`. `fetch` runs the tool loop. `broaden` widens a thin search. `prepare_analysis` fans out with `Send`. `analyse_batch` reads postings. `compute_stats` does the arithmetic. `write_brief` drafts and validates the brief. `finalize` stamps the run notes.

Two choices carry most of the weight.

First, the model reads and writes, it does not count. Each batch of postings goes to a model that returns `PostingFacts` through a Pydantic schema: skills, normalised annual pay, seniority, remote flag. Every number in the brief is computed in `scout/analysis/stats.py` from those facts. That covers the median, the middle 50%, the share of postings that state pay, and the skill counts. It is what lets an insight carry a real support count. It is also why the JSON and the Markdown are rendered from one `MarketBrief` object instead of two code paths.

Second, the state carries the data and the model gets a summary. The `search_jobs` tool writes postings into a recorder and returns counts and sample titles. The context stays small and the dataset stays complete. Deduplication happens twice: in the recorder as postings arrive, and structurally in the `postings` channel, which merges by a company-title-city key.

Confidence and outlook are rules. High needs 25 or more postings and 50% coverage. Medium needs 10 and 20%. `clamp_insight` can only downgrade what the model claims. The outlook comes from a decision table over the computed statistics. If the model disagrees, the rule wins and the override is recorded in the run notes.

## Human-in-the-loop

`clarify` calls `interrupt()` with one to three questions derived from the ambiguities intake found. It resumes with `Command(resume=...)` on the same `thread_id`. `MemorySaver` keeps the thread alive in between.

Everything before the `interrupt()` is pure. The replay on resume rebuilds the same questions and then receives the answers as the interrupt's return value. Nothing is recomputed from memory or from the UI. The answers are applied by the model, then the request is re-checked with the same ambiguity rules. A second round is asked only when something blocking is still open, and two rounds is the cap. If the second answer is still vague, the run proceeds on a recorded assumption rather than looping.

A second, optional pause before `fetch` lets the user approve or edit the search plan. That is where API budget gets committed.

## Failure modes

* The offline reader is rules, not a model. Its prose is flatter and its skills come from a curated vocabulary, so it under-counts niche tools. Live runs replace it.
* Keyword relevance is the weakest link. A posting titled with a synonym the plan did not think of is dropped before analysis, which biases thin markets towards whatever titles the plan guessed. The plan asks for several variants for that reason. The run notes report how many postings were fetched but not analysed.
* Country-level eligibility is not a local market. "US Only" remote roles legitimately match a Texas request, but the brief then describes remote demand, not Austin demand. The run notes say so when it happens.
* Small samples produce low-confidence briefs. That is intended. A three-posting market gets Low confidence on every skill claim, and the outlook reason admits it.
* Salary parsing covers annual, monthly, daily, hourly and lakh formats. Anything else counts as not disclosed, which understates pay coverage instead of inventing a number.
* Model cost scales with postings. One call per 40-posting batch plus three or four for the rest. At the 600-posting cap that is 15 batch calls.

## What is next

* A second jobs provider behind the same `JobsProvider` protocol, so a thin Adzuna market can be cross-checked against another source instead of broadened into noise.
* Semantic title matching with embeddings, to replace keyword relevance. That bias is the one I trust least.
* Persist the Store per user and remember more than currency: seniority defaults, preferred locations, and the last brief for a role, so a repeat request can be compared with the previous market.
* Streaming the brief section by section in the UI, and a human edit step before a CSM sends it.
