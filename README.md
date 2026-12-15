# llm-job-fit-agent

A small tool-using LLM agent that answers two questions about a job posting, and a proper evaluation of how often it gets them right.

1. **Is the posting still open?** (open / closed / unclear)
2. **How well does a given CV fit it today?** (Strong / Good / Partial / Stretch)
3. **Is it worth applying to?** (yes / no, with the must-haves counted and the blocking gaps named)

The agent is the easy part. The point of the project is the evaluation: a labelled test set, scores with error bars, closed-job error types, run-to-run consistency, and paired comparisons between prompt versions and models, so that "prompt B is better" is a measured statement and not an impression.

> Status (15 Dec 2026): first real results on 36 Swiss job postings, five prompt versions, two models. Self-study project. See [Results](#results).

## How the agent works

`src/jobfit/agent.py` is a hand-written tool-use loop on the Claude Messages API (Anthropic Python SDK), default model `claude-opus-5-5` with adaptive thinking.

```
user: "Job posting link: <url>  Today's date: <date>"
  └─ Claude calls fetch_page(url)            -> page text, final URL, redirect flag, HTTP status
  └─ Claude calls read_candidate_profile()   -> CV text
  └─ (optional) fetch_page(employer careers page) when the link is a job-board copy
  └─ Claude calls submit_verdict({...})      -> strict JSON schema, ends the run
```

Design choices:

- **The verdict is a tool call with `strict: true`**, so the API guarantees it matches the schema (`src/jobfit/schema.py`). An out-of-range value is sent back as a tool error and the model retries.
- **Every run is logged**: tool calls, turns, tokens, latency. The evaluation uses this to report cost next to accuracy.
- **Guard rails**: a cap on turns and on page fetches, one nudge if the model stops without a verdict, and explicit handling of refusals, `max_tokens`, and API errors (each counted as a failed run, never silently dropped).
- **Prompt versions are plain files** in `src/jobfit/prompts/`: `v1_minimal` (task only) and `v2_rubric` (explicit closed-job signals and a written rubric for each fit level). Adding a version is adding a file.

## How the evaluation works

`src/jobfit/eval/` runs the agent over a test set and writes a markdown report.

**Frozen inputs.** Job pages change and vanish, so evaluating against the live web is not reproducible. Each test case carries saved snapshots of its pages (including the final URL after redirects and the HTTP status), and `SnapshotFetcher` replays them. Only the model varies between runs.

**What is reported** (see `metrics.py`):

| Metric | Why |
|---|---|
| Open/closed accuracy | Headline for question 1 |
| Recall and precision on *closed*, with the two error counts | The errors cost different things: a missed closed job wastes time, a false "closed" throws away a real opening |
| Fit exact accuracy and within-one-level accuracy | The fit scale is ordinal; Good vs Strong is a smaller miss than Stretch vs Strong |
| Quadratic-weighted Cohen's kappa | Agreement on an ordinal scale, corrected for chance |
| 95% bootstrap intervals on every score | With ~50 cases, an accuracy carries roughly ±10 to 15 points of statistical error |
| Paired bootstrap of the difference between two configurations | The right test for "is B better than A" on the same cases |
| Run-to-run consistency over repeats | Separates model randomness from test-set noise |
| No-verdict rate, turns, tokens, seconds | Reliability and cost |

Failed runs count as wrong answers in accuracy, so a configuration cannot look better by failing on hard cases.

## Quick start

```bash
pip install -e '.[dev]'
pytest                       # offline: uses a fake client, no API calls

ant auth login               # or: export ANTHROPIC_API_KEY=...

# check one live job link against your CV (plain-text file)
jobfit https://example.com/jobs/123 --profile my_cv.txt

# run the evaluation (demo set shown) and write the report
jobfit-eval run --data data/demo --out results/demo.jsonl \
    --prompts v1_minimal v2_rubric --models claude-opus-5-5 claude-haiku-5-5 --repeats 3
jobfit-eval report results/demo.jsonl --data data/demo > results/demo_report.md
```

Use `--limit 2` for a cheap smoke test before a full run. The run step is resumable.

## Test set format

A test set is a folder with `cases.jsonl`, `profiles/` and `snapshots/`. One line per case:

```json
{"id": "demo-05-board-copy-employer-closed",
 "url": "https://swissjobsboard.example/ad/77812",
 "as_of": "2026-12-15",
 "profile": "profiles/sample_physicist.txt",
 "snapshots": {
   "https://swissjobsboard.example/ad/77812": {"file": "snapshots/board_copy.txt", "http_status": 200},
   "https://jobs.lucernemedtech.example/positions/qda-2026": {"file": "snapshots/board_employer_closed.txt"}
 },
 "label_status": "closed",
 "label_fit": "Strong",
 "notes": "Job board copy still up; employer page says filled."}
```

`label_fit` may be `null` when the page left no evidence to judge fit (for example a redirect); such cases count only for the open/closed score.

`data/demo/` is a six-case **synthetic** set (fictional companies) that exercises each failure mode once. It is for testing the pipeline, not for drawing conclusions.

## Results

All runs used frozen page snapshots taken on 15 Dec 2026, so every configuration saw the same pages. Intervals are 95% bootstrap intervals over jobs. Total API spend for everything below was roughly $20-25.

### 1. Is the posting still open? (36 jobs: 28 open, 8 closed)

| Model | Prompt | Accuracy | Missed closed | False closed |
|---|---|---|---|---|
| Haiku 5.5 | v1 minimal | 94% | 2 of 8 | 0 |
| Haiku 5.5 | v2 rubric | 100% | 0 | 0 |
| Opus 5.5 | v1 minimal | 100% | 0 | 0 |
| Opus 5.5 | v2 rubric, v3, v4, v5 | 100% | 0 | 0 |

The rubric's concrete closed signals (redirect to a search page, "no longer accepting", 404) fix the cheaper model's two misses. This part of the task is solved for this set.

### 2. Fit today, against the tracker's earlier ratings (28 open jobs)

Exact agreement 39-46%, within one level 86-93%, quadratic kappa 0.23-0.37 for every configuration. Run-to-run consistency (same rating on all repeats): Opus with the rubric 93%, Haiku with the rubric 61%. The agent rated more generously than the tracker. These labels were quick guesses made while searching, so this number mostly measures label noise.

### 3. Worth applying, against the truth (27 jobs)

The truth here is a yes/no "worth applying" label per job. 13 jobs were labelled first, and prompts v3-v5 were written while looking at those. 14 more jobs were then labelled that no prompt was tuned on: that is the honest test.

![Accuracy vs truth per prompt version, and ROC of v5's must-have coverage](docs/eval_plots.png)

Left: accuracy against the truth for each prompt version, on the 13 tuned-on jobs and the 14 held-out jobs, with 95% bootstrap intervals. v4 rises on the tuned-on jobs and drops on the held-out ones (over-fitting); v5 holds. Right: v5's must-have coverage used as a score; AUC 0.79 means a random truth-yes job scores above a random truth-no job 79% of the time. The plots are made by `python scripts/make_plots.py` from [`docs/worth_applying_scores.csv`](docs/worth_applying_scores.csv), which holds one anonymised row per job (split, truth, each version's answer, v5 coverage) and no job names.

| Prompt (Opus 5.5) | First 13 (tuned on) | 14 held out | All 27 |
|---|---|---|---|
| v2 rubric (fit Strong/Good = yes) | 38% | 57% [29, 79] | 48% [30, 67] |
| v3: separate "worth applying", learnable vs blocking gaps | 54% | 57% [29, 86] | 56% [37, 74] |
| v4: required industry experience is blocking | 69% | 50% [21, 71] | 59% [41, 78] |
| **v5: apply if >= 80% of must-haves met and a core strength** | 77% | **79% [57, 100]** | **78% [63, 93]** |
| Always yes | 46% | 50% | 48% |
| Always no | 54% | 50% | 52% |

What this shows:

- **A rule stated by the user beats rules inferred from their labels.** v4 was fitted to the first 13 answers and fell to 50% on new jobs (over-fitting). v5 encodes the labeller's own stated rule and held its score on unseen jobs.
- **Two questions, not one.** "Do I meet the list today?" and "should I apply?" have different answers. A single fit label mixed them, which is why v2 scored at chance.
- **v5 is the only version whose interval over all 27 jobs lies fully above both baselines.** With 27 jobs the intervals are still wide.

Remaining misses (v5, held out): two jobs the agent rejected where the truth is yes (an ML-research engineering role and an applied-AI role), and one it accepted where the truth is no (an LLM-training role). On the last one the agent's own requirement list does not add up to its total: it counted two "partly met" items as met and padded the list with soft traits that are not must-haves.

## Next steps

- Compute the must-have percentage in code from a per-requirement list (met / partly / missing) instead of trusting the model's arithmetic; use only the posting's must-haves; count "expert in X" or "has trained Y" as met only with concrete evidence.
- Grow the labelled set (about 90 jobs for +-10 points) and add employer outcomes (interview / rejected) as a second label.
- A second labelling pass a few weeks later, to measure how consistent the labels themselves are.

## Plan

- [x] Agent loop, tools, strict verdict schema
- [x] Metrics with bootstrap intervals, paired comparison, report
- [x] Offline tests with a fake client
- [x] Real labelled test set (36 Swiss job postings, truth labels from real apply or skip decisions, page snapshots saved at labelling time)
- [x] Runs: prompts v1-v5, Opus vs Haiku, 1-3 repeats (about 610 runs)
- [x] Error analysis and held-out check
- [x] Write-up of results and limits
- [ ] Coverage computed in code; larger test set; employer outcomes

## Known limits

- **Label quality.** Fit is a judgment call. The labels are one person's calls, so the score measures agreement with that person, not "truth". Where possible a second labelling pass will measure label noise, which sets the ceiling the agent can reach.
- **Small sample.** Tens of cases, so only large differences are detectable. The report says so with its intervals.
- **Labels changed after seeing outputs.** Two labels were corrected after the agent's answer was visible (one because the candidate's first answer was meant for a different job, one changed from no to yes). Both corrections are recorded in the local labels.
- **Snapshot drift.** A snapshot freezes the page as seen on one day; it cannot capture the page's later life.
