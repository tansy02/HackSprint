# Task: build the effectiveness benchmark for the fan-out debugging agent

Paste into Claude Code from the project root:
`Read CLAUDE.md and PROMPT_benchmark.md, then execute PROMPT_benchmark.md.`

---

## Context
Read `CLAUDE.md` first, then `README.md` and `orchestrator.py`. Run
`python orchestrator.py --local --canned` and confirm `winner=1 ranking=[1, 3]` before changing anything.

We need evidence, not just a demo, for this claim: **category-diverse parallel hypotheses (plus an
adversarial gate) produce genuinely correct fixes more often than (A) a sequential retrying agent and
(B) plain best-of-N parallel sampling, at an acceptable cost.** Build a benchmark harness that measures it.
This is a hackathon with limited time: work in the priority order below, and keep the demo working at every step.

## What to build

### 1. Bug suite: `benchmarks/bugs/<bug_id>/`
Each bug folder contains:
- `repo/`: small realistic Python package + `tests/` (4–8 visible tests, at least one failing).
- `hidden/test_hidden.py`: **3–6 hidden tests**, the ground truth for "correct". Must pass on the true fix
  and fail on plausible-but-wrong fixes. Never read by any prompt, never uploaded before selection is final,
  and **different from** `fixtures/adversarial_builtin.py`.
- `bug.json`: `{id, title, description, test_cmd, true_category}`.
- `candidates/` (mock mode only): `correct.py`, 2–3 `wrong_*.py`, optionally `brittle.py` (passes visible
  tests, fails hidden), each with a `# category:` header line, plus a `candidates.json` mapping each
  candidate file to its target path.

Bugs:
1. `race_inventory`: copy of `demo_repo` (hidden suite: new concurrency + error-path cases, not the built-in adversarial file).
2. `easy_pagination`: one obvious cause (e.g. off-by-one on the last page). Every config should solve it; this is the control.
3. `misleading_cart`: the symptom points to the wrong category. Suggested: totals leak between carts because of a
   mutable default argument (`def __init__(self, items=[])`), with float-looking numbers that tempt a
   rounding/Decimal "fix". The rounding fix fails hidden tests; the true fix is a state fix.

Validate every bug with a script (`benchmarks/validate_bugs.py`): original fails visible; `correct` passes visible
and hidden; every `wrong_*` fails visible or hidden; `brittle` passes visible but fails hidden. CI-style exit code.

### 2. Strategies: `benchmarks/strategies.py`
All four get the **same budget: 4 candidate patches per bug**, the same LLM and the same sandbox backend.
- **A, sequential**: ONE sandbox. Up to 4 attempts; each attempt prompt includes the failure plus previous
  attempts' patch summaries and pytest tails. Reset the repo to pristine between attempts (restore originals,
  delete files the patch created, verify with a whole-repo hash). Stop at the first visible pass; that patch is chosen.
- **B, best-of-4**: 4 independent LLM calls at temperature 1.0 with a single-hypothesis "most likely root
  cause" prompt (no forced categories), executed in parallel, ranked with **the same ranker as C**
  (including adversarial). B vs C isolates the value of diversity.
- **C, full system**: existing `run_pipeline` behaviour.
- **D, no adversarial**: C with `adversarial=False` (ranked on pytest runtime → diff size).

Refactor `orchestrator.py` minimally so strategies reuse `run_worker`, the backends, anti-cheat and `rank`
(e.g. extract "execute these candidates" from `run_pipeline`). `run_pipeline`'s signature and event shapes must not change.

### 3. Judging: `benchmarks/judge.py`
After a strategy has **locked its choice**, upload `hidden/` into each sandbox that passed visible tests
(keep sandboxes alive until judging, then clean up) and run it with the same timeout. Record per candidate
`hidden_pass`, and for the run: `chosen_correct`, `false_accept`, `coverage`, `selection_correct`
(only defined when coverage), `time_to_correct_s` (from run start to when the first candidate that later
proves correct finished visible verification; for A, cumulative), `llm_input_tokens`, `llm_output_tokens`,
`sandbox_seconds` (sum of sandbox lifetimes), `est_cost_usd`.

Token tracking: record `usage` inside `_llm_structured` via a `contextvars` accumulator (Anthropic:
`msg.usage.input_tokens/output_tokens`; OpenAI: `resp.usage.prompt_tokens/completion_tokens`).
Prices come from env `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK`, `PRICE_SANDBOX_PER_HOUR` (default 0 → cost column shows tokens/seconds only).

### 4. Runner: `python -m benchmarks.run`
```
--configs A,B,C,D   --bugs all|race_inventory,...   --runs 10
--backend daytona|local   --max-sandboxes 8   --parallel-runs 2
--mock-llm          # offline: candidates sampled from candidates/, labelled MOCK
--out results/      --resume   --yes
```
- Global semaphore caps live sandboxes across concurrent runs (respect the Daytona tier limit).
- Append one JSON line per run to `results/raw.jsonl` (config, bug, run index, seed, model, all metrics,
  candidate table, errors). `--resume` skips (config, bug, run) triples already present.
- Before starting, print an estimate (runs, LLM calls, sandbox-minutes, est. cost) and require `--yes` if
  estimated cost > $5 or runs > 50.
- Mock LLM: C = one candidate per category from the pool; B = 4 draws with replacement weighted toward the
  most "obvious" candidate (weights in `candidates.json`); A = weighted draws without replacement. Every mock
  result row and every report generated from mock rows carries a visible `MOCK — not evidence` label.
- One failing run must never abort the batch; record the error and continue.

### 5. Report: `python -m benchmarks.report results/`
- `summary.csv` and `summary.md`: per config × bug: n, correct-fix rate with 95% **Wilson** interval,
  false-accept rate, coverage, selection accuracy, median time-to-correct, mean tokens, mean sandbox-seconds,
  cost per correct fix. Plus an "all bugs" row per config.
- Significance: Fisher's exact test (two-sided) C vs A and C vs B on correct-fix counts, per bug and pooled
  (`scipy.stats.fisher_exact`; add scipy + matplotlib to requirements).
- `correct_fix_rate.png`: grouped bars (bug on x, config as series) with Wilson error bars; and
  `false_accept_rate.png`. Dark-friendly, labelled axes, slide-ready at 1600×900.
- A 3-sentence plain-English headline at the top of `summary.md` that states the result honestly
  (including ties on the easy bug and wide intervals at n=10).

### 6. UI (stretch): `pages/2_Benchmark.py`
Streamlit page that loads `results/summary.csv`, shows the two charts and the table, and shows the MOCK
banner when applicable. Don't touch the main demo flow in `app.py`.

### 7. Tests: `tests_meta/`
Unit tests (pytest) for: Wilson interval, Fisher wrapper, `rank`, `check_patch_paths`, `parse_pytest`,
repo reset in strategy A, hidden-suite isolation (assert no prompt string contains any hidden test source),
and resume logic. Keep them fast and offline.

## Priority order (stop after any tier if time runs out; each tier must leave everything runnable)
- **P0 (~60 min):** strategies A–D on `race_inventory` + judging + runner with `--mock-llm --backend local`,
  `raw.jsonl`, minimal `summary.md`. Then one real smoke run: `--configs C --runs 1 --backend daytona`.
- **P1 (~45 min):** `easy_pagination` and `misleading_cart` + `validate_bugs.py`; Wilson/Fisher; charts.
- **P2 (~30 min):** tests_meta, Benchmark page, cost estimate gate polish.

## Constraints
- Don't break `streamlit run app.py` or `python orchestrator.py --local --canned` (re-run both after each tier).
- No hidden-test leakage: hidden files live outside `repo/`, are excluded from `read_repo`, and are uploaded only at judging.
- Every sandbox cleaned up in `finally`; after a Daytona run, list sandboxes by label and assert zero remain.
- Per-command timeout 30 s; one runaway candidate must not stall the batch.
- Fallback/local backend is not isolated: only run it on bugs in this repo.
- Prefer small, reviewable commits (if git is initialised) with clear messages.

## Definition of done
1. `python benchmarks/validate_bugs.py` passes for all bugs.
2. `python -m benchmarks.run --mock-llm --backend local --runs 3 --yes` completes and
   `python -m benchmarks.report results/` produces csv, md and both PNGs, all labelled MOCK.
3. `pytest tests_meta -q` passes.
4. A real Daytona smoke run (`--configs C --runs 1`) completes with zero leaked sandboxes, or you
   report exactly what blocked it.
5. Finish with a short report to us: what was built, files changed, how to run the full benchmark
   (exact command + estimated time/cost for 10 runs × 4 configs × 3 bugs), anything unverified, and known risks.
