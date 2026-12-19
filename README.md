# Parallel Fan-Out Debugging Agent

Given a bug report and a repository, four AI agents independently propose category-specific root-cause
hypotheses and patches. Each patch is tested in its own isolated Daytona sandbox against the original
tests, deterministic regression checks and LLM-generated adversarial tests, then ranked. The output is
the **best-ranked verified candidate**, with its model provider, sandbox and evidence.

```
 bug ─► reproduce in    ┬─► agent 1 boundary   (Nosana) ─► sandbox ─► tests ─► integrity ─► regression ─┐
        a sandbox       ├─► agent 2 race       (Nosana) ─► sandbox ─► …                                  ├─► rank ─► report
                        ├─► agent 3 type/null  (Nosana) ─► sandbox ─► …                                  │   + delete all
                        └─► agent 4 logic      (Nosana) ─► sandbox ─► …                                  ┘     sandboxes
```

| Service | What it does here |
|---|---|
| **Daytona** | Runs all repository and model-written code: baseline reproduction, patches, tests |
| **Nosana** | GPU-hosted inference for all four agents, the LLM edge cases and the fix report: an open-weight Qwen coder model served with vLLM |
| **Qwen Cloud** | Supported and set up in the code, **not used at the moment** (see below) |

## Current status (2026-12-19)

- **Daytona and Nosana work live.** The bug is reproduced, patches are written by the model on Nosana and tested in network-blocked
  Daytona sandboxes, and every sandbox is deleted afterwards.
- **Finding a fix is not guaranteed.** With the small `Qwen2.5-Coder-7B-Instruct`, one of three full live runs ended with a verified
  patch. In the other two the app correctly reported that no patch passed. A larger model is being set up and has not been measured yet.
- **Qwen Cloud has not produced a patch yet.** Our key lists the models, but requests return "Access to model denied" until Model
  Studio is activated for the account. The code's default routing gives agents 2 and 4 to Qwen Cloud once it is available.
- **The canned preset is repeatable:** prepared patches, real Daytona sandboxes, and labels that say so on every card.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env              # then fill in DAYTONA_API_KEY and the NOSANA_* and/or QWEN_* values
python create_snapshot.py         # once: builds the sandbox image; then set DAYTONA_SNAPSHOT in .env
python preflight.py               # checks every service with the code the agents use
streamlit run app.py
```

To run everything on Nosana, as we do now, set `AGENT_ROUTING=nosana,nosana,nosana,nosana`, `ADVERSARIAL_PROVIDER=nosana` and
`REPORT_PROVIDER=nosana` in `.env`. On Windows, `start_demo.bat` installs the packages if needed and starts the app.

| Preset in the app | Patches | Sandboxes | Command-line equivalent |
|---|---|---|---|
| Live: agents + Daytona | LLM agents | Daytona | `python orchestrator.py` |
| Canned patches + Daytona | prepared | Daytona | `python orchestrator.py --canned` |
| Offline fallback | prepared | **local, NOT isolated, simulated timing** | `python orchestrator.py --local --canned` |

Canned patches and fallback mode are labelled on every card. See [DEMO.md](DEMO.md) for the three-minute script.

## Checking each service

```bash
python preflight.py --only daytona    # create, run, 4 at once, fork, delete, confirm gone
python preflight.py --only qwen       # models, one small structured request, JSON mode, latency
python preflight.py --only nosana
python preflight.py --leaks-only      # zero sandboxes left behind? (--delete-leaks removes strays)
```

## What "verified" means

A candidate is verified only if it passes every **mandatory check**: all original tests, patch integrity, the
deterministic regression checks (for repos that have them; `demo_repo` uses `fixtures/regression_demo.py`), and no timeout
or error. LLM-generated edge cases are **not** a gate, because generated tests can be wrong: they rank verified candidates
and raise warnings. Order: edge-case pass rate, then pytest runtime, then smallest diff.

Verified means "passed all mandatory checks". It does not mean the patch is correct in every case: review it before merging.
If nothing passes, the app says "No fully verified candidate" and shows the best partial one with the checks it failed.

## The demo bug (`demo_repo/`)

`reserve()` checks stock, then `await`s the persistence backend, then increments `reserved`. In a flash sale all 50
coroutines pass the check before anyone increments, so 50 widgets sell from a stock of 10. With the canned patches:

| Agent | Patch | Original tests | Regression | Result |
|---|---|---|---|---|
| 1 Boundary | `<` → `<=` | 3/6 | – | FAIL |
| **2 Race** | per-SKU `asyncio.Lock` around check, persist and increment | 6/6 | **3/3** | **verified** |
| 3 Type/null | clamp at zero | 5/6 | – | FAIL |
| 4 Logic | global mutex, manual acquire/release | 6/6 | 2/3: an unknown SKU leaks the lock and deadlocks | FAIL |

Agent 4 is the point of the demo: *it passes your test suite, and it's still wrong.*

## Routing and provider failures

`AGENT_ROUTING` sets the provider for boundary, race, type/null and logic, in that order. The default is
`nosana,qwen,nosana,qwen`; we currently run all four on Nosana. If a provider fails, its
card says "provider failed: …" and the other agents carry on. With `FALLBACK_PROVIDER=qwen` that agent re-runs on Qwen,
labelled as a fallback; an answer is never credited to the provider that failed. `QWEN_EXTRA_BODY` and `NOSANA_EXTRA_BODY`
take JSON for server-specific switches. Anthropic and OpenAI also work (`LLM_PROVIDER`).

## Security

- **Live mode runs no repository code on this machine.** The baseline is reproduced in a sandbox too. You can also paste
  existing pytest output, and then nothing is executed to reproduce it.
- **Secrets stay here.** `.env*`, key files, `credentials*`, `.aws/`, `.ssh/`, `.git/` and similar, ignored files, and any file
  containing a token-like string are left out of uploads and prompts. Sandboxes get no environment variables.
- **No network with a snapshot.** Without one, sandboxes need the network to install pytest, and the app warns about it.
- **Patches cannot touch the tests.** Protected paths are checked before a sandbox is created, and hashed again after the run.
- **Cleanup** runs even on errors and cancellation, and repeats until Daytona lists nothing for the run.
- **Limits.** Sandboxing reduces risk but does not remove it. Secret detection works by pattern and can miss a secret. Your source
  code is sent to the LLM providers you configure. Fallback mode has no isolation, so it only accepts repos inside this project.

## Benchmark: does it really find more correct fixes?

Four strategies get the same LLM, the same sandboxes and the same budget of 4 candidate patches:
**A** sequential retry with feedback, **B** best-of-4 independent samples (same ranker as C), **C** the full
system (without the demo repo's hand-written regression checks), **D** C without LLM edge cases. A fix counts as correct only if it passes hidden tests that are
uploaded after the strategy has locked its choice.

```bash
python benchmarks/validate_bugs.py                                          # is the bug suite fair?
python -m benchmarks.run --mock-llm --backend local --runs 3 --yes          # offline check, labelled MOCK
python -m benchmarks.run --configs C --runs 1 --backend daytona --out results/smoke     # real smoke run
python -m benchmarks.run --runs 10 --backend daytona --out results/full --yes           # the real thing
python -m benchmarks.report results/full                                    # summary.csv, summary.md, 2 charts
```

Set the `PRICE_*` variables in `.env` to get dollar estimates. If a batch is interrupted, repeat the command with
`--resume` (add `--retry-errors` to redo failed runs). Results also appear on the app's **Benchmark** page.

## Notes

- `daytona-sdk` is pinned to 0.242. `daytona` 2.x has a different API; don't upgrade to it here.
- `DAYTONA_USE_FORK=1` uploads the repo once and forks it per agent, where the account supports `fork()`.
- **Repository** (under Advanced) accepts any Python repo in live mode. Canned patches only exist for `demo_repo`.
- Every run started from the app or the command line saves `reports/<run id>.md` and `.json`. These files are not committed.
