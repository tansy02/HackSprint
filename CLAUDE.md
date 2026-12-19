# CLAUDE.md: Parallel Fan-Out Debugging Agent

Hackathon project (Daytona, Qwen Cloud, Nosana). A failing pytest is reproduced in a sandbox → four agents, one category and
one LLM provider each, propose patches concurrently → each patch runs in its own Daytona sandbox → mandatory checks (original
tests, integrity, deterministic regression) → LLM edge cases rank the survivors → fix report → every sandbox deleted.
Wording: "best-ranked verified candidate", "passed all mandatory checks". Never "proven correct".

## Layout
- `providers.py`: `call_structured(name, prompt, schema, validate)` for qwen, nosana, anthropic, openai: JSON extraction, one
  corrective retry, 429 backoff, per-call records (`track_usage`). No endpoint, key or Qwen/Nosana model id in code.
- `orchestrator.py`: models, secret filter (`read_repo`), agent routing, `Sandbox`/`Backend` (`DaytonaBackend`, `LocalBackend`),
  `run_worker` (verification), `rank`, `run_pipeline`, CLI.
- `fix_report.py`: PR-style report (measured evidence + LLM prose), saved runs, `last_good_run` for replays.
- `preflight.py`: live checks per service, leak check. `DEMO.md`: the three-minute script.
- `app.py`: Streamlit UI. Runs `run_pipeline` in a thread, drains an event queue, re-renders
  placeholders every 0.2 s.
- `demo_repo/`: the buggy service (check-then-act race in `inventory/store.py`), 6 tests, 1 failing.
- `fixtures/canned/*.store.py`: 4 canned candidate patches. `fixtures/regression_demo.py`:
  3 deterministic, hand-written regression checks. Mandatory for demo_repo, never shown to an LLM.
- `create_snapshot.py`: pre-builds the Daytona snapshot (python 3.12 + pytest).
- `benchmarks/`: effectiveness benchmark. `bugs/<id>/` (repo, hidden, candidates), `suite.py` (loader),
  `strategies.py` (A-D, up to the locked choice), `judge.py` (hidden tests + metrics), `run.py`, `report.py`,
  `validate_bugs.py`. `pages/2_Benchmark.py` shows the results. `tests_meta/`: offline tests of all this.

## Commands
```bash
pip install -r requirements.txt
python orchestrator.py --local --canned          # offline end-to-end check (~12 s), expect winner 1, ranking [1]
streamlit run app.py                             # dashboard; presets depend on which keys are set
python benchmarks/validate_bugs.py               # every bug still discriminates right from wrong fixes
python -m benchmarks.run --mock-llm --backend local --runs 3 --yes && python -m benchmarks.report results/
python preflight.py                              # live services (needs keys); --leaks-only after every live run
python -m pytest tests_meta -q                   # offline, ~2 min
cd demo_repo && python -m pytest -q -p no:cacheprovider tests   # 5 pass, 1 fail (by design)
```

## Verified facts / gotchas (don't re-learn these the hard way)
- SDK is `daytona-sdk` 0.242 (`import daytona_sdk`). It warns it's deprecated in favour of `daytona<1`
  (same API); the code imports either. `daytona` **2.x** has a different, versioned API: unsupported.
- Used SDK calls (signatures checked by introspection + autospec mocks): `AsyncDaytona(DaytonaConfig(...))`,
  `client.create(CreateSandboxFromSnapshotParams(...), timeout=)`, `client.delete(sb, timeout=)`,
  `client.list(ListSandboxesQuery(labels=...))` (async iterator), `sb.get_work_dir()`,
  `sb.process.exec(cmd, cwd=, timeout=)` → `.exit_code`, `.result` (stdout only: we append `2>&1`),
  `sb.fs.upload_files([FileUpload(source=bytes, destination=abs_path)])`, `sb.fork(name=, timeout=)`.
- `AsyncDaytona` binds to the event loop it was created in → construct it inside the coroutine
  (the UI runs each pipeline in a fresh thread with `asyncio.run`).
- `fork()` copies the filesystem, not running processes.
- Live Daytona was exercised on 2026-12-19: create, upload, exec, 4 concurrent, delete all work. `fork()` is refused on the snapshot and the
  default image ("Forking is not supported for this sandbox"). The default image has no pytest.
- `client.delete()` can fail transiently: one sandbox survived a single delete call. Always go through `delete_sandboxes()`,
  which repeats until the label listing is empty.
- Nosana was exercised live on 2026-12-19 (Qwen2.5-Coder-7B-Instruct on vLLM, no API key, JSON mode accepted, about 10 min to load).
  This model often wraps file contents in Markdown fences inside the JSON: `unwrap_source()` undoes that.
- Qwen Cloud: the key lists models, but every call returned 403 "Access to model denied" (Model Studio not activated).
- Commands in sandboxes are wrapped `timeout -k 2 N sh -c '<cmd>' 2>&1`; local backend uses
  asyncio timeout + killpg instead (macOS has no coreutils `timeout`).
- Windows: the local backend runs commands through cmd.exe. Quote arguments with `box.quote()`, write files as
  bytes (no CRLF, or hashes differ), and kill the process tree with taskkill.
- Current Claude models (Sonnet 5.5, Opus 5.5) return 400 for forced `tool_choice`, and the `anthropic` 2.x SDK's
  API version rejects `temperature` at any value. We use structured outputs (`output_config.format`) and the
  API's fixed temperature of 1.0. Thinking tokens count towards `max_tokens`.
- Benchmark strategies use one provider (`llm_provider()`), not `AGENT_ROUTING`, and C skips the regression checks.
- Benchmark: only `judge.py` (once `Outcome.locked` is set) and `validate_bugs.py` may call `suite.load_hidden()`. Never put
  `bug.json` text in a prompt: it names the root cause.
- Benchmark sandboxes outlive the strategy's choice (judging needs them), so cleanup is in `run_once`'s `finally`.
- Protected paths (anti-cheat): `tests/**`, any `conftest.py`, root `pytest.ini`, `pyproject.toml`,
  `setup.cfg`, `tox.ini`. Checked statically before provisioning AND by sha256 inside the sandbox after pytest.
- Tests use `asyncio.run(...)`: no pytest-asyncio needed. Run pytest as `python -m pytest` from the
  repo root so the package imports.
- Streamlit: indented HTML passed to `st.markdown(unsafe_allow_html=True)` becomes a code block →
  always pass through `flat()`. Use `width="stretch"`, not `use_container_width`.
- Fallback (`local`) backend is NOT isolated. Only run it on repos in this project.

## Conventions
- Python 3.11+, type hints, `from __future__ import annotations`, async-first.
- Keep `run_pipeline(cfg, emit)` and the event dict shapes backward compatible: the UI depends on them.
- Never put hidden benchmark tests anywhere an LLM prompt, adversarial generator, or uploaded repo can see them.
- Credit an answer only to the provider that produced it. Label canned, fallback and replayed results everywhere.
- Live mode must not run repo code on the host. Sandboxes get no env vars.
- Always clean up sandboxes in `finally`, through `finish_even_if_cancelled`. Label every sandbox with the run id.
