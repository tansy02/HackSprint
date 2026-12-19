"""Benchmark runner.

    python -m benchmarks.run --mock-llm --backend local --runs 3 --yes     # offline plumbing check
    python -m benchmarks.run --configs A,B,C,D --runs 10 --backend daytona --yes
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import sys
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

warnings.filterwarnings("ignore", message="Unable to find acceptable character detection")

import orchestrator as orch  # noqa: E402
from benchmarks import suite  # noqa: E402
from benchmarks.judge import cost_usd, judge, metrics, price  # noqa: E402
from benchmarks.strategies import (BUDGET, CONFIGS, LLMSource, MeteredBackend, MockSource, run_strategy,  # noqa: E402
                                   single_prompt, slots_needed)

MOCK_LABEL = "MOCK — not evidence"
COST_GATE_USD = 5.0
RUNS_GATE = 50
RUN_TIMEOUT_S = 900  # watchdog: one stuck run must never stall the batch

# Rough planning assumptions, used only for the pre-run estimate
CHARS_PER_TOKEN = 3.5
THINKING_TOKENS_PER_PATCH = 2000
SANDBOX_S = {"A": 120.0, "B": 60.0, "C": 60.0, "D": 50.0}  # lifetime of one sandbox


class SandboxSlots:
    """Global cap on live sandboxes. A run takes all its slots before its clock starts, so queueing
    never shows up in timings, and the FIFO gate means a 4-slot run cannot be starved by 1-slot runs."""

    def __init__(self, total: int) -> None:
        self.total = self.free = total
        self._gate = asyncio.Lock()
        self._changed = asyncio.Condition()

    @contextlib.asynccontextmanager
    async def take(self, n: int) -> AsyncIterator[None]:
        if n > self.total:
            raise ValueError(f"run needs {n} sandboxes but the cap is {self.total}")
        async with self._gate, self._changed:
            await self._changed.wait_for(lambda: self.free >= n)
            self.free -= n
        try:
            yield
        finally:
            async with self._changed:
                self.free += n
                self._changed.notify_all()


@dataclass
class Settings:
    backend: str
    mock: bool
    out: Path
    provider: str | None = None
    model: str | None = None
    run_ids: list[str] = field(default_factory=list)


def run_seed(bug_id: str, run: int) -> int:
    """Same seed for every config, so C and D face the same mock candidates."""
    return int(hashlib.sha256(f"{bug_id}:{run}".encode()).hexdigest()[:8], 16)


def make_backend(cfg: orch.Config, run_id: str) -> orch.Backend:
    return orch.DaytonaBackend(cfg, run_id) if cfg.backend == "daytona" else orch.LocalBackend(cfg, run_id)


async def run_once(config: str, bug: suite.Bug, run: int, failure: str, settings: Settings) -> dict[str, Any]:
    """One (config, bug, run). Never raises: errors end up in the returned row."""
    run_id = uuid.uuid4().hex[:8]
    settings.run_ids.append(run_id)
    seed = run_seed(bug.id, run)
    row: dict[str, Any] = {
        "label": MOCK_LABEL if settings.mock else "real", "mock": settings.mock,
        "config": config, "bug": bug.id, "run": run, "seed": seed if settings.mock else None, "run_id": run_id,
        "provider": settings.provider, "model": settings.model, "backend": settings.backend,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": None, "strategy_error": None,
    }
    backend: MeteredBackend | None = None
    with orch.track_usage() as usage:
        try:
            cfg = orch.Config(repo_dir=bug.repo, failure_output=failure, test_cmd=bug.test_cmd, backend=settings.backend,
                              adversarial=config in ("B", "C"))
            files = orch.read_repo(bug.repo)
            source = MockSource(bug, seed) if settings.mock else LLMSource(files, failure)
            backend = MeteredBackend(make_backend(cfg, run_id), cfg)

            async def work() -> None:
                assert backend is not None
                outcome = await run_strategy(config, bug, cfg, source, backend)
                # what the strategy itself needed; judging time is benchmark overhead, not strategy cost
                sandbox_s = backend.sandbox_seconds(outcome.locked_at)
                verdicts = await judge(outcome, bug, cfg)
                row.update(metrics(outcome, verdicts, usage, sandbox_s))
                row.update(
                    strategy_error=outcome.strategy_error, decision_time_s=outcome.decision_time_s,
                    sandbox_seconds_with_judging=backend.sandbox_seconds(time.perf_counter()),
                    adversarial_source=outcome.adversarial_source, ranking=outcome.ranking,
                    candidates=[{
                        "index": s.index, "category": s.hypothesis.get("category"), "title": s.hypothesis.get("title"),
                        "status": s.status, "reason": s.reason, "adv_passed": s.adv_passed, "adv_total": s.adv_total,
                        "pytest_runtime_s": s.pytest_runtime_s, "diff_size": s.diff_size, "diff": s.diff[:6000],
                        "chosen": s.index == outcome.chosen, "verified_at_s": outcome.verified_at.get(s.index),
                        "hidden_pass": None, **verdicts.get(s.index, {}),
                    } for s in outcome.states],
                )

            await asyncio.wait_for(work(), RUN_TIMEOUT_S)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            row.update(llm_input_tokens=usage.input_tokens, llm_output_tokens=usage.output_tokens, llm_calls=usage.calls)
        finally:
            if backend is not None:
                try:
                    cleanup = await backend.cleanup()
                    row["cleanup_errors"] = cleanup.get("errors", [])
                except Exception as exc:
                    row["cleanup_errors"] = [f"{type(exc).__name__}: {exc}"]
    return row


async def baselines(bugs: list[str], backend_name: str) -> dict[str, str]:
    """Each bug's failing pytest output, reproduced where the candidates will run (never on this machine in Daytona mode)."""
    async def one(bug: suite.Bug) -> str:
        cfg = orch.Config(repo_dir=bug.repo, test_cmd=bug.test_cmd, backend=backend_name)
        backend = make_backend(cfg, uuid.uuid4().hex[:8])
        try:
            return (await orch.reproduce_failure(cfg, backend, bug.repo, orch.read_repo(bug.repo)))[0]
        finally:
            await orch.finish_even_if_cancelled(backend.cleanup())

    return dict(zip(bugs, await asyncio.gather(*(one(suite.load_bug(b)) for b in bugs))))


# ======================================================================================
# Daytona leak check
# ======================================================================================
async def leaked_sandboxes(run_ids: list[str], wait_s: float = 60) -> list[str]:
    """Ids of sandboxes labelled with one of our run ids that still exist. Deletion is asynchronous, so poll."""
    ours = set(run_ids)
    client = orch.AsyncDaytona(orch.DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"],
                                                  api_url=os.getenv("DAYTONA_API_URL") or None))
    try:
        deadline = time.monotonic() + wait_s
        while True:
            left = [sb.id async for sb in client.list(orch.ListSandboxesQuery(labels={"app": "fanout-debugger"}))
                    if (getattr(sb, "labels", None) or {}).get("fanout_run") in ours]
            if not left or time.monotonic() >= deadline:
                return left
            await asyncio.sleep(3)
    finally:
        await client.close()


# ======================================================================================
# Estimate and results file
# ======================================================================================
def estimate(jobs: list[tuple[str, str, int]], failures: dict[str, str], mock: bool, parallel_runs: int) -> dict[str, float]:
    """Upper-bound estimate (strategy A is assumed to use all its attempts)."""
    calls = tokens_in = tokens_out = sandbox_s = wall_s = 0.0
    for config, bug_id, _ in jobs:
        files = orch.read_repo(suite.load_bug(bug_id).repo)
        prompt = len(single_prompt(files, failures[bug_id])) / CHARS_PER_TOKEN
        patch = max(len(t) for p, t in files.items() if p.endswith(".py")) / CHARS_PER_TOKEN + 300 + THINKING_TOKENS_PER_PATCH
        n_calls = {"A": BUDGET, "B": BUDGET + 1, "C": 2, "D": 1}[config]
        n_outputs = BUDGET + (1 if config in ("B", "C") else 0)
        calls += n_calls
        tokens_in += prompt * n_calls * (1.5 if config == "A" else 1)  # A also resends its history
        tokens_out += patch * n_outputs
        sandbox_s += SANDBOX_S[config] * (1 if config == "A" else BUDGET)
        wall_s += SANDBOX_S[config] + (0 if mock else 45)
    if mock:
        calls = tokens_in = tokens_out = 0
    return {"runs": len(jobs), "llm_calls": calls, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "sandbox_min": sandbox_s / 60, "wall_min": wall_s / 60 / parallel_runs,
            "cost_usd": cost_usd(tokens_in, tokens_out, sandbox_s)}


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of raw.jsonl. A half-written last line (killed batch) is ignored."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return rows


def pending(jobs: list[tuple[str, str, int]], rows: list[dict[str, Any]], retry_errors: bool = False) -> list[tuple[str, str, int]]:
    done = {(r["config"], r["bug"], r["run"]) for r in rows if not (retry_errors and r.get("error"))}
    return [j for j in jobs if j not in done]


def append_row(path: Path, row: dict[str, Any]) -> None:
    needs_newline = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(("\n" if needs_newline else "") + json.dumps(row, ensure_ascii=False) + "\n")


# ======================================================================================
# Batch
# ======================================================================================
async def run_batch(jobs: list[tuple[str, str, int]], failures: dict[str, str], settings: Settings,
                    max_sandboxes: int, parallel_runs: int) -> int:
    """Run all jobs and append one row each. Returns the number of rows with an error."""
    raw = settings.out / "raw.jsonl"
    slots, gate = SandboxSlots(max_sandboxes), asyncio.Semaphore(parallel_runs)
    finished = errors = 0

    async def job(config: str, bug_id: str, run: int) -> None:
        nonlocal finished, errors
        async with gate, slots.take(slots_needed(config, orch.Config(backend=settings.backend))):
            row = await run_once(config, suite.load_bug(bug_id), run, failures[bug_id], settings)
        append_row(raw, row)
        finished += 1
        errors += bool(row["error"])
        verdict = (f"ERROR {row['error'][:150]}" if row["error"] else "correct" if row["chosen_correct"]
                   else "FALSE ACCEPT" if row["false_accept"] else "no fix found")
        print(f"[{finished}/{len(jobs)}] {config} {bug_id} run {run}: {verdict}" + (f"  [{MOCK_LABEL}]" if settings.mock else ""),
              flush=True)

    await asyncio.gather(*(job(*j) for j in jobs))
    return errors


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="A,B,C,D")
    ap.add_argument("--bugs", default="all")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--backend", choices=["daytona", "local"], default="daytona")
    ap.add_argument("--max-sandboxes", type=int, default=8)
    ap.add_argument("--parallel-runs", type=int, default=2)
    ap.add_argument("--mock-llm", action="store_true", help=f"offline candidates; every result is labelled '{MOCK_LABEL}'")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--resume", action="store_true", help="skip (config, bug, run) triples already in raw.jsonl")
    ap.add_argument("--retry-errors", action="store_true", help="with --resume: run triples that ended in an error again")
    ap.add_argument("--yes", action="store_true", help=f"confirm batches over ${COST_GATE_USD:.0f} or {RUNS_GATE} runs")
    args = ap.parse_args(argv)
    args.configs = list(dict.fromkeys(c.strip().upper() for c in args.configs.split(",") if c.strip()))
    args.bugs = suite.all_bug_ids() if args.bugs == "all" else [b.strip() for b in args.bugs.split(",") if b.strip()]
    if unknown := [c for c in args.configs if c not in CONFIGS]:
        ap.error(f"unknown configs: {unknown}")
    if unknown := [b for b in args.bugs if b not in suite.all_bug_ids()]:
        ap.error(f"unknown bugs: {unknown} (available: {suite.all_bug_ids()})")
    if args.runs < 1 or args.parallel_runs < 1:
        ap.error("--runs and --parallel-runs must be at least 1")
    need = max(slots_needed(c, orch.Config(backend=args.backend)) for c in args.configs)
    if args.max_sandboxes < need:
        ap.error(f"--max-sandboxes must be at least {need} for these configs")
    if args.retry_errors and not args.resume:
        ap.error("--retry-errors only makes sense with --resume")
    return args


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # an odd character must not kill a batch
    args = parse_args(argv)
    if args.backend == "daytona" and not os.getenv("DAYTONA_API_KEY"):
        print("DAYTONA_API_KEY is not set (put it in .env), or use --backend local.", file=sys.stderr)
        return 2
    if not args.mock_llm and not orch.llm_model():
        print("No LLM is configured (see .env.example), or use --mock-llm.", file=sys.stderr)
        return 2
    settings = Settings(backend=args.backend, mock=args.mock_llm, out=args.out,
                        provider=None if args.mock_llm else orch.llm_provider(),
                        model="mock" if args.mock_llm else orch.llm_model())
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw.jsonl"
    jobs = [(c, b, r) for r in range(args.runs) for b in args.bugs for c in args.configs]
    rows = read_rows(raw)
    if rows and args.resume:
        if mixed := {(r["mock"], r["model"], r["backend"]) for r in rows} - {(settings.mock, settings.model, settings.backend)}:
            print(f"{raw} holds results from a different setup {sorted(map(str, mixed))}; use another --out.", file=sys.stderr)
            return 2
        jobs = pending(jobs, rows, args.retry_errors)
        print(f"Resuming: {len(jobs)} runs left.")

    failures = asyncio.run(baselines(args.bugs, args.backend))
    est = estimate(jobs, failures, args.mock_llm, args.parallel_runs)
    priced = args.mock_llm or price("PRICE_INPUT_PER_MTOK") or price("PRICE_OUTPUT_PER_MTOK")
    print(f"Estimate (upper bound): {est['runs']:.0f} runs, {est['llm_calls']:.0f} LLM calls "
          f"(~{est['input_tokens'] / 1e3:.0f}k in / {est['output_tokens'] / 1e3:.0f}k out tokens), "
          f"~{est['sandbox_min']:.0f} sandbox-minutes, ~{est['wall_min']:.0f} min wall-clock, "
          + (f"~${est['cost_usd']:.2f}" if priced else "cost UNKNOWN: set PRICE_INPUT_PER_MTOK / PRICE_OUTPUT_PER_MTOK"))
    if (est["cost_usd"] > COST_GATE_USD or est["runs"] > RUNS_GATE) and not args.yes:
        print(f"Over ${COST_GATE_USD:.0f} or {RUNS_GATE} runs: re-run with --yes to confirm.", file=sys.stderr)
        return 3

    if rows and not args.resume:
        backup = raw.with_name(f"raw.{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        raw.rename(backup)
        print(f"Existing results moved to {backup.name} (use --resume to continue them instead).")

    t0 = time.perf_counter()
    leaks: list[str] = []

    async def batch() -> int:
        try:
            return await run_batch(jobs, failures, settings, args.max_sandboxes, args.parallel_runs)
        finally:
            if args.backend == "daytona" and settings.run_ids:
                leaks.extend(await leaked_sandboxes(settings.run_ids))

    errors = asyncio.run(batch())
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min: {len(jobs)} runs, {errors} errors -> {raw}")
    if args.backend == "daytona":
        print(f"LEAKED SANDBOXES: {leaks}" if leaks else "Leak check: 0 sandboxes left.")
    return 1 if errors or leaks else 0


if __name__ == "__main__":
    sys.exit(main())
