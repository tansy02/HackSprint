"""The four strategies under test. Same candidate budget, same LLM, same sandbox backend, same worker.

A  sequential      one sandbox, up to 4 attempts with feedback, stop at the first visible pass
B  best-of-4       4 independent "most likely cause" samples, ranked exactly like C
C  full system     4 category-diverse hypotheses + LLM edge cases for ranking (run_pipeline without the demo repo's
                   hand-written regression checks, which would be an unfair hint)
D  no adversarial  C without the adversarial gate
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import orchestrator as orch
from benchmarks import suite
from orchestrator import Hypothesis, Sandbox, WorkerState
from providers import UnusableAnswer, call_structured

BUDGET = 4
CONFIGS = {
    "A": "A: sequential retry",
    "B": "B: best-of-4",
    "C": "C: full system",
    "D": "D: C without adversarial",
}


def slots_needed(config: str, cfg: orch.Config) -> int:
    """Live sandboxes a run holds at once."""
    if config == "A":
        return 1
    return BUDGET + (1 if cfg.use_fork and cfg.backend == "daytona" else 0)


# ======================================================================================
# Prompts for A and B (C and D use orchestrator.hypothesis_prompt)
# ======================================================================================
SINGLE_SCHEMA: dict[str, Any] = orch.HYPOTHESIS_SCHEMA


def single_prompt(files: dict[str, str], failure: str, history: list[WorkerState] | None = None) -> str:
    """One hypothesis, no forced category. `history` adds the feedback loop used by strategy A."""
    previous = ""
    if history:
        blocks = [
            f"### Attempt {i}: {s.hypothesis.get('title', '(no usable answer)')}\n"
            f"Result: {s.reason}\nPatch:\n```diff\n{s.diff[:3000]}\n```\npytest tail:\n```\n{s.pytest_log[-2000:]}\n```"
            for i, s in enumerate(history, 1)
        ]
        previous = ("\n## Previous attempts (all failed; the repository was reset to its original state after each)\n"
                    + "\n\n".join(blocks) + "\n\nUse this evidence. Do not repeat a patch that already failed.\n")
    return f"""You are a senior debugging engineer. A test suite is failing.

Identify the single MOST LIKELY root cause and write the minimal patch you would ship to fix it.
Use `category` for a short free-form label of the kind of bug.

{orch.PATCH_RULES}
{previous}
## Failing test output
```
{orch.redact(failure)[-5000:]}
```

## Repository
{orch._repo_block(files)}
"""


async def generate_single_llm(prompt: str) -> Hypothesis:
    return (await call_structured(orch.llm_provider() or "qwen", prompt, SINGLE_SCHEMA, orch.parse_hypothesis, 8000, temperature=1.0))[0]


# ======================================================================================
# Candidate sources
# ======================================================================================
class Source(Protocol):
    use_llm: bool

    async def diverse(self) -> list[Hypothesis]: ...
    async def independent(self) -> Hypothesis: ...
    async def attempt(self, history: list[WorkerState]) -> Hypothesis: ...


class LLMSource:
    use_llm = True

    def __init__(self, files: dict[str, str], failure: str) -> None:
        self.files, self.failure = files, failure

    async def diverse(self) -> list[Hypothesis]:
        # one provider for every strategy, whatever AGENT_ROUTING says, so only the strategy differs
        name = orch.llm_provider() or "qwen"
        results = await asyncio.gather(*(orch.propose(name, self.files, self.failure, c) for c in orch.CATEGORIES[:BUDGET]),
                                       return_exceptions=True)
        failed = [r for r in results if isinstance(r, BaseException)]
        for exc in failed:
            if not isinstance(exc, UnusableAnswer) or len(failed) == len(results):
                raise exc
        return [r[0] for r in results if not isinstance(r, BaseException)]

    async def independent(self) -> Hypothesis:
        return await generate_single_llm(single_prompt(self.files, self.failure))

    async def attempt(self, history: list[WorkerState]) -> Hypothesis:
        return await generate_single_llm(single_prompt(self.files, self.failure, history))


class MockSource:
    """Offline stand-in. Exercises the harness; says nothing about how real models behave."""

    use_llm = False

    def __init__(self, bug: suite.Bug, seed: int) -> None:
        self.pool = suite.load_candidates(bug)
        self.rng = random.Random(seed)
        self.left = list(self.pool)

    async def diverse(self) -> list[Hypothesis]:
        return [suite.weighted_choice(self.rng, [c for c in self.pool if c.category == cat]).hypothesis()
                for cat in orch.CATEGORIES[:BUDGET]]

    async def independent(self) -> Hypothesis:
        return suite.weighted_choice(self.rng, self.pool).hypothesis()

    async def attempt(self, history: list[WorkerState]) -> Hypothesis:
        if not self.left:
            raise UnusableAnswer("mock pool exhausted")
        pick = suite.weighted_choice(self.rng, self.left)
        self.left.remove(pick)
        return pick.hypothesis()


# ======================================================================================
# Backend wrappers
# ======================================================================================
class MeteredBackend(orch.Backend):
    """Delegates to a real backend and records when each sandbox's lifetime starts."""

    def __init__(self, inner: orch.Backend, cfg: orch.Config) -> None:
        self.inner, self.name = inner, inner.name
        self.has_base = cfg.use_fork and inner.name == "daytona"
        self.started: list[float] = []

    async def prepare(self, repo_files: dict[str, str]) -> float:
        if self.has_base:
            self.started.append(time.perf_counter())
        return await self.inner.prepare(repo_files)

    async def provision(self, index: int, repo_files: dict[str, str]) -> tuple[Sandbox, str]:
        self.started.append(time.perf_counter())
        return await self.inner.provision(index, repo_files)

    async def cleanup(self) -> dict[str, Any]:
        return await self.inner.cleanup()

    def sandbox_seconds(self, until: float) -> float:
        return sum(max(0.0, until - t) for t in self.started)


async def reset_repo(box: Sandbox, repo_files: dict[str, str]) -> None:
    """Restore the sandbox repo to pristine: wipe (incl. patch-created files and stale .pyc), restore, verify."""
    expected = {p: hashlib.sha256(c.encode()).hexdigest() for p, c in repo_files.items()}
    if await box.repo_hashes(wipe=True) != {}:
        raise RuntimeError("sandbox reset failed: repo is not empty after wipe")
    await box.write_files(repo_files)
    if await box.repo_hashes() != expected:
        raise RuntimeError("sandbox reset failed: repo hash does not match the original")


class ReusedSandbox(orch.Backend):
    """Strategy A: every attempt gets the same sandbox, reset to pristine in between."""

    def __init__(self, inner: orch.Backend) -> None:
        self.inner, self.name = inner, inner.name
        self.box: Sandbox | None = None

    async def prepare(self, repo_files: dict[str, str]) -> float:
        return 0.0

    async def provision(self, index: int, repo_files: dict[str, str]) -> tuple[Sandbox, str]:
        if self.box is None:
            self.box, mode = await self.inner.provision(index, repo_files)
            return self.box, mode
        await reset_repo(self.box, repo_files)
        return self.box, "reused"

    async def cleanup(self) -> dict[str, Any]:
        return await self.inner.cleanup()


# ======================================================================================
# Strategies
# ======================================================================================
@dataclass
class Outcome:
    states: list[WorkerState] = field(default_factory=list)
    boxes: dict[int, Sandbox] = field(default_factory=dict)
    chosen: int | None = None
    ranking: list[int] = field(default_factory=list)
    verified_at: dict[int, float] = field(default_factory=dict)  # seconds from run start to visible pass
    adversarial_source: str = "off"
    strategy_error: str | None = None  # the model gave nothing usable: counts as a failed run
    decision_time_s: float = 0.0
    locked: bool = False
    locked_at: float = 0.0  # time.perf_counter() at the moment of the choice

    def lock(self, chosen: int | None, ranking: list[int], elapsed: float) -> None:
        self.chosen, self.ranking, self.decision_time_s, self.locked = chosen, ranking, elapsed, True
        self.locked_at = time.perf_counter()


async def edge_cases(bug: suite.Bug, files: dict[str, str], cfg: orch.Config, source: Source, emit: orch.Emit) -> orch.AdversarialSuite | None:
    """LLM edge cases; in mock runs, the demo repo's hand-written checks stand in for them."""
    if source.use_llm:
        return await orch.build_adversarial(files, cfg.failure_output, emit, orch.llm_provider())
    text = orch.regression_suite(bug.repo)
    return orch.AdversarialSuite(descriptions=[], test_file=text) if text else None


async def run_strategy(config: str, bug: suite.Bug, cfg: orch.Config, source: Source, backend: orch.Backend) -> Outcome:
    """Run one strategy up to and including its locked choice. The caller owns the backend's cleanup."""
    out = Outcome()
    t0 = time.perf_counter()
    repo_files = orch.read_repo(bug.repo)
    hashes = orch.local_protected_hashes(bug.repo, cfg)
    adv_task: asyncio.Task[orch.AdversarialSuite | None] | None = None

    def emit(event: dict[str, Any]) -> None:
        # a candidate has passed visible verification once it moves past the pytest + integrity stage
        if event["type"] == "worker" and event["state"]["stage"] in ("Adversarial Check", "PASS"):
            out.verified_at.setdefault(event["index"], time.perf_counter() - t0)

    def failed_state(i: int, exc: Exception) -> WorkerState:
        return WorkerState(index=i, hypothesis={"title": "(no usable answer)", "category": ""},
                           stage="ERROR", status="ERROR", reason=str(exc), error="hypothesis")

    def new_state(i: int, hyp: Hypothesis) -> WorkerState:
        return WorkerState(index=i, hypothesis=hyp.model_dump(exclude={"patches"}))

    if config in ("B", "C"):
        adv_task = asyncio.create_task(edge_cases(bug, repo_files, cfg, source, emit))
    try:
        if config == "A":
            reused = ReusedSandbox(backend)
            for i in range(BUDGET):
                try:
                    hyp = await source.attempt(out.states)
                except UnusableAnswer as exc:
                    out.states.append(failed_state(i, exc))
                    continue
                st = new_state(i, hyp)
                await orch.run_worker(st, hyp, reused, cfg, repo_files, hashes, None, emit, out.boxes)
                out.states.append(st)
                if st.status == "PASS":
                    break
            ranking = [s.index for s in out.states if s.status == "PASS"]
        elif config == "B":
            slots: list[WorkerState | None] = [None] * BUDGET
            await backend.prepare(repo_files)

            async def sample(i: int) -> None:
                # each sample starts verifying as soon as its own LLM call returns
                try:
                    hyp = await source.independent()
                except UnusableAnswer as exc:
                    slots[i] = failed_state(i, exc)
                    return
                slots[i] = st = new_state(i, hyp)
                await orch.run_worker(st, hyp, backend, cfg, repo_files, hashes, adv_task, emit, out.boxes)

            for result in await asyncio.gather(*(sample(i) for i in range(BUDGET)), return_exceptions=True):
                if isinstance(result, BaseException):  # API/infrastructure failure, same treatment as in C
                    raise result
            out.states = [s for s in slots if s is not None]
            ranking = orch.rank(out.states)
        elif config in ("C", "D"):
            try:
                hyps = await source.diverse()
            except UnusableAnswer as exc:
                out.strategy_error = str(exc)
                hyps = []
            out.states = [new_state(i, h) for i, h in enumerate(hyps)]
            if hyps:
                await orch.execute_candidates(out.states, hyps, backend, cfg, repo_files, hashes, adv_task, emit, out.boxes)
            ranking = orch.rank(out.states)
        else:
            raise ValueError(f"unknown config {config!r}")

        if out.states and all(s.status == "ERROR" for s in out.states):
            reasons = "; ".join(sorted({s.reason for s in out.states}))
            if all(s.error == "hypothesis" for s in out.states):
                out.strategy_error = reasons
            else:
                raise RuntimeError(f"every candidate hit an infrastructure error: {reasons}")
        out.lock(ranking[0] if ranking else None, ranking, time.perf_counter() - t0)
        if adv_task is not None:
            # already billed even when nobody needed it: wait, so that its tokens are counted
            out.adversarial_source = ("llm" if source.use_llm else "built-in") if await adv_task else "unavailable"
    finally:
        if adv_task is not None and not adv_task.done():
            adv_task.cancel()
    return out
