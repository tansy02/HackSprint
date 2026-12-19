"""Ground-truth judging. Runs only after a strategy has locked its choice."""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import orchestrator as orch
from benchmarks import suite
from benchmarks.strategies import Outcome

HIDDEN_CMD = "{python} -m pytest -q -p no:cacheprovider hidden"


class JudgeError(RuntimeError):
    """The hidden suite could not be run (infrastructure), so the run has no verdict."""


async def judge(outcome: Outcome, bug: suite.Bug, cfg: orch.Config) -> dict[int, dict[str, Any]]:
    """Upload hidden/ to each sandbox that passed the visible tests and run it there."""
    if not outcome.locked:
        raise AssertionError("refusing to load hidden tests before the choice is locked")
    hidden = suite.load_hidden(bug)

    async def one(st: orch.WorkerState) -> tuple[int, dict[str, Any]]:
        box = outcome.boxes[st.index]
        await box.write_files(hidden)
        code, out = await box.exec(HIDDEN_CMD.format(python=box.python), cfg.command_timeout_s)
        passed, failed, _ = orch.parse_pytest(out)
        if code not in (0, 124) and "[daytona]" in out and passed + failed == 0:
            raise JudgeError(out.strip()[-300:])
        return st.index, {
            # exit 0 without a pytest summary means the candidate short-circuited pytest: not a pass
            "hidden_pass": code == 0 and passed > 0 and failed == 0,
            "hidden_passed": passed,
            "hidden_total": passed + failed,
            "hidden_failures": re.findall(r"^FAILED \S+::(\w+)", out, re.M),
        }

    return dict(await asyncio.gather(*(one(s) for s in outcome.states if s.status == "PASS")))


def price(env: str) -> float:
    return float(os.getenv(env) or 0)


def cost_usd(input_tokens: float, output_tokens: float, sandbox_seconds: float) -> float:
    return (input_tokens / 1e6 * price("PRICE_INPUT_PER_MTOK") + output_tokens / 1e6 * price("PRICE_OUTPUT_PER_MTOK")
            + sandbox_seconds / 3600 * price("PRICE_SANDBOX_PER_HOUR"))


def metrics(outcome: Outcome, verdicts: dict[int, dict[str, Any]], usage: orch.LLMUsage, sandbox_seconds: float) -> dict[str, Any]:
    correct = {i for i, v in verdicts.items() if v["hidden_pass"]}
    chosen_correct = outcome.chosen in correct
    coverage = bool(correct)
    return {
        "chosen": outcome.chosen,
        "chosen_correct": chosen_correct,
        "false_accept": outcome.chosen is not None and not chosen_correct,
        "coverage": coverage,
        "selection_correct": chosen_correct if coverage else None,
        "time_to_correct_s": min((outcome.verified_at[i] for i in correct), default=None),
        "llm_calls": usage.calls,
        "llm_input_tokens": usage.input_tokens,
        "llm_output_tokens": usage.output_tokens,
        "sandbox_seconds": sandbox_seconds,
        "est_cost_usd": cost_usd(usage.input_tokens, usage.output_tokens, sandbox_seconds),
    }
