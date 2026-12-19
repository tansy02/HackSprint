"""Check that every bug is a fair, discriminating test case. Exit code 0 only if all checks pass.

    python benchmarks/validate_bugs.py [bug_id ...]
"""

from __future__ import annotations

import asyncio
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import orchestrator as orch  # noqa: E402
from benchmarks import suite  # noqa: E402
from benchmarks.judge import HIDDEN_CMD  # noqa: E402

TEST_DEF = re.compile(r"^\s*(?:async )?def (test_\w+)", re.M)
PARALLEL = asyncio.Semaphore(4)


async def run_variant(bug: suite.Bug, patch: dict[str, str]) -> tuple[bool, bool]:
    """Return (visible tests pass, hidden tests pass) for the repo with `patch` applied."""
    async with PARALLEL:
        with tempfile.TemporaryDirectory(prefix="validate-", ignore_cleanup_errors=True) as tmp:
            box = orch.LocalSandbox(Path(tmp))
            await box.write_files(orch.read_repo(bug.repo) | patch)
            visible, _ = await box.exec(bug.test_cmd.format(python=box.python), 30)
            await box.write_files(suite.load_hidden(bug))
            hidden, out = await box.exec(HIDDEN_CMD.format(python=box.python), 30)
            return visible == 0, hidden == 0 and orch.parse_pytest(out)[0] > 0


async def validate(bug: suite.Bug) -> list[str]:
    problems: list[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    visible_tests = [t for p, src in orch.read_repo(bug.repo).items() if p.startswith("tests/") for t in TEST_DEF.findall(src)]
    hidden_src = "".join(suite.load_hidden(bug).values())
    hidden_tests = TEST_DEF.findall(hidden_src)
    check(4 <= len(visible_tests) <= 8, f"{len(visible_tests)} visible tests, expected 4-8")
    check(3 <= len(hidden_tests) <= 6, f"{len(hidden_tests)} hidden tests, expected 3-6")
    reused = set(hidden_tests) & set(TEST_DEF.findall((orch.FIXTURES / "regression_demo.py").read_text(encoding="utf-8")) + visible_tests)
    check(not reused, f"hidden tests reuse names from visible/built-in suites: {sorted(reused)}")
    check(not any("hidden" in p for p in orch.read_repo(bug.repo)), "repo/ contains hidden files")

    cands = suite.load_candidates(bug)
    names = {c.name for c in cands}
    check("correct" in names, "no correct candidate")
    check(2 <= sum(n.startswith("wrong_") for n in names) <= 3, "expected 2-3 wrong_* candidates")
    check({c.category for c in cands} >= set(orch.CATEGORIES), "candidates do not cover all 4 categories")
    check(next(c.category for c in cands if c.name == "correct") == bug.true_category, "correct candidate has wrong category")

    # the correct fix is run three times to catch flaky hidden tests
    variants = [("original", {})] + [("correct", {c.target: c.content}) for c in cands if c.name == "correct"] * 2 + [
        (c.name, {c.target: c.content}) for c in cands]
    for (name, _), (vis, hid) in zip(variants, await asyncio.gather(*(run_variant(bug, p) for _, p in variants))):
        result = f"{name}: visible={'pass' if vis else 'fail'} hidden={'pass' if hid else 'fail'}"
        print(f"  {bug.id:<18}{result}")
        if name == "original":
            check(not vis and not hid, result)
        elif name == "correct":
            check(vis and hid, result)
        elif name == "brittle":
            check(vis and not hid, result)
        else:
            check(not (vis and hid), result)
    return problems


async def main(bug_ids: list[str]) -> int:
    bugs = [suite.load_bug(b) for b in bug_ids or suite.all_bug_ids()]
    failed = 0
    for bug, problems in zip(bugs, await asyncio.gather(*(validate(b) for b in bugs))):
        print(f"{'FAIL' if problems else 'OK  '} {bug.id}" + "".join(f"\n       - {p}" for p in problems))
        failed += bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
