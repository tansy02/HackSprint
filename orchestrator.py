"""Parallel Fan-Out Debugging Agent: orchestrator.

Pipeline
    1. Reproduce the failure in a sandbox.
    2. Four agents, each with its own category and LLM provider, propose a root cause and a patch.
    3. Each patch gets its own isolated Daytona sandbox, as soon as it is written.
    4. Mandatory checks: original tests -> patch integrity -> deterministic regression checks.
       Then LLM-generated edge cases, which only rank candidates and raise warnings.
    5. Rank the verified candidates, always delete every sandbox, write the fix report.

Backends
    * ``daytona``  real Daytona sandboxes (needs DAYTONA_API_KEY)
    * ``local``    fallback for offline UI testing: temp-dir workers + simulated
                   provisioning delay. NOT isolated; only use it on the demo repo.
"""

from __future__ import annotations

import ast
import asyncio
import difflib
import fnmatch
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Iterable

import pathspec
from dotenv import dotenv_values
from pydantic import BaseModel, Field

_from_dotenv: dict[str, str] = {}


def reload_env() -> None:
    """Apply .env again, including removed lines, without touching variables that were set outside it."""
    new = {k: v for k, v in dotenv_values(Path(__file__).resolve().parent / ".env").items() if v}
    for k in _from_dotenv.keys() | new.keys():
        if os.environ.get(k, "") in ("", _from_dotenv.get(k)):
            if k in new:
                os.environ[k] = new[k]
            else:
                os.environ.pop(k, None)
    _from_dotenv.clear()
    _from_dotenv.update(new)


reload_env()

import providers  # noqa: E402
from providers import CallRecord, LLMUsage, ProviderError, ProviderUnavailable, track_usage  # noqa: E402,F401

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"

# --------------------------------------------------------------------------------------
# Daytona SDK import: `daytona-sdk` (what this project pins) or the `daytona` 0.x line it
# is being renamed to. Both expose the same async API.
# --------------------------------------------------------------------------------------
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from daytona_sdk import (  # type: ignore
            AsyncDaytona,
            CreateSandboxFromSnapshotParams,
            DaytonaConfig,
            DaytonaError,
            FileUpload,
            ListSandboxesQuery,
        )
    DAYTONA_AVAILABLE = True
except ImportError:  # pragma: no cover
    try:
        from daytona import (  # type: ignore
            AsyncDaytona,
            CreateSandboxFromSnapshotParams,
            DaytonaConfig,
            DaytonaError,
            FileUpload,
            ListSandboxesQuery,
        )
        DAYTONA_AVAILABLE = True
    except ImportError:
        DAYTONA_AVAILABLE = False
        DaytonaError = Exception  # type: ignore


# ======================================================================================
# Data models
# ======================================================================================
class FilePatch(BaseModel):
    path: str = Field(description="Repo-relative POSIX path, e.g. 'inventory/store.py'")
    content: str = Field(description="Complete new file content")


class Hypothesis(BaseModel):
    id: str
    category: str
    title: str
    rationale: str
    patches: list[FilePatch]


class HypothesisSet(BaseModel):
    hypotheses: list[Hypothesis]


class AdversarialSuite(BaseModel):
    descriptions: list[str]
    test_file: str


STAGES = ["Queued", "Reasoning", "Provisioning Sandbox", "Applying Patch", "Running Pytest", "Regression Checks",
          "Adversarial Check"]
TERMINAL = {"PASS", "FAIL", "REJECTED", "ERROR"}  # PASS = passed all mandatory checks


@dataclass
class WorkerState:
    index: int
    hypothesis: dict[str, Any]
    stage: str = "Queued"
    status: str = "running"  # running | PASS | FAIL | REJECTED | ERROR
    sandbox_id: str | None = None
    provision_mode: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    pytest_exit_code: int | None = None
    pytest_runtime_s: float | None = None
    pytest_log: str = ""
    cheat_reason: str | None = None
    adv_passed: int | None = None
    adv_total: int | None = None
    adv_log: str = ""
    adv_note: str | None = None
    diff: str = ""
    diff_size: int = 0
    error: str | None = None
    reason: str = ""
    # who did the thinking (always the provider that really produced the patch)
    provider: str = ""
    provider_label: str = ""
    model: str = ""
    provider_note: str = ""  # "fallback: ..." when the routed provider failed
    inference_s: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # evidence
    network_blocked: bool | None = None
    tests_passed: int | None = None
    tests_total: int | None = None
    integrity_ok: bool | None = None
    reg_passed: int | None = None
    reg_total: int | None = None
    reg_log: str = ""
    timed_out: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())

    @property
    def adv_rate(self) -> float | None:
        if self.adv_total:
            return (self.adv_passed or 0) / self.adv_total
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_time"] = self.total_time
        d["adv_rate"] = self.adv_rate
        d["checks"] = self.checks
        return d

    @property
    def checks(self) -> dict[str, bool | None]:
        """Mandatory checks. None = not reached, or the repo has no such check."""
        ran = self.tests_total is not None
        return {
            "original tests": (self.tests_passed == self.tests_total and bool(self.tests_total)
                               and self.pytest_exit_code == 0) if ran else None,
            "patch integrity": self.integrity_ok,
            "regression checks": self.reg_passed == self.reg_total if self.reg_total else None,
            "no timeout or error": self.status != "ERROR" and not self.timed_out if ran or self.status == "ERROR" else None,
        }


@dataclass
class RunReport:
    run_id: str
    backend: str
    hypothesis_source: str
    adversarial_source: str
    hypothesis_time_s: float
    fanout_wall_clock_s: float
    sequential_estimate_s: float
    base_setup_s: float
    workers: list[dict[str, Any]]
    ranking: list[int]
    winner: int | None
    cleanup: dict[str, Any]
    selection_reason: str = ""
    best_partial: int | None = None  # only set when nothing passed all mandatory checks
    baseline: dict[str, Any] = field(default_factory=dict)
    routing: list[str] = field(default_factory=list)
    provider_stats: list[dict[str, Any]] = field(default_factory=list)
    network_blocked: bool | None = None
    started_at: str = ""

    @property
    def speedup(self) -> float:
        return self.sequential_estimate_s / self.fanout_wall_clock_s if self.fanout_wall_clock_s else 0.0


@dataclass
class Config:
    repo_dir: Path = ROOT / "demo_repo"
    failure_output: str = ""
    test_cmd: str = "{python} -m pytest -q -p no:cacheprovider tests"
    adversarial_dir: str = "adversarial"
    num_workers: int = 4
    command_timeout_s: int = 30
    backend: str = "daytona"  # daytona | local
    hypothesis_source: str = "llm"  # llm | canned
    adversarial: bool = True
    snapshot: str | None = field(default_factory=lambda: os.getenv("DAYTONA_SNAPSHOT") or None)
    use_fork: bool = field(default_factory=lambda: os.getenv("DAYTONA_USE_FORK", "0") == "1")
    regression: bool = True  # deterministic regression checks, for repos that have them
    agent_routing: list[str] | None = None  # one provider per agent; default: AGENT_ROUTING or the table below
    reports_dir: Path | None = None  # where to save the fix report and the run's evidence; None = don't
    protected_dirs: tuple[str, ...] = ("tests",)
    protected_files: tuple[str, ...] = ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini")
    protected_names: tuple[str, ...] = ("conftest.py",)


Emit = Callable[[dict[str, Any]], None]


# ======================================================================================
# Repo helpers
# ======================================================================================
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules", ".mypy_cache"}


SECRET_NAMES = (".env*", "*.pem", "*.key", "id_rsa*", "*.p12", "*.pfx", ".npmrc", ".pypirc", ".netrc", "credentials*",
                "secrets*", ".aws", ".ssh", ".git")
SECRET_TEXT = re.compile(
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"                      # AWS access key id
    r"|\bsk-[A-Za-z0-9_-]{20,}"                           # OpenAI / Anthropic / Qwen style keys
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}"  # GitHub tokens
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"                    # Slack tokens
    r"|\bdtn_[A-Za-z0-9]{30,}"                            # Daytona keys
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def is_secret_path(rel: str) -> bool:
    return any(fnmatch.fnmatch(part.lower(), pattern) for part in rel.split("/") for pattern in SECRET_NAMES)


def redact(text: str) -> str:
    """Mask token-like strings in logs before they reach a prompt or a report."""
    return SECRET_TEXT.sub("[redacted]", text)


def read_repo(repo: Path, max_bytes: int = 200_000, withheld: list[str] | None = None) -> dict[str, str]:
    """Text files that may leave this machine: this feeds both sandbox uploads and LLM prompts.

    Secret-looking names or contents, .gitignore'd files and links that point outside the repo are left out
    and listed in `withheld`.
    """
    withheld = withheld if withheld is not None else []
    repo = repo.resolve()
    ignore_file = repo / ".gitignore"
    ignored = pathspec.GitIgnoreSpec.from_lines(
        ignore_file.read_text(encoding="utf-8", errors="replace").splitlines() if ignore_file.is_file() else [])
    files: dict[str, str] = {}
    total = 0
    for p in sorted(repo.rglob("*")):
        rel = p.relative_to(repo).as_posix()
        if any(part in SKIP_DIRS for part in rel.split("/")) or not p.is_file():
            continue
        if p.suffix in {".pyc", ".png", ".jpg", ".zip", ".so"}:
            continue
        if is_secret_path(rel) or ignored.match_file(rel) or not p.resolve().is_relative_to(repo):
            withheld.append(rel)
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if SECRET_TEXT.search(text):
            withheld.append(rel)
            continue
        total += len(text)
        if total > max_bytes:
            break
        files[rel] = text
    return files


def is_project_repo(repo: Path) -> bool:
    return repo.resolve().is_relative_to(ROOT)


HASH_SCRIPT = r'''
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
dirs, files, names = json.loads(sys.argv[2])
out = {}
for p in sorted(root.rglob("*")):
    if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
        continue
    rel = p.relative_to(root).as_posix()
    if rel.split("/")[0] in dirs or rel in files or p.name in names:
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
print("__HASHES__" + json.dumps(out, sort_keys=True))
'''


# Whole-repo state: hash every file, or wipe the repo first (strategy A resets one sandbox between attempts).
REPO_STATE_SCRIPT = r'''
import hashlib, json, pathlib, shutil, sys
root = pathlib.Path(sys.argv[1]).resolve()
if "--wipe" in sys.argv:
    for p in list(root.iterdir()):
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
out = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
       for p in sorted(root.rglob("*"))
       if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
print("__HASHES__" + json.dumps(out, sort_keys=True))
'''

TOOLS = {"hash_protected.py": HASH_SCRIPT, "repo_state.py": REPO_STATE_SCRIPT}


def protected_spec(cfg: Config) -> str:
    return json.dumps([list(cfg.protected_dirs), list(cfg.protected_files), list(cfg.protected_names)])


def local_protected_hashes(repo: Path, cfg: Config) -> dict[str, str]:
    """Hash protected files exactly as they are uploaded (LF newlines), so CRLF checkouts still match."""
    return {
        rel: hashlib.sha256(text.encode()).hexdigest()
        for rel, text in read_repo(repo).items()
        if rel.split("/")[0] in cfg.protected_dirs or rel in cfg.protected_files
        or PurePosixPath(rel).name in cfg.protected_names
    }


def check_patch_paths(hyp: Hypothesis, cfg: Config) -> str | None:
    """Return a rejection reason if the patch touches protected or unsafe paths."""
    if not hyp.patches:
        return "empty patch"
    for fp in hyp.patches:
        p = PurePosixPath(fp.path.replace("\\", "/"))
        if p.is_absolute() or ".." in p.parts or not p.parts:
            return f"unsafe path: {fp.path}"
        if p.parts[0] in cfg.protected_dirs:
            return f"patch modifies protected test file: {fp.path}"
        if p.as_posix() in cfg.protected_files or p.name in cfg.protected_names:
            return f"patch modifies test configuration: {fp.path}"
    return None


def make_diff(original: dict[str, str], hyp: Hypothesis) -> tuple[str, int]:
    chunks: list[str] = []
    size = 0
    for fp in hyp.patches:
        old = original.get(fp.path, "")
        lines = list(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                fp.content.splitlines(keepends=True),
                fromfile=f"a/{fp.path}" if fp.path in original else "/dev/null",
                tofile=f"b/{fp.path}",
            )
        )
        size += sum(1 for l in lines if l[:1] in "+-" and not l.startswith(("+++", "---")))
        chunks.append("".join(lines))
    return "".join(chunks), size


SUMMARY_RE = re.compile(r"(\d+) (passed|failed|error|errors)")
DURATION_RE = re.compile(r" in ([\d.]+)s")


def parse_pytest(output: str) -> tuple[int, int, float | None]:
    """Return (passed, failed_or_errored, reported_runtime_s) from pytest -q output."""
    tail = "\n".join(output.strip().splitlines()[-3:])
    passed = failed = 0
    for n, kind in SUMMARY_RE.findall(tail):
        if kind == "passed":
            passed += int(n)
        else:
            failed += int(n)
    m = DURATION_RE.findall(tail)
    return passed, failed, float(m[-1]) if m else None


def capture_baseline_failure(repo: Path, test_cmd: str, timeout_s: int = 60) -> str:
    """Fallback mode only: run the failing tests on THIS machine, for repos inside this project.
    Live runs reproduce the failure in a sandbox instead (see reproduce_failure)."""
    if not is_project_repo(repo):
        raise PermissionError("refusing to run code from outside this project on this machine")
    cmd = test_cmd.format(python=f'"{sys.executable}"')
    try:
        proc = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True, text=True, timeout=timeout_s, env=_clean_env())
        return (proc.stdout + proc.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return "baseline test run timed out"


def _clean_env() -> dict[str, str]:
    """Environment for code we run locally: no credentials, and no ANSI colours in prompts and logs."""
    return {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)} | {"PY_COLORS": "0"}


# ======================================================================================
# Agents: one category and one LLM provider each
# ======================================================================================
def llm_provider() -> str | None:
    return providers.default_provider()


def llm_model() -> str | None:
    name = llm_provider()
    return providers.get_provider(name).model if name and providers.is_configured(name) else None


# The race agent stays on Qwen on purpose: it must not depend on the less certain provider.
DEFAULT_ROUTING = ["nosana", "qwen", "nosana", "qwen"]


def agent_routing() -> list[str]:
    """Provider per agent: AGENT_ROUTING, else one forced LLM_PROVIDER, else the default Qwen/Nosana table,
    else whichever single provider is configured."""
    if raw := os.getenv("AGENT_ROUTING", "").strip():
        names = [n.strip().lower() for n in raw.split(",")]
        if len(names) != len(CATEGORIES) or any(n not in providers.NAMES for n in names):
            raise ValueError(f"AGENT_ROUTING needs {len(CATEGORIES)} comma-separated names from: {', '.join(providers.NAMES)}")
        return names
    if not os.getenv("LLM_PROVIDER") and (providers.is_configured("qwen") or providers.is_configured("nosana")):
        return list(DEFAULT_ROUTING)
    return [llm_provider() or "qwen"] * len(CATEGORIES)


def role_provider(variable: str) -> str | None:
    """Provider for a single job (ADVERSARIAL_PROVIDER, REPORT_PROVIDER); defaults to Qwen when configured."""
    name = os.getenv(variable, "").strip().lower() or ("qwen" if providers.is_configured("qwen") else llm_provider())
    return name if name in providers.NAMES and providers.is_configured(name) else None


HYPOTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "short slug, e.g. 'h1-race'"},
        "category": {"type": "string"},
        "title": {"type": "string", "description": "one-line hypothesis"},
        "rationale": {"type": "string", "description": "2-3 sentences: why this explains the failure"},
        "patches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "complete new file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    "required": ["id", "category", "title", "rationale", "patches"],
}

ADVERSARIAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "descriptions": {"type": "array", "items": {"type": "string"}},
        "test_file": {"type": "string", "description": "complete pytest module source"},
    },
    "required": ["descriptions", "test_file"],
}

CATEGORIES = [
    "Boundary condition",
    "Race condition / shared state mutation",
    "Type / null handling",
    "Algorithm logic",
]


CATEGORY_ROLES = {
    CATEGORIES[0]: "comparison operators, off-by-one errors, and behaviour at empty, full and exact limits",
    CATEGORIES[1]: "check-then-act sequences, read-modify-write that is not atomic, state that is shared by accident, "
                   "and what happens to locks and state when an operation fails or is interrupted",
    CATEGORIES[2]: "None, missing or wrongly typed values, unsafe coercions, and values that are never validated",
    CATEGORIES[3]: "wrong order of operations, wrong formula, missing steps, and broken invariants",
}


def _repo_block(files: dict[str, str]) -> str:
    return "\n\n".join(f"### FILE: {path}\n```\n{text}\n```" for path, text in files.items())


PATCH_RULES = """Hard rules:
- Patches are COMPLETE file contents for each file you change (not diffs), as raw source: no Markdown fences.
- NEVER modify anything under tests/, any conftest.py, or pytest/pyproject/setup.cfg/tox config.
- Do not delete or skip tests. Do not special-case test values.
- Keep each patch minimal and in the existing code style."""


def hypothesis_prompt(files: dict[str, str], failure: str, category: str) -> str:
    return f"""You are a senior debugging engineer. A test suite is failing. You are one of {len(CATEGORIES)} independent
specialists; each investigates a different category of root cause.

Your category: {category}
Look specifically at {CATEGORY_ROLES[category]}.

Propose the most plausible root cause WITHIN your category and write the minimal patch you would ship if it
were the real cause. Fix the root cause, not the symptom. Do not write a strawman.

{PATCH_RULES}

## Failing test output
```
{redact(failure)[-5000:]}
```

## Repository
{_repo_block(files)}
"""


def adversarial_prompt(files: dict[str, str], failure: str) -> str:
    return f"""You are writing an ADVERSARIAL test module for a bug fix that has not been written yet.

The existing tests in tests/ already pass on a correct fix. Write exactly 3 NEW pytest test functions
(named test_adv_*) that a brittle or incomplete fix would fail but a correct root-cause fix passes.
Target: error paths that must leave state consistent and not deadlock, high-contention concurrency,
and boundary values. Use only the public API visible in the repo.

Rules:
- Plain synchronous pytest functions. Wrap any coroutine as
  asyncio.run(asyncio.wait_for(coro, 3)) so a deadlock fails in 3 s instead of hanging.
- Do not import from tests/. No new third-party dependencies. No randomness without a fixed seed.
- test_file is raw Python source (no Markdown fences) and includes every import it needs.
- The module is saved as adversarial/test_adversarial.py at the repo root and run from the repo root.

## Original failure
```
{redact(failure)[-3000:]}
```

## Repository
{_repo_block(files)}
"""


def unwrap_source(text: str) -> str:
    """Undo two ways small models wrap a Python file: a Markdown fence around it, and line breaks escaped twice.
    Source that already parses is returned untouched, and only the wrapping is ever removed."""
    def parses(source: str) -> bool:
        try:
            ast.parse(source)
            return True
        except (SyntaxError, ValueError):
            return False

    def unfence(source: str) -> str:
        m = re.fullmatch(r"\s*```[\w+-]*[ \t]*\n(.*?)\n?```\s*", source, re.S)
        return m[1].rstrip("\n") + "\n" if m else source

    if parses(text):
        return text
    candidates = [unfence(text)]
    if "\n" not in text.strip():
        try:
            candidates.append(unfence(json.loads(f'"{text}"')))
        except json.JSONDecodeError:
            candidates.append(unfence(text.replace("\\n", "\n").replace('\\"', '"')))
    return next((c for c in candidates if parses(c)), candidates[0])


def parse_hypothesis(raw: Any) -> Hypothesis:
    """Validate a model's answer. Raises ValueError with a message the model can act on."""
    hyp = Hypothesis.model_validate(raw)
    if not hyp.patches:
        raise ValueError("patches is empty: return the complete new content of at least one file")
    for fp in hyp.patches:
        fp.path = fp.path.replace("\\", "/").removeprefix("./")
        if fp.path.endswith(".py"):
            fp.content = unwrap_source(fp.content)
            try:
                ast.parse(fp.content)  # parses only, never executes
            except SyntaxError as exc:
                raise ValueError(f"{fp.path} is not valid Python: {exc}") from exc
    return hyp


async def propose(provider: str, files: dict[str, str], failure: str, category: str) -> tuple[Hypothesis, CallRecord]:
    """One agent's hypothesis, from exactly this provider."""
    hyp, rec = await providers.call_structured(provider, hypothesis_prompt(files, failure, category), HYPOTHESIS_SCHEMA,
                                               parse_hypothesis, max_tokens=6000)
    hyp.category = category  # the agent's assignment, not the model's wording
    return hyp, rec


def parse_suite(raw: Any) -> AdversarialSuite:
    suite = AdversarialSuite.model_validate(raw)
    suite.test_file = unwrap_source(suite.test_file)
    try:
        ast.parse(suite.test_file)
    except SyntaxError as exc:
        raise ValueError(f"test_file is not valid Python: {exc}") from exc
    if not re.search(r"^def test_", suite.test_file, re.M):
        raise ValueError("test_file has no top-level test functions")
    return suite


async def generate_adversarial_llm(files: dict[str, str], failure: str, provider: str | None = None) -> AdversarialSuite:
    name = provider or role_provider("ADVERSARIAL_PROVIDER")
    if not name:
        raise ProviderUnavailable("no provider is configured for adversarial tests")
    return (await providers.call_structured(name, adversarial_prompt(files, failure), ADVERSARIAL_SCHEMA, parse_suite, 4000))[0]


# ---- canned demo data (no LLM needed) -------------------------------------------------
CANNED = [
    ("h1-boundary", CATEGORIES[0], "Off-by-one in the stock check lets the last unit be double-sold",
     "The availability comparison uses `<` instead of `<=`, so a request for exactly the remaining stock "
     "slips through on concurrent requests. Tightening the comparison should stop the oversell.",
     "h1_boundary.store.py"),
    ("h2-race", CATEGORIES[1], "Check-then-act race across the persist() await",
     "reserve() reads availability, then awaits the persistence backend before incrementing `reserved`. "
     "Every concurrent shopper passes the check before anyone decrements. Make check+persist+increment "
     "atomic per SKU with an asyncio.Lock.",
     "h3_race.store.py"),
    ("h3-type-null", CATEGORIES[2], "Negative availability is never guarded or coerced",
     "`available` can go negative (or be non-int after persistence round-trips) and nothing clamps it. "
     "Coerce to int, floor at zero, and cap `reserved` at `on_hand`.",
     "h2_type_null.store.py"),
    ("h4-logic", CATEGORIES[3], "Reservations aren't serialized: process them one at a time",
     "The store has no ordering guarantee between reservations. Serializing every reserve() through a single "
     "global mutex makes the stock check consistent.",
     "h4_global_mutex.store.py"),
]


def canned_hypotheses(repo: Path, n: int) -> list[Hypothesis]:
    if not (repo / "inventory" / "store.py").exists():
        raise RuntimeError("Canned hypotheses only apply to ./demo_repo; set an LLM key for other repos.")
    return [
        Hypothesis(id=i, category=c, title=t, rationale=r,
                   patches=[FilePatch(path="inventory/store.py", content=(FIXTURES / "canned" / f).read_text(encoding="utf-8"))])
        for i, c, t, r, f in CANNED[:n]
    ]


def regression_suite(repo: Path) -> str | None:
    """Deterministic, hand-written regression checks for repos that have them (mandatory for a verified candidate)."""
    if (repo / "inventory" / "store.py").exists():
        return (FIXTURES / "regression_demo.py").read_text(encoding="utf-8")
    return None


# ======================================================================================
# Sandbox backends
# ======================================================================================
class Sandbox(ABC):
    id: str
    repo_path: str
    python: str
    network_blocked: bool | None = None  # None = not a sandbox with network control

    @abstractmethod
    async def exec(self, cmd: str, timeout_s: int) -> tuple[int, str]: ...

    @abstractmethod
    async def write_files(self, files: dict[str, str]) -> None:
        """Write files at repo-relative paths."""

    async def protected_hashes(self, cfg: Config) -> dict[str, str] | None:
        script = self.tool("hash_protected.py")
        return self._parse_hashes((await self.exec(f"{self.python} {script} . {self.quote(protected_spec(cfg))}", 30))[1])

    async def repo_hashes(self, wipe: bool = False) -> dict[str, str] | None:
        """sha256 of every repo file; with wipe=True, empty the repo first."""
        script = self.tool("repo_state.py")
        return self._parse_hashes((await self.exec(f"{self.python} {script} ." + (" --wipe" if wipe else ""), 30))[1])

    @staticmethod
    def _parse_hashes(out: str) -> dict[str, str] | None:
        for line in out.splitlines():
            if line.startswith("__HASHES__"):
                return json.loads(line[len("__HASHES__"):])
        return None

    tools_path: str = ""

    def quote(self, s: str) -> str:
        """Quote one argument for the shell that exec() uses."""
        return _sh_quote(s)

    def tool(self, name: str) -> str:
        return self.quote(f"{self.tools_path}/{name}")


class Backend(ABC):
    name: str

    async def __aenter__(self) -> "Backend":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.cleanup()

    @abstractmethod
    async def prepare(self, repo_files: dict[str, str]) -> float:
        """One-time setup before fan-out. Returns seconds spent."""

    @abstractmethod
    async def provision(self, index: int | str, repo_files: dict[str, str]) -> tuple[Sandbox, str]:
        """Return a ready sandbox with the repo checked out, plus a provisioning-mode label."""

    async def release(self, box: Sandbox) -> None:
        """Delete one sandbox early. Optional: cleanup() deletes everything anyway."""

    @abstractmethod
    async def cleanup(self) -> dict[str, Any]: ...


# ---- Daytona --------------------------------------------------------------------------
class DaytonaSandbox(Sandbox):
    def __init__(self, sb: Any, workdir: str) -> None:
        self.sb = sb
        self.id = sb.id
        self.repo_path = f"{workdir}/repo"
        self.tools_path = f"{workdir}/fanout_tools"
        self.python = "python3"
        self.network_blocked = bool(getattr(sb, "network_block_all", False))

    async def exec(self, cmd: str, timeout_s: int) -> tuple[int, str]:
        # coreutils `timeout` kills runaway code server-side; exec timeout + wait_for are backstops
        wrapped = f"timeout -k 2 {timeout_s} sh -c {_sh_quote(cmd)} 2>&1"
        try:
            resp = await asyncio.wait_for(
                self.sb.process.exec(wrapped, cwd=self.repo_path, timeout=timeout_s + 5),
                timeout=timeout_s + 15,
            )
            return int(resp.exit_code if resp.exit_code is not None else 1), resp.result or ""
        except asyncio.TimeoutError:
            return 124, f"[orchestrator] command exceeded {timeout_s}s and was abandoned"
        except DaytonaError as exc:
            msg = str(exc)
            return (124 if "timeout" in msg.lower() else 1), f"[daytona] {msg}"

    async def write_files(self, files: dict[str, str]) -> None:
        await _daytona_upload(self.sb, self.repo_path, files)


def _sh_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


async def _daytona_upload(sb: Any, base: str, files: dict[str, str]) -> None:
    dirs = sorted({str(PurePosixPath(base, p).parent) for p in files})
    await sb.process.exec("mkdir -p " + " ".join(_sh_quote(d) for d in dirs), timeout=30)
    await sb.fs.upload_files([FileUpload(source=c.encode(), destination=f"{base}/{p}") for p, c in files.items()])


async def delete_sandboxes(client: Any, labels: dict[str, str], tracked: Iterable[Any] = (), wait_s: float = 45) -> tuple[set[str], list[str]]:
    """Delete everything we created plus everything carrying our label, and keep at it until Daytona confirms.

    A delete call can fail transiently, and a create call can time out after the server already made the
    sandbox, so neither is trusted: only an empty listing counts. Returns (deleted ids, ids still there).
    """
    deadline = time.monotonic() + wait_s
    pending = {sb.id: sb for sb in tracked}
    seen: set[str] = set(pending)
    while True:
        await asyncio.gather(*(client.delete(sb, timeout=60) for sb in pending.values()), return_exceptions=True)
        pending = {sb.id: sb async for sb in client.list(ListSandboxesQuery(labels=labels))}
        seen |= set(pending)
        if not pending or time.monotonic() >= deadline:
            return seen - set(pending), sorted(pending)
        await asyncio.sleep(1)


async def finish_even_if_cancelled(work: Awaitable[Any]) -> Any:
    """Cleanup must complete when the run is cancelled: wait for it, then let the cancellation continue."""
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class DaytonaBackend(Backend):
    name = "daytona"

    def __init__(self, cfg: Config, run_id: str) -> None:
        if not DAYTONA_AVAILABLE:
            raise RuntimeError("daytona-sdk is not installed: pip install daytona-sdk")
        if not os.getenv("DAYTONA_API_KEY"):
            raise RuntimeError("DAYTONA_API_KEY is not set (or enable Demo Fallback Mode)")
        self.cfg = cfg
        self.run_id = run_id
        self.client = AsyncDaytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"],
                                                 api_url=os.getenv("DAYTONA_API_URL") or None))
        self.created: list[Any] = []
        self._born: dict[str, float] = {}
        self._sandbox_s = 0.0
        self._released = 0
        self._lock = asyncio.Lock()
        self._base: asyncio.Future[DaytonaSandbox] | None = None

    def _params(self, index: int | str) -> Any:
        common = dict(
            name=f"fanout-{self.run_id}-{index}",
            labels={"app": "fanout-debugger", "fanout_run": self.run_id},
            ephemeral=True,          # deleted as soon as it stops: safety net if this process dies
            auto_stop_interval=10,   # minutes
        )
        if self.cfg.snapshot:
            # pytest is preinstalled in the snapshot, so nothing inside needs the network
            return CreateSandboxFromSnapshotParams(snapshot=self.cfg.snapshot, network_block_all=True, **common)
        return CreateSandboxFromSnapshotParams(language="python", **common)

    async def _track(self, sb: Any, born: float) -> None:
        async with self._lock:
            self.created.append(sb)
            self._born[sb.id] = born

    async def _fresh(self, index: int | str, repo_files: dict[str, str]) -> DaytonaSandbox:
        born = time.perf_counter()
        sb = await self.client.create(self._params(index), timeout=120)
        await self._track(sb, born)
        workdir = (await sb.get_work_dir()).rstrip("/")
        box = DaytonaSandbox(sb, workdir)
        await _daytona_upload(sb, box.repo_path, repo_files)
        await _daytona_upload(sb, box.tools_path, TOOLS)
        # no-op when the snapshot already has pytest; installs it on the default image
        await sb.process.exec("python3 -m pytest --version >/dev/null 2>&1 || python3 -m pip install -q pytest",
                              cwd=box.repo_path, timeout=180)
        return box

    async def prepare(self, repo_files: dict[str, str]) -> float:
        if not self.cfg.use_fork:
            return 0.0
        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()
        self._base = loop.create_future()
        try:
            self._base.set_result(await self._fresh("base", repo_files))
        except Exception as exc:  # fork mode is optional; fall back to fresh sandboxes
            self._base.set_exception(exc)
            self._base.exception()  # mark retrieved
        return time.perf_counter() - t0

    async def provision(self, index: int | str, repo_files: dict[str, str]) -> tuple[Sandbox, str]:
        if self._base is not None and self._base.done() and not self._base.exception():
            base = self._base.result()
            try:
                born = time.perf_counter()
                forked = await base.sb.fork(name=f"fanout-{self.run_id}-w{index}", timeout=120)
                await self._track(forked, born)
                return DaytonaSandbox(forked, base.repo_path.rsplit("/repo", 1)[0]), "fork"
            except Exception:
                pass  # fork not enabled on this tier/version -> fresh sandbox
        return await self._fresh(f"w{index}", repo_files), "snapshot" if self.cfg.snapshot else "default image"

    async def release(self, box: Sandbox) -> None:
        assert isinstance(box, DaytonaSandbox)
        await self.client.delete(box.sb, timeout=60)  # if this fails the sandbox stays tracked for cleanup()
        async with self._lock:
            self.created = [sb for sb in self.created if sb.id != box.id]
            self._sandbox_s += time.perf_counter() - self._born.pop(box.id)
            self._released += 1

    async def cleanup(self) -> dict[str, Any]:
        async with self._lock:
            tracked = list(self.created)
        errors: list[str] = []
        deleted: set[str] = set()
        left: list[str] = [sb.id for sb in tracked]
        try:
            deleted, left = await delete_sandboxes(self.client, {"fanout_run": self.run_id}, tracked)
            if left:
                errors.append(f"still listed after cleanup: {', '.join(left)}")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        now = time.perf_counter()
        self._sandbox_s += sum(now - t for t in self._born.values())
        try:
            await self.client.close()
        except Exception:
            pass
        return {"created": self._released + len(deleted | set(left)), "deleted": self._released + len(deleted),
                "swept": len(deleted - {sb.id for sb in tracked}), "errors": errors, "sandbox_seconds": self._sandbox_s}


# ---- Local fallback -------------------------------------------------------------------
class LocalSandbox(Sandbox):
    def __init__(self, root: Path) -> None:
        self.root = root
        self.id = f"local-{root.name}"
        self.repo_path = str(root / "repo")
        self.tools_path = str(root / "fanout_tools")
        self.python = f'"{sys.executable}"'

    def quote(self, s: str) -> str:
        return subprocess.list2cmdline([s]) if os.name == "nt" else _sh_quote(s)

    async def exec(self, cmd: str, timeout_s: int) -> tuple[int, str]:
        kwargs: dict[str, Any] = {"start_new_session": True} if os.name != "nt" else {}
        proc = await asyncio.create_subprocess_shell(
            cmd, cwd=self.repo_path, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env=_clean_env(), **kwargs  # no isolation here, so at least keep credentials away from this code
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            return proc.returncode or 0, out.decode(errors="replace")
        except asyncio.TimeoutError:
            try:
                if os.name != "nt":
                    os.killpg(proc.pid, 9)
                else:
                    # proc.kill() would only kill cmd.exe and leave the python child running
                    killer = await asyncio.create_subprocess_exec(
                        "taskkill", "/F", "/T", "/PID", str(proc.pid),
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                    await killer.wait()
            except ProcessLookupError:
                pass
            await proc.wait()
            return 124, f"[orchestrator] killed after {timeout_s}s timeout"

    async def write_files(self, files: dict[str, str]) -> None:
        for rel, content in files.items():
            dst = Path(self.repo_path) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content.encode())  # bytes: no newline translation on Windows


class LocalBackend(Backend):
    """Offline fallback. Runs real pytest in temp dirs and simulates sandbox boot latency."""

    name = "local"

    def __init__(self, cfg: Config, run_id: str) -> None:
        if not is_project_repo(Path(cfg.repo_dir)):
            raise PermissionError("fallback mode is not isolated, so it only runs repos inside this project")
        self.cfg = cfg
        self.born: list[float] = []
        self.base = Path(tempfile.mkdtemp(prefix=f"fanout-{run_id}-"))
        self.created: list[Path] = []

    async def prepare(self, repo_files: dict[str, str]) -> float:
        return 0.0

    async def provision(self, index: int | str, repo_files: dict[str, str]) -> tuple[Sandbox, str]:
        self.born.append(time.perf_counter())
        await asyncio.sleep(random.uniform(1.0, 2.2))  # simulated sandbox creation latency
        root = self.base / f"w{index}"
        self.created.append(root)
        box = LocalSandbox(root)
        await box.write_files(repo_files)
        (root / "fanout_tools").mkdir(parents=True, exist_ok=True)
        for name, source in TOOLS.items():
            (root / "fanout_tools" / name).write_text(source, encoding="utf-8")
        return box, "simulated"

    async def cleanup(self) -> dict[str, Any]:
        n = len(self.created)
        shutil.rmtree(self.base, ignore_errors=True)
        now = time.perf_counter()
        return {"created": n, "deleted": n, "swept": 0, "errors": [], "sandbox_seconds": sum(now - t for t in self.born)}


# ======================================================================================
# Worker: verify one candidate
# ======================================================================================
REPORTS = ROOT / "reports"
FALLBACK_BANNER = "Fallback mode: local, NOT isolated, simulated sandbox timing"
REGRESSION_DIR = "regression_checks"


def _push(st: WorkerState, emit: Emit, stage: str | None = None, **changes: Any) -> None:
    if stage:
        st.stage = stage
    for k, v in changes.items():
        setattr(st, k, v)
    emit({"type": "worker", "index": st.index, "state": st.to_dict()})


async def run_worker(
    st: WorkerState,
    hyp: Hypothesis,
    backend: Backend,
    cfg: Config,
    repo_files: dict[str, str],
    baseline_hashes: dict[str, str],
    adversarial: "asyncio.Task[AdversarialSuite | None] | None",
    emit: Emit,
    boxes: dict[int, Sandbox] | None = None,
    regression: str | None = None,
    expected_tests: int | None = None,
) -> None:
    """Verify one candidate. Status PASS means it passed every mandatory check; LLM edge cases never change that.

    `regression`: source of the repo's deterministic regression checks, if it has any.
    `expected_tests`: how many original tests the baseline ran, so a patch cannot pass by running fewer.
    If `boxes` is given, the sandbox is registered there for later judging.
    """
    def push(stage: str | None = None, **changes: Any) -> None:
        _push(st, emit, stage, **changes)

    def finish(status: str, reason: str) -> None:
        push(status, status=status, reason=reason)

    try:
        st.diff, st.diff_size = make_diff(repo_files, hyp)

        # integrity 1: static path check, before we spend a sandbox on it
        bad = check_patch_paths(hyp, cfg)
        if bad:
            st.cheat_reason, st.integrity_ok = bad, False
            return finish("REJECTED", bad)

        push("Provisioning Sandbox")
        t = time.perf_counter()
        box, mode = await backend.provision(st.index, repo_files)
        st.timings["provision"] = time.perf_counter() - t
        if boxes is not None:
            boxes[st.index] = box
        push(sandbox_id=box.id, provision_mode=mode, network_blocked=box.network_blocked)

        push("Applying Patch")
        t = time.perf_counter()
        await box.write_files({fp.path: fp.content for fp in hyp.patches})
        st.timings["apply"] = time.perf_counter() - t
        push()

        push("Running Pytest")
        t = time.perf_counter()
        code, out = await box.exec(cfg.test_cmd.format(python=box.python), cfg.command_timeout_s)
        st.timings["pytest"] = time.perf_counter() - t
        passed, failed, runtime = parse_pytest(out)
        push(pytest_exit_code=code, pytest_log=out[-8000:], pytest_runtime_s=runtime, timed_out=code == 124,
             tests_passed=passed, tests_total=max(passed + failed, expected_tests or 0))

        # integrity 2: hash protected files after the run, so tampering at import/runtime is caught too
        after = await box.protected_hashes(cfg)
        if after is None:
            return finish("ERROR", "could not verify test-file integrity")
        st.integrity_ok = after == baseline_hashes
        if not st.integrity_ok:
            changed = sorted(set(after.items()) ^ set(baseline_hashes.items()))
            st.cheat_reason = "protected test files changed: " + ", ".join(sorted({k for k, _ in changed}))
            return finish("REJECTED", st.cheat_reason)

        if code == 124:
            return finish("FAIL", "original tests timed out (possible infinite loop / deadlock)")
        if code != 0:
            return finish("FAIL", f"original tests failed: {passed}/{st.tests_total} passed" if st.tests_total
                          else f"pytest could not run the tests (exit code {code})")
        if not passed or passed < st.tests_total:  # exit code 0 alone is not proof that the tests ran
            return finish("FAIL", f"only {passed} of {st.tests_total} original tests ran to a pass")

        if regression:
            push("Regression Checks")
            t = time.perf_counter()
            await box.write_files({f"{REGRESSION_DIR}/test_regression.py": regression})
            code, out = await box.exec(f"{box.python} -m pytest -q -p no:cacheprovider {REGRESSION_DIR}", cfg.command_timeout_s)
            st.timings["regression"] = time.perf_counter() - t
            passed, _, _ = parse_pytest(out)
            total = len(re.findall(r"^def test_", regression, re.M))
            push(reg_passed=passed, reg_total=total, reg_log=out[-8000:], timed_out=code == 124)
            if code != 0 or passed < total:
                names = re.findall(r"^FAILED \S+::(\w+)", out, re.M)
                detail = "timed out" if code == 124 else f"{passed}/{total}" + (f" ({', '.join(names)})" if names else "")
                return finish("FAIL", f"passed the original tests, but failed the deterministic regression checks: {detail}")

        if adversarial is not None:
            push("Adversarial Check")
            suite = await adversarial
            if suite is None:
                st.adv_note = "LLM edge cases unavailable"
            else:
                t = time.perf_counter()
                await box.write_files({f"{cfg.adversarial_dir}/test_adversarial.py": suite.test_file})
                acode, aout = await box.exec(
                    f"{box.python} -m pytest -q -p no:cacheprovider {cfg.adversarial_dir}", cfg.command_timeout_s
                )
                st.timings["adversarial"] = time.perf_counter() - t
                passed, failed, _ = parse_pytest(aout)
                if acode in (0, 1) and passed + failed > 0:
                    push(adv_passed=passed, adv_total=passed + failed, adv_log=aout[-8000:])
                    if failed:
                        st.warnings.append(f"{failed} LLM-generated edge case(s) failed; generated tests can be wrong, so check the log")
                else:
                    push(adv_log=aout[-8000:], adv_note=f"LLM edge cases did not run cleanly (exit {acode})")

        finish("PASS", "passed all mandatory checks" if regression else "passed the current suite")
    except Exception as exc:  # one broken worker must never take down the others
        st.error = f"{type(exc).__name__}: {exc}"
        finish("ERROR", st.error)


def _runtime(s: WorkerState) -> float:
    return s.pytest_runtime_s if s.pytest_runtime_s is not None else s.timings.get("pytest", 1e9)


def rank(states: list[WorkerState]) -> list[int]:
    """Verified candidates ranked by LLM edge-case pass rate desc, pytest runtime asc, diff size asc."""
    alive = [s for s in states if s.status == "PASS"]
    alive.sort(key=lambda s: (-(s.adv_rate if s.adv_rate is not None else 0.0), _runtime(s), s.diff_size))
    return [s.index for s in alive]


def best_partial(states: list[WorkerState]) -> int | None:
    """The candidate that got furthest, for when nothing passed every mandatory check."""
    tried = [s for s in states if s.status == "FAIL" and s.tests_total]
    if not tried:
        return None
    return max(tried, key=lambda s: (bool(s.checks["original tests"]), (s.reg_passed or 0) / (s.reg_total or 1),
                                     (s.tests_passed or 0) / s.tests_total, -s.diff_size)).index


def selection_reason(states: list[WorkerState], order: list[int], partial: int | None) -> str:
    by_index = {s.index: s for s in states}
    if not order:
        if partial is None:
            return "No fully verified candidate: no patch got as far as running the original tests."
        p = by_index[partial]
        return (f"No fully verified candidate. Agent {partial + 1} got furthest, but failed: "
                + ", ".join(name for name, ok in p.checks.items() if ok is False) + ".")
    win = by_index[order[0]]
    if len(order) == 1:
        return f"Agent {win.index + 1} is the only candidate that passed all mandatory checks."
    second = by_index[order[1]]
    if (win.adv_rate or 0) != (second.adv_rate or 0):
        why = f"a better LLM edge-case result than the runner-up ({win.adv_passed or 0}/{win.adv_total or 0} vs {second.adv_passed or 0}/{second.adv_total or 0})"
    elif _runtime(win) != _runtime(second):
        why = (f"a faster pytest run than the runner-up ({_runtime(win):.2f}s vs {_runtime(second):.2f}s); "
               "the candidates are otherwise tied, and small timing differences are noise")
    else:
        why = f"a smaller diff than the runner-up ({win.diff_size} vs {second.diff_size} lines)"
    return f"{len(order)} candidates passed all mandatory checks. Agent {win.index + 1} ranks first because of {why}."


# ======================================================================================
# Pipeline
# ======================================================================================
async def build_adversarial(repo_files: dict[str, str], failure: str, emit: Emit, provider: str | None = None) -> AdversarialSuite | None:
    try:
        return await generate_adversarial_llm(repo_files, failure, provider)
    except Exception as exc:
        emit({"type": "log", "message": f"LLM edge cases unavailable: {exc}"})
        return None


async def execute_candidates(
    states: list[WorkerState],
    hyps: list[Hypothesis],
    backend: Backend,
    cfg: Config,
    repo_files: dict[str, str],
    baseline_hashes: dict[str, str],
    adv_task: "asyncio.Task[AdversarialSuite | None] | None",
    emit: Emit,
    boxes: dict[int, Sandbox] | None = None,
) -> float:
    """Verify ready-made candidates in parallel, one sandbox each (used by the benchmark). Returns base-setup
    seconds. Does not clean up: the caller owns the backend."""
    base_setup = await backend.prepare(repo_files)
    await asyncio.gather(
        *(run_worker(s, h, backend, cfg, repo_files, baseline_hashes, adv_task, emit, boxes) for s, h in zip(states, hyps)),
        return_exceptions=True,
    )
    return base_setup


async def think(st: WorkerState, provider: str, files: dict[str, str], failure: str, emit: Emit) -> Hypothesis | None:
    """Get this agent's hypothesis from its provider, or from FALLBACK_PROVIDER, credited to whoever really answered."""
    _push(st, emit, "Reasoning", provider=providers.DISPLAY[provider],
          provider_label=providers.get_provider(provider).label if providers.is_configured(provider) else providers.DISPLAY[provider])
    t0 = time.perf_counter()
    fallback = os.getenv("FALLBACK_PROVIDER", "").strip().lower()
    chain = [provider] + ([fallback] if fallback in providers.NAMES and fallback != provider else [])
    failures: list[str] = []
    for name in chain:
        try:
            hyp, rec = await propose(name, files, failure, st.hypothesis["category"])
        except ProviderError as exc:
            failures.append(f"{providers.DISPLAY[name]}: {exc}")
            continue
        st.timings["inference"] = time.perf_counter() - t0
        _push(st, emit, hypothesis=hyp.model_dump(exclude={"patches"}), provider=providers.DISPLAY[name],
              provider_label=providers.get_provider(name).label, model=rec.model, inference_s=rec.latency_s,
              input_tokens=rec.input_tokens, output_tokens=rec.output_tokens,
              provider_note=f"fallback: {providers.DISPLAY[name]} ({providers.DISPLAY[provider]} failed)" if failures else "",
              warnings=[f"provider failed: {f}" for f in failures])
        return hyp
    st.timings["inference"] = time.perf_counter() - t0
    _push(st, emit, "ERROR", status="ERROR", error="provider", reason="provider failed: " + "; ".join(failures))
    return None


async def reproduce_failure(cfg: Config, backend: Backend, repo: Path, repo_files: dict[str, str]) -> tuple[str, dict[str, Any]]:
    """Baseline pytest output. Order of preference: text the user supplied, a sandbox, this machine (fallback mode only)."""
    if cfg.failure_output.strip():
        text, info = cfg.failure_output, {"source": "supplied by the user, not re-run"}
    elif backend.name == "local":
        text = await asyncio.to_thread(capture_baseline_failure, repo, cfg.test_cmd)
        info = {"source": "local run (not isolated)"}
    else:
        t = time.perf_counter()
        box, mode = await backend.provision("baseline", repo_files)
        _, text = await box.exec(cfg.test_cmd.format(python=box.python), cfg.command_timeout_s)
        info = {"source": "Daytona sandbox", "sandbox_id": box.id, "provision_mode": mode, "seconds": time.perf_counter() - t}
        try:
            await backend.release(box)  # frees a slot for the agents
        except Exception:
            pass  # still tracked: cleanup() deletes it
    passed, failed, _ = parse_pytest(text)
    return text[-6000:], info | {"passed": passed, "failed": failed}


async def run_pipeline(cfg: Config, emit: Emit | None = None) -> RunReport:
    emit = emit or (lambda e: None)
    run_id = uuid.uuid4().hex[:8]
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    repo = Path(cfg.repo_dir).resolve()
    withheld: list[str] = []
    repo_files = read_repo(repo, withheld=withheld)
    if not repo_files:
        raise RuntimeError(f"no files found in {repo}")
    if withheld:
        emit({"type": "log", "message": f"Withheld {len(withheld)} secret, ignored or outside file(s) from uploads and prompts: "
              + ", ".join(withheld[:5])})
    baseline_hashes = local_protected_hashes(repo, cfg)
    regression = regression_suite(repo) if cfg.regression else None

    routing = list(cfg.agent_routing or agent_routing())[:cfg.num_workers]
    fallback = os.getenv("FALLBACK_PROVIDER", "").strip().lower()
    use_llm = cfg.hypothesis_source == "llm" and any(providers.is_configured(n) for n in [*routing, fallback] if n in providers.NAMES)
    if cfg.hypothesis_source == "llm" and not use_llm:
        emit({"type": "log", "message": "No LLM provider is configured: using canned demo patches"})
    canned = [] if use_llm else canned_hypotheses(repo, cfg.num_workers)

    backend: Backend = DaytonaBackend(cfg, run_id) if cfg.backend == "daytona" else LocalBackend(cfg, run_id)
    states: list[WorkerState] = []
    adv_task: asyncio.Task[AdversarialSuite | None] | None = None
    cleanup: dict[str, Any] = {}
    baseline: dict[str, Any] = {}
    base_setup = fanout_wall = 0.0
    with track_usage() as usage:
        try:
            emit({"type": "phase", "phase": "baseline", "message": "Reproducing the failure"
                  + (" in a Daytona sandbox" if backend.name == "daytona" and not cfg.failure_output.strip() else "")})
            failure, baseline = await reproduce_failure(cfg, backend, repo, repo_files)
            emit({"type": "baseline", "output": failure, "info": baseline})
            if not baseline["failed"]:
                emit({"type": "log", "message": "Warning: the baseline output shows no failing test"})
            # a patch must pass every test the baseline ran (only known if we ran it ourselves)
            expected = None if cfg.failure_output.strip() else (baseline["passed"] + baseline["failed"]) or None

            # LLM edge cases are generated while the agents work, so they add little latency
            if cfg.adversarial and use_llm:
                adv_task = asyncio.create_task(build_adversarial(repo_files, failure, emit))

            states = [WorkerState(index=i, hypothesis={"id": f"agent-{i + 1}", "category": c, "title": "", "rationale": ""})
                      for i, c in enumerate(CATEGORIES[:cfg.num_workers])]
            for st in states:
                _push(st, emit)
            t_fan = time.perf_counter()
            emit({"type": "phase", "phase": "fanout", "message": f"{len(states)} agents "
                  + ("proposing and testing patches" if use_llm else "testing canned demo patches") + f" in parallel ({backend.name})"})
            base_setup = await backend.prepare(repo_files)

            async def agent(st: WorkerState) -> None:
                if use_llm:
                    hyp = await think(st, routing[st.index], repo_files, failure, emit)
                    if hyp is None:
                        return
                else:
                    hyp = canned[st.index]
                    _push(st, emit, hypothesis=hyp.model_dump(exclude={"patches"}), provider_label="canned demo patch, no LLM")
                # each patch is tested as soon as it exists: a slow provider only delays its own card
                await run_worker(st, hyp, backend, cfg, repo_files, baseline_hashes, adv_task, emit,
                                 regression=regression, expected_tests=expected)

            for st, result in zip(states, await asyncio.gather(*(agent(st) for st in states), return_exceptions=True)):
                if isinstance(result, BaseException):
                    _push(st, emit, "ERROR", status="ERROR", error=str(result), reason=f"{type(result).__name__}: {result}")
            fanout_wall = time.perf_counter() - t_fan
        finally:
            if adv_task and not adv_task.done():
                adv_task.cancel()
            emit({"type": "phase", "phase": "cleanup", "message": "Deleting sandboxes"})
            cleanup = await finish_even_if_cancelled(backend.cleanup())

        edge_source = "off"
        if adv_task is not None:
            edge_source = "llm" if any(s.adv_total for s in states) else "generated or requested, but not used"
        order = rank(states)
        partial = None if order else best_partial(states)
        blocked = [s.network_blocked for s in states if s.network_blocked is not None]
        report = RunReport(
            run_id=run_id,
            backend=backend.name,
            hypothesis_source="llm" if use_llm else "canned",
            adversarial_source=edge_source,
            hypothesis_time_s=max((s.timings.get("inference", 0.0) for s in states), default=0.0),
            fanout_wall_clock_s=fanout_wall,
            sequential_estimate_s=base_setup + sum(s.total_time for s in states),
            base_setup_s=base_setup,
            workers=[s.to_dict() for s in states],
            ranking=order,
            winner=order[0] if order else None,
            cleanup=cleanup,
            selection_reason=selection_reason(states, order, partial),
            best_partial=partial,
            baseline=baseline,
            routing=routing if use_llm else [],
            provider_stats=usage.by_provider(),
            network_blocked=all(blocked) if blocked else None,
            started_at=started_at,
        )
        emit({"type": "done", "report": asdict(report) | {"speedup": report.speedup}})

        if cfg.reports_dir is not None:
            import fix_report

            emit({"type": "phase", "phase": "report", "message": "Writing the fix report"})
            text, source = await fix_report.write(asdict(report) | {"speedup": report.speedup}, use_llm)
            report.provider_stats = usage.by_provider()  # now includes the report call
            path = fix_report.save(cfg.reports_dir, asdict(report) | {"speedup": report.speedup}, text)
            emit({"type": "fix_report", "markdown": text, "source": source, "path": str(path), "provider_stats": report.provider_stats})
            emit({"type": "phase", "phase": "done", "message": "Done"})
    return report


# ======================================================================================
# CLI: python orchestrator.py [--local] [--canned] [--failure-file FILE]
# ======================================================================================
def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Parallel fan-out debugging agent")
    ap.add_argument("--repo", default=str(ROOT / "demo_repo"))
    ap.add_argument("--local", action="store_true", help="Fallback mode: local, NOT isolated (project repos only)")
    ap.add_argument("--canned", action="store_true", help="use canned demo hypotheses (no LLM)")
    ap.add_argument("--fork", action="store_true", help="provision one base sandbox and fork it")
    ap.add_argument("--failure-file", type=Path, help="existing pytest output: skips reproducing the failure")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    cfg = Config(repo_dir=Path(args.repo), backend="local" if args.local else "daytona",
                 hypothesis_source="canned" if args.canned else "llm", reports_dir=REPORTS,
                 failure_output=args.failure_file.read_text(encoding="utf-8") if args.failure_file else "")
    if args.fork:
        cfg.use_fork = True
    if args.local:
        print(FALLBACK_BANNER)

    def log(e: dict[str, Any]) -> None:
        if e["type"] == "worker":
            s = e["state"]
            print(f"  [agent {s['index'] + 1}] {s['stage']:<22} {s['provider_label'][:44]:<44} {s['hypothesis']['title'][:50]}  {s['reason']}")
        elif e["type"] in ("phase", "log"):
            print(f"== {e['message']}")

    r = asyncio.run(run_pipeline(cfg, log))
    print(f"\nwall-clock {r.fanout_wall_clock_s:.1f}s vs sequential {r.sequential_estimate_s:.1f}s "
          f"({r.speedup:.1f}x) | ranking {r.ranking} | winner {r.winner} | cleanup {r.cleanup}")
    print(r.selection_reason)
    for row in r.provider_stats:
        print(f"  {row['provider']} {row['model']}: {row['calls']} calls, {row['failed']} failed, "
              f"{row['input_tokens']}+{row['output_tokens']} tokens, mean {row['mean_latency_s']:.1f}s")
    if r.winner is not None:
        print(r.workers[r.winner]["diff"])


if __name__ == "__main__":
    _cli()
