"""Behaviour of the harness itself: isolation, reset, judging order, caps, error handling, LLM and Daytona calls."""

import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest

import orchestrator as orch
import providers
from benchmarks import judge, run, strategies, suite

BUGS = suite.all_bug_ids()


def settings(tmp_path, backend="local"):
    return run.Settings(backend=backend, mock=True, out=tmp_path, model="mock")


# ---------------------------------------------------------------- hidden-suite isolation
@pytest.mark.parametrize("bug_id", BUGS)
def test_no_prompt_or_upload_contains_hidden_or_answer_material(bug_id, monkeypatch):
    bug = suite.load_bug(bug_id)
    prompts = []

    async def spy(name, prompt, schema, validate, max_tokens, temperature=None):
        prompts.append(prompt)
        one = {"id": "h", "category": "c", "title": "t", "rationale": "r", "patches": [{"path": "x.py", "content": ""}]}
        tests = {"descriptions": [], "test_file": "def test_x(): pass"}
        return validate(tests if schema is orch.ADVERSARIAL_SCHEMA else one), providers.CallRecord(name, "m")

    monkeypatch.setattr(providers, "call_structured", spy)
    monkeypatch.setattr(strategies, "call_structured", spy)
    files = orch.read_repo(bug.repo)
    source = strategies.LLMSource(files, "FAILED tests/test_x.py")
    history = [orch.WorkerState(index=0, hypothesis={"title": "first try"}, reason="pytest exit code 1", pytest_log="tail")]

    async def all_prompts():
        await source.diverse()
        await source.independent()
        await source.attempt(history)
        await orch.generate_adversarial_llm(files, "failure", "qwen")

    asyncio.run(all_prompts())
    assert len(prompts) == 7  # 4 categories, independent, retry, edge cases

    hidden = "\n".join(suite.load_hidden(bug).values())
    visible = "\n".join(files.values())
    secret = {line.strip() for line in hidden.splitlines() if len(line.strip()) > 25} - {l.strip() for l in visible.splitlines()}
    assert len(secret) > 5
    for text in (*prompts, visible):
        assert not [line for line in secret if line in text]
        assert bug.description not in text and bug.title not in text
    assert not any("hidden" in path or "candidates" in path for path in files)


def test_judge_refuses_an_unlocked_outcome():
    with pytest.raises(AssertionError, match="locked"):
        asyncio.run(judge.judge(strategies.Outcome(), suite.load_bug(BUGS[0]), orch.Config()))


@pytest.mark.parametrize("config", list(strategies.CONFIGS))
def test_hidden_tests_are_read_only_after_the_choice(config, monkeypatch, tmp_path, fast_local):
    events = []
    lock, load = strategies.Outcome.lock, suite.load_hidden
    monkeypatch.setattr(strategies.Outcome, "lock", lambda self, *a: (events.append("lock"), lock(self, *a))[1])
    monkeypatch.setattr(suite, "load_hidden", lambda bug: (events.append("hidden"), load(bug))[1])
    row = asyncio.run(run.run_once(config, suite.load_bug("easy_pagination"), 0, "failure", settings(tmp_path)))
    assert row["error"] is None and events == ["lock", "hidden"]


# ---------------------------------------------------------------- strategy A: reset and feedback
def test_reset_restores_the_pristine_repo(tmp_path):
    files = {"pkg/a.py": "A = 1\n", "tests/test_a.py": "def test(): pass\n"}

    async def scenario():
        box = orch.LocalSandbox(tmp_path)
        await box.write_files(files)
        for name, source in orch.TOOLS.items():
            (tmp_path / "fanout_tools").mkdir(exist_ok=True)
            (tmp_path / "fanout_tools" / name).write_text(source)
        before = await box.repo_hashes()
        await box.write_files({"pkg/a.py": "A = 2\n", "pkg/new/deep.py": "", "pkg/__pycache__/a.pyc": "stale"})
        assert await box.repo_hashes() != before
        await strategies.reset_repo(box, files)
        assert await box.repo_hashes() == before
        assert not (tmp_path / "repo/pkg/new").exists() and not (tmp_path / "repo/pkg/__pycache__").exists()

    asyncio.run(scenario())


def test_failed_reset_is_detected():
    class StuckBox:
        async def repo_hashes(self, wipe=False):
            return {"leftover.py": "x"}

    with pytest.raises(RuntimeError, match="reset failed"):
        asyncio.run(strategies.reset_repo(StuckBox(), {"a.py": ""}))


def test_sequential_uses_one_sandbox_and_stops_at_first_visible_pass(fast_local):
    bug = suite.load_bug("easy_pagination")
    pool = {c.name: c for c in suite.load_candidates(bug)}
    order, seen = ["wrong_coerce", "wrong_extra_page", "correct", "wrong_snapshot"], []

    class Scripted:
        use_llm = False

        async def attempt(self, history):
            seen.append([s.hypothesis["title"] for s in history])
            return pool[order[len(history)]].hypothesis()

    async def scenario():
        cfg = orch.Config(repo_dir=bug.repo, failure_output="f", backend="local", adversarial=False)
        backend = strategies.MeteredBackend(orch.LocalBackend(cfg, "t"), cfg)
        try:
            return await strategies.run_strategy("A", bug, cfg, Scripted(), backend), backend
        finally:
            await backend.cleanup()

    out, backend = asyncio.run(scenario())
    assert [s.status for s in out.states] == ["FAIL", "FAIL", "PASS"] and out.chosen == 2
    assert len(backend.started) == 1 and len({id(b) for b in out.boxes.values()}) == 1
    assert seen[2] == ["[mock] wrong_coerce", "[mock] wrong_extra_page"]


def test_feedback_prompt_contains_previous_patch_and_pytest_tail():
    st = orch.WorkerState(index=0, hypothesis={"title": "Wrong guess"}, reason="pytest exit code 1",
                          diff="-old\n+new", pytest_log="E   assert 1 == 2")
    prompt = strategies.single_prompt({"a.py": "x"}, "boom", [st])
    assert all(part in prompt for part in ("Wrong guess", "+new", "assert 1 == 2"))
    assert "Previous attempts" not in strategies.single_prompt({"a.py": "x"}, "boom")


# ---------------------------------------------------------------- C is run_pipeline without the regression checks
def test_strategy_c_matches_run_pipeline(fast_local, tmp_path):
    async def both():
        return await asyncio.gather(
            run.run_once("C", suite.load_bug("race_inventory"), 0, "failure", settings(tmp_path)),
            orch.run_pipeline(orch.Config(backend="local", hypothesis_source="canned", failure_output="failure", regression=False)))

    row, rep = asyncio.run(both())
    # canned runs have no LLM edge cases, so the pipeline cannot separate these two; the mock benchmark can
    assert sorted(rep.ranking) == [1, 3] == row["ranking"]
    assert [w["status"] for w in rep.workers] == [c["status"] for c in row["candidates"]]
    assert row["chosen_correct"] and [c["hidden_pass"] for c in row["candidates"]] == [None, True, None, False]


# ---------------------------------------------------------------- batch robustness
def test_one_failing_run_does_not_abort_the_batch(monkeypatch, tmp_path, fast_local):
    real = strategies.run_strategy

    async def flaky(config, *args):
        if config == "B":
            raise ConnectionError("sandbox API down")
        return await real(config, *args)

    monkeypatch.setattr(run, "run_strategy", flaky)
    jobs = [(c, "easy_pagination", 0) for c in "BAD"]
    errors = asyncio.run(run.run_batch(jobs, {"easy_pagination": "f"}, settings(tmp_path), 8, 2))
    rows = {r["config"]: r for r in run.read_rows(tmp_path / "raw.jsonl")}
    assert errors == 1 and set(rows) == set("ABD")
    assert "sandbox API down" in rows["B"]["error"] and rows["A"]["error"] is None
    assert all(r["label"] == run.MOCK_LABEL for r in rows.values())


def test_api_failure_is_an_error_but_unusable_answers_count_as_a_failed_run(fast_local):
    bug = suite.load_bug("easy_pagination")

    def outcome(config, exc):
        class Broken:
            use_llm = False

            async def diverse(self):
                raise exc

            async def independent(self):
                raise exc

            async def attempt(self, history):
                raise exc

        async def scenario():
            cfg = orch.Config(repo_dir=bug.repo, failure_output="f", backend="local")
            backend = orch.LocalBackend(cfg, "t")
            try:
                return await strategies.run_strategy(config, bug, cfg, Broken(), backend)
            finally:
                await backend.cleanup()

        return asyncio.run(scenario())

    for config in strategies.CONFIGS:
        out = outcome(config, providers.UnusableAnswer("not JSON"))
        assert out.locked and out.chosen is None and "not JSON" in out.strategy_error
        with pytest.raises(ConnectionError):
            outcome(config, ConnectionError("429"))


def test_sandbox_cap_is_never_exceeded():
    live = peak = 0

    async def scenario():
        nonlocal live, peak
        slots = run.SandboxSlots(8)

        async def one(n):
            nonlocal live, peak
            async with slots.take(n):
                live += n
                peak = max(peak, live)
                await asyncio.sleep(0.002)
                live -= n

        await asyncio.gather(*(one(n) for n in [4, 1, 4, 4, 1, 1, 4, 1, 4, 4]))

    asyncio.run(scenario())
    assert live == 0 and 4 < peak <= 8


def test_runaway_command_is_killed(tmp_path):
    async def scenario():
        box = orch.LocalSandbox(tmp_path)
        await box.write_files({"loop.py": "while True: pass\n"})
        return await asyncio.wait_for(box.exec(f"{box.python} loop.py", 1), 15)

    assert asyncio.run(scenario())[0] == 124


# ---------------------------------------------------------------- LLM request shape and usage
def test_anthropic_request_is_valid_for_current_models_and_usage_is_counted(monkeypatch):
    import anthropic

    sent = []

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def get_final_message(self):
            return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=100, output_tokens=20),
                                   content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text='{"ok": 1}')])

    signature = inspect.signature(anthropic.AsyncAnthropic(api_key="test").messages.stream)

    class Client:
        def __init__(self, **kwargs):
            pass

        messages = SimpleNamespace(stream=lambda **kw: (signature.bind(**kw), sent.append(kw), Stream())[2])  # rejects unknown arguments

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(anthropic, "AsyncAnthropic", Client)

    async def scenario():
        with orch.track_usage() as usage:
            # child tasks must report into the same accumulator
            await asyncio.gather(*(asyncio.create_task(providers.call_structured("anthropic", "p", orch.HYPOTHESIS_SCHEMA, dict, 10, 1.0)) for _ in range(3)))
        return usage

    usage = asyncio.run(scenario())
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (3, 300, 60)
    assert not {"temperature", "tool_choice", "tools"} & set(sent[0])  # all rejected with a 400 by current models
    schema = sent[0]["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["patches"]["items"]["additionalProperties"] is False


# ---------------------------------------------------------------- Daytona path, with a fake client
class FakeDaytona:
    """In-memory Daytona: records sandboxes and answers each command with canned output."""

    live: dict = {}

    def __init__(self, config=None):
        pass

    async def create(self, params, timeout=None):
        files = {}

        async def upload(items):
            files.update({f.destination: f.source.decode() for f in items})

        async def execute(cmd, cwd=None, timeout=None):
            if "hash_protected" in cmd:
                cfg = orch.Config()
                repo = {p.split("/repo/")[1]: c for p, c in files.items() if "/repo/" in p}
                hashes = {p: orch.hashlib.sha256(c.encode()).hexdigest() for p, c in repo.items() if p.split("/")[0] in cfg.protected_dirs}
                return SimpleNamespace(exit_code=0, result="__HASHES__" + json.dumps(hashes))
            return SimpleNamespace(exit_code=0, result="5 passed in 0.10s")

        async def workdir():
            return "/home/daytona"

        sb = SimpleNamespace(id=params.name, labels=params.labels, get_work_dir=workdir,
                             process=SimpleNamespace(exec=execute), fs=SimpleNamespace(upload_files=upload))
        self.live[sb.id] = sb
        return sb

    async def delete(self, sb, timeout=None):
        self.live.pop(sb.id, None)

    async def list(self, query):
        for sb in list(self.live.values()):
            if all(sb.labels.get(k) == v for k, v in query.labels.items()):
                yield sb

    async def close(self):
        pass


@pytest.mark.skipif(not orch.DAYTONA_AVAILABLE, reason="daytona-sdk not installed")
def test_daytona_run_cleans_up_and_leak_check_sees_only_our_sandboxes(monkeypatch, tmp_path):
    monkeypatch.setenv("DAYTONA_API_KEY", "test")
    monkeypatch.setattr(orch, "AsyncDaytona", FakeDaytona)
    FakeDaytona.live = {}
    conf = settings(tmp_path, backend="daytona")

    async def scenario():
        row = await run.run_once("C", suite.load_bug("easy_pagination"), 0, "f", conf)
        clean = await run.leaked_sandboxes(conf.run_ids, wait_s=0)
        for name, run_id in (("leak", conf.run_ids[0]), ("someone-else", "other")):
            FakeDaytona.live[name] = SimpleNamespace(id=name, labels={"app": "fanout-debugger", "fanout_run": run_id})
        return row, clean, await run.leaked_sandboxes(conf.run_ids, wait_s=0)

    row, clean, leaks = asyncio.run(scenario())
    assert row["error"] is None and row["chosen_correct"] and len(row["candidates"]) == 4
    assert clean == [] and leaks == ["leak"]


@pytest.mark.skipif(not orch.DAYTONA_AVAILABLE, reason="daytona-sdk not installed")
def test_daytona_sandboxes_are_deleted_when_judging_crashes(monkeypatch, tmp_path):
    async def boom(*args):
        raise RuntimeError("judge exploded")

    monkeypatch.setenv("DAYTONA_API_KEY", "test")
    monkeypatch.setattr(orch, "AsyncDaytona", FakeDaytona)
    monkeypatch.setattr(run, "judge", boom)
    FakeDaytona.live = {}
    row = asyncio.run(run.run_once("D", suite.load_bug("easy_pagination"), 0, "f", settings(tmp_path, "daytona")))
    assert "judge exploded" in row["error"] and FakeDaytona.live == {}
