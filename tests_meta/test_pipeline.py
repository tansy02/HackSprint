"""Security rules, provider behaviour, attribution and verification semantics. Offline: fake Daytona, local HTTP model server."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import fix_report
import orchestrator as orch
import providers
from test_harness import FakeDaytona

CANNED = orch.canned_hypotheses(orch.ROOT / "demo_repo", 4)


# ---------------------------------------------------------------- a model server that speaks the OpenAI protocol
class ModelServer:
    """Answers with `reply(body) -> (status, text)`, and records every request."""

    def __init__(self, reply):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                status, text = reply(body)
                data = ({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
                        if status == 200 else {"error": {"message": text}})
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def serve(monkeypatch):
    servers = []

    def start(name, reply):
        server = ModelServer(reply)
        servers.append(server)
        monkeypatch.setenv(f"{name.upper()}_BASE_URL", server.url)
        monkeypatch.setenv(f"{name.upper()}_MODEL", f"{name}-model")
        monkeypatch.setenv(f"{name.upper()}_API_KEY", "test")
        return server

    monkeypatch.setattr(providers, "BACKOFF_S", 0.0)
    yield start
    for s in servers:
        s.http.shutdown()
        s.http.server_close()


def ask(schema=None, name="qwen"):
    return asyncio.run(providers.call_structured(name, "q", schema or {"type": "object"}, lambda d: int(d["answer"])))


def agent_reply(body):
    """Plays every role: an agent returns the canned patch of its category, plus edge cases and report prose."""
    prompt = body["messages"][1]["content"]
    for hyp in CANNED:
        if f"Your category: {hyp.category}" in prompt:
            return 200, hyp.model_dump_json()
    if "pull request" in prompt:
        return 200, json.dumps({"summary": "s", "root_cause": "<img src=x> cause", "rejected": [{"agent": 1, "why": "its log"}]})
    return 200, json.dumps({"descriptions": ["d"], "test_file": "def test_ok():\n    pass\n\n\ndef test_bad():\n    assert False\n"})


# ---------------------------------------------------------------- providers
@pytest.mark.parametrize("text", ['{"answer": 1}', 'Sure!\n```json\n{"answer": 1}\n```', '<think>{"answer": 9}</think> {"answer": 1} done',
                                  'code {x} then {"answer": 1}'])
def test_extract_json(text):
    assert providers.extract_json(text) == {"answer": 1}


@pytest.mark.parametrize("text", ["```python\nx = '\\\\n'\n```", "x = '\\\\n'\n", "```python\\nx = 1\\n```", "x = 1\\ny = \\\"a\\\""])
def test_unwrap_source(text):
    clean = orch.unwrap_source(text)
    compile(clean, "x", "exec")
    assert "```" not in clean
    assert orch.unwrap_source(clean) == clean


def test_unwrap_source_leaves_normal_files_alone():
    for source in (p.read_text(encoding="utf-8") for p in (orch.ROOT / "demo_repo").rglob("*.py")):
        assert orch.unwrap_source(source) == source


def test_rejected_json_mode_falls_back_to_plain_text(serve):
    server = serve("qwen", lambda b: (400, "response_format unsupported") if "response_format" in b else (200, 'ok: {"answer": 42}'))
    value, rec = ask()
    assert value == 42 and rec.json_mode is False and (rec.provider, rec.model) == ("qwen", "qwen-model")
    assert (rec.input_tokens, rec.output_tokens) == (100, 20) and rec.latency_s > 0
    assert len(server.requests) == 2


def test_malformed_answer_gets_one_retry_with_the_error(serve):
    server = serve("qwen", lambda b: (200, '{"answer": "not a number"}' if len(b["messages"]) == 2 else '{"answer": 7}'))
    assert ask()[0] == 7
    assert "not a number" in server.requests[1]["messages"][-1]["content"]
    always_bad = serve("qwen", lambda b: (200, "no json here"))
    with pytest.raises(providers.UnusableAnswer):
        ask()
    assert len(always_bad.requests) == 2


def test_rate_limits_are_retried_twice_but_an_empty_balance_is_not(serve):
    limited = serve("qwen", lambda b: (429, "slow down"))
    with pytest.raises(providers.ProviderUnavailable, match="429"):
        ask()
    assert len(limited.requests) == 3
    broke = serve("qwen", lambda b: (429, "You have no credits remaining"))
    with pytest.raises(providers.ProviderUnavailable, match="credits"):
        ask()
    assert len(broke.requests) == 1


def test_default_routing_and_override(monkeypatch):
    monkeypatch.setenv("NOSANA_BASE_URL", "http://x")
    monkeypatch.setenv("NOSANA_MODEL", "m")
    assert orch.agent_routing() == ["nosana", "qwen", "nosana", "qwen"]
    assert providers.get_provider("nosana").label == "m · hosted on Nosana"
    monkeypatch.setenv("AGENT_ROUTING", "qwen, qwen,qwen,qwen")
    assert orch.agent_routing() == ["qwen"] * 4
    monkeypatch.setenv("AGENT_ROUTING", "qwen,typo")
    with pytest.raises(ValueError, match="AGENT_ROUTING"):
        orch.agent_routing()


# ---------------------------------------------------------------- whole pipeline, models over HTTP
def test_full_run_credits_each_provider_and_gates_on_regression(serve, fast_local, tmp_path):
    qwen, nosana = serve("qwen", agent_reply), serve("nosana", agent_reply)
    rep = asyncio.run(orch.run_pipeline(orch.Config(backend="local", reports_dir=tmp_path)))
    by = rep.workers
    assert [w["provider"] for w in by] == ["Nosana", "Qwen Cloud", "Nosana", "Qwen Cloud"]
    assert [w["status"] for w in by] == ["FAIL", "PASS", "FAIL", "FAIL"] and rep.winner == 1
    assert "failed the deterministic regression checks: 2/3 (test_regression_unknown_sku" in by[3]["reason"]
    assert (by[1]["reg_passed"], by[1]["adv_passed"], by[1]["adv_total"]) == (3, 1, 2)  # a failed LLM test only warns
    assert "1 LLM-generated edge case(s) failed" in by[1]["warnings"][0]
    assert len(nosana.requests) == 2 and len(qwen.requests) == 4  # 2 agents + edge cases + report
    assert {r["provider"]: r["calls"] for r in rep.provider_stats} == {"Nosana": 2, "Qwen Cloud": 4}
    text = (tmp_path / f"{rep.run_id}.md").read_text(encoding="utf-8")
    assert "<img" not in text and "Agent 1" in text and "its log" in text and orch.FALLBACK_BANNER in text
    assert fix_report.last_good_run(tmp_path) is None  # a local run is never offered as a live replay


@pytest.mark.parametrize("fallback", [False, True])
def test_failed_provider_is_never_credited(serve, fast_local, monkeypatch, fallback):
    serve("qwen", agent_reply)  # Nosana is not configured at all
    if fallback:
        monkeypatch.setenv("FALLBACK_PROVIDER", "qwen")
    rep = asyncio.run(orch.run_pipeline(orch.Config(backend="local", adversarial=False)))
    first = rep.workers[0]
    assert rep.winner == 1
    if fallback:
        assert first["provider"] == "Qwen Cloud" and first["provider_note"] == "fallback: Qwen Cloud (Nosana failed)"
        assert first["status"] == "FAIL" and "NOSANA_BASE_URL" in first["warnings"][0]
    else:
        assert first["status"] == "ERROR" and first["reason"].startswith("provider failed: Nosana")
        assert first["sandbox_id"] is None


# ---------------------------------------------------------------- verification semantics
def st(i, status="FAIL", tests=(6, 6), reg=(None, None), runtime=1.0):
    return orch.WorkerState(index=i, hypothesis={}, status=status, tests_passed=tests[0], tests_total=tests[1], pytest_exit_code=0 if tests[0] == tests[1] else 1,
                            reg_passed=reg[0], reg_total=reg[1], integrity_ok=True, pytest_runtime_s=runtime)


def test_no_verified_candidate_names_the_best_partial_and_its_failed_checks():
    states = [st(0, tests=(3, 6)), st(1, reg=(2, 3)), st(2, tests=(5, 6)), st(3, "ERROR", tests=(None, None))]
    assert orch.rank(states) == [] and orch.best_partial(states) == 1
    assert orch.selection_reason(states, [], 1).endswith("but failed: regression checks.")
    assert orch.best_partial([states[3]]) is None


def test_patch_that_runs_fewer_tests_is_not_verified(tmp_path):
    class Box(orch.LocalSandbox):
        async def exec(self, cmd, timeout_s):
            return 0, "1 passed in 0.1s"

        async def protected_hashes(self, cfg):
            return {}

    class Backend:
        async def provision(self, index, files):
            return Box(tmp_path), "test"

    state = orch.WorkerState(index=0, hypothesis={})
    hyp = orch.Hypothesis(id="h", category="c", title="t", rationale="r", patches=[orch.FilePatch(path="a.py", content="x = 1")])
    asyncio.run(orch.run_worker(state, hyp, Backend(), orch.Config(), {"a.py": ""}, {}, None, lambda e: None, expected_tests=6))
    assert state.status == "FAIL" and "1 of 6" in state.reason


# ---------------------------------------------------------------- secrets
def test_read_repo_withholds_secrets(tmp_path):
    secret_names = [".env", ".env.local", "server.pem", "a.key", "id_rsa", "id_rsa.pub", "x.p12", "x.pfx", ".npmrc", ".pypirc", ".netrc",
                    "credentials.json", "Secrets.yaml", ".aws/config", ".ssh/known_hosts", ".git/config", "pkg/.env.prod"]
    secret_text = {"aws.py": "K = 'AKIA" + "A" * 16 + "'", "llm.py": "k = 'sk-" + "a" * 30 + "'", "gh.py": "t = 'ghp_" + "b" * 36 + "'",
                   "pk.txt": "-----BEGIN RSA PRIVATE KEY-----"}
    normal = {"app.py": "task-list = 'risk-based'", "pkg/mod.py": "x = 1", ".gitignore": "ignored/\n*.log\n"}
    for name, text in {**dict.fromkeys([*secret_names, "ignored/a.py", "run.log"], "x"), **secret_text, **normal}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    withheld = []
    assert set(orch.read_repo(tmp_path, withheld=withheld)) == set(normal)
    assert {"aws.py", "llm.py", "gh.py", "pk.txt", "ignored/a.py", "run.log", "pkg/.env.prod"} <= set(withheld)
    assert "AKIA" not in orch.redact("key AKIA" + "A" * 16)


def test_fallback_mode_refuses_repos_outside_this_project(tmp_path):
    with pytest.raises(PermissionError):
        orch.capture_baseline_failure(tmp_path, "{python} -V")
    with pytest.raises(PermissionError):
        orch.LocalBackend(orch.Config(repo_dir=tmp_path), "x")


# ---------------------------------------------------------------- Daytona rules, with a fake client
class Recorder(FakeDaytona):
    params: list = []
    refuse_first_delete = False

    async def create(self, params, timeout=None):
        self.params.append(params)
        return await super().create(params, timeout)

    async def delete(self, sb, timeout=None):
        if Recorder.refuse_first_delete and sb.id not in self.refused:
            self.refused.add(sb.id)
            raise ConnectionError("502")
        await super().delete(sb, timeout)


@pytest.fixture
def fake_daytona(monkeypatch):
    if not orch.DAYTONA_AVAILABLE:
        pytest.skip("daytona-sdk not installed")

    def never(*args, **kwargs):
        raise AssertionError("repo code must not run on this machine in live mode")

    monkeypatch.setenv("DAYTONA_API_KEY", "test")
    monkeypatch.setattr(orch, "AsyncDaytona", Recorder)
    monkeypatch.setattr(orch, "capture_baseline_failure", never)
    monkeypatch.setattr(orch.subprocess, "run", never)
    Recorder.live, Recorder.params, Recorder.refused, Recorder.refuse_first_delete = {}, [], set(), False
    return Recorder


@pytest.mark.parametrize("snapshot", [None, "snap"])
def test_live_mode_runs_everything_in_sandboxes_without_credentials(fake_daytona, snapshot):
    rep = asyncio.run(orch.run_pipeline(orch.Config(hypothesis_source="canned", snapshot=snapshot)))
    assert len(fake_daytona.params) == 5 and fake_daytona.live == {}  # baseline + 4 agents
    assert rep.baseline["source"] == "Daytona sandbox"
    assert (rep.cleanup["created"], rep.cleanup["deleted"]) == (5, 5) and rep.cleanup["sandbox_seconds"] > 0
    for p in fake_daytona.params:
        assert not p.env_vars and not p.secrets and p.ephemeral
        assert bool(p.network_block_all) is bool(snapshot)
        assert p.labels["app"] == "fanout-debugger" and p.labels["fanout_run"] == rep.run_id


def test_supplied_failure_output_executes_no_baseline(fake_daytona):
    rep = asyncio.run(orch.run_pipeline(orch.Config(hypothesis_source="canned", failure_output="1 failed, 5 passed in 0.1s")))
    assert len(fake_daytona.params) == 4 and "supplied" in rep.baseline["source"]


def test_failed_deletes_are_retried_until_nothing_is_listed(fake_daytona):
    fake_daytona.refuse_first_delete = True
    rep = asyncio.run(orch.run_pipeline(orch.Config(hypothesis_source="canned")))
    assert fake_daytona.live == {} and rep.cleanup["errors"] == [] and rep.cleanup["deleted"] == 5


def test_cancelled_run_still_deletes_its_sandboxes(fake_daytona, monkeypatch):
    async def scenario():
        started = asyncio.Event()

        async def stuck(state, hyp, backend, cfg, files, *args, **kwargs):
            await backend.provision(state.index, files)
            if len(fake_daytona.live) == 5:
                started.set()
            await asyncio.sleep(60)

        fake_daytona.live["other"] = SimpleNamespace(id="other", labels={"app": "fanout-debugger", "fanout_run": "other"})
        monkeypatch.setattr(orch, "run_worker", stuck)
        task = asyncio.create_task(orch.run_pipeline(orch.Config(hypothesis_source="canned", failure_output="1 failed")))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert set(fake_daytona.live) == {"other"}  # ours are gone, another run's sandbox is left alone


def test_cleanup_finishes_when_cancelled_midway():
    done = []

    async def scenario():
        async def cleanup():
            await asyncio.sleep(0.05)
            done.append(True)

        task = asyncio.create_task(orch.finish_even_if_cancelled(cleanup()))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert done == [True]


# ---------------------------------------------------------------- replay
def test_only_verified_live_runs_are_replayed(tmp_path):
    for name, backend, source, winner in (("a", "daytona", "llm", 1), ("b", "local", "llm", 1), ("c", "daytona", "canned", 1), ("d", "daytona", "llm", None)):
        fix_report.save(tmp_path, {"run_id": name, "backend": backend, "hypothesis_source": source, "winner": winner}, "text")
    assert fix_report.last_good_run(tmp_path)["run_id"] == "a"


def test_reload_env_applies_edits_but_respects_the_shell(monkeypatch):
    env = {}
    monkeypatch.setattr(orch, "dotenv_values", lambda path: env)
    monkeypatch.setattr(orch, "_from_dotenv", {})
    monkeypatch.setenv("NOSANA_MODEL", "from-shell")
    monkeypatch.setenv("NOSANA_BASE_URL", "")
    env.update(NOSANA_BASE_URL="http://x", NOSANA_MODEL="from-file")
    orch.reload_env()
    assert (orch.os.environ["NOSANA_BASE_URL"], orch.os.environ["NOSANA_MODEL"]) == ("http://x", "from-shell")
    env.clear()
    orch.reload_env()
    assert "NOSANA_BASE_URL" not in orch.os.environ
