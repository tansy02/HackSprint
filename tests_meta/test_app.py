"""The real app.py, driven through Streamlit's test runner: fake Daytona, models over local HTTP."""

import pytest
from streamlit.testing.v1 import AppTest

import orchestrator as orch
from test_pipeline import agent_reply, fake_daytona, serve  # noqa: F401  (fixtures)


@pytest.fixture
def app(monkeypatch, tmp_path, fake_daytona):  # noqa: F811
    monkeypatch.setattr(orch, "dotenv_values", lambda path: {})  # the developer's .env must not leak in
    monkeypatch.setattr(orch, "_from_dotenv", {})
    monkeypatch.setattr(orch, "REPORTS", tmp_path)
    return AppTest.from_file(str(orch.ROOT / "app.py"), default_timeout=60)


def cards(at):
    return [m.value for m in at.markdown if m.value.startswith('<div class="card')]


def test_live_run_then_lost_nosana_then_replay(app, serve, monkeypatch):  # noqa: F811
    serve("qwen", agent_reply)
    serve("nosana", agent_reply)
    at = app.run()
    assert at.radio[0].value.startswith("Live") and not at.exception

    # 1. live: every card credits the model and host that really answered, and nothing is labelled canned
    at.button[0].click().run()
    assert not at.exception and not at.error
    shown = cards(at)
    assert [("hosted on Nosana" in c, "Qwen Cloud" in c) for c in shown] == [(True, False), (False, True)] * 2
    assert all("s inference" in c and "CANNED" not in c and "NOT ISOLATED" not in c for c in shown)
    good_run = at.session_state["report"]["run_id"]

    # 2. Nosana disappears mid-session: its two cards say so, the other two still work
    monkeypatch.delenv("NOSANA_BASE_URL")
    at.button[0].click().run()
    shown = cards(at)
    assert ["PROVIDER FAILED" in c for c in shown] == [True, False, True, False]
    assert "provider failed: Nosana: not configured (NOSANA_BASE_URL not set)" in shown[0]
    assert not any("Replay" in w.value for w in at.warning)
    last_run = at.session_state["report"]["run_id"]

    # 3. the live run itself breaks: the last good run appears, labelled as a replay on the page and on every card
    def down(*args, **kwargs):
        raise ConnectionError("Daytona is down")

    monkeypatch.setattr(orch, "AsyncDaytona", down)
    at.button[0].click().run()
    assert "Daytona is down" in at.error[0].value
    assert any(f"Replay of run {last_run} at " in w.value for w in at.warning) and last_run != good_run
    assert all("REPLAY" in c for c in cards(at))


def test_offline_preset_is_labelled_and_the_page_never_runs_repo_code_on_load(app):
    at = app.run()  # `fake_daytona` makes any local execution raise
    assert not at.exception
    assert at.radio[0].options == ["Canned patches + Daytona", "Offline fallback"]
    at.radio[0].set_value("Offline fallback").run()
    assert any(orch.FALLBACK_BANNER in w.value for w in at.warning)
