"""Streamlit dashboard for the Parallel Fan-Out Debugging Agent.

    streamlit run app.py
"""

from __future__ import annotations

import asyncio
import html
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import streamlit as st

import fix_report
import orchestrator as orch
import providers

st.set_page_config(page_title="Fan-Out Debugger", page_icon="🧪", layout="wide")
orch.reload_env()  # pick up edits to .env without a restart

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
.banner {display:flex; gap:28px; align-items:center; background:linear-gradient(90deg,#111827,#0b1220);
  border:1px solid #1f2937; border-radius:14px; padding:18px 24px; margin-bottom:14px;}
.banner .metric {display:flex; flex-direction:column;}
.banner .label {font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:#94a3b8;}
.banner .value {font-size:1.9rem; font-weight:700; color:#f8fafc; font-variant-numeric:tabular-nums;}
.banner .value.accent {color:#34d399;}
.banner .value.muted {color:#cbd5e1;}
.banner .sep {width:1px; align-self:stretch; background:#1f2937;}
.phase {color:#94a3b8; font-size:.9rem; margin:-4px 0 12px 2px;}
.card {background:#0f172a; border:1px solid #1e293b; border-radius:14px; padding:16px; min-height:430px;}
.card.PASS {border-color:#10b981; box-shadow:0 0 0 1px #10b98155 inset;}
.card.WIN {border-color:#34d399; box-shadow:0 0 22px #10b98140;}
.card.FAIL, .card.ERROR {border-color:#7f1d1d;}
.card.REJECTED {border-color:#92400e;}
.cat {font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#60a5fa;}
.title {font-weight:600; color:#e2e8f0; margin:4px 0 12px; min-height:3em; line-height:1.35;}
.step {display:flex; align-items:center; gap:8px; font-size:.86rem; color:#475569; margin:5px 0;}
.step.done {color:#94a3b8;} .step.active {color:#f8fafc; font-weight:600;}
.dot {width:9px; height:9px; border-radius:50%; background:#334155; flex:none;}
.step.done .dot {background:#10b981;}
.step.active .dot {background:#f59e0b; animation:pulse 1s infinite;}
.step.skip {color:#334155; text-decoration:line-through;}
@keyframes pulse {0%{opacity:1}50%{opacity:.25}100%{opacity:1}}
.t {margin-left:auto; font-variant-numeric:tabular-nums; color:#64748b; font-size:.78rem;}
.pill {display:inline-block; margin-top:12px; padding:4px 12px; border-radius:999px; font-weight:700; font-size:.82rem;}
.pill.PASS {background:#064e3b; color:#6ee7b7;} .pill.FAIL {background:#450a0a; color:#fca5a5;}
.pill.ERROR {background:#450a0a; color:#fca5a5;} .pill.REJECTED {background:#451a03; color:#fdba74;}
.pill.running {background:#1e293b; color:#cbd5e1;}
.reason {color:#94a3b8; font-size:.8rem; margin-top:8px; line-height:1.35;}
.sbid {color:#475569; font-size:.72rem; font-family:ui-monospace,monospace; margin-top:6px;}
.adv {color:#cbd5e1; font-size:.8rem; margin-top:6px;}
.stTextArea textarea {font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.8rem;}
.who {color:#cbd5e1; font-size:.8rem; margin:-6px 0 10px;}
.chip {display:inline-block; margin:0 6px 6px 0; padding:2px 8px; border-radius:6px; font-size:.7rem; font-weight:700;
  background:#1e293b; color:#cbd5e1;}
.chip.warn {background:#451a03; color:#fdba74;}
.ev {display:flex; font-size:.8rem; color:#94a3b8; margin:3px 0;} .ev b {margin-left:auto; color:#e2e8f0;}
.ev b.bad {color:#fca5a5;} .evs {margin-top:10px; border-top:1px solid #1e293b; padding-top:8px;}
.warnline {color:#fdba74; font-size:.78rem; margin-top:6px; line-height:1.35;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

STEP_KEYS = [("Reasoning", "inference"), ("Provisioning Sandbox", "provision"), ("Applying Patch", "apply"),
             ("Running Pytest", "pytest"), ("Regression Checks", "regression"), ("Adversarial Check", "adversarial")]
LIVE, SANDBOX_ONLY, OFFLINE = "Live: agents + Daytona", "Canned patches + Daytona", "Offline fallback"

ss = st.session_state
for key, default in {"workers": {}, "phase": "Idle", "report": None, "fix_report": None, "error": None, "run": None,
                     "replay": None, "mode": None}.items():
    ss.setdefault(key, default)


# ------------------------------------------------------------------------------ sidebar
has_daytona = bool(os.getenv("DAYTONA_API_KEY")) and orch.DAYTONA_AVAILABLE
routing_error = None
try:
    routing = orch.agent_routing()
except ValueError as exc:
    routing, routing_error = [], str(exc)
has_llm = any(providers.is_configured(n) for n in routing)

with st.sidebar:
    st.header("Run settings")
    presets = ([LIVE] if has_daytona and has_llm else []) + ([SANDBOX_ONLY] if has_daytona else []) + [OFFLINE]
    preset = st.radio("Preset", presets, index=0)
    if not has_daytona:
        st.caption("DAYTONA_API_KEY is not set, so only the offline fallback is available.")
    if routing_error:
        st.error(routing_error)
    st.markdown("**Providers**")
    in_use = {*routing, orch.role_provider("ADVERSARIAL_PROVIDER"), orch.role_provider("REPORT_PROVIDER")}
    for name in ("qwen", "nosana"):
        missing = providers.missing_settings(name)
        st.caption(f"❌ {providers.DISPLAY[name]}: disabled, {', '.join(missing)} not set" if missing
                   else f"✅ {providers.get_provider(name).label}" if name in in_use
                   else f"⚪ {providers.get_provider(name).label}: set up, not used")
    if has_llm:
        st.caption("Routing: " + ", ".join(f"{i}→{providers.DISPLAY[n]}" for i, n in enumerate(routing, 1)))
    adversarial = st.checkbox("LLM edge cases", value=True, help="Ranking signal and warnings only, never a gate.")
    with st.expander("Advanced"):
        use_fork = st.checkbox("Fork from one base sandbox", value=os.getenv("DAYTONA_USE_FORK") == "1",
                               disabled=preset == OFFLINE, help="Not every Daytona account supports fork().")
        snapshot = st.text_input("Daytona snapshot", value=os.getenv("DAYTONA_SNAPSHOT", ""), disabled=preset == OFFLINE,
                                 placeholder="default python image")
        timeout_s = st.slider("Per-command timeout (s)", 10, 60, 30)
        repo_dir = st.text_input("Repository", value=str(orch.ROOT / "demo_repo"))
        test_cmd = st.text_input("Test command", value=orch.Config.test_cmd)


# ------------------------------------------------------------------------------ header
st.markdown("## 🧪 Parallel Fan-Out Debugging Agent")
st.caption("Given a bug report and a repository, four AI agents independently propose category-specific root-cause hypotheses and "
           "patches. Each patch is tested in its own isolated Daytona sandbox against the original tests, deterministic regression "
           "checks and LLM-generated adversarial tests, then ranked. The output is the best-ranked verified candidate, with its "
           "model provider, sandbox and evidence.")
if preset == OFFLINE:
    st.warning(orch.FALLBACK_BANNER, icon="⚠️")
elif not snapshot:
    st.warning("No Daytona snapshot is set: sandboxes keep network access to install pytest. "
               "Run `python create_snapshot.py` and set DAYTONA_SNAPSHOT to block it.", icon="🌐")

with st.expander("Bug report: failing pytest output (optional)"):
    failure = st.text_area("pytest output", "", height=160, label_visibility="collapsed",
                           placeholder="Leave empty to reproduce the failure first (in a Daytona sandbox, unless the offline "
                                       "fallback is selected), or paste existing pytest output here.")

run_clicked = st.button("🚀  Fan out", type="primary")

replay_ph = st.empty()
banner_ph = st.empty()
phase_ph = st.empty()
cols = st.columns(4)
card_phs = [c.empty() for c in cols]
results_ph = st.container()


# ------------------------------------------------------------------------------ rendering
def flat(markup: str) -> str:
    """Strip indentation/newlines: Markdown would otherwise turn indented HTML into a code block."""
    return "".join(line.strip() for line in markup.splitlines())


def fmt(s: float | None) -> str:
    return "–" if s is None else f"{s:.1f}s"


def ratio(passed: int | None, total: int | None) -> str:
    return f"{passed}/{total}" if total else "–"


def metric(label: str, value: str, cls: str = "muted", style: str = "") -> str:
    return (f'<div class="metric"><span class="label">{label}</span>'
            f'<span class="value {cls}" style="{style}">{html.escape(value)}</span></div>')


def labels() -> list[str]:
    """What every card must say about how this run was produced."""
    mode = ss.mode or {}
    return [text for text, on in (("REPLAY", ss.replay), ("CANNED PATCH, NO LLM", mode.get("canned")),
                                  ("LOCAL, NOT ISOLATED, SIMULATED TIMING", mode.get("local"))) if on]


def render_banner(elapsed: float | None = None) -> None:
    rep = ss.report
    if rep:
        winner = f"Agent {rep['winner'] + 1}" if rep["winner"] is not None else "No fully verified candidate"
        clean = rep["cleanup"]
        body = (metric("Parallel wall-clock", fmt(rep["fanout_wall_clock_s"]), "accent")
                + metric("Sum of all agents", fmt(rep["sequential_estimate_s"]))
                + metric("Speed-up", f"{rep['speedup']:.1f}×", "accent") + '<div class="sep"></div>'
                + metric("Sandboxes created / deleted", f"{clean.get('created', 0)} / {clean.get('deleted', 0)}")
                + metric("Best-ranked verified candidate", winner, "", "font-size:1.2rem"))
    else:
        seq = sum(sum(w["timings"].values()) for w in ss.workers.values())
        body = metric("Elapsed", fmt(elapsed), "accent") + metric("Sum of all agents so far", fmt(seq if ss.workers else None))
    banner_ph.markdown(flat(f'<div class="banner">{body}</div>'), unsafe_allow_html=True)


def evidence(name: str, value: str, bad: bool = False) -> str:
    return f'<div class="ev">{name}<b class="{"bad" if bad else ""}">{html.escape(value)}</b></div>'


def render_card(i: int) -> None:
    w = ss.workers.get(i)
    category = w["hypothesis"].get("category", "") if w else orch.CATEGORIES[i]
    head = f'<div class="cat">Agent {i + 1} · {html.escape(category)}</div>'
    if w is None:
        card_phs[i].markdown(f'<div class="card">{head}<div class="title">Waiting to start</div></div>', unsafe_allow_html=True)
        return
    stage, status, timings = w["stage"], w["status"], w["timings"]
    steps = []
    for name, key in STEP_KEYS:
        if key == "inference" and (ss.mode or {}).get("canned"):
            continue
        cls = ("done" if key in timings else "active" if status == "running" and name == stage
               else "skip" if status != "running" else "")
        t = f'<span class="t">{timings[key]:.1f}s</span>' if key in timings else ""
        shown = {"Regression Checks": "Regression checks", "Adversarial Check": "LLM edge cases"}.get(name, name)
        steps.append(f'<div class="step {cls}"><span class="dot"></span>{shown}{t}</div>')

    is_win = ss.report is not None and ss.report["winner"] == i
    pill = ("BEST-RANKED, VERIFIED" if is_win else "VERIFIED" if status == "PASS"
            else "PROVIDER FAILED" if w["error"] == "provider" else stage if status == "running" else status)
    who = html.escape(w["provider_label"] or "")
    if w["inference_s"] is not None:
        who += f" · {w['inference_s']:.1f}s inference"
    chips = "".join(f'<span class="chip warn">{html.escape(text)}</span>' for text in labels()
                    + ([w["provider_note"]] if w["provider_note"] else []) + (["TIMEOUT"] if w["timed_out"] else []))
    ev = ""
    if w["sandbox_id"] or w["integrity_ok"] is not None:
        net = {True: "yes", False: "no", None: "not applicable"}[w["network_blocked"]]
        ev = '<div class="evs">' + "".join((
            evidence("Original tests", ratio(w["tests_passed"], w["tests_total"]), w["checks"]["original tests"] is False),
            evidence("Patch integrity", {True: "✓", False: "✗", None: "–"}[w["integrity_ok"]], w["integrity_ok"] is False),
            evidence("Regression checks", ratio(w["reg_passed"], w["reg_total"]), w["checks"]["regression checks"] is False),
            evidence("LLM edge cases", ratio(w["adv_passed"], w["adv_total"])),
            evidence("Network blocked", net, w["network_blocked"] is False),
        )) + "</div>"
    sandbox = ""
    if w["sandbox_id"]:
        sandbox = f'<div class="sbid">{html.escape(w["sandbox_id"])}<br>{html.escape(w["provision_mode"] or "")} · diff {w["diff_size"]} lines</div>'
    notes = [*w["warnings"], *([w["adv_note"]] if w["adv_note"] else [])]
    card_phs[i].markdown(
        flat(f"""<div class="card {'WIN' if is_win else status if status != 'running' else ''}">
        {head}
        <div class="title">{html.escape(w['hypothesis'].get('title') or ('No hypothesis' if status != 'running' else 'Thinking…'))}</div>
        <div class="who">{who}</div>
        {chips}
        {''.join(steps)}
        <span class="pill {status if status != 'running' else 'running'}">{html.escape(pill)}</span>
        <div class="reason">{html.escape(w['reason'] or '')}</div>
        {ev}
        {''.join(f'<div class="warnline">⚠ {html.escape(n)}</div>' for n in notes)}
        {sandbox}
        </div>"""),
        unsafe_allow_html=True,
    )


def render_all(elapsed: float | None = None) -> None:
    if ss.replay:
        replay_ph.warning(f"**{ss.replay}** This is a saved run, not a live one.", icon="⏪")
    else:
        replay_ph.empty()
    render_banner(elapsed)
    phase_ph.markdown(f'<div class="phase">{html.escape(ss.phase)}</div>', unsafe_allow_html=True)
    for i in range(4):
        render_card(i)


def render_logs(w: dict[str, Any]) -> None:
    for title, key in (("original tests", "pytest_log"), ("deterministic regression checks", "reg_log"), ("LLM edge cases", "adv_log")):
        if w[key]:
            st.caption(f"Output: {title}")
            st.code(w[key][-4000:], language="text")


def render_candidate(w: dict[str, Any]) -> None:
    # model-written text goes through st.text, so it cannot inject links, images or markup
    st.text(f"{w['hypothesis']['title']}\n{w['hypothesis']['rationale']}")
    if w["diff"]:
        st.code(w["diff"], language="diff")


def render_results() -> None:
    rep = ss.report
    if not rep:
        return
    with results_ph:
        st.divider()
        left, right = st.columns([3, 2])
        with left:
            shown = rep["winner"] if rep["winner"] is not None else rep["best_partial"]
            if rep["winner"] is not None:
                st.subheader(f"🏆 Best-ranked verified candidate: agent {shown + 1}")
                st.markdown("Passed all mandatory checks: " + ", ".join(
                    name for name, ok in rep["workers"][shown]["checks"].items() if ok) + ".")
            else:
                st.subheader("No fully verified candidate")
            st.text(rep["selection_reason"])
            if shown is not None:
                if rep["winner"] is None:
                    st.markdown(f"**Best partial candidate: agent {shown + 1} (not verified)**")
                render_candidate(rep["workers"][shown])
        with right:
            st.subheader("This run")
            clean, base = rep["cleanup"], rep["baseline"]
            local = rep["backend"] == "local"
            st.caption(f"Failure reproduced: {base.get('source', 'unknown')} ({base.get('failed', 0)} failing, {base.get('passed', 0)} passing)")
            st.caption(f"{'Local temp folders' if local else 'Daytona sandboxes'}: {clean.get('created', 0)} created, "
                       f"{clean.get('deleted', 0)} deleted, {clean.get('sandbox_seconds', 0):.0f} sandbox-seconds"
                       + (" (simulated)" if local else ""))
            for problem in clean.get("errors", []):
                st.error(f"Cleanup: {problem}")
            if rep["provider_stats"]:
                st.dataframe([{"provider": r["provider"], "model": r["model"], "calls": r["calls"], "failed": r["failed"],
                               "tokens in": r["input_tokens"], "tokens out": r["output_tokens"],
                               "mean latency s": round(r["mean_latency_s"], 1)} for r in rep["provider_stats"]],
                             hide_index=True, width="stretch")
            else:
                st.caption("No LLM calls.")
            st.caption("Ranking: LLM edge-case pass rate, then pytest runtime, then smallest diff. "
                       "Passing means a patch passed the current checks, not that it is correct in every case.")
            if ss.fix_report:
                st.download_button("Download fix report", ss.fix_report["markdown"], file_name=f"{rep['run_id']}.md",
                                   mime="text/markdown", on_click="ignore")

        if ss.fix_report:
            with st.expander(f"Fix report ({ss.fix_report['source']})"):
                st.markdown(ss.fix_report["markdown"])
        for w in rep["workers"]:
            with st.expander(f"Agent {w['index'] + 1}, {w['hypothesis']['category']}: {w['status']}"):
                st.text(w["reason"])
                render_candidate(w)
                render_logs(w)


# ------------------------------------------------------------------------------ run loop
def start_run() -> None:
    cfg = orch.Config(
        repo_dir=Path(repo_dir),
        failure_output=failure,
        test_cmd=test_cmd,
        command_timeout_s=timeout_s,
        backend="local" if preset == OFFLINE else "daytona",
        hypothesis_source="llm" if preset == LIVE else "canned",
        adversarial=adversarial,
        snapshot=snapshot or None,
        use_fork=use_fork and preset != OFFLINE,
        reports_dir=orch.REPORTS,
    )
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            asyncio.run(orch.run_pipeline(cfg, q.put))
        except Exception as exc:  # surfaced in the UI
            box["error"] = f"{type(exc).__name__}: {exc}"

    ss.workers, ss.report, ss.fix_report, ss.error, ss.replay = {}, None, None, None, None
    ss.mode = {"local": preset == OFFLINE, "canned": preset != LIVE}
    ss.phase = "Starting…"
    thread = threading.Thread(target=target, daemon=True)
    ss.run = {"thread": thread, "queue": q, "box": box, "t0": time.perf_counter(), "live": preset == LIVE}
    thread.start()


def show_replay() -> None:
    """After a failed live run: the last good live run, clearly labelled as a replay."""
    saved = fix_report.last_good_run(orch.REPORTS)
    if saved is None:
        return
    ss.report, ss.workers = saved, {w["index"]: w for w in saved["workers"]}
    ss.fix_report = {"markdown": saved["fix_report"], "source": f"from run {saved['run_id']}"}
    ss.mode = {"local": False, "canned": False}
    ss.replay = f"Replay of run {saved['run_id']} at {saved['started_at']}"
    ss.phase = ss.replay


def follow_run() -> None:
    """Show the active run until it ends. Survives reruns: clicking a widget mid-run doesn't lose it."""
    run = ss.run
    while run["thread"].is_alive() or not run["queue"].empty():
        try:
            while True:
                ev = run["queue"].get_nowait()
                if ev["type"] == "worker":
                    ss.workers[ev["index"]] = ev["state"]
                elif ev["type"] in ("phase", "log"):
                    ss.phase = ev["message"]
                elif ev["type"] == "done":
                    ss.report = ev["report"]
                elif ev["type"] == "fix_report":
                    ss.fix_report = ev
                    ss.report["provider_stats"] = ev["provider_stats"]
        except queue.Empty:
            pass
        render_all(time.perf_counter() - run["t0"])
        time.sleep(0.2)
    ss.run = None
    ss.error = run["box"].get("error")
    if not ss.error and ss.report and all(w["status"] == "ERROR" for w in ss.report["workers"]):
        ss.error = "Every agent failed: " + " | ".join(dict.fromkeys(w["reason"] for w in ss.report["workers"]))
    if ss.error:
        ss.phase = "Failed"
        if run["live"]:
            show_replay()


if run_clicked and ss.run is None:
    start_run()
if ss.run is not None:
    follow_run()

render_all()
if ss.error:
    st.error("The live run failed. " * bool(ss.replay) + ss.error)
render_results()
