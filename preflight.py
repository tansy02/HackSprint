"""Connectivity and smoke tests to run before a demo. Uses the same provider code as the agents.

    python preflight.py                 # everything
    python preflight.py --only daytona  # or qwen, nosana, leaks
    python preflight.py --leaks-only    # zero sandboxes left behind?
    python preflight.py --delete-leaks  # delete strays labelled app=fanout-debugger

Exit code 0 only if every required check passed.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
import warnings
from typing import Any

warnings.filterwarnings("ignore", message="Unable to find acceptable character detection")

import orchestrator as orch  # noqa: E402
import providers  # noqa: E402

LABELS = {"app": "fanout-debugger"}
failures = 0


def show(ok: bool | None, name: str, detail: str = "", latency: float | None = None, hint: str = "") -> None:
    """ok=None is a warning: reported, but not a hard failure."""
    global failures
    failures += ok is False
    mark = {True: "✓", False: "✗", None: "!"}[ok]
    print(f" {mark} {name:<34}{f'{latency:6.2f}s' if latency is not None else '       '}  {detail}")
    if hint and not ok:
        print(f"     → {hint}")


def why(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"


def daytona_client() -> Any:
    return orch.AsyncDaytona(orch.DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"], api_url=os.getenv("DAYTONA_API_URL") or None))


async def labelled(client: Any, labels: dict[str, str]) -> list[Any]:
    return [sb async for sb in client.list(orch.ListSandboxesQuery(labels=labels))]


async def check_daytona() -> None:
    print("\nDaytona")
    if not orch.DAYTONA_AVAILABLE:
        return show(False, "SDK", "daytona-sdk is not installed", hint="pip install -r requirements.txt")
    if not os.getenv("DAYTONA_API_KEY"):
        return show(False, "API key", "DAYTONA_API_KEY is not set", hint="add it to .env (app.daytona.io → Keys)")
    snapshot = os.getenv("DAYTONA_SNAPSHOT") or None
    run = f"preflight-{uuid.uuid4().hex[:8]}"
    labels = LABELS | {"fanout_run": run}

    def params(name: str) -> Any:
        source = {"snapshot": snapshot, "network_block_all": True} if snapshot else {"language": "python"}
        return orch.CreateSandboxFromSnapshotParams(name=f"fanout-{run}-{name}", labels=labels, ephemeral=True,
                                                    auto_stop_interval=5, **source)

    client = daytona_client()
    try:
        t = time.perf_counter()
        try:
            sb = await client.create(params("one"), timeout=120)
        except Exception as exc:
            return show(False, "create sandbox", why(exc), hint="check the key, the account limits and DAYTONA_SNAPSHOT")
        show(True, "auth + create sandbox", f"id {sb.id}, {'snapshot ' + snapshot if snapshot else 'default image'}", time.perf_counter() - t)

        t = time.perf_counter()
        base = (await sb.get_work_dir()).rstrip("/")
        await orch._daytona_upload(sb, f"{base}/repo", {"hello.py": "import sys\nprint('hello from', sys.version.split()[0])\nsys.exit(7)\n"})
        box = orch.DaytonaSandbox(sb, base)
        code, out = await box.exec("python3 hello.py", 20)
        show(code == 7 and "hello from" in out, "upload + exec", f"exit code {code} (expected 7), output {out.strip()!r}", time.perf_counter() - t)

        code, out = await box.exec("python3 -m pytest --version", 20)
        show(code == 0 or None, "pytest preinstalled", out.strip().splitlines()[-1] if out.strip() else "no output",
             hint="without a snapshot every worker installs pytest first: run python create_snapshot.py")

        probe = "python3 -c \"import urllib.request as u; u.urlopen('https://pypi.org', timeout=5); print('open')\""
        code, out = await box.exec(probe, 15)
        if snapshot:
            show(code != 0, "network blocked", "outbound request refused" if code else "outbound request WORKED",
                 hint="network_block_all was not honoured")
        else:
            show(None, "network blocked", "no: DAYTONA_SNAPSHOT is not set, so workers need network to install pytest",
                 hint="run python create_snapshot.py and set DAYTONA_SNAPSHOT in .env")

        t = time.perf_counter()
        try:
            forked = await sb.fork(name=f"fanout-{run}-fork", timeout=60)
            show(True, "fork (optional)", "works", time.perf_counter() - t)
            await client.delete(forked, timeout=60)
        except Exception as exc:
            show(None, "fork (optional)", f"not available: {why(exc)}", hint="leave DAYTONA_USE_FORK=0")

        t = time.perf_counter()
        results = await asyncio.gather(*(client.create(params(f"c{i}"), timeout=120) for i in range(4)), return_exceptions=True)
        refused = [r for r in results if isinstance(r, BaseException)]
        show(not refused, "4 concurrent sandboxes", f"{4 - len(refused)}/4 created" + (f", {why(refused[0])}" if refused else ""),
             time.perf_counter() - t, hint="the account limit may be too low: close other sandboxes or upgrade the tier")
    finally:
        try:
            t = time.perf_counter()
            deleted, left = await orch.delete_sandboxes(client, labels)
            show(not left, "deleted and confirmed gone", f"{len(deleted)} deleted, {len(left)} left", time.perf_counter() - t,
                 hint="python preflight.py --delete-leaks")
        finally:
            await client.close()


async def check_llm(name: str) -> None:
    print(f"\n{providers.DISPLAY[name]}")
    missing = providers.missing_settings(name)
    model_var = f"{name.upper()}_MODEL"
    if [m for m in missing if m != model_var]:
        if name == "nosana":
            return show(None, "configured", "disabled: NOSANA_BASE_URL is not set", hint="set NOSANA_BASE_URL and NOSANA_MODEL in .env")
        return show(False, "configured", f"not set: {', '.join(missing)}", hint="fill them in .env")

    t = time.perf_counter()
    try:
        ids = await providers.list_models(name)
        wanted = os.getenv(model_var)
        shown = ", ".join(ids[:8]) + (f" … ({len(ids)} in total)" if len(ids) > 8 else "")
        show(True if wanted in ids else None, "GET /models", shown or "empty list", time.perf_counter() - t,
             hint=f"{model_var}={wanted or ''} is not in this list")
    except providers.ProviderError as exc:
        show(None, "GET /models", str(exc), time.perf_counter() - t, hint="not every endpoint supports this; the next check decides")
    if missing:
        return show(False, "configured", f"{model_var} is not set", hint="pick one of the models above")

    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
    for attempt in ("first (cold)", "second (warm)") if name == "nosana" else ("structured request",):
        try:
            value, rec = await providers.call_structured(name, "What is 6 times 7?", schema, lambda d: int(d["answer"]), max_tokens=2000)
            show(value == 42, attempt, f"{rec.model}, answer {value}, JSON mode {'accepted' if rec.json_mode else 'REJECTED (using fallback parser)'}, "
                 f"{rec.input_tokens}+{rec.output_tokens} tokens", rec.latency_s)
        except (providers.ProviderError, KeyError, TypeError) as exc:
            return show(False, attempt, str(exc), hint="check key, base URL (account region) and model id")


async def check_leaks(delete: bool) -> None:
    print("\nLeak check")
    if not orch.DAYTONA_AVAILABLE or not os.getenv("DAYTONA_API_KEY"):
        return show(None, "sandboxes left", "skipped: Daytona is not configured")
    client = daytona_client()
    try:
        strays = await labelled(client, LABELS)
        if strays and delete:
            deleted, left = await orch.delete_sandboxes(client, LABELS)
            return show(not left, "strays deleted", ", ".join(sorted(deleted)))
        show(not strays, "zero sandboxes left", ", ".join(f"{s.id} ({(s.labels or {}).get('fanout_run')})" for s in strays),
             hint="a run may still be active; otherwise: python preflight.py --delete-leaks")
    except Exception as exc:
        show(False, "sandboxes left", why(exc), hint="check DAYTONA_API_KEY")
    finally:
        await client.close()


async def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["daytona", "qwen", "nosana", "leaks"])
    ap.add_argument("--leaks-only", action="store_true")
    ap.add_argument("--delete-leaks", action="store_true")
    args = ap.parse_args()
    only = "leaks" if args.leaks_only or args.delete_leaks else args.only
    if only in (None, "daytona"):
        await check_daytona()
    for name in ("qwen", "nosana"):
        if only in (None, name):
            await check_llm(name)
    if only in (None, "leaks", "daytona"):
        await check_leaks(args.delete_leaks)
    print(f"\n{'All required checks passed.' if not failures else f'{failures} required check(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
