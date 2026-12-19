"""LLM providers: one structured-output call with honest attribution.

qwen       Qwen Cloud (Alibaba Model Studio), OpenAI-compatible
nosana     a model served on Nosana GPUs, OpenAI-compatible endpoint from our deployment
openai     OpenAI
anthropic  Anthropic

Endpoints, keys and model ids all come from the environment. Every answer carries the provider, model id,
latency and tokens of the call that produced it, so a result can never be credited to the wrong host.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, TypeVar

T = TypeVar("T")

NAMES = ("qwen", "nosana", "anthropic", "openai")
DISPLAY = {"qwen": "Qwen Cloud", "nosana": "Nosana", "anthropic": "Anthropic", "openai": "OpenAI"}
REQUEST_TIMEOUT_S = 60.0
MAX_RATE_LIMIT_RETRIES = 2
BACKOFF_S = 2.0


class ProviderError(RuntimeError):
    """This provider could not produce a usable answer. The message is short and safe to show."""


class ProviderUnavailable(ProviderError):
    """The service failed (not configured, network, timeout, quota), as opposed to a bad answer."""


class UnusableAnswer(ProviderError):
    """The service answered, but not with something we could use, even after one retry."""


# ======================================================================================
# Configuration
# ======================================================================================
def _env(name: str) -> str:
    return (os.getenv(name) or "").strip()


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    api_key: str = field(repr=False)
    base_url: str | None = None

    @property
    def label(self) -> str:
        """How the UI credits this provider: model first, then who ran the inference."""
        return f"{self.model} · hosted on Nosana" if self.name == "nosana" else f"{self.model} · {DISPLAY[self.name]}"


def missing_settings(name: str) -> list[str]:
    """Environment variables that still have to be set before this provider can be used."""
    if name == "qwen":
        need = {"QWEN_API_KEY": _env("QWEN_API_KEY") or _env("DASHSCOPE_API_KEY"),
                "QWEN_BASE_URL": _env("QWEN_BASE_URL"), "QWEN_MODEL": _env("QWEN_MODEL")}
    elif name == "nosana":
        need = {"NOSANA_BASE_URL": _env("NOSANA_BASE_URL"), "NOSANA_MODEL": _env("NOSANA_MODEL")}
    elif name in ("anthropic", "openai"):
        key = f"{name.upper()}_API_KEY"
        need = {key: _env(key)}
    else:
        raise ValueError(f"unknown provider {name!r}; use one of {', '.join(NAMES)}")
    return [k for k, v in need.items() if not v]


def get_provider(name: str) -> Provider:
    if missing := missing_settings(name):
        raise ProviderUnavailable(f"not configured ({', '.join(missing)} not set)")
    if name == "qwen":
        return Provider(name, _env("QWEN_MODEL"), _env("QWEN_API_KEY") or _env("DASHSCOPE_API_KEY"), _env("QWEN_BASE_URL"))
    if name == "nosana":
        # some deployments have no auth, but the SDK insists on a non-empty key
        return Provider(name, _env("NOSANA_MODEL"), _env("NOSANA_API_KEY") or "none", _env("NOSANA_BASE_URL"))
    if name == "anthropic":
        return Provider(name, _env("ANTHROPIC_MODEL") or "claude-sonnet-5-5", _env("ANTHROPIC_API_KEY"))
    return Provider(name, _env("OPENAI_MODEL") or "gpt-4.1", _env("OPENAI_API_KEY"))


def is_configured(name: str) -> bool:
    return not missing_settings(name)


def default_provider() -> str | None:
    """LLM_PROVIDER if set, else the first configured of qwen, anthropic, openai."""
    forced = _env("LLM_PROVIDER").lower()
    if forced in NAMES:
        return forced
    return next((n for n in ("qwen", "anthropic", "openai") if is_configured(n)), None)


# ======================================================================================
# Usage accounting
# ======================================================================================
@dataclass
class CallRecord:
    provider: str
    model: str
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    ok: bool = False
    error: str | None = None
    json_mode: bool | None = None  # did the endpoint accept response_format=json_object / a JSON schema?


@dataclass
class LLMUsage:
    records: list[CallRecord] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.records)

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    def by_provider(self) -> list[dict[str, Any]]:
        """One row per (provider, model): measured calls, failures, tokens and mean latency."""
        rows: dict[tuple[str, str], list[CallRecord]] = {}
        for r in self.records:
            rows.setdefault((r.provider, r.model), []).append(r)
        return [{"provider": DISPLAY[p], "model": m, "calls": len(rs), "failed": sum(not r.ok for r in rs),
                 "input_tokens": sum(r.input_tokens for r in rs), "output_tokens": sum(r.output_tokens for r in rs),
                 "mean_latency_s": sum(r.latency_s for r in rs) / len(rs)} for (p, m), rs in rows.items()]

    def to_dict(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.records]


_usage: contextvars.ContextVar[LLMUsage | None] = contextvars.ContextVar("llm_usage", default=None)


@contextlib.contextmanager
def track_usage() -> Iterator[LLMUsage]:
    """Collect every LLM call made in this context, including in child asyncio tasks."""
    acc = LLMUsage()
    token = _usage.set(acc)
    try:
        yield acc
    finally:
        _usage.reset(token)


# ======================================================================================
# JSON robustness
# ======================================================================================
def extract_json(text: str) -> Any:
    """Parse JSON, or the first balanced JSON object inside prose, <think> blocks or code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    with contextlib.suppress(json.JSONDecodeError):
        return json.loads(text)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        with contextlib.suppress(json.JSONDecodeError):
            return decoder.raw_decode(text, m.start())[0]
    raise ValueError("no JSON object in the answer")


def closed_schema(node: Any) -> Any:
    """Anthropic structured outputs require additionalProperties: false on every object."""
    if isinstance(node, dict):
        out = {k: closed_schema(v) for k, v in node.items()}
        if out.get("type") == "object":
            out["additionalProperties"] = False
        return out
    return [closed_schema(v) for v in node] if isinstance(node, list) else node


# ======================================================================================
# Calls
# ======================================================================================
def _short(exc: BaseException) -> str:
    """One line for a card or a log: no keys, no response dumps."""
    status = getattr(exc, "status_code", None)
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "Timeout" in type(exc).__name__:
        return f"timed out after {REQUEST_TIMEOUT_S:.0f} s"
    body = getattr(exc, "body", None)
    message = (body.get("message") if isinstance(body, dict) else None) or str(exc)
    message = re.sub(r"(sk-|Bearer )[\w*.-]+", r"\1…", " ".join(str(message).split()))[:160]
    return f"HTTP {status}: {message}" if status else f"{type(exc).__name__}: {message}"


async def _openai_compatible(p: Provider, messages: list[dict[str, str]], max_tokens: int,
                             temperature: float | None, rec: CallRecord) -> str:
    import openai

    async with openai.AsyncOpenAI(api_key=p.api_key, base_url=p.base_url, timeout=REQUEST_TIMEOUT_S, max_retries=0) as client:
        kwargs: dict[str, Any] = {"model": p.model, "max_tokens": max_tokens, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if raw := _env(f"{p.name.upper()}_EXTRA_BODY"):  # server-specific switches, e.g. {"enable_thinking": false}
            kwargs["extra_body"] = json.loads(raw)
        rec.json_mode = True
        rate_limited = 0
        while True:
            try:
                extra = {"response_format": {"type": "json_object"}} if rec.json_mode else {}
                resp = await client.chat.completions.create(**kwargs, **extra)
                break
            except openai.RateLimitError as exc:
                # an empty balance is also a 429, but waiting does not fix it
                quota = re.search(r"insufficient_quota|credits|arrear|billing", str(exc), re.I)
                if quota or rate_limited >= MAX_RATE_LIMIT_RETRIES:
                    raise
                rate_limited += 1
                await asyncio.sleep(BACKOFF_S * (2 ** (rate_limited - 1) + random.random() / 2))
            except (openai.BadRequestError, openai.UnprocessableEntityError):
                if not rec.json_mode:
                    raise
                rec.json_mode = False  # maybe response_format is what it rejected: ask once without it
    if resp.usage:
        rec.input_tokens += resp.usage.prompt_tokens or 0
        rec.output_tokens += resp.usage.completion_tokens or 0
    if not resp.choices:
        raise ValueError("the answer has no choices")
    if resp.choices[0].finish_reason == "length":
        raise ValueError(f"the answer was cut off at {max_tokens} tokens")
    return resp.choices[0].message.content or ""


async def _anthropic(p: Provider, messages: list[dict[str, str]], max_tokens: int, schema: dict[str, Any], rec: CallRecord) -> str:
    from anthropic import AsyncAnthropic

    # Current Claude models reject forced tool_choice and `temperature`: use structured outputs, which sample at 1.0.
    async with AsyncAnthropic(api_key=p.api_key, max_retries=MAX_RATE_LIMIT_RETRIES) as client:
        async with client.messages.stream(
            model=p.model,
            max_tokens=max(max_tokens, 32_000),  # thinking tokens count towards this limit
            system=messages[0]["content"],
            messages=messages[1:],
            output_config={"format": {"type": "json_schema", "schema": closed_schema(schema)}},
        ) as stream:
            msg = await stream.get_final_message()
    rec.json_mode = True
    rec.input_tokens += msg.usage.input_tokens
    rec.output_tokens += msg.usage.output_tokens
    if msg.stop_reason in ("max_tokens", "refusal"):
        raise ValueError(f"the model stopped early: {msg.stop_reason}")
    return "".join(b.text for b in msg.content if b.type == "text")


async def call_structured(name: str, prompt: str, schema: dict[str, Any], validate: Callable[[Any], T],
                          max_tokens: int = 6000, temperature: float | None = None) -> tuple[T, CallRecord]:
    """One validated JSON answer from `name`, with one retry that shows the model its own validation error.

    Raises ProviderUnavailable if the service failed, UnusableAnswer if it answered unusably twice.
    """
    p = get_provider(name)
    if name == "anthropic" and temperature not in (None, 1.0):
        raise ValueError("the Anthropic API only samples at temperature 1.0")
    messages = [
        {"role": "system", "content": "Reply with one JSON object matching this JSON schema, and nothing else:\n" + json.dumps(schema)},
        {"role": "user", "content": prompt},
    ]
    total = CallRecord(p.name, p.model)
    problem = ""
    for _ in range(2):
        rec = CallRecord(p.name, p.model)
        acc = _usage.get()
        if acc is not None:
            acc.records.append(rec)
        t0 = time.perf_counter()
        text = ""
        try:
            if name == "anthropic":
                text = await _anthropic(p, messages, max_tokens, schema, rec)
            else:
                text = await _openai_compatible(p, messages, max_tokens, temperature, rec)
            value = validate(extract_json(text))
            rec.ok = True
        except ValueError as exc:  # truncated, not JSON, or rejected by pydantic
            problem = " ".join(str(exc).split())[:600]
            rec.error = f"malformed answer: {problem[:160]}"
        except Exception as exc:
            rec.error = _short(exc)
            raise ProviderUnavailable(rec.error) from exc
        finally:
            rec.latency_s = time.perf_counter() - t0
            total.latency_s += rec.latency_s
            total.input_tokens += rec.input_tokens
            total.output_tokens += rec.output_tokens
            total.json_mode = rec.json_mode
        if rec.ok:
            total.ok = True
            return value, total
        messages = messages[:2] + ([{"role": "assistant", "content": text[:20_000]}] if text else []) + [
            {"role": "user", "content": f"That answer was not usable: {problem}\nReply again with only the corrected JSON object."}]
    raise UnusableAnswer(f"malformed answer after one retry: {problem[:160]}")


async def list_models(name: str) -> list[str]:
    """GET {base_url}/models. Works before a model id is configured."""
    import openai

    if name == "nosana":
        key, url = _env("NOSANA_API_KEY") or "none", _env("NOSANA_BASE_URL")
    else:
        key, url = _env("QWEN_API_KEY") or _env("DASHSCOPE_API_KEY"), _env("QWEN_BASE_URL")
    async with openai.AsyncOpenAI(api_key=key, base_url=url, timeout=REQUEST_TIMEOUT_S, max_retries=0) as client:
        try:
            return [m.id async for m in client.models.list()]
        except Exception as exc:
            raise ProviderUnavailable(_short(exc)) from exc
