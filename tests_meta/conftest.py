import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import orchestrator as orch  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may reach a real LLM or Daytona, whatever is in the developer's environment or .env."""
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DAYTONA_API_KEY", "LLM_PROVIDER", "ANTHROPIC_MODEL",
                 "OPENAI_MODEL", "PRICE_INPUT_PER_MTOK", "PRICE_OUTPUT_PER_MTOK", "PRICE_SANDBOX_PER_HOUR", "DAYTONA_USE_FORK",
                 "DAYTONA_SNAPSHOT", "QWEN_API_KEY", "DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL", "QWEN_EXTRA_BODY", "NOSANA_BASE_URL",
                 "NOSANA_MODEL", "NOSANA_API_KEY", "NOSANA_EXTRA_BODY", "AGENT_ROUTING", "FALLBACK_PROVIDER", "ADVERSARIAL_PROVIDER",
                 "REPORT_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fast_local(monkeypatch):
    """Skip LocalBackend's simulated boot delay."""
    monkeypatch.setattr(orch.random, "uniform", lambda a, b: 0.0)
