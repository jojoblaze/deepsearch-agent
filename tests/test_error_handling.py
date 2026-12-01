from __future__ import annotations

import asyncio
from typing import Any

from deepsearch_agent import cli as cli_main
from deepsearch_agent.agent.graph import build_graph
from deepsearch_core.config import Settings
from deepsearch_core.llm_factory import default_llm_factory

_TIMEOUT_MESSAGE = "Error code: 408"


class _FailingAgent:
    def invoke(self, _: Any, **kwargs: Any) -> dict[str, Any]:
        raise TimeoutError(_TIMEOUT_MESSAGE)


class _ExplodingApp:
    def get_graph(self) -> Any:
        raise AssertionError("the diagram is not requested")

    async def ainvoke(self, _: dict[str, str]) -> dict[str, str]:
        raise TimeoutError(_TIMEOUT_MESSAGE)


def _settings() -> Settings:
    # Ignore the developer's .env so the defaults under test stay deterministic.
    return Settings(_env_file=None, OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model")


def test_plan_query_reports_model_failures_instead_of_crashing() -> None:
    app = build_graph(
        search_fn=lambda query, max_results: [],
        llm_factory=lambda _: object(),
        app_settings=_settings(),
        agent_factory=lambda **kwargs: _FailingAgent(),
    )

    result = asyncio.run(app.ainvoke({"query": "ultimo bilancio nvidia"}))

    assert result["error"].startswith("Planning the search queries failed:")
    assert _TIMEOUT_MESSAGE in result["error"]
    assert result["answer"] == f"Search failed: {result['error']}"


def test_cli_prints_error_when_invoke_raises(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli_main, "build_graph", lambda: _ExplodingApp())
    monkeypatch.setattr("sys.argv", ["deepsearch", "ultimo", "bilancio", "nvidia"])

    cli_main.main()

    assert f"Search failed: TimeoutError: {_TIMEOUT_MESSAGE}" in capsys.readouterr().out


def test_llm_factory_applies_timeout_and_retry_settings() -> None:
    llm = default_llm_factory(_settings())

    assert llm.request_timeout == 180.0
    assert llm.max_retries == 1

    tuned = default_llm_factory(
        Settings(
            OPENAI_API_KEY="test-key",
            OPENAI_MODEL="dummy-model",
            MODEL_TIMEOUT_SECONDS=30,
            MODEL_MAX_RETRIES=0,
        )
    )

    assert tuned.request_timeout == 30.0
    assert tuned.max_retries == 0
