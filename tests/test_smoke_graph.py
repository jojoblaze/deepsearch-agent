from deepsearch_agent.agent.graph import build_graph
from deepsearch_agent.agent.nodes import WebSearchNavigationPlan, WebSearchPlan
from deepsearch_agent.config import Settings


class _DummyResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DummyLlm:
    def invoke(self, prompt: str) -> _DummyResponse:
        return _DummyResponse(f"stubbed-response: {prompt[:30]}")


class _StructuredRunner:
    def __init__(self, schema: type[object]) -> None:
        self._schema = schema

    def invoke(self, _: object):
        if self._schema is WebSearchPlan:
            return WebSearchPlan.model_validate(
                {
                    "searches": [
                        {"reason": "current context", "query": "latest AI agent frameworks"},
                        {"reason": "official sources", "query": "AI agent frameworks documentation"},
                    ]
                }
            )

        if self._schema is WebSearchNavigationPlan:
            return WebSearchNavigationPlan.model_validate(
                {
                    "searches": [
                        {
                            "query": "latest AI agent frameworks",
                            "url": "https://example.com",
                            "title": "Result",
                            "snippet": "Snippet",
                            "reason": "high relevance",
                            "relevance_score": 0.95,
                        }
                    ]
                }
            )

        raise AssertionError(f"Unexpected schema: {self._schema}")


class _StructuredDummyLlm(_DummyLlm):
    def with_structured_output(self, schema: type[object]) -> _StructuredRunner:
        return _StructuredRunner(schema)


class _DummyAgent:
    def __init__(self, response: dict[str, object]) -> None:
        self._response = response

    def invoke(self, _: object) -> dict[str, object]:
        return self._response


def _fake_agent_factory(*, name: str, **kwargs):
    if name == "planning_agent":
        return _DummyAgent(
            {
                "structured_response": {
                    "searches": [
                        {"reason": "current context", "query": "latest AI agent frameworks"},
                        {"reason": "official sources", "query": "AI agent frameworks documentation"},
                    ]
                }
            }
        )
    return _DummyAgent(
        {
            "structured_response": {
                "searches": [
                    {
                        "query": "latest AI agent frameworks",
                        "url": "https://example.com",
                        "reason": "high relevance",
                        "relevance_score": 0.95,
                    }
                ]
            }
        }
    )


def _fake_search(query: str, max_results: int):
    return [
        {
            "title": "Result",
            "url": "https://example.com",
            "snippet": f"Snippet for {query}",
        }
    ][:max_results]


def _fake_llm_factory(_: Settings) -> _DummyLlm:
    return _DummyLlm()


def _fake_browse(url: str) -> str:
    return f"Fetched content for {url}"


def test_graph_smoke_run() -> None:
    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_fake_agent_factory,
        browse_fn=_fake_browse,
    )

    result = app.invoke({"query": "latest AI agent frameworks"})

    assert "answer" in result
    assert "stubbed-response" in result["answer"]


def _fake_search_with_empty_result(query: str, max_results: int):
    return [
        {},
        {
            "title": "Result",
            "url": "https://example.com",
            "snippet": f"Snippet for {query}",
        },
    ][:max_results]


def test_graph_skips_malformed_search_results() -> None:
    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search_with_empty_result,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_fake_agent_factory,
        browse_fn=_fake_browse,
    )

    result = app.invoke({"query": "chi e Satoshi Nakamoto"})

    assert "Search failed:" not in result["answer"]
    assert "stubbed-response" in result["answer"]


def test_graph_uses_structured_llm_without_agent_fallback() -> None:
    def _unexpected_agent_factory(*args, **kwargs):
        raise AssertionError("agent_factory fallback should not be used")

    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=lambda _: _StructuredDummyLlm(),
        app_settings=app_settings,
        agent_factory=_unexpected_agent_factory,
        browse_fn=_fake_browse,
    )

    result = app.invoke({"query": "latest AI agent frameworks"})

    assert "answer" in result
    assert "stubbed-response" in result["answer"]


def test_graph_exposes_mermaid_diagram() -> None:
    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_fake_agent_factory,
        browse_fn=_fake_browse,
    )

    mermaid = app.get_graph().draw_mermaid()

    assert isinstance(mermaid, str)
    assert "graph" in mermaid.lower()
