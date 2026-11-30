import asyncio
from contextlib import asynccontextmanager

from deepsearch_agent.agent.graph import build_graph
from deepsearch_agent.config import Settings


class _DummyResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DummyLlm:
    def invoke(self, prompt: str) -> _DummyResponse:
        return _DummyResponse(f"stubbed-response: {prompt[:30]}")


class _DummyAgent:
    def __init__(self, response: dict[str, object]) -> None:
        self._response = response

    def invoke(self, _: object) -> dict[str, object]:
        return self._response

    async def ainvoke(self, _: object) -> dict[str, object]:
        return self._response


class _RecordingAgent:
    """Stub deep agent that records browsing results through the bound tool."""

    def __init__(self, tools: list[object], records: list[dict[str, object]]) -> None:
        self._tools = tools
        self._records = records

    def _record(self) -> dict[str, object]:
        tool = next(t for t in self._tools if getattr(t, "name", None) == "record_browsing_result")
        for entry in self._records:
            tool.invoke(entry)
        return {"messages": []}

    def invoke(self, _: object) -> dict[str, object]:
        return self._record()

    async def ainvoke(self, _: object) -> dict[str, object]:
        return self._record()


@asynccontextmanager
async def _fake_browser_tools():
    yield [object()]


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
    if name == "researcher_agent":
        return _RecordingAgent(
            list(kwargs.get("tools", [])),
            [
                {
                    "query": "latest AI agent frameworks",
                    "title": "Result",
                    "url": "https://example.com",
                    "snippet": "Snippet",
                    "page_content": "Page content",
                }
            ],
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
        deep_agent_factory=_fake_agent_factory,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(app.ainvoke({"query": "latest AI agent frameworks"}))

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
        deep_agent_factory=_fake_agent_factory,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(app.ainvoke({"query": "chi e Satoshi Nakamoto"}))

    assert "Search failed:" not in result["answer"]
    assert "stubbed-response" in result["answer"]


def test_graph_uses_agent_for_structured_output() -> None:
    agent_names: list[str] = []

    def _recording_agent_factory(*, name: str, **kwargs):
        agent_names.append(name)
        return _fake_agent_factory(name=name, **kwargs)

    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_recording_agent_factory,
        browse_fn=_fake_browse,
        deep_agent_factory=_recording_agent_factory,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(app.ainvoke({"query": "latest AI agent frameworks"}))

    assert "answer" in result
    assert "stubbed-response" in result["answer"]
    assert agent_names == ["planning_agent", "search evaluator agent", "researcher_agent"]


def test_web_search_passes_supported_response_format_to_agent() -> None:
    """create_agent only accepts Pydantic models, dataclasses, TypedDicts or JSON schemas."""
    from langchain.agents.structured_output import ToolStrategy

    missing = object()

    def _validating_agent_factory(*, name: str, response_format=missing, **kwargs):
        if name == "researcher_agent":
            # Browsing collects results through record_browsing_result, not response_format.
            assert response_format is missing
        else:
            ToolStrategy(schema=response_format)
        return _fake_agent_factory(name=name, **kwargs)

    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_validating_agent_factory,
        browse_fn=_fake_browse,
        deep_agent_factory=_validating_agent_factory,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(app.ainvoke({"query": "latest AI agent frameworks"}))

    assert "Search failed:" not in result["answer"]
    assert "stubbed-response" in result["answer"]


def test_graph_exposes_mermaid_diagram() -> None:
    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(
        search_fn=_fake_search,
        llm_factory=_fake_llm_factory,
        app_settings=app_settings,
        agent_factory=_fake_agent_factory,
        browse_fn=_fake_browse,
        deep_agent_factory=_fake_agent_factory,
        browser_tools_factory=_fake_browser_tools,
    )

    mermaid = app.get_graph().draw_mermaid()

    assert isinstance(mermaid, str)
    assert "graph" in mermaid.lower()
