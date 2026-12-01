import asyncio
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage

from deepsearch_agent.agent.graph import build_graph
from deepsearch_core.config import Settings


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


class _MarkdownAgent:
    """Stub deep agent that answers with Markdown, like the browsing agent."""

    def __init__(self, markdown: str) -> None:
        self._markdown = markdown

    def invoke(self, _: object) -> dict[str, object]:
        return {"messages": [AIMessage(content=self._markdown)]}

    async def ainvoke(self, _: object) -> dict[str, object]:
        return {"messages": [AIMessage(content=self._markdown)]}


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
    if name == "web_navigator_agent":
        return _MarkdownAgent("# Result\n\nPage content")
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
    assert agent_names == ["planning_agent", "search evaluator agent", "web_navigator_agent"]


def test_web_search_passes_supported_response_format_to_agent() -> None:
    """create_agent only accepts Pydantic models, dataclasses, TypedDicts or JSON schemas."""
    from langchain.agents.structured_output import ToolStrategy

    missing = object()

    def _validating_agent_factory(*, name: str, response_format=missing, **kwargs):
        if name == "web_navigator_agent":
            # Browsing returns the Markdown of the final message, not a structured response.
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
