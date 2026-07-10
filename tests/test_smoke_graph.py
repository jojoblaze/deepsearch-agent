from deepsearch_agent.agent.graph import build_graph
from deepsearch_agent.config import Settings


class _DummyResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DummyLlm:
    def invoke(self, prompt: str) -> _DummyResponse:
        return _DummyResponse(f"stubbed-response: {prompt[:30]}")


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


def test_graph_smoke_run() -> None:
    app_settings = Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model", SEARCH_MAX_RESULTS=3)
    app = build_graph(search_fn=_fake_search, llm_factory=_fake_llm_factory, app_settings=app_settings)

    result = app.invoke({"query": "latest AI agent frameworks"})

    assert "answer" in result
    assert "stubbed-response" in result["answer"]
