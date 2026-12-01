from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pymupdf
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepsearch_agent.agent.nodes import build_nodes
from deepsearch_core.config import Settings
from deepsearch_core.guards.binary_read_guard import make_binary_read_guard


class _MarkdownAgent:
    """Stub deep agent that answers with a Markdown page, like the browsing agent."""

    def __init__(self, markdown: str) -> None:
        self._markdown = markdown

    def invoke(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"messages": [AIMessage(content=self._markdown)]}

    async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"messages": [AIMessage(content=self._markdown)]}


@asynccontextmanager
async def _fake_browser_tools():
    yield [object()]


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _ToolCallingFakeModel:
        return self


def _pdf_backend(tmp_path) -> FilesystemBackend:
    doc = pymupdf.open()
    try:
        doc.new_page().insert_text((72, 72), "Annual report")
        payload = doc.tobytes()
    finally:
        doc.close()
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend.upload_files([("/downloads/report.pdf", payload)])
    return backend


def test_browse_pages_binds_backend_and_guards_pdf_reads(monkeypatch, tmp_path) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> _MarkdownAgent:
        captured.update(kwargs)
        return _MarkdownAgent("# Annual report\n\nAnnual report content")

    monkeypatch.chdir(tmp_path)

    _, _, _, _, browse_pages, _ = build_nodes(
        lambda query, max_results: [],
        lambda _: object(),
        Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model"),
        deep_agent_factory=fake_create_deep_agent,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(
        browse_pages(
            {
                "search_results": [
                    {
                        "reason": "r",
                        "query": "ferrari bilancio",
                        "url": "https://example.com",
                        "snippet": "s",
                    }
                ]
            }
        )
    )

    assert isinstance(result["search_results"], list)
    assert result["search_results"][0]["url"] == "https://example.com"
    assert result["search_results"][0]["snippet"] == "s"
    assert result["search_results"][0]["page_content"] == "# Annual report\n\nAnnual report content"
    # Browsing returns the Markdown of the final message, not a structured response.
    assert "response_format" not in captured

    backend = captured["backend"]
    assert isinstance(backend, CompositeBackend)
    # Summarization and subagents must share the filesystem backend, otherwise
    # conversation-history offloading fails with KeyError: 'files'.
    assert captured["middleware"][0].backend is backend
    assert [getattr(middleware, "name", None) for middleware in captured["middleware"]] == [
        "FilesystemMiddleware",
        "log_tool_calls",
        "redirect_binary_reads",
    ]
    assert [getattr(middleware, "name", None) for middleware in captured["subagents"][0]["middleware"]] == [
        "redirect_binary_reads"
    ]
    # A non-string prompt (e.g. a one-element tuple) is sent as a content-block
    # array such as ["Perform OCR ..."], which OpenAI-compatible servers reject.
    assert isinstance(captured["subagents"][0]["system_prompt"], str)


def test_browse_pages_keeps_browser_session_open_while_the_agent_runs(monkeypatch, tmp_path) -> None:
    """The MCP session owns the browser state, so it must outlive the agent run."""
    session: dict[str, bool] = {"open": False}
    session_state_during_run: list[bool] = []

    @asynccontextmanager
    async def _tracked_browser_tools():
        session["open"] = True
        try:
            yield [object()]
        finally:
            session["open"] = False

    class _SessionAwareAgent(_MarkdownAgent):
        async def ainvoke(self, *_: Any, **__: Any) -> dict[str, Any]:
            session_state_during_run.append(session["open"])
            return {"messages": [AIMessage(content="# Annual report")]}

    def fake_create_deep_agent(**kwargs: Any) -> _SessionAwareAgent:
        return _SessionAwareAgent("# Annual report")

    monkeypatch.chdir(tmp_path)

    _, _, _, _, browse_pages, _ = build_nodes(
        lambda query, max_results: [],
        lambda _: object(),
        Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model"),
        deep_agent_factory=fake_create_deep_agent,
        browser_tools_factory=_tracked_browser_tools,
    )

    result = asyncio.run(
        browse_pages(
            {
                "search_results": [
                    {"reason": "r", "query": "ferrari bilancio", "url": "https://example.com"}
                ]
            }
        )
    )

    assert session_state_during_run == [True]
    assert session["open"] is False
    assert result["search_results"][0]["url"] == "https://example.com"


def test_browse_pages_errors_when_agent_returns_no_content(monkeypatch, tmp_path) -> None:
    def fake_create_deep_agent(**kwargs: Any) -> _MarkdownAgent:
        return _MarkdownAgent("")

    monkeypatch.chdir(tmp_path)

    _, _, _, _, browse_pages, _ = build_nodes(
        lambda query, max_results: [],
        lambda _: object(),
        Settings(OPENAI_API_KEY="test-key", OPENAI_MODEL="dummy-model"),
        deep_agent_factory=fake_create_deep_agent,
        browser_tools_factory=_fake_browser_tools,
    )

    result = asyncio.run(
        browse_pages(
            {
                "search_results": [
                    {"reason": "r", "query": "ferrari bilancio", "url": "https://example.com"}
                ]
            }
        )
    )

    assert "did not return any page content" in result["error"]


def test_read_file_on_pdf_is_redirected(tmp_path) -> None:
    model = _ToolCallingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"file_path": "/downloads/report.pdf"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_deep_agent(
        model=model,
        system_prompt="test",
        tools=[],
        backend=_pdf_backend(tmp_path),
        middleware=[
            make_binary_read_guard("Delegate it to the ocr-agent with the task tool.")
        ],
    )

    result = agent.invoke({"messages": [HumanMessage(content="read the pdf")]})

    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert tool_messages[0].status == "error"
    assert "not readable as text" in tool_messages[0].content
    assert all(
        block["type"] != "file"
        for message in result["messages"]
        for block in message.content_blocks
    )
