from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from web_navigator_agent.web_navigator_agent import (
    build_web_navigator_task,
    run_web_navigator_agent,
    run_web_navigator_urls,
)


class _StubAgent:
    """Stub deep agent that answers each prompt with the configured Markdown."""

    def __init__(self, prompts: list[str], replies: dict[str, str]) -> None:
        self._prompts = prompts
        self._replies = replies

    async def ainvoke(self, payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        prompt = payload["messages"][0]["content"]
        self._prompts.append(prompt)
        url = next(url for url in self._replies if url in prompt)
        return {"messages": [AIMessage(content=self._replies[url])]}


@asynccontextmanager
async def _browser_tools():
    yield [object()]


def _agent_factory(prompts: list[str], replies: dict[str, str]):
    def _build(**_: Any) -> _StubAgent:
        return _StubAgent(prompts, replies)

    return _build


def test_build_web_navigator_task_mentions_the_url_and_extra_instructions() -> None:
    task = build_web_navigator_task("https://example.com/page", "Solo la tabella prezzi")

    assert "https://example.com/page" in task
    assert "verbatim and in full" in task
    assert "Additional instructions:\nSolo la tabella prezzi" in task


def test_build_web_navigator_task_without_instructions_adds_no_section() -> None:
    task = build_web_navigator_task("https://example.com/page", "   ")

    assert "Additional instructions" not in task


def test_run_web_navigator_agent_returns_the_markdown_answer(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    prompts: list[str] = []

    markdown = asyncio.run(
        run_web_navigator_agent(
            "https://example.com/page",
            object(),
            build_deep_agent=_agent_factory(
                prompts, {"https://example.com/page": "# Page\n\nBody"}
            ),
            load_browser_tools=_browser_tools,
        )
    )

    assert markdown == "# Page\n\nBody"
    assert prompts == [build_web_navigator_task("https://example.com/page")]


def test_run_web_navigator_urls_visits_every_url_in_one_session(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    prompts: list[str] = []
    session_events: list[str] = []

    @asynccontextmanager
    async def _tracked_browser_tools():
        session_events.append("open")
        try:
            yield [object()]
        finally:
            session_events.append("closed")

    markdowns = asyncio.run(
        run_web_navigator_urls(
            ["https://a.example", "https://b.example"],
            object(),
            build_deep_agent=_agent_factory(
                prompts,
                {"https://a.example": "A", "https://b.example": "B"},
            ),
            load_browser_tools=_tracked_browser_tools,
        )
    )

    assert markdowns == ["A", "B"]
    assert prompts == [
        build_web_navigator_task("https://a.example"),
        build_web_navigator_task("https://b.example"),
    ]
    assert session_events == ["open", "closed"]


def test_unsupported_url_scheme_is_rejected(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="only absolute http"):
        asyncio.run(
            run_web_navigator_agent(
                "ftp://example.com/file",
                object(),
                build_deep_agent=_agent_factory([], {}),
                load_browser_tools=_browser_tools,
            )
        )
