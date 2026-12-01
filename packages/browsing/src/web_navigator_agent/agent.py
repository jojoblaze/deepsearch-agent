from __future__ import annotations

import os
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.mcp import MCPAdapter
from langchain.tools import BaseTool

from deepsearch_core.benchmark import _record_node_timing
from deepsearch_core.guards.binary_read_guard import make_binary_read_guard
from deepsearch_core.observability import get_logger, trace_span
from deepsearch_core.runtime import accepts_invoke_config, build_backend, final_message_text
from deepsearch_core.tool_call_logger import ToolCallLogger
from deepsearch_core.web_tools import current_date_and_time, make_download_binary_file_tool
from ocr_agent.agent import make_ocr_subagent
from web_navigator_agent.prompts import WEB_NAVIGATOR_AGENT_INSTRUCTIONS

logger = get_logger(__name__)
log_tool_calls = ToolCallLogger()


# Official Playwright MCP server (Node.js 20+, launched over stdio).
PLAYWRIGHT_MCP_CONFIG = {
    "mcpServers": {
        "playwright": {
            "command": "npx",
            "args": [
                "-y",
                "@playwright/mcp@latest",
                "--headless",
                "--isolated",
                "--output-dir",
                os.path.join(tempfile.gettempdir(), "playwright-mcp"),
            ],
        }
    }
}

# The server exposes ~20 tools; only the ones needed to read a page are bound to the
# model, to keep the prompt small.
_BROWSER_TOOL_NAMES = {
    "browser_navigate",
    "browser_navigate_back",
    "browser_snapshot",
    "browser_click",
    "browser_type",
    "browser_press_key",
    "browser_wait_for",
    "browser_tabs",
    "browser_evaluate",
    # "browser_close",
}


def _select_browser_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """Keep the Playwright tools, tolerating the `playwright_` prefix from MCPConfig."""
    selected: list[BaseTool] = []
    for item in tools:
        suffix = item.name.rsplit("browser_", 1)[-1]
        if f"browser_{suffix}" in _BROWSER_TOOL_NAMES:
            selected.append(item)
    return selected


@asynccontextmanager
async def playwright_browser_tools() -> AsyncIterator[list[BaseTool]]:
    """Open the Playwright MCP session and yield its browser tools."""
    async with MCPAdapter(PLAYWRIGHT_MCP_CONFIG) as adapter:
        yield _select_browser_tools(await adapter.list_tools())


DeepAgentFactory = Callable[..., Any]
BrowserToolsFactory = Callable[[], Any]

_PDF_GUARD_PROMPT = (
    "Delegate it to the ocr-agent with the `task` tool, passing the saved path; "
    "the ocr-agent converts it to images and returns the extracted text."
)

_FILESYSTEM_PROMPT = (
    "Save PDFs and other binary documents with the "
    "download_binary_file tool, then delegate them to the "
    "ocr-agent with the task tool instead of read_file."
)


def _validate_http_url(url: str) -> str:
    """Return `url` stripped, or raise when it is not an absolute http(s) URL."""
    candidate = (url or "").strip()
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported URL {url!r}: only absolute http(s) URLs can be browsed.")
    return candidate


def build_web_navigator_task(url: str, instructions: str | None = None) -> str:
    """Build the user message that asks the agent to read one page."""
    task = (
        f"Visit the page at {url} and return its main content as clean Markdown.\n\n"
        "Reproduce the content verbatim and in full, without summarizing it or adding "
        "any commentary of your own."
    )
    if instructions and instructions.strip():
        task = f"{task}\n\nAdditional instructions:\n{instructions.strip()}"
    return task


def make_web_navigator_agent(
    llm: Any,
    browser_tools: Sequence[BaseTool],
    *,
    build_deep_agent: DeepAgentFactory,
    backend: CompositeBackend,
) -> Any:
    """Build the web navigator agent around an already-connected browser tool set.

    `browser_tools` stay bound to the MCP session they were listed from, so the
    returned agent has to be invoked before that session is closed.
    """
    return build_deep_agent(
        name="web_navigator_agent",
        model=llm,
        system_prompt=WEB_NAVIGATOR_AGENT_INSTRUCTIONS,
        tools=[
            current_date_and_time,
            make_download_binary_file_tool(backend),
            *browser_tools,
        ],
        backend=backend,
        middleware=[
            FilesystemMiddleware(backend=backend, system_prompt=_FILESYSTEM_PROMPT),
            log_tool_calls,
            make_binary_read_guard(_PDF_GUARD_PROMPT),
        ],
        subagents=[make_ocr_subagent(backend)],
    )


async def _browse_urls(
    urls: Sequence[str],
    llm: Any,
    *,
    instructions: str | None,
    build_deep_agent: DeepAgentFactory | None,
    load_browser_tools: BrowserToolsFactory | None,
    callbacks: Sequence[Any],
) -> list[str]:
    """Visit every URL in one browser session, returning the Markdown of each page.

    The MCP session is held open for the whole run: its tools are bound to that
    session, so closing it earlier would drop the browser state between calls.
    """
    if not urls:
        raise ValueError("At least one URL is required to run the web navigator agent.")

    targets = [_validate_http_url(url) for url in urls]
    build_deep_agent = build_deep_agent or create_deep_agent
    load_browser_tools = load_browser_tools or playwright_browser_tools

    backend = build_backend()
    markdowns: list[str] = []

    with trace_span("web_navigator_agent", logger=logger):
        async with load_browser_tools() as browser_tools:
            if not browser_tools:
                raise RuntimeError("Playwright MCP did not expose any browser tools.")

            started = time.perf_counter()
            agent = make_web_navigator_agent(
                llm,
                browser_tools,
                build_deep_agent=build_deep_agent,
                backend=backend,
            )
            _record_node_timing("make_web_navigator_agent", started)

            invoke_kwargs: dict[str, Any] = {}
            if callbacks and accepts_invoke_config(agent.ainvoke):
                invoke_kwargs["config"] = {"callbacks": list(callbacks)}

            for url in targets:
                with trace_span("web_navigator_url", logger=logger, url=url):
                    result = await agent.ainvoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": build_web_navigator_task(url, instructions),
                                }
                            ]
                        },
                        **invoke_kwargs,
                    )
                markdowns.append(final_message_text(result))

    return markdowns


async def run_web_navigator_agent(
    url: str,
    llm: Any,
    *,
    instructions: str | None = None,
    build_deep_agent: DeepAgentFactory | None = None,
    load_browser_tools: BrowserToolsFactory | None = None,
    callbacks: Sequence[Any] = (),
) -> str:
    """Visit a single `url` and return the page content as a Markdown string."""
    markdowns = await _browse_urls(
        [url],
        llm,
        instructions=instructions,
        build_deep_agent=build_deep_agent,
        load_browser_tools=load_browser_tools,
        callbacks=callbacks,
    )
    return markdowns[0]


async def run_web_navigator_urls(
    urls: Sequence[str],
    llm: Any,
    *,
    instructions: str | None = None,
    build_deep_agent: DeepAgentFactory | None = None,
    load_browser_tools: BrowserToolsFactory | None = None,
    callbacks: Sequence[Any] = (),
) -> list[str]:
    """Visit each URL of `urls`, returning one Markdown string per URL."""
    return await _browse_urls(
        urls,
        llm,
        instructions=instructions,
        build_deep_agent=build_deep_agent,
        load_browser_tools=load_browser_tools,
        callbacks=callbacks,
    )
