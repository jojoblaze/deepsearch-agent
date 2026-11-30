from __future__ import annotations
from contextlib import asynccontextmanager
from html.parser import HTMLParser
import inspect
import json
import os
import tempfile
import time
from pathlib import PurePosixPath
from typing import Any, AsyncIterator, Callable, TypedDict

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend, StoreBackend
import httpx

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage
from langfuse import Langfuse

from deepsearch_agent.agent.guards.binary_read_guard import make_binary_read_guard
from deepsearch_agent.agent.models import WebSearchNavigationPlan, WebSearchPlan, WebSearchPlanResult, WebSearchResult, WebSearchResultItem
from deepsearch_agent.agent.state import AgentState
from deepsearch_agent.agent.prompts import PLANNER_AGENT_INSTRUCTIONS, WEB_NAVIGATOR_AGENT_INSTRUCTIONS, SEARCH_RESULTS_EVALUATION_INSTRUCTIONS, SYNTHESIZER_AGENT_INSTRUCTIONS
from deepsearch_agent.agent.tools.pdf_to_image import make_pdf_to_image_tool
from deepsearch_agent.agent.tools.web_tools import (
    current_date_and_time,
    make_download_binary_file_tool,
    make_record_browsing_result_tool,
)
from deepsearch_agent.agent.web_helper import _extract_text_from_html
from deepsearch_agent.benchmark import get_current_collector
from deepsearch_agent.config import Settings
from deepsearch_agent.observability import get_logger, trace_span
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import AgentMiddleware
from langchain.mcp import MCPAdapter
from langchain.tools import BaseTool
from langchain.tools.tool_node import ToolCallRequest

from pydantic import BaseModel, Field
from langfuse.langchain import CallbackHandler
from deepsearch_agent.config import settings

from typing import Sequence

logger = get_logger(__name__)

langfuse_handler: CallbackHandler | None = None
if settings.langfuse_api_key and settings.langfuse_secret_key and settings.langfuse_base_url_key:
    try:
        Langfuse(
            public_key=settings.langfuse_api_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url_key,
        )
        langfuse_handler = CallbackHandler()
    except Exception as exc:
        logger.warning("Langfuse initialization failed: %s", exc)


def _accepts_invoke_config(invoke_fn: Callable[..., Any]) -> bool:
    try:
        invoke_parameters = inspect.signature(invoke_fn).parameters
    except (TypeError, ValueError):
        return False

    return "config" in invoke_parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in invoke_parameters.values()
    )


def _invoke_with_optional_langfuse_callbacks(runnable: Any, payload: Any) -> Any:
    invoke_fn = getattr(runnable, "invoke", None)
    if not callable(invoke_fn):
        raise TypeError("Runnable does not expose a callable invoke method.")

    invoke_kwargs: dict[str, Any] = {}
    if langfuse_handler is not None and _accepts_invoke_config(invoke_fn):
        invoke_kwargs["config"] = {"callbacks": [langfuse_handler]}

    return invoke_fn(payload, **invoke_kwargs)


async def _ainvoke_with_optional_langfuse_callbacks(runnable: Any, payload: Any) -> Any:
    ainvoke_fn = getattr(runnable, "ainvoke", None)
    if not callable(ainvoke_fn):
        raise TypeError("Runnable does not expose a callable ainvoke method.")

    invoke_kwargs: dict[str, Any] = {}
    if langfuse_handler is not None and _accepts_invoke_config(ainvoke_fn):
        invoke_kwargs["config"] = {"callbacks": [langfuse_handler]}

    return await ainvoke_fn(payload, **invoke_kwargs)


SearchFn = Callable[[str, int], list[dict[str, str]]]
BrowseFn = Callable[[str], str]
LlmFactory = Callable[[Settings], Any]
AgentFactory = Callable[..., Any]
DeepAgentFactory = Callable[..., Any]
BrowserToolsFactory = Callable[[], Any]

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





def default_browse_fn(url: str, timeout_seconds: float = 10.0) -> str:
    started = time.perf_counter()
    with trace_span("api.browse_url", logger=logger, url=url):
        response = httpx.get(
            url,
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "deepsearch-agent/0.1"},
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "html" in content_type:
            text = _extract_text_from_html(response.text)
        else:
            text = " ".join(response.text.split())

    collector = get_current_collector()
    if collector is not None:
        collector.add_api_call(
            "browse_url",
            duration_ms=(time.perf_counter() - started) * 1000,
            status="ok",
            url=url,
        )
    return text





class ToolCallLogger(AgentMiddleware):
    """Log every tool call, in both sync and async agent executions."""

    name = "log_tool_calls"

    @staticmethod
    def _log(request: ToolCallRequest) -> None:
        call = request.tool_call
        logger.info(
            "tool_call",
            extra={"event": {"event_name": "tool_call", "tool_name": call["name"], "tool_args": call["args"]}},
        )

    def wrap_tool_call(self, request, handler):
        self._log(request)
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        self._log(request)
        return await handler(request)


log_tool_calls = ToolCallLogger()







def _record_node_timing(node_name: str, started: float) -> None:
    collector = get_current_collector()
    if collector is not None:
        collector.add_node_timing(node_name, (time.perf_counter() - started) * 1000)


def _invoke_structured_response(
    llm: Any,
    *,
    schema: type[BaseModel],
    system_prompt: str,
    user_content: str,
    agent_factory: AgentFactory,
    agent_name: str,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
    middleware: list[Callable[..., Any]] | None = None,
) -> BaseModel | dict[str, Any]:
    """Invoke the LLM with structured output if supported, otherwise use a fallback agent to get structured response."""

    # structured_output_fn = getattr(llm, "with_structured_output", None)
    # if callable(structured_output_fn):
    #     runnable = structured_output_fn(schema)
    #     return _invoke_with_optional_langfuse_callbacks(
    #         runnable,
    #         [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": user_content},
    #         ],
    #     )
    fallback_agent = agent_factory(
        name=agent_name,
        model=llm,
        system_prompt=system_prompt,
        tools=tools,
        response_format=schema,
        middleware=middleware,
    )
    response = _invoke_with_optional_langfuse_callbacks(
        fallback_agent,
        {"messages": [{"role": "user", "content": user_content}]},
    )
    return response.get("structured_response", {})



def build_nodes(
    search_fn: SearchFn,
    llm_factory: LlmFactory,
    app_settings: Settings,
    agent_factory: AgentFactory = create_agent,
    browse_fn: BrowseFn = default_browse_fn,
    deep_agent_factory: DeepAgentFactory | None = None,
    browser_tools_factory: BrowserToolsFactory | None = None,
):
    """Build the nodes for the deep-search workflow graph."""

    def plan_query(state: AgentState) -> AgentState:
        """Plan a set of web search queries to answer the user's query."""
        started = time.perf_counter()
        try:
            with trace_span("node.plan_query", logger=logger):
                query = state.get("query", "").strip()
                if not query:
                    return {"error": "Empty query provided."}

                try:
                    llm = llm_factory(app_settings)
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Cannot initialize LLM: {exc}"}

                try:
                    structured_plan = _invoke_structured_response(
                        llm,
                        schema=WebSearchPlan,
                        system_prompt=PLANNER_AGENT_INSTRUCTIONS,
                        user_content=query,
                        agent_factory=agent_factory,
                        agent_name="planning_agent",
                        tools=[current_date_and_time],
                        middleware=[log_tool_calls]
                    )
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Planning the search queries failed: {exc}"}

                results = []
                if isinstance(structured_plan, WebSearchPlan) and structured_plan.searches:
                    for search in structured_plan.searches:
                        results.append({"reason": search.reason, "query": search.query})
                elif isinstance(structured_plan, dict):
                    searches = structured_plan.get("searches", [])
                    if searches and isinstance(searches[0], dict):
                        for search in searches:
                            reason = search.get("reason", "No reason provided.")
                            query = search.get("query", "").strip()
                            if query:
                                results.append({"reason": reason, "query": query})

                collector = get_current_collector()
                if collector is not None:
                    collector.increment("planned_queries", len(results))
                return {"search_tasks": results}
        finally:
            _record_node_timing("plan_query", started)



    def web_search(state: AgentState) -> AgentState:
        """Perform web searches for the planned queries and return the results."""
        started = time.perf_counter()
        try:
            with trace_span("node.web_search", logger=logger):
                tasks = state.get("search_tasks", [])
                if not tasks:
                    return {"error": "No search tasks available for search."}
                search_results_list = []
                for task in tasks:
                    try:
                        task_result = search_fn(task["query"], app_settings.search_max_results)
                        result_items = []
                        for tr in task_result:
                            if not isinstance(tr, dict):
                                continue
                            url = (tr.get("url") or "").strip()
                            if not url:
                                continue
                            wsr = WebSearchResultItem(
                                title=(tr.get("title") or "Untitled").strip(),
                                url=url,
                                snippet=(tr.get("snippet") or "").strip(),
                            )
                            result_items.append(wsr.model_dump())
                        webSearchResults = WebSearchResult(query=task["query"], results=result_items)
                        search_results_list.append(webSearchResults)
                    except Exception as exc:  # noqa: BLE001
                        return {"error": f"Web search failed: {exc}"}
                results = WebSearchPlanResult(searches=search_results_list)
                return {"search_results": results}
        finally:
            _record_node_timing("web_search", started)

    def search_evaluation(state: AgentState) -> AgentState:
        """Evaluate the relevance of web search results and return a navigation plan."""
        started = time.perf_counter()
        try:
            with trace_span("node.search_evaluation", logger=logger):
                if state.get("error"):
                    return {}

                search_results = state.get("search_results", [])
                if not search_results:
                    return {"error": "No evaluation tasks available for search."}

                results_payload: dict[str, Any] = {}
                if isinstance(search_results, BaseModel):
                    results_payload = search_results.model_dump()
                    evaluation_input = search_results.model_dump_json(indent=2)
                elif isinstance(search_results, dict):
                    results_payload = search_results
                    evaluation_input = str(search_results)
                else:
                    evaluation_input = str(search_results)

                try:
                    llm = llm_factory(app_settings)
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Cannot initialize LLM: {exc}"}

                try:
                    structured_plan = _invoke_structured_response(
                        llm,
                        schema=WebSearchNavigationPlan,
                        system_prompt=SEARCH_RESULTS_EVALUATION_INSTRUCTIONS,
                        user_content=evaluation_input,
                        agent_factory=agent_factory,
                        agent_name="search evaluator agent",
                        middleware=[log_tool_calls]
                    )
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Search evaluation failed: {exc}"}

                evaluated_items: list[dict[str, str]] = []

                if isinstance(structured_plan, WebSearchNavigationPlan):
                    navigation_items = structured_plan.searches
                elif isinstance(structured_plan, dict):
                    navigation_items = structured_plan.get("searches", [])
                else:
                    navigation_items = []

                searches_by_query: dict[str, list[dict[str, str]]] = {}
                for search in results_payload.get("searches", []):
                    query = (search.get("query") or "").strip()
                    items = search.get("results") or []
                    if query and isinstance(items, list):
                        searches_by_query[query] = [item for item in items if isinstance(item, dict)]

                for nav in navigation_items:
                    if isinstance(nav, BaseModel):
                        nav_data = nav.model_dump()
                    elif isinstance(nav, dict):
                        nav_data = nav
                    else:
                        continue

                    query = (nav_data.get("query") or "").strip()
                    url = (nav_data.get("url") or "").strip()
                    if not query or not url:
                        continue

                    for item in searches_by_query.get(query, []):
                        if (item.get("url") or "").strip() == url:
                            evaluated_items.append({
                                "query": query,
                                "title": (item.get("title") or "Untitled").strip(),
                                "url": url,
                                "snippet": (item.get("snippet") or "").strip(),
                                "reason": (nav_data.get("reason") or "").strip(),
                                "relevance_score": float(nav_data.get("relevance_score", 0)),
                            })
                            break

                if not evaluated_items:
                    return {"error": "Search evaluation did not select any usable results."}

                return {"search_results": evaluated_items}
        finally:
            _record_node_timing("search_evaluation", started)

    def select_best_results(state: AgentState) -> AgentState:
        """Select the best search results based on relevance scores for each query, keeping the top 3 results per query."""
        started = time.perf_counter()
        try:
            with trace_span("node.select_best_results", logger=logger):
                if state.get("error"):
                    return {}

                search_results = state.get("search_results", [])
                if not search_results:
                    return {"error": "No search results available for selection."}

                grouped_results: dict[str, list[dict[str, Any]]] = {}
                for result in search_results:
                    if not isinstance(result, dict):
                        continue
                    query = (result.get("query") or "").strip()
                    if not query:
                        continue
                    grouped_results.setdefault(query, []).append(result)

                if not grouped_results:
                    return {"error": "No valid search results available for selection."}

                best_results: list[dict[str, Any]] = []
                for query_results in grouped_results.values():
                    sorted_results = sorted(
                        query_results,
                        key=lambda x: float(x.get("relevance_score", 0) or 0),
                        reverse=True,
                    )
                    best_results.extend(sorted_results[:3])

                collector = get_current_collector()
                if collector is not None:
                    collector.increment("selected_results", len(best_results))

                return {"search_results": best_results}
        finally:
            _record_node_timing("select_best_results", started)

    async def browse_pages(state: AgentState) -> AgentState:
        """Browse the selected URLs with Playwright and return page contents."""
        started = time.perf_counter()
        try:
            with trace_span("node.browse_pages", logger=logger):
                if state.get("error"):
                    return {}

                tasks = state.get("search_results", [])
                if not tasks:
                    return {"error": "No search results available for browsing."}

                try:
                    llm = llm_factory(app_settings)
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Cannot initialize LLM: {exc}"}

                project_dir = os.getcwd()

                backend = CompositeBackend(
                    default=FilesystemBackend(root_dir=os.path.join(project_dir, "filesystem-backend"), virtual_mode=True), 
                    routes={"/memories/": FilesystemBackend(root_dir=os.path.join(project_dir, "deepsearch-memories"), virtual_mode=True)},
                )
                download_binary_file_tool = make_download_binary_file_tool(backend)

                pdf_to_image = make_pdf_to_image_tool(backend=backend)

                researcher_pdf_guard = make_binary_read_guard(
                    "Delegate it to the ocr-agent with the `task` tool, passing the saved path; "
                    "the ocr-agent converts it to images and returns the extracted text."
                )
                ocr_pdf_guard = make_binary_read_guard(
                    "Convert it to images with the pdf_to_image tool first, then read the returned image paths."
                )

                ocr_subagent = {
                    "name": "ocr-agent",
                    "description": "Used to perform Optical Character Recognition (OCR) on images",
                    "system_prompt": (
                        "Perform Optical Character Recognition (OCR) on pdf or image data. "
                        "If the input is a PDF, first convert it to images using the pdf_to_image tool before performing OCR. "
                        "Ensure that the extracted text preserves the original layout and formatting as much as possible. "
                        "The output should be the extracted text formatted in Markdown."
                    ),
                    "tools": [pdf_to_image],
                    "middleware": [ocr_pdf_guard],
                    # "model": "glm-ocr",  # Optional override, defaults to main agent model
                }
                subagents = [ocr_subagent]

                records: list[dict[str, Any]] = []
                record_browsing_result = make_record_browsing_result_tool(records)

                build_deep_agent = deep_agent_factory or create_deep_agent
                load_browser_tools = browser_tools_factory or playwright_browser_tools

                try:
                    async with load_browser_tools() as browser_tools:
                        if not browser_tools:
                            return {"error": "Playwright MCP did not expose any browser tools."}

                        researcher_deep_agent = build_deep_agent(
                            name="researcher_agent",
                            model=llm,
                            system_prompt=WEB_NAVIGATOR_AGENT_INSTRUCTIONS,
                            tools=[
                                current_date_and_time,
                                download_binary_file_tool,
                                record_browsing_result,
                                *browser_tools,
                            ],
                            backend=backend,
                            middleware=[FilesystemMiddleware(
                                    backend=backend,
                                    system_prompt=(
                                        "Save PDFs and other binary documents with the "
                                        "download_binary_file tool, then delegate them to the "
                                        "ocr-agent with the task tool instead of read_file."
                                    ),
                                ),
                                log_tool_calls,
                                researcher_pdf_guard,
                            ],
                            subagents=subagents
                        )
                        await _ainvoke_with_optional_langfuse_callbacks(
                            researcher_deep_agent,
                            {
                                "messages": [{
                                    "role": "user",
                                    "content": json.dumps(tasks, ensure_ascii=False, indent=2),
                                }]
                            },
                        )
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Web browsing failed: {exc}"}

                if not records:
                    return {
                        "error": (
                            "Web browsing did not record any results: the researcher agent "
                            "must call record_browsing_result for every visited page."
                        )
                    }

                flattened_results = records

                collector = get_current_collector()
                if collector is not None:
                    collector.increment("search_results", len(flattened_results))
                    collector.increment(
                        "browsed_urls",
                        sum(1 for item in flattened_results if item.get("page_content")),
                    )

                return {"search_results": flattened_results}
        finally:
            _record_node_timing("browse_pages", started)


    def synthesize_answer(state: AgentState) -> AgentState:
        """Synthesize an answer based on the browsed search results."""
        started = time.perf_counter()
        try:
            with trace_span("node.synthesize_answer", logger=logger):
                if state.get("error"):
                    return {"answer": f"Search failed: {state['error']}"}

                query = state.get("query", "")
                results = state.get("search_results", [])
                if not results:
                    return {"answer": f"No useful web results found for: {query}"}

                try:
                    llm = llm_factory(app_settings)
                except Exception as exc:  # noqa: BLE001
                    return {"answer": f"Cannot initialize LLM: {exc}"}

                sources = "\n".join(
                    f"- {item.get('title', 'Untitled')} | {item.get('url', '')} | {item.get('page_content') or item.get('snippet', '')}"
                    for item in results
                )
                prompt = (
                    SYNTHESIZER_AGENT_INSTRUCTIONS + "\n\n"
                    f"Query: {query}\n\n"
                    f"Sources:\n{sources}"
                )
                try:
                    response = _invoke_with_optional_langfuse_callbacks(
                        llm, [HumanMessage(content=prompt)]
                    )
                except Exception as exc:  # noqa: BLE001
                    return {"answer": f"LLM synthesis failed: {exc}"}
                content = response.content if isinstance(response.content, str) else str(response.content)
                return {"answer": content}
        finally:
            _record_node_timing("synthesize_answer", started)

    return plan_query, web_search, search_evaluation, select_best_results, browse_pages, synthesize_answer
