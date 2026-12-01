from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.tools import BaseTool
from langchain_core.messages import HumanMessage
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel

from deepsearch_agent.agent.models import (
    WebSearchNavigationPlan,
    WebSearchPlan,
    WebSearchPlanResult,
    WebSearchResult,
    WebSearchResultItem,
)
from deepsearch_agent.agent.prompts import (
    PLANNER_AGENT_INSTRUCTIONS,
    SEARCH_RESULTS_EVALUATION_INSTRUCTIONS,
    SYNTHESIZER_AGENT_INSTRUCTIONS,
)
from deepsearch_agent.agent.state import AgentState
from deepsearch_core.benchmark import _record_node_timing, get_current_collector
from deepsearch_core.config import Settings, settings
from deepsearch_core.observability import get_logger, trace_span
from deepsearch_core.tool_call_logger import ToolCallLogger
from deepsearch_core.web_helper import _extract_text_from_html
from deepsearch_core.web_tools import current_date_and_time
from web_navigator_agent.agent import run_web_navigator_urls

logger = get_logger(__name__)
log_tool_calls = ToolCallLogger()


langfuse_handler: CallbackHandler | None = None
if settings.langfuse_api_key and settings.langfuse_secret_key and settings.langfuse_base_url_key:
    try:
        Langfuse(
            public_key=settings.langfuse_api_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url_key,
        )
        langfuse_handler = CallbackHandler()
    except Exception as exc:  # noqa: BLE001 - a tracing failure must not abort the run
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


SearchFn = Callable[[str, int], list[dict[str, str]]]
BrowseFn = Callable[[str], str]
LlmFactory = Callable[[Settings], Any]
AgentFactory = Callable[..., Any]
DeepAgentFactory = Callable[..., Any]
BrowserToolsFactory = Callable[[], Any]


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
                if state.get("error"):
                    return {}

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

                targets = [
                    (item, str(item.get("url") or "").strip())
                    for item in tasks
                    if str(item.get("url") or "").strip()
                ]
                if not targets:
                    return {"error": "No browsable URL among the search results."}

                try:
                    llm = llm_factory(app_settings)
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Cannot initialize LLM: {exc}"}

                try:
                    markdowns = await run_web_navigator_urls(
                        [url for _item, url in targets],
                        llm,
                        build_deep_agent=deep_agent_factory,
                        load_browser_tools=browser_tools_factory,
                        callbacks=(langfuse_handler,) if langfuse_handler is not None else (),
                    )
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Web browsing failed: {exc}"}

                records = [
                    {**item, "page_content": markdown}
                    for (item, _url), markdown in zip(targets, markdowns)
                ]
                if not any(record["page_content"] for record in records):
                    return {"error": "Web browsing did not return any page content."}

                collector = get_current_collector()
                if collector is not None:
                    collector.increment("search_results", len(records))
                    collector.increment(
                        "browsed_urls",
                        sum(1 for item in records if item.get("page_content")),
                    )

                return {"search_results": records}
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
