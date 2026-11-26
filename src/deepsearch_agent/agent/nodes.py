from __future__ import annotations
from html.parser import HTMLParser
import inspect
import time
from typing import Any, Callable, TypedDict

import httpx

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langfuse import Langfuse

from deepsearch_agent.benchmark import get_current_collector
from deepsearch_agent.config import Settings
from deepsearch_agent.observability import get_logger, trace_span
from langchain.agents.middleware import wrap_tool_call

from pydantic import BaseModel, Field
from langfuse.langchain import CallbackHandler
from deepsearch_agent.config import settings

# from agents import Agent,ModelSettings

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

class AgentState(TypedDict, total=False):
    query: str
    search_tasks: list[dict[str, str]]
    search_results: list[dict[str, Any]]
    answer: str
    error: str


SearchFn = Callable[[str, int], list[dict[str, str]]]
BrowseFn = Callable[[str], str]
LlmFactory = Callable[[Settings], Any]
AgentFactory = Callable[..., Any]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def text(self) -> str:
        return " ".join(self._chunks)


def _extract_text_from_html(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.text().split())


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


def default_llm_factory(app_settings: Settings) -> ChatOpenAI:
    if not app_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to synthesize results.")
    return ChatOpenAI(base_url=app_settings.model_api_base_url, model=app_settings.openai_model, api_key=app_settings.openai_api_key)


@wrap_tool_call
def log_tool_calls(request, handler):
    call = request.tool_call
    logger.info(
        "tool_call",
        extra={"event": {"event_name": "tool_call", "tool_name": call["name"], "tool_args": call["args"]}},
    )
    return handler(request)


def _record_node_timing(node_name: str, started: float) -> None:
    collector = get_current_collector()
    if collector is not None:
        collector.add_node_timing(node_name, (time.perf_counter() - started) * 1000)


PLANNER_AGENT_INSTRUCTIONS = """You are a research planning assistant. Given a user query, generate a set of distinct web search queries \
    that together will provide comprehensive, well-rounded information to answer it.

Guidelines:
- Generate between 3 and 5 search queries.
- Each query must target a DIFFERENT angle of the topic (e.g. definition/background, recent developments or news, statistics/data, expert opinions or comparisons, official/primary sources).
- Do NOT generate near-duplicate queries (same keywords rephrased).
- Write queries as concise search-engine keywords, not full natural-language questions (e.g. "EU AI Act enforcement timeline 2026", not "When will the EU AI Act be enforced?").
- If the query implies a specific date or recent context, include relevant years or "latest" in at least one query.
"""

class WebSearchItem(BaseModel):
    reason: str = Field(description="Your reasoning for why this search is important to the query.")
    query: str = Field(description="The search term to use for the web search.")


class WebSearchPlan(BaseModel):
    searches: list[WebSearchItem] = Field(description="A list of web searches to perform to best answer the query.")

SEARCH_RESULTS_EVALUATION_INSTRUCTIONS = """You are a research assistant. 
You will be provided with a list of queries. Each query will have a set of web search results, each associated with a URL and a snippet of the content.
Your task is to evaluate the search results for each query and calculate a relevance score for each search result that indicates how relevant and useful it is for answering the user's query.
Guidelines:
- For each query, calculate a relevance score for each search result that indicates how relevant and useful it is for answering the user's query.
- If a search result is not relevant or useful, do not include it in your selection.
- If none of the search results are relevant or useful, you may return an empty list for that query.
- Provide your reasoning for selecting each search result, and include the URL of the selected search result in your response.
- Return your response in a structured format,
"""

SYNTHESIZER_AGENT_INSTRUCTIONS = """Sei un assistente di ricerca. Ti verranno forniti una query utente e un insieme di risultati di ricerca web, ciascuno identificato da un numero e associato a un URL.

Il tuo compito è sintetizzare una risposta chiara e accurata in italiano, basandoti ESCLUSIVAMENTE sui contenuti forniti nei risultati di ricerca.

Regole:
- Non inventare informazioni non presenti nei risultati forniti. Se i risultati non contengono informazioni sufficienti per rispondere alla query, dillo esplicitamente invece di generare contenuto plausibile ma non verificato.
- Quando riporti un'affermazione specifica (dati, fatti, citazioni), aggiungi un riferimento numerico tra parentesi quadre a fine frase, es. [1], corrispondente alla fonte da cui proviene.
- Se le fonti si contraddicono tra loro, segnala esplicitamente il disaccordo invece di scegliere una versione a caso.
- Struttura la risposta in 2-4 paragrafi (o un elenco puntato se la query lo richiede), evitando ripetizioni inutili.
- Non aggiungere opinioni personali o informazioni di background non presenti nelle fonti.

Formato di output (markdown), ESATTAMENTE in questa struttura:

## Risposta
<sintesi con riferimenti numerici [1], [2], ecc.>

## Fonti
- [1] <URL>
- [2] <URL>
...

Se nessuna fonte è rilevante rispetto alla query, scrivi nella sezione "Risposta": "Le fonti disponibili non contengono informazioni sufficienti per rispondere a questa domanda." e lascia comunque l'elenco delle fonti consultate.
"""


class WebSearchResultItem(BaseModel):
    """Web search main fields."""
    title: str = Field(description="The title of the web search result.")
    url: str = Field(description="The URL of the web search result.")
    snippet: str = Field(description="A brief snippet or summary of the web search result.")

class WebSearchResult(BaseModel):
    """Web search results for a specific query."""
    query: str = Field(description="The query used for the web search.")
    results: list[WebSearchResultItem] = Field(description="A list of web search results to use for synthesizing the answer.")

class WebSearchPlanResult(BaseModel):
    """The results of the web searches performed for the user's query."""
    searches: list[WebSearchResult] = Field(description="A list of web searches performed, each with its query and results, to provide comprehensive information for answering the user's query.")


class WebSearchNavigationItem(BaseModel):
    """A single web search result evaluated for relevance to visit."""
    query: str = Field(description="The query used for the web search.")
    url: str = Field(description="The URL of the web search result.")
    title: str = Field(description="The title of the web search result.")
    snippet: str = Field(description="A brief snippet or summary of the web search result.")
    reason: str = Field(description="Your reasoning for why this URL is important to visit.")
    relevance_score: float = Field(description="A score from 0 to 1 indicating how relevant this URL is to the user's query, with 1 being highly relevant and 0 being not relevant at all.")

class WebSearchNavigationPlan(BaseModel):
    """A plan for navigating web search results based on their relevance."""
    searches: list[WebSearchNavigationItem] = Field(description="A list of websites evaluated by relevance to visit, each with its query and url, to navigate each search result and provide comprehensive information for answering the user's query.")


def _invoke_structured_response(
    llm: Any,
    *,
    schema: type[BaseModel],
    system_prompt: str,
    user_content: str,
    agent_factory: AgentFactory,
    agent_name: str,
) -> BaseModel | dict[str, Any]:
    """Invoke the LLM with structured output if supported, otherwise use a fallback agent to get structured response."""

    structured_output_fn = getattr(llm, "with_structured_output", None)
    if callable(structured_output_fn):
        runnable = structured_output_fn(schema)
        return _invoke_with_optional_langfuse_callbacks(
            runnable,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )

    fallback_agent = agent_factory(
        name=agent_name,
        model=llm,
        system_prompt=system_prompt,
        middleware=[log_tool_calls],
        callbacks=[langfuse_handler] if langfuse_handler is not None else [],
        response_format=schema,
    )
    response = fallback_agent.invoke({"messages": [{"role": "user", "content": user_content}]})
    return response.get("structured_response", {})


def _prepare_page_content(raw_content: str, limit: int = 12000) -> str:
    normalized = " ".join(raw_content.split())
    return normalized[:limit]



def build_nodes(
    search_fn: SearchFn,
    llm_factory: LlmFactory,
    app_settings: Settings,
    agent_factory: AgentFactory = create_agent,
    browse_fn: BrowseFn = default_browse_fn,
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

                structured_plan = _invoke_structured_response(
                    llm,
                    schema=WebSearchPlan,
                    system_prompt=PLANNER_AGENT_INSTRUCTIONS,
                    user_content=query,
                    agent_factory=agent_factory,
                    agent_name="planning_agent",
                )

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

                structured_plan = _invoke_structured_response(
                    llm,
                    schema=WebSearchNavigationPlan,
                    system_prompt=SEARCH_RESULTS_EVALUATION_INSTRUCTIONS,
                    user_content=evaluation_input,
                    agent_factory=agent_factory,
                    agent_name="search evaluator agent",
                )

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
    
    def browse_pages(state: AgentState) -> AgentState:
        """Browse the web pages of the selected search results and enrich them with page content."""
        started = time.perf_counter()
        try:
            with trace_span("node.browse_pages", logger=logger):
                search_results = state.get("search_results", [])
                if not search_results:
                    return {"error": "No search results available for browsing."}

                browsed_results: list[dict[str, Any]] = []
                for result in search_results:
                    if not isinstance(result, dict):
                        continue

                    url = (result.get("url") or "").strip()
                    if not url:
                        continue

                    enriched_result = dict(result)
                    try:
                        page_content = browse_fn(url).strip()
                        enriched_result["page_content"] = _prepare_page_content(page_content)
                        enriched_result.pop("browse_error", None)
                    except Exception as exc:  # noqa: BLE001
                        enriched_result["page_content"] = ""
                        enriched_result["browse_error"] = str(exc)
                    browsed_results.append(enriched_result)

                if not browsed_results:
                    return {"error": "No browsable search results were found."}

                collector = get_current_collector()
                if collector is not None:
                    collector.increment("browsed_urls", len(browsed_results))

                return {"search_results": browsed_results}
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
