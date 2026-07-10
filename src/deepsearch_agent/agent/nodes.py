from __future__ import annotations

from typing import Any, Callable, TypedDict

from langchain_openai import ChatOpenAI

from deepsearch_agent.config import Settings


class AgentState(TypedDict, total=False):
    query: str
    search_results: list[dict[str, str]]
    answer: str
    error: str


SearchFn = Callable[[str, int], list[dict[str, str]]]
LlmFactory = Callable[[Settings], Any]


def default_llm_factory(app_settings: Settings) -> ChatOpenAI:
    if not app_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to synthesize results.")
    return ChatOpenAI(base_url=app_settings.model_api_base_url, model=app_settings.openai_model, api_key=app_settings.openai_api_key)


def build_nodes(search_fn: SearchFn, llm_factory: LlmFactory, app_settings: Settings):
    def plan_query(state: AgentState) -> AgentState:
        query = state.get("query", "").strip()
        if not query:
            return {"error": "Empty query provided."}
        return {"query": query}

    def web_search(state: AgentState) -> AgentState:
        query = state.get("query", "")
        if not query:
            return {"error": "No query available for search."}

        try:
            results = search_fn(query, app_settings.search_max_results)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"Web search failed: {exc}"}

        return {"search_results": results}

    def synthesize_answer(state: AgentState) -> AgentState:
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
            f"- {item.get('title', 'Untitled')} | {item.get('url', '')} | {item.get('snippet', '')}"
            for item in results
        )
        prompt = (
            "You are a deep web research assistant. "
            "Use only the provided sources and provide a concise answer in Italian. "
            "Add a 'Fonti' section with bullet URLs.\n\n"
            f"Query: {query}\n\n"
            f"Sources:\n{sources}"
        )
        try:
            response = llm.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            return {"answer": f"LLM synthesis failed: {exc}"}
        content = response.content if isinstance(response.content, str) else str(response.content)
        return {"answer": content}

    return plan_query, web_search, synthesize_answer
