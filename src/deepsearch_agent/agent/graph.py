from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from deepsearch_agent.agent.nodes import build_nodes
from deepsearch_agent.agent.state import AgentState
from deepsearch_agent.agent.llm_factory import default_llm_factory

from deepsearch_agent.agent.web_helper import serper_search
from deepsearch_agent.config import settings


def build_graph(
    search_fn=serper_search,
    llm_factory=default_llm_factory,
    app_settings=settings,
    agent_factory=None,
    browse_fn=None,
    deep_agent_factory=None,
    browser_tools_factory=None,
) -> Any:
    """Build and compile the deep-search workflow graph."""
    build_nodes_kwargs: dict[str, Any] = {}
    if agent_factory is not None:
        build_nodes_kwargs["agent_factory"] = agent_factory
    if browse_fn is not None:
        build_nodes_kwargs["browse_fn"] = browse_fn
    if deep_agent_factory is not None:
        build_nodes_kwargs["deep_agent_factory"] = deep_agent_factory
    if browser_tools_factory is not None:
        build_nodes_kwargs["browser_tools_factory"] = browser_tools_factory

    plan_query, web_search, search_evaluation, select_best_results, browse_pages, synthesize_answer = build_nodes(
        search_fn,
        llm_factory,
        app_settings,
        **build_nodes_kwargs,
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("plan_query", plan_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("search_evaluation", search_evaluation)
    workflow.add_node("select_best_results", select_best_results)
    workflow.add_node("browse_pages", browse_pages)
    workflow.add_node("synthesize_answer", synthesize_answer)

    workflow.add_edge(START, "plan_query")
    workflow.add_edge("plan_query", "web_search")
    workflow.add_edge("web_search", "search_evaluation")
    workflow.add_edge("search_evaluation", "select_best_results")
    workflow.add_edge("select_best_results", "browse_pages")
    workflow.add_edge("browse_pages", "synthesize_answer")
    workflow.add_edge("synthesize_answer", END)


    return workflow.compile()
