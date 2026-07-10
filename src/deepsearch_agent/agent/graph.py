from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from deepsearch_agent.agent.nodes import AgentState, build_nodes, default_llm_factory
from deepsearch_agent.agent.tools import search_web
from deepsearch_agent.config import settings


def build_graph(
    search_fn=search_web,
    llm_factory=default_llm_factory,
    app_settings=settings,
) -> Any:
    """Build and compile the deep-search workflow graph."""
    plan_query, web_search, synthesize_answer = build_nodes(search_fn, llm_factory, app_settings)

    workflow = StateGraph(AgentState)
    workflow.add_node("plan_query", plan_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("synthesize_answer", synthesize_answer)

    workflow.add_edge(START, "plan_query")
    workflow.add_edge("plan_query", "web_search")
    workflow.add_edge("web_search", "synthesize_answer")
    workflow.add_edge("synthesize_answer", END)

    return workflow.compile()
