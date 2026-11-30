
from __future__ import annotations
import time




from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langfuse import Langfuse

from deepsearch_agent.agent.models import WebSearchNavigationPlan, WebSearchPlan, WebSearchPlanResult, WebSearchResult, WebSearchResultItem
from deepsearch_agent.agent.prompts import PLANNER_AGENT_INSTRUCTIONS, SEARCH_RESULTS_EVALUATION_INSTRUCTIONS, SYNTHESIZER_AGENT_INSTRUCTIONS
from deepsearch_agent.benchmark import get_current_collector
from deepsearch_agent.config import Settings
from deepsearch_agent.observability import get_logger, trace_span
from langchain.agents.middleware import wrap_tool_call

from pydantic import BaseModel, Field
from langfuse.langchain import CallbackHandler
from deepsearch_agent.config import settings

def default_llm_factory(app_settings: Settings) -> ChatOpenAI:
    if not app_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to synthesize results.")
    return ChatOpenAI(
        base_url=app_settings.model_api_base_url,
        model=app_settings.openai_model,
        api_key=app_settings.openai_api_key,
        request_timeout=app_settings.model_timeout_seconds,
        max_retries=app_settings.model_max_retries,
    )