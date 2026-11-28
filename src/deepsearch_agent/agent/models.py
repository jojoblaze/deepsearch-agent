
from __future__ import annotations
from html.parser import HTMLParser
import inspect
import time
from typing import Any, Callable, TypedDict
from deepsearch_agent.observability import get_logger, trace_span
from pydantic import BaseModel, Field
from langfuse.langchain import CallbackHandler

logger = get_logger(__name__)


class WebSearchItem(BaseModel):
    reason: str = Field(description="Your reasoning for why this search is important to the query.")
    query: str = Field(description="The search term to use for the web search.")

class WebSearchPlan(BaseModel):
    searches: list[WebSearchItem] = Field(description="A list of web searches to perform to best answer the query.")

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
