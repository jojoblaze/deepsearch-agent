
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    search_tasks: list[dict[str, str]]
    search_results: list[dict[str, Any]]
    answer: str
    error: str