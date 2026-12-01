from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain.tools.tool_node import ToolCallRequest

from deepsearch_core.observability import get_logger


class ToolCallLogger(AgentMiddleware):
    """Log every tool call, in both sync and async agent executions."""

    name = "log_tool_calls"

    @staticmethod
    def _log(request: ToolCallRequest) -> None:
        call = request.tool_call
        logger = get_logger(__name__)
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
