
from __future__ import annotations
from pathlib import PurePosixPath
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.agents.middleware import AgentMiddleware
from langchain.tools.tool_node import ToolCallRequest

_BINARY_DOCUMENT_SUFFIXES = frozenset(
    {
        ".pdf", ".ppt", ".pptx", ".doc", ".docx", ".xls", ".xlsx",
        ".zip", ".gz", ".tar", ".7z", ".rar",
    }
)

class BinaryReadGuard(AgentMiddleware):
    """Tool-call middleware that blocks `read_file` on binary documents.

    `read_file` would otherwise attach the document as a base64 content block: it floods
    the context window and most endpoints reject it, so the model must use the configured
    action instead.
    """

    name = "redirect_binary_reads"

    def __init__(self, action: str) -> None:
        self._action = action

    def _blocked_response(self, request: ToolCallRequest) -> ToolMessage | None:
        call = request.tool_call
        if call["name"] != "read_file":
            return None

        file_path = call["args"].get("file_path")
        if not isinstance(file_path, str):
            return None
        if PurePosixPath(file_path).suffix.lower() not in _BINARY_DOCUMENT_SUFFIXES:
            return None

        return ToolMessage(
            content=(
                f"read_file cannot open {file_path}: binary documents are not readable as text. "
                f"{self._action}"
            ),
            name="read_file",
            tool_call_id=call.get("id"),
            status="error",
        )

    def wrap_tool_call(self, request, handler):
        blocked = self._blocked_response(request)
        return blocked if blocked is not None else handler(request)

    async def awrap_tool_call(self, request, handler):
        blocked = self._blocked_response(request)
        return blocked if blocked is not None else await handler(request)


def make_binary_read_guard(action: str) -> BinaryReadGuard:
    """Build the binary-read guard middleware for `action`."""
    return BinaryReadGuard(action)