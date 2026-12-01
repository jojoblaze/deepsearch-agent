"""Runtime helpers shared by the agent modules and their CLI entry points."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend

FILESYSTEM_ROOT = "filesystem-backend"
MEMORIES_ROOT = "deepsearch-memories"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Return the data directory, creating the filesystem and memories subdirectories."""
    if data_dir is None:
        from deepsearch_core.config import settings

        data_dir = settings.data_dir

    root = Path(data_dir).expanduser()
    (root / FILESYSTEM_ROOT).mkdir(parents=True, exist_ok=True)
    (root / MEMORIES_ROOT).mkdir(parents=True, exist_ok=True)
    return root


def build_backend(data_dir: str | Path | None = None) -> CompositeBackend:
    """Build the filesystem backend shared by an agent, its memory route and subagents.

    The root defaults to the configured data directory (`DEEPSEARCH_DATA_DIR`) instead of
    the process working directory, so an agent embedded in another project never writes
    into that project.
    """
    root = resolve_data_dir(data_dir)
    return CompositeBackend(
        default=FilesystemBackend(root_dir=root / FILESYSTEM_ROOT, virtual_mode=True),
        routes={"/memories/": FilesystemBackend(root_dir=root / MEMORIES_ROOT, virtual_mode=True)},
    )


def accepts_invoke_config(invoke_fn: Callable[..., Any]) -> bool:
    """Tell whether `invoke_fn` accepts a LangGraph `config` keyword."""
    try:
        parameters = inspect.signature(invoke_fn).parameters
    except (TypeError, ValueError):
        return False

    return "config" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def message_text(message: Any) -> str:
    """Flatten a message content (string or content blocks) to plain text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def final_message_text(result: Any) -> str:
    """Return the last message of a deep agent run as stripped plain text."""
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return ""
    return message_text(messages[-1]).strip()
