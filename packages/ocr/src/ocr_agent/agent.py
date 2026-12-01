"""OCR agent that extracts text from PDFs and images.

The agent is exposed in two forms:

- `make_ocr_subagent()` returns the declarative spec a parent deep agent registers in
  `subagents=`, so it can delegate a saved document with the `task` tool.
- `make_ocr_agent()` / `run_ocr_agent()` build and run the agent on its own, e.g. from
  the `deepsearch-ocr` CLI.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import BackendProtocol
from langchain.tools import BaseTool

from deepsearch_core.benchmark import _record_node_timing
from deepsearch_core.guards.binary_read_guard import make_binary_read_guard
from deepsearch_core.observability import get_logger, trace_span
from deepsearch_core.runtime import accepts_invoke_config, build_backend, final_message_text
from deepsearch_core.tool_call_logger import ToolCallLogger
from ocr_agent.pdf_to_image import make_pdf_to_image_tool
from ocr_agent.prompts import OCR_AGENT_PROMPT, OCR_PDF_GUARD_PROMPT

logger = get_logger(__name__)
log_tool_calls = ToolCallLogger()

OCR_SUBAGENT_NAME = "ocr-agent"

OCR_SUBAGENT_DESCRIPTION = (
    "Used to perform Optical Character Recognition (OCR) on PDFs and images. "
    "Pass the path of a document already saved in the agent filesystem, for example "
    "/downloads/report.pdf: the ocr-agent renders the pages to images and returns the "
    "extracted text as Markdown."
)

# Same default folder as `download_binary_file`, so documents saved by the browsing
# agent are staged where the OCR agent looks for them.
DEFAULT_DOCUMENT_DIR = "/downloads"
MAX_LOCAL_FILE_BYTES = 50 * 1024 * 1024

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_PAGE_SELECTION_PATTERN = re.compile(r"^\d+(?:-\d+)?(?:\s*,\s*\d+(?:-\d+)?)*$")

DeepAgentFactory = Callable[..., Any]


def normalize_pages(pages: str | None) -> str | None:
    """Validate a page selection such as `1-3,5`; empty means every page."""
    candidate = (pages or "").strip()
    if not candidate:
        return None
    if not _PAGE_SELECTION_PATTERN.match(candidate):
        raise ValueError(
            f"Invalid page selection {pages!r}: use comma-separated pages or ranges "
            "such as '1-3,5'."
        )

    for part in candidate.split(","):
        bounds = [int(value) for value in part.strip().split("-")]
        if bounds[0] < 1 or (len(bounds) == 2 and bounds[1] < bounds[0]):
            raise ValueError(
                f"Invalid page selection {pages!r}: pages are 1-based and ranges must "
                "be ascending."
            )
    return candidate


def make_ocr_subagent(backend: BackendProtocol) -> dict[str, Any]:
    """Return the deepagents subagent spec for OCR.

    The subagent inherits the parent's filesystem tools (including `read_file`, which
    returns images as multimodal blocks), so it can inspect the pages rendered by
    `pdf_to_image`; the guard blocks direct reads of binary documents.
    """
    return {
        "name": OCR_SUBAGENT_NAME,
        "description": OCR_SUBAGENT_DESCRIPTION,
        "system_prompt": OCR_AGENT_PROMPT,
        "tools": [make_pdf_to_image_tool(backend=backend)],
        "middleware": [make_binary_read_guard(OCR_PDF_GUARD_PROMPT)],
    }


def make_ocr_agent(
    llm: Any,
    *,
    build_deep_agent: DeepAgentFactory = create_deep_agent,
    backend: BackendProtocol | None = None,
) -> Any:
    """Build the standalone OCR agent over `backend` (a fresh backend by default)."""
    backend = backend or build_backend()
    tools: list[BaseTool] = [make_pdf_to_image_tool(backend=backend)]

    return build_deep_agent(
        name="ocr_agent",
        model=llm,
        system_prompt=OCR_AGENT_PROMPT,
        tools=tools,
        backend=backend,
        middleware=[
            log_tool_calls,
            make_binary_read_guard(OCR_PDF_GUARD_PROMPT),
        ],
    )


def build_ocr_task(
    virtual_path: str,
    instructions: str | None = None,
    pages: str | None = None,
) -> str:
    """Build the user message that asks the agent to OCR one staged document."""
    task = f"Perform OCR on the document at {virtual_path} and return the extracted text."

    selection = normalize_pages(pages)
    if selection:
        task = (
            f"{task}\n\nIf the document is a PDF, only process these pages: {selection}. "
            "Pass that selection to the pdf_to_image `pages` parameter and ignore the "
            "other pages."
        )

    if instructions and instructions.strip():
        task = f"{task}\n\nAdditional instructions:\n{instructions.strip()}"
    return task


def _safe_filename(name: str) -> str:
    candidate = _UNSAFE_FILENAME_CHARS.sub("_", name).strip("._-")
    return candidate or "document"


def _unique_filename(name: str, used: set[str]) -> str:
    stem, suffix = os.path.splitext(name)
    candidate = name
    index = 2
    while candidate in used:
        candidate = f"{stem}_{index}{suffix}"
        index += 1
    used.add(candidate)
    return candidate


def _stage_document(backend: BackendProtocol, path: Path, used: set[str]) -> str:
    """Copy a local document into the agent filesystem and return its virtual path."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    size = path.stat().st_size
    if size > MAX_LOCAL_FILE_BYTES:
        raise ValueError(f"{path} is {size} bytes, above the {MAX_LOCAL_FILE_BYTES} byte limit.")

    virtual_path = f"{DEFAULT_DOCUMENT_DIR}/{_unique_filename(_safe_filename(path.name), used)}"
    uploads = backend.upload_files([(virtual_path, path.read_bytes())])
    upload = uploads[0] if uploads else None
    if upload is None or upload.error:
        reason = upload.error if upload is not None else "no upload response"
        raise ValueError(f"Cannot store {path} in the agent filesystem: {reason}")
    return virtual_path


async def run_ocr_agent(
    files: Sequence[str | os.PathLike[str]],
    llm: Any,
    *,
    instructions: str | None = None,
    pages: str | None = None,
    build_deep_agent: DeepAgentFactory | None = None,
    backend: BackendProtocol | None = None,
    callbacks: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Run OCR on `files`, returning one record per document.

    Every record carries the original `path`, the `virtual_path` the document was
    staged at inside the agent filesystem and the extracted `text`. Local files are
    copied into the backend first: the agent only reads the agent filesystem, never
    the host filesystem.

    `pages` restricts PDFs to a selection such as `1-3,5` (empty means every page).
    """
    if not files:
        raise ValueError("At least one file is required to run the OCR agent.")

    selection = normalize_pages(pages)
    build_deep_agent = build_deep_agent or create_deep_agent
    backend = backend or build_backend()

    used_names: set[str] = set()
    paths = [Path(file) for file in files]
    staged = [(path, _stage_document(backend, path, used_names)) for path in paths]

    started = time.perf_counter()
    agent = make_ocr_agent(llm, build_deep_agent=build_deep_agent, backend=backend)
    _record_node_timing("make_ocr_agent", started)

    invoke_kwargs: dict[str, Any] = {}
    if callbacks and accepts_invoke_config(agent.ainvoke):
        invoke_kwargs["config"] = {"callbacks": list(callbacks)}

    records: list[dict[str, Any]] = []
    for path, virtual_path in staged:
        with trace_span("ocr_agent", logger=logger, path=str(path), virtual_path=virtual_path):
            result = await agent.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": build_ocr_task(virtual_path, instructions, selection),
                        }
                    ]
                },
                **invoke_kwargs,
            )
        records.append(
            {"path": str(path), "virtual_path": virtual_path, "text": final_message_text(result)}
        )

    return records
