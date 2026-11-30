from __future__ import annotations
from html.parser import HTMLParser
import mimetypes
import os
import re
import socket
import time
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from deepagents.backends.protocol import BackendProtocol
from deepsearch_agent.agent.web_helper import _extract_results, serper_search
from deepsearch_agent.benchmark import get_current_collector
from deepsearch_agent.config import settings
from deepsearch_agent.observability import get_logger, trace_span
from langchain.tools import BaseTool, tool
logger = get_logger(__name__)

DEFAULT_DOWNLOAD_DIR = "/downloads"
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
MAX_DOWNLOAD_TIMEOUT_SECONDS = 120.0
MAX_FILENAME_LENGTH = 120

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_CONTENT_DISPOSITION_FILENAME = re.compile(
    r"filename\*?=(?:UTF-8'')?\"?([^\";]+)\"?", re.IGNORECASE
)




@tool("current_date_and_time",
      description="Return the current date and time in ISO 8601 with timezone. "
                  "Call it before generating search queries or judging recency "
                  "whenever the query refers to 'latest', 'today' or a specific year.")
def current_date_and_time() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat()


@tool("search_web", description="Perform search on the web.")
def search_web(query: str, max_results: int = 5, timeout_seconds: float = 10.0) -> list[dict[str, str]]:
    """Search the web via Serper API.
    
    Args:
        query: Search terms to look for
        max_results: Maximum number of results to return
        timeout_seconds: Maximum time to wait for the search response
    """
    return serper_search(query, max_results=max_results, timeout_seconds=timeout_seconds)


PAGE_CONTENT_LIMIT = 12000


def normalize_page_content(raw_content: str, limit: int = PAGE_CONTENT_LIMIT) -> str:
    """Collapse whitespace and cap the text extracted from a page."""
    return " ".join(raw_content.split())[:limit]


def make_record_browsing_result_tool(
    records: list[dict[str, Any]],
    *,
    page_content_limit: int = PAGE_CONTENT_LIMIT,
) -> BaseTool:
    """Build the `record_browsing_result` tool that collects browsed pages into `records`.

    The browsing step writes its output through this tool instead of returning a
    `structured_response`: the model records one page at a time, so it never has to
    re-emit every extracted page in a single final answer.
    """
    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    @tool(
        "record_browsing_result",
        description=(
            "Record the relevant content extracted from one browsed web page. Call it once per "
            "search result, right after reading the page and before moving to the next one. "
            "These entries are the final output of the browsing step, so do not skip any result."
        ),
    )
    def record_browsing_result(
        query: str,
        url: str,
        title: str = "",
        snippet: str = "",
        page_content: str = "",
    ) -> str:
        """Record one browsed search result.

        Args:
            query: The original search query the result belongs to.
            url: The URL of the page, exactly as it appears in the search results.
            title: The title of the search result.
            snippet: The snippet shown in the search results.
            page_content: A concise excerpt of the relevant text from the page.
                Leave empty when the page could not be reached or has no useful content.
        """
        normalized_query = " ".join(query.split())
        normalized_url = url.strip()
        if not normalized_query or not normalized_url:
            return "Error: `query` and `url` are both required."

        content = normalize_page_content(page_content, page_content_limit)
        key = (normalized_query, normalized_url)
        existing = by_key.get(key)
        if existing is not None:
            if len(content) > len(existing["page_content"]):
                existing["page_content"] = content
            return f"Updated the recorded content for {normalized_url}."

        record = {
            "query": normalized_query,
            "title": " ".join(title.split()) or "Untitled",
            "url": normalized_url,
            "snippet": " ".join(snippet.split()),
            "page_content": content,
        }
        by_key[key] = record
        records.append(record)
        return f"Recorded {normalized_url} ({len(content)} characters of content)."

    return record_browsing_result


def _make_http_client(timeout_seconds: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_seconds, follow_redirects=True)


def _filename_from_content_disposition(header: str | None) -> str:
    if not header:
        return ""
    match = _CONTENT_DISPOSITION_FILENAME.search(header)
    return unquote(match.group(1).strip().strip('"')) if match else ""


def _filename_from_url(url: str) -> str:
    return PurePosixPath(unquote(urlparse(url).path)).name


def _sanitize_filename(filename: str, content_type: str) -> str:
    """Reduce a remote file name to a safe single path segment."""
    candidate = _UNSAFE_FILENAME_CHARS.sub("-", filename).strip("-._")
    if not candidate:
        candidate = "download"

    if not os.path.splitext(candidate)[1] and content_type:
        guessed = mimetypes.guess_extension(content_type)
        if guessed:
            candidate = f"{candidate}{guessed}"

    if len(candidate) > MAX_FILENAME_LENGTH:
        stem, suffix = os.path.splitext(candidate)
        candidate = f"{stem[: max(MAX_FILENAME_LENGTH - len(suffix), 1)]}{suffix}"

    return candidate


def _resolve_download_path(file_path: str, filename: str, default_dir: str) -> str:
    """Return the virtual path to store the download at.

    An empty `file_path` means `default_dir`; a value ending with `/` is treated as a
    directory, anything else as the full target file path.
    """
    candidate = file_path.strip()
    if not candidate:
        path = f"{default_dir.rstrip('/')}/{filename}"
    else:
        if not candidate.startswith("/"):
            candidate = f"/{candidate}"
        path = f"{candidate}{filename}" if candidate.endswith("/") else candidate

    if ".." in PurePosixPath(path).parts or path.startswith("~"):
        raise ValueError(f"Path traversal not allowed: {path}")
    if not PurePosixPath(path).name:
        raise ValueError(f"Invalid file path: {path}")
    return path


def _download_bytes(
    url: str,
    *,
    timeout_seconds: float,
    max_bytes: int,
) -> tuple[bytes, str, str]:
    """Download `url` into memory, returning `(content, content_type, suggested_filename)`."""
    client = _make_http_client(timeout_seconds)
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            raw_content_type = response.headers.get("content-type") or ""
            content_type = raw_content_type.split(";")[0].strip().lower()

            declared_length = response.headers.get("content-length", "")
            if declared_length.isdigit() and int(declared_length) > max_bytes:
                raise ValueError(
                    f"File is too large ({int(declared_length)} bytes, limit is {max_bytes} bytes)."
                )

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"File exceeds the {max_bytes} byte download limit.")
                chunks.append(chunk)

            filename = _filename_from_content_disposition(
                response.headers.get("content-disposition")
            ) or _filename_from_url(url)
    finally:
        client.close()

    return b"".join(chunks), content_type, filename


def _record_download_call(started: float, status: str, **extra: Any) -> None:
    duration_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "download_binary_file",
        extra={
            "event": {
                "event_name": "download_binary_file",
                "status": status,
                "duration_ms": round(duration_ms, 2),
                **extra,
            }
        },
    )
    collector = get_current_collector()
    if collector is not None:
        collector.add_api_call(
            "download_binary_file", duration_ms=duration_ms, status=status, **extra
        )


def make_download_binary_file_tool(
    backend: BackendProtocol,
    *,
    default_dir: str = DEFAULT_DOWNLOAD_DIR,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
):
    """Build the `download_binary_file` tool bound to a deepagents backend.

    Bytes are stored through `backend.upload_files`, so virtual paths keep the same
    routing (and `root_dir` confinement) as the `write_file` tool.
    """

    @tool(
        "download_binary_file",
        description=(
            "Download a binary file (PDF, image, archive, ...) from an http(s) URL and save "
            "it in the agent filesystem. Use it when a search result links to a PDF or another "
            "binary document you need to inspect, then open the saved path with read_file. "
            "Returns the saved path, its size in bytes and its content type."
        ),
    )
    def download_binary_file(
        url: str,
        file_path: str = "",
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        """Download a binary file and save it to the agent filesystem.

        Args:
            url: Absolute http(s) URL of the file to download.
            file_path: Target path inside the agent filesystem. Leave empty to save in
                `/downloads/`, end with `/` to keep the remote file name in that
                directory, or pass a full path such as `/memories/paper.pdf`.
            timeout_seconds: Maximum time to wait for the response, in seconds.
        """
        started = time.perf_counter()
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {
                "status": "error",
                "error": f"Unsupported URL {url!r}: only absolute http(s) URLs can be downloaded.",
            }
        if timeout_seconds <= 0:
            return {"status": "error", "error": "timeout_seconds must be positive."}

        with trace_span("api.download_binary_file", logger=logger, url=url):
            try:
                content, content_type, remote_name = _download_bytes(
                    url,
                    timeout_seconds=min(timeout_seconds, MAX_DOWNLOAD_TIMEOUT_SECONDS),
                    max_bytes=max_bytes,
                )
            except httpx.HTTPStatusError as exc:
                _record_download_call(started, "error", url=url)
                return {
                    "status": "error",
                    "error": f"Download failed with HTTP {exc.response.status_code}.",
                }
            except (httpx.HTTPError, OSError, ValueError) as exc:
                _record_download_call(started, "error", url=url)
                return {"status": "error", "error": f"Download failed: {exc}"}

            try:
                path = _resolve_download_path(
                    file_path, _sanitize_filename(remote_name, content_type), default_dir
                )
                uploads = backend.upload_files([(path, content)])
            except (NotImplementedError, OSError, ValueError) as exc:
                _record_download_call(started, "error", url=url)
                return {"status": "error", "error": f"Cannot save the downloaded file: {exc}"}

            upload = uploads[0] if uploads else None
            if upload is None or upload.error:
                _record_download_call(started, "error", url=url)
                reason = upload.error if upload is not None else "no upload response"
                return {
                    "status": "error",
                    "error": f"Cannot save {path}: {reason}",
                    "path": path,
                }

            _record_download_call(started, "ok", url=url, path=path, bytes=len(content))

        collector = get_current_collector()
        if collector is not None:
            collector.increment("downloaded_files")

        return {
            "status": "ok",
            "path": path,
            "bytes": len(content),
            "content_type": content_type or "application/octet-stream",
        }

    return download_binary_file
