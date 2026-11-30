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
from deepsearch_agent.benchmark import get_current_collector
from deepsearch_agent.config import settings
from deepsearch_agent.observability import get_logger, trace_span
from langchain.tools import tool
logger = get_logger(__name__)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def text(self) -> str:
        return " ".join(self._chunks)




def _extract_text_from_html(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.text().split())


def _extract_results(payload: dict[str, Any], max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []

    for row in payload.get("organic", []) or []:
        title = row.get("title") or "Untitled"
        url = row.get("link") or ""
        snippet = row.get("snippet") or title
        if url:
            results.append({"title": title, "url": url, "snippet": snippet})

    for row in payload.get("news", []) or []:
        title = row.get("title") or "Untitled"
        url = row.get("link") or ""
        snippet = row.get("snippet") or title
        if url:
            results.append({"title": title, "url": url, "snippet": snippet})

    return results[:max_results]


# def _resolve_serper_config() -> tuple[str, str, str, str]:
#     base_url = os.getenv("SERPER_BASE_URL", "").strip()
#     api_key = os.getenv("SERPER_API_KEY", "").strip()
#     country = os.getenv("SERPER_GL", "").strip()
#     language = os.getenv("SERPER_HL", "").strip()

#     if api_key and country and language:
#         return base_url, api_key, country, language

#     # Fallback to app settings that load values from .env.
#     from deepsearch_agent.config import settings

#     base_url = base_url or settings.serper_base_url.strip()
#     api_key = api_key or settings.serper_api_key.strip()
#     country = country or settings.serper_gl
#     language = language or settings.serper_hl
#     return base_url, api_key, country, language


def serper_search(query: str, max_results: int = 5, timeout_seconds: float = 10.0) -> list[dict[str, str]]:
    """Search the web via Serper API.
    
    Args:
        query: Search terms to look for
        max_results: Maximum number of results to return
        timeout_seconds: Maximum time to wait for the search response
    """
    if not query.strip():
        return []

    # base_url, api_key, country, language = _resolve_serper_config()
    base_url = settings.serper_base_url.strip()
    api_key = settings.serper_api_key.strip()
    country = settings.serper_gl
    language = settings.serper_hl

    if not api_key:
        raise ValueError("SERPER_API_KEY is required for web search.")

    serper_url = base_url or "https://google.serper.dev/search"
    request_payload = {
        "q": query,
        "num": max_results,
        "gl": country or "it",
        "hl": language or "it",
    }

    last_exc: Exception | None = None
    started = time.perf_counter()
    with trace_span("api.search_web", logger=logger, max_results=max_results):
        for _ in range(2):
            try:
                response = httpx.post(
                    serper_url,
                    headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                    json=request_payload,
                    timeout=timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                break
            except httpx.ConnectError as exc:
                last_exc = exc
                continue
            except socket.gaierror as exc:
                last_exc = exc
                continue
        else:
            collector = get_current_collector()
            if collector is not None:
                collector.add_api_call(
                    "serper_search",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    status="error",
                )
            raise ConnectionError(
                "Cannot reach Serper endpoint. Check DNS/network connectivity and SERPER_BASE_URL. "
                f"Endpoint: {serper_url}. Last error: {last_exc}"
            )

    results = _extract_results(payload, max_results)
    collector = get_current_collector()
    if collector is not None:
        collector.add_api_call(
            "serper_search",
            duration_ms=(time.perf_counter() - started) * 1000,
            status="ok",
            result_count=len(results),
        )

    return results