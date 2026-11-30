from __future__ import annotations

from typing import Any

from deepsearch_agent.agent.tools.web_tools import make_record_browsing_result_tool


def test_record_browsing_result_normalizes_dedupes_and_truncates() -> None:
    records: list[dict[str, Any]] = []
    tool = make_record_browsing_result_tool(records, page_content_limit=5)

    tool.invoke(
        {
            "query": "  q  ",
            "url": " https://example.com ",
            "title": " T ",
            "snippet": " s ",
            "page_content": "  abcdefgh  ",
        }
    )
    # A second call for the same result must not duplicate the entry.
    tool.invoke({"query": "q", "url": "https://example.com", "page_content": "xy"})

    assert records == [
        {
            "query": "q",
            "title": "T",
            "url": "https://example.com",
            "snippet": "s",
            "page_content": "abcde",
        }
    ]


def test_record_browsing_result_requires_query_and_url() -> None:
    records: list[dict[str, Any]] = []
    tool = make_record_browsing_result_tool(records)

    message = tool.invoke({"query": "", "url": "https://example.com"})

    assert "required" in message
    assert records == []
