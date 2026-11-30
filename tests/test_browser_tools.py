from __future__ import annotations
from web_navigator_agent.web_navigator_agent import _select_browser_tools

class _NamedTool:
    def __init__(self, name: str) -> None:
        self.name = name


def test_select_browser_tools_handles_prefixed_and_unprefixed_names() -> None:
    tools = [
        _NamedTool("browser_navigate"),
        _NamedTool("playwright_browser_snapshot"),
        _NamedTool("browser_install"),
        _NamedTool("search_web"),
    ]

    selected = _select_browser_tools(tools)

    assert [tool.name for tool in selected] == [
        "browser_navigate",
        "playwright_browser_snapshot",
    ]
