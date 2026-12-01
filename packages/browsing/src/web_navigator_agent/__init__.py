"""Web navigator agent package."""

from web_navigator_agent.agent import (
    build_web_navigator_task,
    make_web_navigator_agent,
    run_web_navigator_agent,
    run_web_navigator_urls,
)

__all__ = [
    "__version__",
    "build_web_navigator_task",
    "make_web_navigator_agent",
    "run_web_navigator_agent",
    "run_web_navigator_urls",
]
__version__ = "0.1.0"
