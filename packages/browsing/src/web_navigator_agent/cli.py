from __future__ import annotations

import argparse
import asyncio
import json
import sys

from langfuse import get_client

from deepsearch_core.benchmark import BenchmarkCollector, set_current_collector
from deepsearch_core.config import settings
from deepsearch_core.llm_factory import default_llm_factory
from deepsearch_core.observability import (
    get_logger,
    init_logging,
    make_langfuse_handler,
    set_run_context,
    trace_span,
)
from web_navigator_agent.agent import run_web_navigator_agent


def _print_markdown(url: str, markdown: str) -> None:
    if not markdown:
        print("No content extracted.")
        return

    print(f"### {url}")
    print(markdown)


def main() -> int:
    init_logging(settings.log_level, settings.log_format)
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(
        description="Run only the web navigator agent on a single URL",
    )
    parser.add_argument("url", metavar="URL", help="http(s) URL to visit")
    parser.add_argument(
        "--query",
        default="",
        help="Extra instructions appended to the browsing task",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result as JSON (url + markdown)",
    )
    parser.add_argument(
        "--benchmark-output",
        metavar="PATH",
        help="Write benchmark metrics JSON to PATH",
    )
    args = parser.parse_args()

    if not args.url.lower().startswith(("http://", "https://")):
        parser.error(f"invalid URL, only http(s) URLs are supported: {args.url}")

    query = args.query.strip() or f"Visit {args.url}"

    try:
        llm = default_llm_factory(settings)
    except Exception as exc:  # noqa: BLE001
        print(f"Cannot initialize LLM: {exc}", file=sys.stderr)
        return 1

    langfuse_handler = make_langfuse_handler(logger)

    run_id, query_id = set_run_context(query=query)
    collector = BenchmarkCollector(query=query)
    set_current_collector(collector)
    logger.info(
        "query_start",
        extra={
            "event": {
                "event_name": "query_start",
                "run_id": run_id,
                "query_id": query_id,
                "url": args.url,
            }
        },
    )

    try:
        failure: str | None = None
        try:
            with trace_span("cli.web_navigator", logger=logger, query=query):
                markdown = asyncio.run(
                    run_web_navigator_agent(
                        args.url,
                        llm,
                        instructions=args.query.strip() or None,
                        callbacks=(langfuse_handler,) if langfuse_handler is not None else (),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
            logger.error(
                "query_exception",
                extra={"event": {"event_name": "query_exception", "error": failure}},
            )
            markdown = ""

        collector.increment("browsed_urls", 1 if markdown else 0)
        collector.mark_outcome("error" if failure else "ok", error=failure)

        benchmark_output = args.benchmark_output or settings.benchmark_output
        if benchmark_output:
            collector.write_json(benchmark_output)
            logger.info(
                "benchmark_written",
                extra={"event": {"event_name": "benchmark_written", "path": benchmark_output}},
            )

        logger.info(
            "query_end",
            extra={"event": {"event_name": "query_end", "outcome": collector.outcome}},
        )

        if failure is not None:
            print(f"Web navigation failed: {failure}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps({"url": args.url, "markdown": markdown}, ensure_ascii=False, indent=2))
        else:
            _print_markdown(args.url, markdown)
        return 0
    finally:
        if (
            settings.langfuse_api_key
            and settings.langfuse_secret_key
            and settings.langfuse_base_url_key
        ):
            try:
                get_client(public_key=settings.langfuse_api_key).flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse flush failed: %s", exc)
        set_current_collector(None)


if __name__ == "__main__":
    sys.exit(main())
