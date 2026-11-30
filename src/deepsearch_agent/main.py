from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from langfuse import get_client

from deepsearch_agent.agent.graph import build_graph
from deepsearch_agent.benchmark import BenchmarkCollector, set_current_collector
from deepsearch_agent.config import settings
from deepsearch_agent.observability import get_logger, init_logging, set_run_context, trace_span

def main() -> None:

    init_logging(settings.log_level, settings.log_format)
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(description="Deep search CLI agent")
    parser.add_argument("query", nargs="*", help="Query to search on the web")
    parser.add_argument(
        "--mermaid-output",
        metavar="PATH",
        help="Write the workflow Mermaid diagram to PATH (for example: graph.mmd)",
    )
    parser.add_argument(
        "--benchmark-output",
        metavar="PATH",
        help="Write benchmark metrics JSON to PATH",
    )
    args = parser.parse_args()

    if not args.query and not args.mermaid_output:
        parser.print_usage()
        return

    app = build_graph()

    if args.mermaid_output:
        mermaid = app.get_graph().draw_mermaid()
        output_path = Path(args.mermaid_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(mermaid, encoding="utf-8")
        print(f"Mermaid diagram saved to {output_path}")
        return

    if args.query:
        query = " ".join(args.query).strip()
        run_id, query_id = set_run_context(query=query)
        collector = BenchmarkCollector(query=query)
        set_current_collector(collector)
        logger.info(
            "query_start",
            extra={"event": {"event_name": "query_start", "run_id": run_id, "query_id": query_id}},
        )

        try:
            failure: str | None = None
            try:
                with trace_span("cli.invoke", logger=logger, query=query):
                    result = asyncio.run(app.ainvoke({"query": query}))
            except Exception as exc:  # noqa: BLE001
                failure = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "query_exception",
                    extra={"event": {"event_name": "query_exception", "error": failure}},
                )
                result = {}

            error: str | None = failure
            if isinstance(result, dict):
                explicit_error = result.get("error")
                if error is None and isinstance(explicit_error, str) and explicit_error:
                    error = explicit_error
                answer = result.get("answer")
                if error is None and isinstance(answer, str) and answer.startswith("Search failed:"):
                    error = answer

            collector.mark_outcome("error" if error else "ok", error=error)

            benchmark_output = args.benchmark_output or settings.benchmark_output
            if benchmark_output:
                collector.write_json(benchmark_output)
                logger.info(
                    "benchmark_written",
                    extra={"event": {"event_name": "benchmark_written", "path": benchmark_output}},
                )

            logger.info("query_end", extra={"event": {"event_name": "query_end", "outcome": collector.outcome}})
            if failure is not None:
                print(f"Search failed: {failure}")
            else:
                print(result.get("answer", "No answer generated."))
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
    main()
