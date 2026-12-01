from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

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
from ocr_agent.agent import normalize_pages, run_ocr_agent


def _print_records(records: list[dict[str, Any]]) -> None:
    if not records:
        print("No text extracted.")
        return

    for index, record in enumerate(records, start=1):
        print(f"### [{index}] {record.get('path') or 'unknown file'}")
        text = record.get("text")
        print(text if text else "(no text extracted)")
        print()


def main() -> int:
    init_logging(settings.log_level, settings.log_format)
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(
        description="Run the OCR agent on local PDFs and images",
    )
    parser.add_argument("files", nargs="+", metavar="FILE", help="PDF or image files to OCR")
    parser.add_argument(
        "--query",
        default="",
        help="Extra instructions appended to the OCR task",
    )
    parser.add_argument(
        "--pages",
        default="",
        metavar="PAGES",
        help="Only OCR these PDF pages, e.g. '1-3,5' (default: every page)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the extracted text as JSON",
    )
    parser.add_argument(
        "--benchmark-output",
        metavar="PATH",
        help="Write benchmark metrics JSON to PATH",
    )
    args = parser.parse_args()

    missing = [path for path in args.files if not Path(path).is_file()]
    if missing:
        parser.error(f"file(s) not found: {', '.join(missing)}")

    try:
        pages = normalize_pages(args.pages)
    except ValueError as exc:
        parser.error(str(exc))

    instructions = args.query.strip()
    query = instructions or "OCR " + ", ".join(Path(path).name for path in args.files)
    if pages:
        query = f"{query} (pages {pages})"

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
                "files": args.files,
            }
        },
    )

    try:
        failure: str | None = None
        try:
            with trace_span("cli.ocr", logger=logger, query=query):
                records = asyncio.run(
                    run_ocr_agent(
                        args.files,
                        llm,
                        instructions=instructions or None,
                        pages=pages,
                        callbacks=(langfuse_handler,) if langfuse_handler is not None else (),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
            logger.error(
                "query_exception",
                extra={"event": {"event_name": "query_exception", "error": failure}},
            )
            records = []

        collector.increment("ocr_documents", len(records))
        collector.increment("ocr_extracted", sum(1 for item in records if item.get("text")))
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
            print(f"OCR failed: {failure}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps(records, ensure_ascii=False, indent=2))
        else:
            _print_records(records)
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
