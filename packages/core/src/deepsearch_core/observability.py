from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_run_id_ctx: ContextVar[str | None] = ContextVar("run_id", default=None)
_query_id_ctx: ContextVar[str | None] = ContextVar("query_id", default=None)
_span_id_ctx: ContextVar[str | None] = ContextVar("span_id", default=None)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run_id": get_run_id(),
            "query_id": get_query_id(),
            "span_id": get_span_id(),
        }
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            payload.update(event)
        return json.dumps(payload, ensure_ascii=True)


def init_logging(level: str = "INFO", fmt: str = "json") -> None:
    logger = logging.getLogger()
    if logger.handlers:
        return

    handler = logging.StreamHandler()
    if fmt.lower() == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def set_run_context(*, query: str = "") -> tuple[str, str]:
    run_id = uuid.uuid4().hex
    query_id = uuid.uuid4().hex
    _run_id_ctx.set(run_id)
    _query_id_ctx.set(query_id)
    _span_id_ctx.set(None)
    return run_id, query_id


def get_run_id() -> str | None:
    return _run_id_ctx.get()


def get_query_id() -> str | None:
    return _query_id_ctx.get()


def get_span_id() -> str | None:
    return _span_id_ctx.get()


@contextmanager
def trace_span(name: str, logger: logging.Logger | None = None, **fields: Any) -> Iterator[str]:
    span_id = uuid.uuid4().hex
    token = _span_id_ctx.set(span_id)
    started = time.perf_counter()
    if logger is not None:
        logger.info(
            "span_start",
            extra={"event": {"event_name": "span_start", "span_name": name, **fields}},
        )
    try:
        yield span_id
        if logger is not None:
            logger.info(
                "span_end",
                extra={
                    "event": {
                        "event_name": "span_end",
                        "span_name": name,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        "status": "ok",
                        **fields,
                    }
                },
            )
    except Exception as exc:
        if logger is not None:
            logger.error(
                "span_error",
                extra={
                    "event": {
                        "event_name": "span_end",
                        "span_name": name,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        "status": "error",
                        "error": str(exc),
                        **fields,
                    }
                },
            )
        raise
    finally:
        _span_id_ctx.reset(token)


def make_langfuse_handler(logger: logging.Logger | None = None) -> Any | None:
    """Create a Langfuse callback handler when Langfuse is fully configured."""
    from deepsearch_core.config import settings

    if not (
        settings.langfuse_api_key
        and settings.langfuse_secret_key
        and settings.langfuse_base_url_key
    ):
        return None

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        Langfuse(
            public_key=settings.langfuse_api_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url_key,
        )
        return CallbackHandler()
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("Langfuse initialization failed: %s", exc)
        return None
