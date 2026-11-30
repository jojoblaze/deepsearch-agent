from __future__ import annotations

import json
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

# Per-run benchmark collector stored in context so nodes/tools can emit metrics
# without passing an object through every function signature.
_current_collector: ContextVar["BenchmarkCollector | None"] = ContextVar("benchmark_collector", default=None)

def _record_node_timing(node_name: str, started: float) -> None:
    collector = get_current_collector()
    if collector is not None:
        collector.add_node_timing(node_name, (time.perf_counter() - started) * 1000)
        
class BenchmarkCollector:
    """Collect runtime metrics for a single CLI query execution."""

    def __init__(self, query: str) -> None:
        self.query = query
        self.started_at = time.time()
        self._perf_start = time.perf_counter()
        # Node timings are stored by node name (last measured duration per node).
        self.node_timings_ms: dict[str, float] = {}
        self.api_calls: list[dict[str, Any]] = []
        self.counters: dict[str, int] = {
            "planned_queries": 0,
            "selected_results": 0,
            "browsed_urls": 0,
        }
        self.outcome = "unknown"
        self.error: str | None = None

    def add_node_timing(self, node_name: str, duration_ms: float) -> None:
        """Record node duration in milliseconds."""
        self.node_timings_ms[node_name] = round(duration_ms, 2)

    def add_api_call(self, api_name: str, duration_ms: float, status: str, **extra: Any) -> None:
        """Append one external/API call observation with optional metadata."""
        call = {
            "api_name": api_name,
            "duration_ms": round(duration_ms, 2),
            "status": status,
        }
        call.update(extra)
        self.api_calls.append(call)

    def increment(self, key: str, amount: int = 1) -> None:
        """Increment aggregate counters used in benchmark reporting."""
        self.counters[key] = self.counters.get(key, 0) + amount

    def mark_outcome(self, outcome: str, error: str | None = None) -> None:
        """Set final run outcome and optional error message."""
        self.outcome = outcome
        self.error = error

    def to_dict(self) -> dict[str, Any]:
        """Build a JSON-serializable snapshot for benchmark artifacts."""
        return {
            "query": self.query,
            "started_at": self.started_at,
            "total_duration_ms": round((time.perf_counter() - self._perf_start) * 1000, 2),
            "outcome": self.outcome,
            "error": self.error,
            "node_timings_ms": self.node_timings_ms,
            "api_calls": self.api_calls,
            "counters": self.counters,
        }

    def write_json(self, output_path: str) -> None:
        """Persist benchmark snapshot to disk as pretty-printed JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def set_current_collector(collector: BenchmarkCollector | None) -> None:
    _current_collector.set(collector)


def get_current_collector() -> BenchmarkCollector | None:
    return _current_collector.get()
