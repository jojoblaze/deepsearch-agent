# Deepsearch Agent

Portfolio deep web-search agent for AI applications, built with Python, LangChain, and LangGraph.

## Requirements

- Python 3.12+
- uv

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` and `SERPER_API_KEY` in `.env` before running the CLI.
To enable Langfuse traces, also set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` (for local Langfuse use `http://localhost:3000`).

## Run

```bash
uv run deepsearch "ultime novita su langgraph"
```

Run with benchmark artifact output:

```bash
uv run deepsearch "ultime novita su langgraph" --benchmark-output benchmarks/latest.json
```

## Export Workflow Diagram (Mermaid)

Workflow diagram source file: [graph.mmd](graph.mmd).

```bash
uv run deepsearch --mermaid-output docs/workflow.mmd
```

When `--mermaid-output` is present, the command only exports the Mermaid file and ignores any query arguments.

```bash
uv run deepsearch --mermaid-output docs/workflow.mmd "ultime novita su langgraph"
```

## Development

```bash
uv run ruff check .
uv run pytest -q
```

## Observability

- Structured logs are enabled by default (`LOG_FORMAT=json`).
- Each run emits correlation fields: `run_id`, `query_id`, and `span_id`.
- Main workflow steps and API calls are traced with duration and status.
- Optional benchmark artifact can be exported with `--benchmark-output` or `BENCHMARK_OUTPUT`.
- Langfuse tracing is enabled automatically when all `LANGFUSE_*` variables are present.

Example log line (JSON):

```json
{"timestamp":"2026-07-11T12:00:00Z","level":"INFO","logger":"deepsearch_agent.main","message":"query_start","run_id":"...","query_id":"...","span_id":null,"event_name":"query_start"}
```

## Benchmarks

Methodology:
- Fixed query set
- Stable network conditions
- End-to-end latency from CLI invoke to final answer
- Success rate based on non-error outcomes

Reproducible command:

```bash
uv run deepsearch "ultime novita su langgraph" --benchmark-output benchmarks/latest.json
```

Latest benchmark table:

| Run Date (UTC) | Query Set Size | Success Rate | p50 Latency (ms) | p95 Latency (ms) | Avg Selected Results | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pending | pending | pending | pending | pending | pending | Run local benchmark and update this row |

## Project Layout

```text
src/deepsearch_agent/
	agent/
		graph.py
		nodes.py
		tools.py
	config.py
	main.py
tests/
```

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Note: this project integrates third-party services (e.g. OpenAI and Serper APIs).
Usage of those services is subject to their respective Terms of Service and pricing.
