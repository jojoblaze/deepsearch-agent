# Deepsearch Agent

Portfolio deep web-search agent for AI applications, built with Python, LangChain, and LangGraph.

## Requirements

- Python 3.12+
- uv
- Node.js 20+ (Playwright MCP server used for page browsing)

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` and `SERPER_API_KEY` in `.env` before running the CLI.
To enable Langfuse traces, also set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` (for local Langfuse use `http://localhost:3000`).
Model calls time out after `MODEL_TIMEOUT_SECONDS` (default 180) and retry `MODEL_MAX_RETRIES` times (default 1); raise both when using a slow local model server.

## Run

```bash
uv run deepsearch "ultime novita su langgraph"
```

Run with benchmark artifact output:

```bash
uv run deepsearch "ultime novita su langgraph" --benchmark-output benchmarks/latest.json
```

## Modules and entry points

Each agent lives in its own package under `src/` and has a dedicated entry point, so it can be
run (and tested) on its own while sharing configuration, tools and observability:

| Command | Package | Description |
| --- | --- | --- |
| `deepsearch` | `src/deepsearch_agent/` | Full search workflow (planning, search, browsing, synthesis) |
| `deepsearch-browse` | `src/web_navigator_agent/` | Browse a single URL and return its content as Markdown |
| `deepsearch-ocr` | `src/ocr_agent/` | OCR of local PDFs and images |

`web_navigator_agent` reuses the OCR agent: `ocr_agent.make_ocr_subagent()` is registered as
one of its subagents, so a document saved in `/downloads` can be delegated with the `task`
tool. The reverse is not needed: `run_ocr_agent()` builds the same agent standalone.

### Web navigator CLI

```bash
uv run deepsearch-browse https://example.com --query "Cosa c'è in questa pagina?"
```

The agent visits that one URL and returns the page content as Markdown, printed as is (or as
`{"url", "markdown"}` with `--json`). `--query` is optional and appends extra instructions to
the browsing task.

### OCR CLI

```bash
uv run deepsearch-ocr filesystem-backend/downloads/2026-Annual-Report-Web.pdf \
  --query "Mantieni la struttura delle tabelle"
```

Each file is copied into the agent filesystem under `/downloads/` and the agent returns the
extracted text as Markdown; `--json` prints one record per document (`path`, `virtual_path`,
`text`).

Restrict a PDF to a set of pages with `--pages` (the selection is forwarded to the
`pdf_to_image` tool, so only those pages are rendered and OCR'd):

```bash
uv run deepsearch-ocr report.pdf --pages "1-3,5"
```

The same works for the browsing agent, which can ask the `ocr-agent` subagent for a page
range when it delegates a downloaded PDF.

## Web browsing (Playwright MCP)

`browse_pages` visits the selected results with the official
[Playwright MCP](https://github.com/microsoft/playwright-mcp) server (`@playwright/mcp`),
launched over stdio with `npx`. Install a browser on first use if the server reports a
missing executable:

```bash
npx playwright install chrome
```

The server runs headless with an isolated profile (`--isolated`), so concurrent runs do not
share browser state. Command and arguments are defined in `PLAYWRIGHT_MCP_CONFIG` in
[src/web_navigator_agent/web_navigator_agent.py](src/web_navigator_agent/web_navigator_agent.py).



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
src/
	agent_runtime.py      # backend filesystem e helper condivisi dagli agenti
	benchmark.py
	config.py
	llm_factory.py
	observability.py
	main.py               # CLI `deepsearch`
	deepsearch_agent/     # grafo LangGraph principale
		agent/
	web_navigator_agent/  # agente di browsing (CLI `deepsearch-browse`)
	web_navigator_main.py
	ocr_agent/            # agente OCR (CLI `deepsearch-ocr`)
	ocr_agent_main.py
	tools/
	guards/
tests/
```

## Example: annual report analysis

The same prompt template works for any company: replace `Nvidia` and the document URLs.

```bash
QUERY=$(cat <<'EOF'
Apri l'ultimo bilancio annuale e le ultime quattro trimestali di Nvidia.
Estrai esclusivamente da quei documenti, senza interagire con fonti terze:
- Ricavi per segmento operativo, ultimi 3 esercizi
- Margine lordo per segmento se disponibile
- Scadenze del debito anno per anno, con cedola media
- Posizione di cassa e liquidità disponibile
- I 3 fattori di rischio che sono cambiati rispetto all'anno precedente
- Ogni voce delle note che contenga un cambio di criterio contabile

Per ogni numero indica documento, pagina e sezione.
Se un dato non è presente nei documenti, scrivi "non disponibile".
Non stimare, non interpolare, non usare consensus di analisti.
EOF
)

The browsing agent visits one URL per run, so ask it once per document and save each
Markdown output:

```bash
uv run deepsearch-browse \
  "https://s201.q4cdn.com/141608511/files/doc_financials/2025/annual/NVIDIA-2025-Annual-Report.pdf" \
  --query "$QUERY" > nvidia-2025.md

uv run deepsearch-browse \
  "https://s201.q4cdn.com/141608511/files/doc_financials/2026/ar/2026-Annual-Report-Web.pdf" \
  --query "$QUERY" > nvidia-2026.md
```

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Note: this project integrates third-party services (e.g. OpenAI and Serper APIs).
Usage of those services is subject to their respective Terms of Service and pricing.
