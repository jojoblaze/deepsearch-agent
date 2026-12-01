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

### Runtime data

Downloads, temporary files and agent memories are written under a single data directory,
never in the process working directory, so an agent imported by another project cannot write
into that project:

- default: the platform user data directory (`platformdirs`), e.g.
  `~/.local/share/deepsearch` on Linux, `~/Library/Application Support/deepsearch` on macOS;
- override with `DEEPSEARCH_DATA_DIR`;
- layout inside it: `filesystem-backend/` (the virtual filesystem, including `/downloads`) and
  `deepsearch-memories/` (the `/memories` route).

Set `DEEPSEARCH_DATA_DIR=.` to keep the data inside the repository, where earlier versions
wrote it by default.

## Modules and entry points

The project is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/): each
agent is its own installable distribution under `packages/`, with a stable top-level import
name and a dedicated entry point. They share `deepsearch_core` (configuration, observability,
runtime, web tools) and can be installed and used one at a time:

| Command | Distribution | Import package | Description |
| --- | --- | --- | --- |
| `deepsearch` | `packages/agent/` (`deepsearch-agent`) | `deepsearch_agent` | Full search workflow (planning, search, browsing, synthesis) |
| `deepsearch-browse` | `packages/browsing/` (`deepsearch-browsing`) | `web_navigator_agent` | Browse a single URL and return its content as Markdown |
| `deepsearch-ocr` | `packages/ocr/` (`deepsearch-ocr`) | `ocr_agent` | OCR of local PDFs and images |
| — | `packages/core/` (`deepsearch-core`) | `deepsearch_core` | Shared config, observability, runtime, web tools, guards |

The dependency chain is acyclic: `deepsearch_core` ← `ocr_agent` ← `web_navigator_agent` ←
`deepsearch_agent`. `web_navigator_agent` reuses the OCR agent: `ocr_agent.make_ocr_subagent()`
is registered as one of its subagents, so a document saved in `/downloads` can be delegated with
the `task` tool. The reverse is not needed: `run_ocr_agent()` builds the same agent standalone.

Each package exposes its public API from `__init__.py`, so it can be imported from another
project:

```python
from ocr_agent import run_ocr_agent
from web_navigator_agent import run_web_navigator_agent
```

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
packages/
	core/                 # deepsearch-core → import `deepsearch_core`
		src/deepsearch_core/
			config.py          # ambient configuration (.env)
			observability.py   # structured logging, spans, Langfuse
			benchmark.py       # per-run metrics collector
			llm_factory.py     # ChatOpenAI factory
			runtime.py         # filesystem backend e helper condivisi
			web_helper.py      # Serper + estrazione HTML
			web_tools.py       # search_web, download, current_date_and_time
			tool_call_logger.py
			guards/            # middleware condivisi
	ocr/                  # deepsearch-ocr → import `ocr_agent` (CLI `deepsearch-ocr`)
		src/ocr_agent/
			agent.py  prompts.py  cli.py  pdf_to_image.py
	browsing/             # deepsearch-browsing → import `web_navigator_agent`
		src/web_navigator_agent/
			agent.py  prompts.py  cli.py          # CLI `deepsearch-browse`
	agent/                # deepsearch-agent → import `deepsearch_agent`
		src/deepsearch_agent/
			cli.py                                # CLI `deepsearch`
			agent/                                # grafo LangGraph principale
tests/                    # test suite (importa i package installati)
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
