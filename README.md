# Deepsearch Agent

Production-ready deep web-search agent for AI applications, built with Python, LangChain, and LangGraph.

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

## Run

```bash
uv run deepsearch "ultime novita su langgraph"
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
