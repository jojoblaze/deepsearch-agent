from __future__ import annotations

import argparse
from pathlib import Path

from deepsearch_agent.agent.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep search CLI agent")
    parser.add_argument("query", nargs="*", help="Query to search on the web")
    parser.add_argument(
        "--mermaid-output",
        metavar="PATH",
        help="Write the workflow Mermaid diagram to PATH (for example: graph.mmd)",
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
        result = app.invoke({"query": query})
        print(result.get("answer", "No answer generated."))


if __name__ == "__main__":
    main()
