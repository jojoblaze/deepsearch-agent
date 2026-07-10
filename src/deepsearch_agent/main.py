from __future__ import annotations

import argparse

from deepsearch_agent.agent.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep search CLI agent")
    parser.add_argument("query", nargs="+", help="Query to search on the web")
    args = parser.parse_args()

    query = " ".join(args.query).strip()
    app = build_graph()
    result = app.invoke({"query": query})
    print(result.get("answer", "No answer generated."))


if __name__ == "__main__":
    main()
