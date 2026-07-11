from __future__ import annotations

from deepsearch_agent import main as cli_main


class _FakeGraphView:
    def draw_mermaid(self) -> str:
        return "graph TD; A-->B;"


class _FakeApp:
    def __init__(self) -> None:
        self.invoke_called = False

    def get_graph(self) -> _FakeGraphView:
        return _FakeGraphView()

    def invoke(self, _: dict[str, str]) -> dict[str, str]:
        self.invoke_called = True
        return {"answer": "should not be called"}


class _FakeInvokeApp:
    def get_graph(self) -> _FakeGraphView:
        return _FakeGraphView()

    def invoke(self, _: dict[str, str]) -> dict[str, str]:
        return {"answer": "ok"}


def test_mermaid_output_ignores_query(monkeypatch, tmp_path, capsys) -> None:
    app = _FakeApp()
    output_path = tmp_path / "graph.mmd"

    monkeypatch.setattr(cli_main, "build_graph", lambda: app)
    monkeypatch.setattr(
        "sys.argv",
        [
            "deepsearch",
            "this",
            "query",
            "must",
            "be",
            "ignored",
            "--mermaid-output",
            str(output_path),
        ],
    )

    cli_main.main()

    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == "graph TD; A-->B;"
    assert app.invoke_called is False

    captured = capsys.readouterr()
    assert "Mermaid diagram saved to" in captured.out


def test_no_args_prints_usage_and_exits(monkeypatch, capsys) -> None:
    def _unexpected_build_graph():
        raise AssertionError("build_graph should not be called with no args")

    monkeypatch.setattr(cli_main, "build_graph", _unexpected_build_graph)
    monkeypatch.setattr("sys.argv", ["deepsearch"])

    cli_main.main()

    captured = capsys.readouterr()
    assert "usage:" in captured.out.lower()


def test_benchmark_output_writes_json(monkeypatch, tmp_path, capsys) -> None:
    app = _FakeInvokeApp()
    benchmark_path = tmp_path / "benchmark.json"

    monkeypatch.setattr(cli_main, "build_graph", lambda: app)
    monkeypatch.setattr(
        "sys.argv",
        [
            "deepsearch",
            "agent",
            "benchmark",
            "query",
            "--benchmark-output",
            str(benchmark_path),
        ],
    )

    cli_main.main()

    assert benchmark_path.exists()
    assert "total_duration_ms" in benchmark_path.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "ok" in captured.out
