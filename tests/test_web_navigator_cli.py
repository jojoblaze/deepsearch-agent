from __future__ import annotations

import json

import pytest

from web_navigator_agent import cli as navigator_cli


def _patch_settings(monkeypatch) -> None:
    monkeypatch.setattr(navigator_cli.settings, "benchmark_output", "")
    monkeypatch.setattr(navigator_cli, "make_langfuse_handler", lambda _logger: None)


def test_a_single_url_is_browsed_and_printed_as_markdown(monkeypatch, capsys) -> None:
    captured: dict[str, object] = {}

    async def _fake_run(url, llm, *, instructions=None, callbacks=()):
        captured["url"] = url
        captured["instructions"] = instructions
        return "# Example\n\nContent of the page."

    monkeypatch.setattr(navigator_cli, "run_web_navigator_agent", _fake_run)
    monkeypatch.setattr(navigator_cli, "default_llm_factory", lambda _: object())
    monkeypatch.setattr(
        "sys.argv",
        ["deepsearch-web-navigator", "https://example.com/a", "--query", "Solo i prezzi"],
    )
    _patch_settings(monkeypatch)

    exit_code = navigator_cli.main()

    assert exit_code == 0
    assert captured["url"] == "https://example.com/a"
    assert captured["instructions"] == "Solo i prezzi"

    captured_output = capsys.readouterr().out
    assert "### https://example.com/a" in captured_output
    assert "Content of the page." in captured_output


def test_query_defaults_to_no_extra_instructions(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def _fake_run(url, llm, *, instructions=None, callbacks=()):
        captured["instructions"] = instructions
        return "# Example"

    monkeypatch.setattr(navigator_cli, "run_web_navigator_agent", _fake_run)
    monkeypatch.setattr(navigator_cli, "default_llm_factory", lambda _: object())
    monkeypatch.setattr("sys.argv", ["deepsearch-web-navigator", "https://example.com/a"])
    _patch_settings(monkeypatch)

    assert navigator_cli.main() == 0
    assert captured["instructions"] is None


def test_json_output_carries_url_and_markdown(monkeypatch, capsys) -> None:
    async def _fake_run(url, llm, *, instructions=None, callbacks=()):
        return "# Title\n\nBody."

    monkeypatch.setattr(navigator_cli, "run_web_navigator_agent", _fake_run)
    monkeypatch.setattr(navigator_cli, "default_llm_factory", lambda _: object())
    monkeypatch.setattr(
        "sys.argv",
        ["deepsearch-web-navigator", "https://example.com/a", "--json"],
    )
    _patch_settings(monkeypatch)

    assert navigator_cli.main() == 0

    assert json.loads(capsys.readouterr().out) == {
        "url": "https://example.com/a",
        "markdown": "# Title\n\nBody.",
    }


def test_a_second_url_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["deepsearch-web-navigator", "https://example.com/a", "https://example.com/b"],
    )
    _patch_settings(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        navigator_cli.main()

    assert excinfo.value.code == 2


def test_invalid_url_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["deepsearch-web-navigator", "example.com"])
    _patch_settings(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        navigator_cli.main()

    assert excinfo.value.code == 2
