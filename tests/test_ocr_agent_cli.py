from __future__ import annotations

import pytest

from ocr_agent import cli as ocr_cli


def _patch_settings(monkeypatch) -> None:
    monkeypatch.setattr(ocr_cli.settings, "benchmark_output", "")
    monkeypatch.setattr(ocr_cli, "make_langfuse_handler", lambda _logger: None)


def test_files_are_processed_by_the_ocr_agent(monkeypatch, capsys, tmp_path) -> None:
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    captured: dict[str, object] = {}

    async def _fake_run(files, llm, *, instructions=None, pages=None, callbacks=()):
        captured["files"] = list(files)
        captured["instructions"] = instructions
        captured["pages"] = pages
        return [
            {
                "path": files[0],
                "virtual_path": "/downloads/report.pdf",
                "text": "# Annual report",
            }
        ]

    monkeypatch.setattr(ocr_cli, "run_ocr_agent", _fake_run)
    monkeypatch.setattr(ocr_cli, "default_llm_factory", lambda _: object())
    monkeypatch.setattr(
        "sys.argv",
        ["deepsearch-ocr", str(pdf), "--query", "keep the tables", "--pages", "1-2"],
    )
    _patch_settings(monkeypatch)

    exit_code = ocr_cli.main()

    assert exit_code == 0
    assert captured["files"] == [str(pdf)]
    assert captured["instructions"] == "keep the tables"
    assert captured["pages"] == "1-2"
    captured_output = capsys.readouterr().out
    assert str(pdf) in captured_output
    assert "# Annual report" in captured_output


def test_missing_file_is_rejected(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("sys.argv", ["deepsearch-ocr", str(tmp_path / "missing.pdf")])
    _patch_settings(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        ocr_cli.main()

    assert excinfo.value.code == 2


def test_invalid_page_selection_is_rejected(monkeypatch, tmp_path) -> None:
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    monkeypatch.setattr("sys.argv", ["deepsearch-ocr", str(pdf), "--pages", "3-1"])
    _patch_settings(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        ocr_cli.main()

    assert excinfo.value.code == 2
