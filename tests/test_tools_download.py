from __future__ import annotations

import httpx

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepsearch_agent.agent.tools import web_tools as tools_module

PDF_BYTES = b"%PDF-1.4 fake binary payload"


def _mock_client(monkeypatch, handler) -> None:
    transport = httpx.MockTransport(handler)

    def _factory(timeout_seconds: float) -> httpx.Client:
        return httpx.Client(transport=transport, timeout=timeout_seconds, follow_redirects=True)

    monkeypatch.setattr(tools_module, "_make_http_client", _factory)


def _pdf_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        content=PDF_BYTES,
        headers={
            "content-type": "application/pdf",
            "content-disposition": 'attachment; filename="Report Finale.pdf"',
        },
    )


def test_download_binary_file_saves_bytes_in_default_folder(tmp_path, monkeypatch) -> None:
    _mock_client(monkeypatch, _pdf_handler)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    download = tools_module.make_download_binary_file_tool(backend)

    result = download.invoke({"url": "https://example.com/paper"})

    assert result["status"] == "ok"
    assert result["path"] == "/downloads/Report-Finale.pdf"
    assert result["bytes"] == len(PDF_BYTES)
    assert result["content_type"] == "application/pdf"
    assert (tmp_path / "downloads" / "Report-Finale.pdf").read_bytes() == PDF_BYTES


def test_download_binary_file_derives_filename_from_url(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"png-bytes", headers={"content-type": "image/png"})

    _mock_client(monkeypatch, handler)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    download = tools_module.make_download_binary_file_tool(backend)

    result = download.invoke(
        {"url": "https://example.com/media/chart.png?sig=abc", "file_path": "/assets/"}
    )

    assert result["path"] == "/assets/chart.png"
    assert (tmp_path / "assets" / "chart.png").read_bytes() == b"png-bytes"


def test_download_binary_file_rejects_oversized_file(tmp_path, monkeypatch) -> None:
    payload = b"x" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"content-type": "application/pdf", "content-length": str(len(payload))},
        )

    _mock_client(monkeypatch, handler)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    download = tools_module.make_download_binary_file_tool(backend, max_bytes=32)

    result = download.invoke({"url": "https://example.com/big.pdf"})

    assert result["status"] == "error"
    assert "too large" in result["error"]
    assert list(tmp_path.iterdir()) == []


def test_download_binary_file_respects_composite_routes(tmp_path, monkeypatch) -> None:
    _mock_client(monkeypatch, _pdf_handler)
    backend = CompositeBackend(
        default=FilesystemBackend(root_dir=tmp_path / "files", virtual_mode=True),
        routes={
            "/memories/": FilesystemBackend(root_dir=tmp_path / "memories", virtual_mode=True)
        },
    )
    download = tools_module.make_download_binary_file_tool(backend)

    result = download.invoke(
        {"url": "https://example.com/report.pdf", "file_path": "/memories/report.pdf"}
    )

    assert result["status"] == "ok"
    assert (tmp_path / "memories" / "report.pdf").read_bytes() == PDF_BYTES
    assert not (tmp_path / "files").exists()


def test_download_binary_file_rejects_non_http_url(tmp_path) -> None:
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    download = tools_module.make_download_binary_file_tool(backend)

    result = download.invoke({"url": "file:///etc/passwd"})

    assert result["status"] == "error"
    assert "http" in result["error"]


def test_download_binary_file_rejects_path_traversal(tmp_path, monkeypatch) -> None:
    _mock_client(monkeypatch, _pdf_handler)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    download = tools_module.make_download_binary_file_tool(backend)

    result = download.invoke(
        {"url": "https://example.com/report.pdf", "file_path": "/downloads/../../escaped.pdf"}
    )

    assert result["status"] == "error"
    assert "traversal" in result["error"]
    assert not (tmp_path.parent / "escaped.pdf").exists()
