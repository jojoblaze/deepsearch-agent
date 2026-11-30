from __future__ import annotations

import pymupdf

from deepagents.backends import FilesystemBackend
from deepsearch_agent.agent.tools.pdf_to_image import make_pdf_to_image_tool


def _pdf_bytes(pages: int) -> bytes:
    doc = pymupdf.open()
    try:
        for index in range(pages):
            doc.new_page().insert_text((72, 72), f"Page {index + 1}")
        return doc.tobytes()
    finally:
        doc.close()


def _backend_with_pdf(tmp_path, pages: int = 2) -> FilesystemBackend:
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend.upload_files([("/downloads/sample.pdf", _pdf_bytes(pages))])
    return backend


def test_make_pdf_to_image_tool_returns_tool(tmp_path) -> None:
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    pdf_to_image = make_pdf_to_image_tool(backend)

    assert pdf_to_image.name == "pdf_to_image"


def test_pdf_to_image_renders_every_page(tmp_path) -> None:
    backend = _backend_with_pdf(tmp_path, pages=2)
    pdf_to_image = make_pdf_to_image_tool(backend)

    result = pdf_to_image.invoke({"pdf_path": "/downloads/sample.pdf"})

    assert result["status"] == "ok"
    assert result["pages_converted"] == 2
    assert result["images"] == ["/downloads/sample_p1.png", "/downloads/sample_p2.png"]
    assert (tmp_path / "downloads" / "sample_p1.png").read_bytes().startswith(b"\x89PNG")


def test_pdf_to_image_honours_page_range_and_jpeg(tmp_path) -> None:
    backend = _backend_with_pdf(tmp_path, pages=3)
    pdf_to_image = make_pdf_to_image_tool(backend)

    result = pdf_to_image.invoke(
        {
            "pdf_path": "/downloads/sample.pdf",
            "output_dir": "/images",
            "format": "jpeg",
            "pages": "2",
        }
    )

    assert result["status"] == "ok"
    assert result["images"] == ["/images/sample_p2.jpg"]
    assert (tmp_path / "images" / "sample_p2.jpg").read_bytes().startswith(b"\xff\xd8")


def test_pdf_to_image_reports_missing_pdf(tmp_path) -> None:
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    pdf_to_image = make_pdf_to_image_tool(backend)

    result = pdf_to_image.invoke({"pdf_path": "/downloads/missing.pdf"})

    assert result["status"] == "error"
    assert "missing.pdf" in result["error"]
