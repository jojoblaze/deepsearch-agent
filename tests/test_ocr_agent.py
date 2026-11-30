from __future__ import annotations

import asyncio
from typing import Any

import pymupdf
import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ocr_agent.ocr_agent import (
    DEFAULT_DOCUMENT_DIR,
    OCR_SUBAGENT_NAME,
    build_ocr_task,
    make_ocr_agent,
    make_ocr_subagent,
    normalize_pages,
    run_ocr_agent,
)
from ocr_agent.prompts import OCR_AGENT_PROMPT


def _write_pdf(path, text: str = "Annual report") -> None:
    doc = pymupdf.open()
    try:
        doc.new_page().insert_text((72, 72), text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(doc.tobytes())
    finally:
        doc.close()


class _FakeAgent:
    def __init__(self, text: str = "extracted text") -> None:
        self.text = text
        self.invocations: list[dict[str, Any]] = []

    async def ainvoke(self, state: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.invocations.append(state)
        return {"messages": [AIMessage(content=self.text)]}


def _fake_factory(agent: _FakeAgent, captured: dict[str, Any]):
    def factory(**kwargs: Any) -> _FakeAgent:
        captured.update(kwargs)
        return agent

    return factory


def test_make_ocr_subagent_exposes_pdf_to_image_and_guard(tmp_path) -> None:
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    spec = make_ocr_subagent(backend)

    assert spec["name"] == OCR_SUBAGENT_NAME == "ocr-agent"
    assert spec["system_prompt"] == OCR_AGENT_PROMPT
    assert isinstance(spec["system_prompt"], str)
    assert [tool.name for tool in spec["tools"]] == ["pdf_to_image"]
    assert [middleware.name for middleware in spec["middleware"]] == ["redirect_binary_reads"]


def test_run_ocr_agent_stages_documents_and_returns_text(tmp_path) -> None:
    pdf = tmp_path / "report.pdf"
    _write_pdf(pdf)
    backend = FilesystemBackend(root_dir=tmp_path / "agent-fs", virtual_mode=True)
    captured: dict[str, Any] = {}
    agent = _FakeAgent("# Annual report")

    records = asyncio.run(
        run_ocr_agent(
            [pdf],
            object(),
            instructions="Keep the tables",
            pages="2-3",
            build_deep_agent=_fake_factory(agent, captured),
            backend=backend,
        )
    )

    assert records == [
        {
            "path": str(pdf),
            "virtual_path": f"{DEFAULT_DOCUMENT_DIR}/report.pdf",
            "text": "# Annual report",
        }
    ]
    # The local file is copied into the agent filesystem, which is all the agent reads.
    stored = backend.download_files([f"{DEFAULT_DOCUMENT_DIR}/report.pdf"])[0]
    assert stored.content == pdf.read_bytes()
    assert captured["name"] == "ocr_agent"
    assert [tool.name for tool in captured["tools"]] == ["pdf_to_image"]
    prompt = agent.invocations[0]["messages"][0]["content"]
    assert f"{DEFAULT_DOCUMENT_DIR}/report.pdf" in prompt
    assert "2-3" in prompt
    assert "Keep the tables" in prompt


def test_run_ocr_agent_keeps_same_named_files_apart(tmp_path) -> None:
    first = tmp_path / "one" / "report.pdf"
    second = tmp_path / "two" / "report.pdf"
    _write_pdf(first, "first")
    _write_pdf(second, "second")
    backend = FilesystemBackend(root_dir=tmp_path / "agent-fs", virtual_mode=True)

    records = asyncio.run(
        run_ocr_agent(
            [first, second],
            object(),
            build_deep_agent=_fake_factory(_FakeAgent(), {}),
            backend=backend,
        )
    )

    assert [record["virtual_path"] for record in records] == [
        f"{DEFAULT_DOCUMENT_DIR}/report.pdf",
        f"{DEFAULT_DOCUMENT_DIR}/report_2.pdf",
    ]


def test_run_ocr_agent_rejects_missing_file(tmp_path) -> None:
    backend = FilesystemBackend(root_dir=tmp_path / "agent-fs", virtual_mode=True)

    with pytest.raises(FileNotFoundError):
        asyncio.run(
            run_ocr_agent(
                [tmp_path / "missing.pdf"],
                object(),
                build_deep_agent=_fake_factory(_FakeAgent(), {}),
                backend=backend,
            )
        )


def test_build_ocr_task_appends_optional_instructions() -> None:
    task = build_ocr_task("/downloads/report.pdf")

    assert "/downloads/report.pdf" in task
    assert "Additional instructions" not in task
    assert "only process these pages" not in task
    assert "only tables" in build_ocr_task("/downloads/report.pdf", "only tables")


def test_build_ocr_task_carries_the_page_selection() -> None:
    task = build_ocr_task("/downloads/report.pdf", pages="2-3,7")

    assert "2-3,7" in task
    assert "pdf_to_image" in task


def test_normalize_pages_accepts_empty_and_ranges() -> None:
    assert normalize_pages("") is None
    assert normalize_pages("   ") is None
    assert normalize_pages(None) is None
    assert normalize_pages("1") == "1"
    assert normalize_pages(" 1-3,5 ") == "1-3,5"


@pytest.mark.parametrize("pages", ["abc", "1-", "0", "3-1", "1,,2"])
def test_normalize_pages_rejects_invalid_selections(pages: str) -> None:
    with pytest.raises(ValueError):
        normalize_pages(pages)


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _ToolCallingFakeModel:
        return self


def test_standalone_agent_renders_pages_and_reads_them_as_images(tmp_path) -> None:
    """The OCR steps must be possible: pdf_to_image, then read_file on page images."""
    pdf = tmp_path / "report.pdf"
    _write_pdf(pdf)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend.upload_files([("/downloads/report.pdf", pdf.read_bytes())])
    model = _ToolCallingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pdf_to_image",
                        "args": {"pdf_path": "/downloads/report.pdf", "pages": "1"},
                        "id": "render",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"file_path": "/downloads/report_p1.png"},
                        "id": "read",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Annual report"),
        ]
    )

    agent = make_ocr_agent(model, backend=backend)
    result = agent.invoke({"messages": [HumanMessage(content="OCR /downloads/report.pdf")]})

    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert [(message.name, message.status) for message in tool_messages] == [
        ("pdf_to_image", "success"),
        ("read_file", "success"),
    ]
    # Pages are read as multimodal images, not as text or blocked binary documents.
    assert [block["type"] for block in tool_messages[1].content_blocks] == ["image"]
    assert result["messages"][-1].content == "Annual report"
