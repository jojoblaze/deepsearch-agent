"""Optical Character Recognition (OCR) agent package."""

from ocr_agent.agent import build_ocr_task, make_ocr_subagent, normalize_pages, run_ocr_agent

__all__ = ["__version__", "build_ocr_task", "make_ocr_subagent", "normalize_pages", "run_ocr_agent"]
__version__ = "0.1.0"