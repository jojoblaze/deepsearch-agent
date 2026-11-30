
"""Prompts for the OCR agent."""

__all__ = ["OCR_AGENT_PROMPT", "OCR_PDF_GUARD_PROMPT"]

OCR_AGENT_PROMPT = (
    "Perform Optical Character Recognition (OCR) on pdf or image data. "
    "If the input is a PDF, first convert it to images using the pdf_to_image tool "
    "before performing OCR. "
    "If the request asks for specific pages, pass that selection to the pdf_to_image "
    "`pages` parameter (for example '1-3,5') and OCR only those pages. "
    "Open every page image with read_file to read its text. "
    "Ensure that the extracted text preserves the original layout and formatting as "
    "much as possible. "
    "The output should be the extracted text formatted in Markdown."
)

OCR_PDF_GUARD_PROMPT = (
    "Convert it to images with the pdf_to_image tool first, then read the returned "
    "image paths."
)