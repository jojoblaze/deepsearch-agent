"""Agent tools for rendering the pages of a PDF to images with PyMuPDF."""

import re
from pathlib import PurePosixPath
from typing import Any

import pymupdf  # PyMuPDF
from deepagents.backends import BackendProtocol
from langchain.tools import tool

DEFAULT_DOWNLOAD_DIR = "/downloads"

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _resolve_output_dir(output_dir: str, default_dir: str) -> str:
    """Return the absolute virtual directory that will hold the images."""
    candidate = (output_dir or "").strip() or default_dir
    if not candidate.startswith("/"):
        candidate = f"/{candidate}"
    candidate = candidate.rstrip("/") or "/"
    if ".." in PurePosixPath(candidate).parts or candidate.startswith("~"):
        raise ValueError(f"Path traversal not allowed: {candidate}")
    return candidate


def _safe_filename(value: str) -> str:
    return _UNSAFE_FILENAME_CHARS.sub("_", (value or "").strip()).strip("._-")


def parse_page_ranges(pages_str, total_pages):
    """Converte una stringa tipo '1-3,5,7-9' in una lista di indici pagina (0-based)."""
    if not pages_str:
        return list(range(total_pages))

    indices = set()
    parts = pages_str.split(",")
    for part in parts:
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            start, end = int(start), int(end)
            for i in range(start, end + 1):
                if 1 <= i <= total_pages:
                    indices.add(i - 1)
        else:
            i = int(part)
            if 1 <= i <= total_pages:
                indices.add(i - 1)

    return sorted(indices)


def resize_pixmap_if_needed(pix, max_width, max_height):
    """Ridimensiona il pixmap se supera le dimensioni massime, mantenendo le proporzioni."""
    if not max_width and not max_height:
        return pix

    width, height = pix.width, pix.height
    scale = 1.0

    if max_width and width > max_width:
        scale = min(scale, max_width / width)
    if max_height and height > max_height:
        scale = min(scale, max_height / height)

    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        pix = pymupdf.Pixmap(pix, new_width, new_height, None)

    return pix


def make_pdf_to_image_tool(
    backend: BackendProtocol,
    *,
    default_dir: str = DEFAULT_DOWNLOAD_DIR,
):
    """Build the `pdf_to_image` tool bound to a deepagents backend.

    The PDF is read through `backend.download_files` and the rendered pages are
    stored through `backend.upload_files`, so virtual paths keep the same routing
    (and `root_dir` confinement) as the `read_file`/`write_file` tools.
    """

    @tool(
        "pdf_to_image",
        description=(
            "Render the pages of a PDF stored in the agent filesystem to PNG or JPEG "
            "images and save them in the agent filesystem. Use it before OCR so the "
            "pages can be inspected as images, then open the returned paths."
        ),
    )
    def pdf_to_image(
        pdf_path: str,
        output_dir: str = "",
        dpi: int = 300,
        max_width: int = 0,
        max_height: int = 0,
        format: str = "png",
        quality: int = 90,
        prefix: str = "",
        pages: str = "",
    ) -> dict[str, Any]:
        """Convert PDF pages to images.

        Args:
            pdf_path: Absolute path of the PDF inside the agent filesystem, e.g. `/downloads/paper.pdf`.
            output_dir: Directory that receives the images. Defaults to `/downloads`.
            dpi: Resolution in DPI (default: 300).
            max_width: Maximum image width in pixels (0 means no limit).
            max_height: Maximum image height in pixels (0 means no limit).
            format: Output image format, `png` or `jpg`/`jpeg`.
            quality: JPEG quality (1-100), relevant only for JPEG output.
            prefix: Prefix for the output filenames. Defaults to the PDF file name.
            pages: Page ranges to convert, e.g. `1-5` or `1,3,5`. Defaults to every page.
        """
        target = (pdf_path or "").strip()
        if not target:
            return {"status": "error", "error": "pdf_path is required."}
        if not target.startswith("/"):
            return {
                "status": "error",
                "error": f"pdf_path must be an absolute agent path such as /downloads/paper.pdf, got {pdf_path!r}.",
            }
        if dpi <= 0:
            return {"status": "error", "error": "dpi must be positive."}
        if max_width < 0 or max_height < 0:
            return {"status": "error", "error": "max_width and max_height must not be negative."}

        normalized_format = (format or "png").strip().lower()
        if normalized_format in {"jpg", "jpeg"}:
            ext = "jpg"
        elif normalized_format == "png":
            ext = "png"
        else:
            return {"status": "error", "error": f"Unsupported format {format!r}: use 'png' or 'jpg'."}
        if not 1 <= quality <= 100:
            return {"status": "error", "error": "quality must be between 1 and 100."}

        try:
            directory = _resolve_output_dir(output_dir, default_dir)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}

        downloads = backend.download_files([target])
        download = downloads[0] if downloads else None
        if download is None or download.content is None or download.error:
            reason = download.error if download is not None else "no download response"
            return {"status": "error", "error": f"Cannot read {target}: {reason}", "path": target}

        try:
            doc = pymupdf.open(stream=download.content, filetype="pdf")
        except Exception as exc:  # noqa: BLE001 - pymupdf raises several error types on bad input
            return {"status": "error", "error": f"Cannot open {target} as a PDF: {exc}", "path": target}

        try:
            total_pages = doc.page_count
            try:
                page_indices = parse_page_ranges(pages, total_pages)
            except (TypeError, ValueError) as exc:
                return {"status": "error", "error": f"Invalid pages value {pages!r}: {exc}", "path": target}
            if not page_indices:
                return {
                    "status": "error",
                    "error": f"No valid pages selected (the PDF has {total_pages} pages).",
                    "path": target,
                }

            base_prefix = (
                _safe_filename(prefix)
                or _safe_filename(PurePosixPath(target).stem)
                or "page"
            )
            zoom = dpi / 72.0
            matrix = pymupdf.Matrix(zoom, zoom)
            num_digits = len(str(total_pages))
            uploads_input: list[tuple[str, bytes]] = []
            paths: list[str] = []

            for idx in page_indices:
                page = doc.load_page(idx)
                pix = resize_pixmap_if_needed(page.get_pixmap(matrix=matrix), max_width, max_height)
                page_number = idx + 1
                filename = f"{base_prefix}_p{str(page_number).zfill(num_digits)}.{ext}"
                path = f"{directory}/{filename}"
                if ext == "jpg":
                    content = pix.tobytes("jpg", jpg_quality=quality)
                else:
                    content = pix.tobytes("png")
                uploads_input.append((path, content))
                paths.append(path)
        finally:
            doc.close()

        uploads = backend.upload_files(uploads_input)
        failed = [upload for upload in uploads if upload.error]
        if failed:
            return {
                "status": "error",
                "error": "; ".join(
                    f"Cannot save {upload.path}: {upload.error}" for upload in failed
                ),
                "images": paths,
            }

        return {
            "status": "ok",
            "pdf_path": target,
            "pages_converted": len(paths),
            "images": paths,
        }

    return pdf_to_image

