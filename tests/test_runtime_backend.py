from __future__ import annotations

from pathlib import Path

from deepsearch_core.config import Settings, default_data_dir, settings
from deepsearch_core.runtime import FILESYSTEM_ROOT, MEMORIES_ROOT, build_backend, resolve_data_dir


def test_resolve_data_dir_creates_both_subdirectories(tmp_path: Path) -> None:
    root = resolve_data_dir(tmp_path / "data")

    assert root == tmp_path / "data"
    assert (root / FILESYSTEM_ROOT).is_dir()
    assert (root / MEMORIES_ROOT).is_dir()


def test_build_backend_reads_and_writes_inside_the_data_dir(tmp_path: Path) -> None:
    backend = build_backend(tmp_path)

    backend.upload_files([("/downloads/report.pdf", b"%PDF-1.4 payload")])

    stored = tmp_path / FILESYSTEM_ROOT / "downloads" / "report.pdf"
    assert stored.read_bytes() == b"%PDF-1.4 payload"


def test_build_backend_defaults_to_the_configured_data_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "configured")

    backend = build_backend()

    assert (tmp_path / "configured" / FILESYSTEM_ROOT).is_dir()
    assert (tmp_path / "configured" / MEMORIES_ROOT).is_dir()
    backend.upload_files([("/downloads/a.txt", b"x")])
    assert (tmp_path / "configured" / FILESYSTEM_ROOT / "downloads" / "a.txt").exists()


def test_build_backend_never_writes_to_the_working_directory(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "host-project"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    build_backend(tmp_path / "data")

    assert sorted(p.name for p in workdir.iterdir()) == []


def test_data_dir_is_read_from_the_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEARCH_DATA_DIR", str(tmp_path / "custom"))

    assert Settings(_env_file=None).data_dir == tmp_path / "custom"


def test_blank_data_dir_falls_back_to_the_default(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEARCH_DATA_DIR", "")

    assert Settings(_env_file=None).data_dir == default_data_dir()
