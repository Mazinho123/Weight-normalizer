"""Archive handling: peek at config.json without full extraction, and full extraction with progress."""

from __future__ import annotations

import json
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

console = Console()

SUPPORTED_EXTENSIONS = {".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"}


def is_supported_archive(path: Path) -> bool:
    """Check if a path has a supported archive extension."""
    suffixes = "".join(path.suffixes).lower()
    return suffixes in SUPPORTED_EXTENSIONS or path.suffix.lower() in {".zip", ".tar", ".tgz"}


def peek_config(path: Path) -> dict[str, Any] | None:
    """Extract only config.json from an archive for fast preview.

    Searches for any file ending in 'config.json' within the archive
    and returns its parsed JSON content without extracting other files.

    Returns:
        Parsed config.json dict, or None if not found.
    """
    path = Path(path)

    if path.suffix.lower() == ".zip":
        return _peek_config_zip(path)
    else:
        return _peek_config_tar(path)


def _peek_config_zip(path: Path) -> dict[str, Any] | None:
    """Peek at config.json inside a ZIP archive."""
    try:
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.endswith("config.json") and not name.startswith("__MACOSX"):
                    data = zf.read(name)
                    return json.loads(data)
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError) as e:
        console.print(f"[yellow]Warning: Could not read config.json from {path}: {e}[/yellow]")
    return None


def _peek_config_tar(path: Path) -> dict[str, Any] | None:
    """Peek at config.json inside a tar archive (gz, bz2, xz, or plain)."""
    try:
        with tarfile.open(path) as tf:
            for member in tf.getmembers():
                if member.name.endswith("config.json"):
                    f = tf.extractfile(member)
                    if f is not None:
                        data = f.read()
                        return json.loads(data)
    except (tarfile.TarError, json.JSONDecodeError) as e:
        console.print(f"[yellow]Warning: Could not read config.json from {path}: {e}[/yellow]")
    return None


def extract(path: Path, dest: Path, progress: bool = True) -> Path:
    """Full extraction of an archive with optional progress reporting.

    Args:
        path: Archive file path.
        dest: Destination directory.
        progress: Show Rich progress bar.

    Returns:
        The destination directory containing extracted files.
    """
    dest.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".zip":
        _extract_zip(path, dest, progress)
    else:
        _extract_tar(path, dest, progress)

    # If archive contains a single top-level directory, return that
    contents = list(dest.iterdir())
    if len(contents) == 1 and contents[0].is_dir():
        return contents[0]
    return dest


def _extract_zip(path: Path, dest: Path, show_progress: bool) -> None:
    """Extract a ZIP archive."""
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.infolist() if not m.filename.startswith("__MACOSX")]
        if show_progress:
            with _make_progress("Extracting") as prog:
                task = prog.add_task("Extracting", total=len(members))
                for member in members:
                    zf.extract(member, dest)
                    prog.update(task, advance=1)
        else:
            zf.extractall(dest)


def _extract_tar(path: Path, dest: Path, show_progress: bool) -> None:
    """Extract a tar archive (gz, bz2, xz, or plain)."""
    with tarfile.open(path) as tf:
        members = tf.getmembers()
        if show_progress:
            with _make_progress("Extracting") as prog:
                task = prog.add_task("Extracting", total=len(members))
                for member in members:
                    tf.extract(member, dest, filter="data")
                    prog.update(task, advance=1)
        else:
            tf.extractall(dest, filter="data")


def estimate_uncompressed_size(path: Path) -> int:
    """Estimate the uncompressed size of an archive.

    For ZIP files, uses the header metadata.
    For tar archives, sums member sizes.
    Falls back to 2x compressed size as a rough estimate.
    """
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                return sum(info.file_size for info in zf.infolist())
        else:
            with tarfile.open(path) as tf:
                return sum(m.size for m in tf.getmembers() if m.isfile())
    except Exception:
        # Fallback: assume ~2x compression ratio
        return path.stat().st_size * 2


def _make_progress(description: str) -> Progress:
    """Create a Rich progress bar for archive operations."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    )
