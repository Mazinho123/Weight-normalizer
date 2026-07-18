"""Weight format detection, metadata extraction, and parameter counting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from wt.analyzer.config import ModelConfig, load_config, parse_config


class Format(str, Enum):
    """Detected weight format."""

    SAFETENSORS = "safetensors"
    PYTORCH = "pytorch"
    GGUF = "gguf"
    ARCHIVE = "archive"
    UNKNOWN = "unknown"


@dataclass
class WeightInfo:
    """Comprehensive information about detected model weights."""

    format: Format
    path: Path
    arch: str = "unknown"
    num_params: int = 0
    num_layers: int = 0
    hidden_size: int = 0
    total_bytes: int = 0
    config: ModelConfig | None = None
    weight_files: list[Path] = field(default_factory=list)

    @property
    def params_b(self) -> float:
        """Parameter count in billions."""
        return self.num_params / 1e9

    @property
    def size_gb(self) -> float:
        """Total size in gigabytes."""
        return self.total_bytes / (1024**3)

    def summary(self) -> str:
        parts = [f"Format: {self.format.value}"]
        if self.arch != "unknown":
            parts.append(f"Architecture: {self.arch}")
        if self.num_params > 0:
            parts.append(f"Parameters: ~{self.params_b:.1f}B")
        if self.num_layers > 0:
            parts.append(f"Layers: {self.num_layers}")
        if self.total_bytes > 0:
            parts.append(f"Size: {self.size_gb:.2f} GB")
        return " | ".join(parts)


def analyze(path: Path) -> WeightInfo:
    """Detect format, extract metadata, and count parameters from a weight path.

    Supports:
    - Directories with config.json + .safetensors/.bin/.pt files
    - Archive files (.zip, .tar, .tar.gz, .tgz, .tar.bz2, .tar.xz)
    - GGUF files (already converted)
    """
    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if path.is_dir():
        return _analyze_directory(path)
    elif _is_archive(path):
        return _analyze_archive(path)
    elif path.suffix == ".gguf":
        return _analyze_gguf(path)
    else:
        raise ValueError(
            f"Unsupported format: {path.suffix}\n"
            "Supported: directories with .safetensors/.bin/.pt, "
            ".zip, .tar, .tar.gz, .tgz, .tar.bz2, .tar.xz, .gguf"
        )


def _analyze_directory(path: Path) -> WeightInfo:
    """Analyze a directory containing model weights."""
    # Find weight files by priority
    weight_files = (
        list(path.glob("*.safetensors"))
        or list(path.glob("*.bin"))
        or list(path.glob("*.pt"))
    )

    # Also check for sharded weights (model-00001-of-00005.safetensors)
    if not weight_files:
        weight_files = (
            list(path.rglob("*.safetensors"))
            or list(path.rglob("*.bin"))
            or list(path.rglob("*.pt"))
        )

    if not weight_files:
        raise ValueError(f"No weight files found in {path}")

    # Determine format
    fmt = Format.UNKNOWN
    if any(f.suffix == ".safetensors" for f in weight_files):
        fmt = Format.SAFETENSORS
    elif any(f.suffix == ".bin" for f in weight_files):
        fmt = Format.PYTORCH
    elif any(f.suffix == ".pt" for f in weight_files):
        fmt = Format.PYTORCH

    total_size = sum(f.stat().st_size for f in weight_files)

    # Parse config.json if available
    config_path = path / "config.json"
    config = None
    if config_path.exists():
        config = load_config(config_path)

    return WeightInfo(
        format=fmt,
        path=path,
        arch=config.model_type if config else "unknown",
        num_params=config.estimated_params if config else _estimate_params_from_size(total_size),
        num_layers=config.num_hidden_layers if config else 0,
        hidden_size=config.hidden_size if config else 0,
        total_bytes=total_size,
        config=config,
        weight_files=weight_files,
    )


def _analyze_archive(path: Path) -> WeightInfo:
    """Analyze an archive file by peeking at config.json."""
    from wt.converter.archive import estimate_uncompressed_size, peek_config

    config_dict = peek_config(path)
    config = parse_config(config_dict) if config_dict else None
    total_size = estimate_uncompressed_size(path)

    return WeightInfo(
        format=Format.ARCHIVE,
        path=path,
        arch=config.model_type if config else "unknown",
        num_params=config.estimated_params if config else _estimate_params_from_size(total_size),
        num_layers=config.num_hidden_layers if config else 0,
        hidden_size=config.hidden_size if config else 0,
        total_bytes=total_size,
        config=config,
    )


def _analyze_gguf(path: Path) -> WeightInfo:
    """Analyze a GGUF file (already converted)."""
    file_size = path.stat().st_size

    return WeightInfo(
        format=Format.GGUF,
        path=path,
        total_bytes=file_size,
    )


def _is_archive(path: Path) -> bool:
    """Check if a path is a supported archive format."""
    suffixes = "".join(path.suffixes).lower()
    return suffixes in {".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"} or path.suffix.lower() in {
        ".zip", ".tar", ".tgz",
    }


def _estimate_params_from_size(total_bytes: int) -> int:
    """Rough parameter estimate from total weight file size.

    Assumes FP16 (2 bytes per parameter) as a reasonable default.
    """
    return total_bytes // 2
