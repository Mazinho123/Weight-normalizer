"""Hardware detection: GPU (NVIDIA/AMD/Apple), RAM, and disk space."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import psutil


@dataclass(frozen=True)
class GPUInfo:
    """Detected GPU information."""

    vendor: str  # "nvidia", "amd", "apple", "cpu"
    name: str = "Unknown"
    vram: int = 0  # bytes
    available: bool = False

    @property
    def vram_gb(self) -> float:
        return self.vram / (1024**3)

    def summary(self) -> str:
        if not self.available:
            return "No GPU detected (CPU-only mode)"
        vram_str = f"{self.vram_gb:.1f} GB"
        return f"{self.name} ({self.vendor.upper()}, {vram_str} VRAM)"


@dataclass(frozen=True)
class HardwareInfo:
    """Aggregated hardware information."""

    gpu: GPUInfo
    ram: int  # bytes
    disk_free: int  # bytes
    os_name: str = field(default_factory=platform.system)
    arch: str = field(default_factory=platform.machine)

    @property
    def ram_gb(self) -> float:
        return self.ram / (1024**3)

    @property
    def disk_free_gb(self) -> float:
        return self.disk_free / (1024**3)


def detect_gpu() -> GPUInfo:
    """Detect available GPU: NVIDIA (pynvml) → AMD (rocminfo) → Apple (sysctl) → CPU fallback."""
    gpu = _detect_nvidia()
    if gpu:
        return gpu

    gpu = _detect_amd()
    if gpu:
        return gpu

    gpu = _detect_apple()
    if gpu:
        return gpu

    return GPUInfo(vendor="cpu", name="CPU-only", vram=0, available=False)


def _detect_nvidia() -> GPUInfo | None:
    """Detect NVIDIA GPU via pynvml."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        pynvml.nvmlShutdown()
        return GPUInfo(vendor="nvidia", name=name, vram=mem_info.total, available=True)
    except Exception:
        return None


def _detect_amd() -> GPUInfo | None:
    """Detect AMD GPU via rocminfo CLI."""
    try:
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None

        name = "AMD GPU"
        vram = 0
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Marketing Name:"):
                name = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Size:") and "pool" not in stripped.lower():
                # Parse VRAM size in KB from rocminfo output
                try:
                    size_str = stripped.split(":", 1)[1].strip().split()[0]
                    vram = max(vram, int(size_str) * 1024)  # KB → bytes
                except (ValueError, IndexError):
                    pass

        return GPUInfo(vendor="amd", name=name, vram=vram, available=True)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _detect_apple() -> GPUInfo | None:
    """Detect Apple Silicon unified memory via sysctl."""
    if platform.system() != "Darwin":
        return None
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None

        unified_mem = int(result.stdout.strip())

        # Get chip name
        chip_result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        chip_name = "Apple Silicon"
        if chip_result.returncode == 0:
            chip_name = chip_result.stdout.strip()

        return GPUInfo(
            vendor="apple",
            name=chip_name,
            vram=unified_mem,
            available=True,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return None


def detect_ram() -> int:
    """Return total system RAM in bytes."""
    return psutil.virtual_memory().total


def detect_disk_free(path: Path | None = None) -> int:
    """Return free disk space in bytes at the given path."""
    target = path or Path.home()
    return shutil.disk_usage(target).free


def detect_hardware(disk_path: Path | None = None) -> HardwareInfo:
    """Aggregate all hardware detection into a single result."""
    return HardwareInfo(
        gpu=detect_gpu(),
        ram=detect_ram(),
        disk_free=detect_disk_free(disk_path),
    )
