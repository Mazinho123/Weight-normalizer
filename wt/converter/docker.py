"""Docker helpers: image selection, container execution, image pulling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import IO

from rich.console import Console

from wt.analyzer.hardware import GPUInfo

console = Console()

# Docker image registry per GPU vendor
_IMAGES = {
    "nvidia": "ghcr.io/ggml-org/llama.cpp:full-cuda",
    "amd": "ghcr.io/ggml-org/llama.cpp:full-rocm",
    "apple": "ghcr.io/ggml-org/llama.cpp:full",
    "cpu": "ghcr.io/ggml-org/llama.cpp:full",
}


def image_for_gpu(gpu: GPUInfo) -> str:
    """Return the appropriate Docker image for the detected GPU."""
    return _IMAGES.get(gpu.vendor, _IMAGES["cpu"])


def docker_flags_for_gpu(gpu: GPUInfo) -> list[str]:
    """Return Docker run flags for GPU passthrough."""
    if gpu.vendor == "nvidia":
        return ["--gpus", "all"]
    elif gpu.vendor == "amd":
        return ["--device", "/dev/kfd", "--device", "/dev/dri"]
    return []


def is_docker_available() -> tuple[bool, str]:
    """Check if Docker CLI is available and the daemon is running.

    Returns:
        Tuple of (available, version_or_error_message).
    """
    try:
        result = subprocess.run(
            ["docker", "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        if result.returncode != 0:
            return False, "Docker CLI found but returned an error."
        version = result.stdout.strip()
    except FileNotFoundError:
        return False, (
            "Docker not found. Install Docker Desktop:\n"
            "  https://docs.docker.com/desktop/"
        )
    except subprocess.TimeoutExpired:
        return False, "Docker command timed out."

    # Verify daemon is running
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        if result.returncode != 0:
            return False, f"Docker installed ({version}) but daemon is not running. Start Docker Desktop first."
    except subprocess.TimeoutExpired:
        return False, "Docker daemon check timed out. Is Docker Desktop running?"

    return True, version


def pull_image(image: str) -> bool:
    """Pull a Docker image with live progress output.

    Returns:
        True if pull succeeded, False otherwise.
    """
    console.print(f"[bold blue]Pulling image:[/] {image}")
    console.print("[dim]This may take several minutes on first run...[/dim]\n")

    try:
        process = subprocess.Popen(
            ["docker", "pull", image],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip()
            if line:
                console.print(f"  [dim]{line}[/dim]")
        process.wait()
        if process.returncode != 0:
            console.print(f"[bold red]Failed to pull image[/] (exit code {process.returncode})")
            return False
        console.print(f"\n[bold green]✓[/] Image pulled: {image}")
        return True
    except Exception as e:
        console.print(f"[bold red]Error pulling image:[/] {e}")
        return False


def verify_gpu_passthrough(gpu: GPUInfo) -> bool:
    """Verify that GPU passthrough works in Docker."""
    if not gpu.available or gpu.vendor == "apple":
        return True  # No GPU passthrough needed

    image = image_for_gpu(gpu)
    flags = docker_flags_for_gpu(gpu)

    try:
        cmd = ["docker", "run", "--rm", *flags, image, "echo", "gpu-ok"]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=30)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def run_container(
    image: str,
    cmd: list[str],
    volumes: dict[str, str],
    gpu_flags: list[str] | None = None,
    detach: bool = False,
    name: str | None = None,
    ports: dict[int, int] | None = None,
    stream_output: bool = True,
) -> subprocess.CompletedProcess | subprocess.Popen:
    """Run a Docker container with the specified configuration.

    Args:
        image: Docker image to use.
        cmd: Command and arguments to run inside the container.
        volumes: Host path → container path mapping.
        gpu_flags: GPU-specific Docker flags (e.g., ['--gpus', 'all']).
        detach: Run in detached mode.
        name: Container name.
        ports: Host port → container port mapping.
        stream_output: If True, stream output to console (only for non-detached).

    Returns:
        CompletedProcess for blocking runs, Popen for detached runs.
    """
    docker_args = ["docker", "run", "--rm"]

    if detach:
        docker_args.append("-d")

    if name:
        docker_args.extend(["--name", name])

    if gpu_flags:
        docker_args.extend(gpu_flags)

    if ports:
        for host_port, container_port in ports.items():
            docker_args.extend(["-p", f"{host_port}:{container_port}"])

    for host_path, container_path in volumes.items():
        docker_args.extend(["-v", f"{host_path}:{container_path}"])

    docker_args.append(image)
    docker_args.extend(cmd)

    if detach:
        result = subprocess.run(docker_args, capture_output=True, text=True, encoding="utf-8")
        return result

    if stream_output:
        process = subprocess.Popen(
            docker_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        return process

    return subprocess.run(docker_args, capture_output=True, text=True, encoding="utf-8")


def stream_process_output(process: subprocess.Popen, prefix: str = "") -> int:
    """Stream output from a Popen process to the console.

    Returns:
        Process exit code.
    """
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        if line:
            if prefix:
                console.print(f"  [dim]{prefix}[/dim] {line}")
            else:
                console.print(f"  [dim]{line}[/dim]")
    process.wait()
    return process.returncode
