"""llama-server Docker container lifecycle management."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from wt.analyzer.hardware import detect_gpu, GPUInfo
from wt.converter.docker import docker_flags_for_gpu, image_for_gpu, run_container
from wt.planner.plan import Plan
from wt.server.health import check_health, wait_for_health

console = Console()

CONTAINER_NAME = "wt-llama-server"


def start(
    model_path: Path,
    plan: Plan | None = None,
    port: int = 8080,
    gpu: GPUInfo | None = None,
    ctx_size: int = 8192,
    n_gpu_layers: int | None = None,
) -> None:
    """Start a llama-server Docker container serving the given GGUF model.

    Args:
        model_path: Path to the GGUF model file.
        plan: Build plan (used for gpu_layers and ctx_size if provided).
        port: Host port for the server (default: 8080).
        gpu: GPU info (auto-detected if None).
        ctx_size: Context size (overridden by plan if provided).
        n_gpu_layers: GPU layers (overridden by plan if provided).
    """
    model_path = model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not model_path.suffix == ".gguf":
        raise ValueError(f"Expected a .gguf file, got: {model_path.suffix}")

    # Stop any existing server
    if is_running():
        console.print("[yellow]Stopping existing server...[/yellow]")
        stop()

    gpu = gpu or detect_gpu()
    image = image_for_gpu(gpu)
    gpu_flags = docker_flags_for_gpu(gpu) if gpu.available else []

    # Use plan values if provided
    effective_ctx = plan.ctx_size if plan else ctx_size
    effective_layers = plan.n_gpu_layers if plan else (n_gpu_layers or 0)

    # Build server command
    cmd = [
        "--server",
        "--model", "/model.gguf",
        "--port", "8080",
        "--host", "0.0.0.0",
        "--ctx-size", str(effective_ctx),
    ]
    if effective_layers > 0 and gpu.available:
        cmd.extend(["--n-gpu-layers", str(effective_layers)])

    # Volume mount: model file as read-only
    volumes = {str(model_path): "/model.gguf:ro"}

    console.print(Panel(
        f"[bold]Model:[/bold]      {model_path.name}\n"
        f"[bold]Image:[/bold]      {image}\n"
        f"[bold]Port:[/bold]       {port}\n"
        f"[bold]GPU layers:[/bold] {effective_layers}\n"
        f"[bold]Context:[/bold]    {effective_ctx}",
        title="wt serve",
        style="blue",
    ))
    console.print()

    # Launch container
    console.print("[bold]Starting llama-server container...[/bold]")
    result = run_container(
        image=image,
        cmd=cmd,
        volumes=volumes,
        gpu_flags=gpu_flags,
        detach=True,
        name=CONTAINER_NAME,
        ports={port: 8080},
    )

    if hasattr(result, "returncode") and result.returncode != 0:
        stderr = result.stderr if hasattr(result, "stderr") else ""
        raise RuntimeError(f"Failed to start server container:\n{stderr}")

    # Wait for health
    console.print()
    try:
        wait_for_health(port=port)
    except TimeoutError as e:
        console.print(f"[bold red]✗[/] {e}")
        console.print("[dim]Container logs:[/dim]")
        get_logs(tail=20)
        stop()
        raise

    console.print()
    console.print(Panel(
        f"[bold green]Server is ready![/bold green]\n\n"
        f"API endpoint:       [cyan]http://localhost:{port}[/cyan]\n"
        f"Chat completions:   [cyan]POST http://localhost:{port}/v1/chat/completions[/cyan]\n"
        f"Text completions:   [cyan]POST http://localhost:{port}/v1/completions[/cyan]\n"
        f"Embeddings:         [cyan]POST http://localhost:{port}/v1/embeddings[/cyan]\n"
        f"Models:             [cyan]GET  http://localhost:{port}/v1/models[/cyan]\n"
        f"Health:             [cyan]GET  http://localhost:{port}/health[/cyan]\n\n"
        f"Stop with:          [cyan]wt stop[/cyan]",
        style="green",
    ))


def stop() -> None:
    """Stop the running llama-server container."""
    result = subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode == 0:
        console.print(f"[bold green]✓[/] Server stopped ({CONTAINER_NAME})")
    else:
        console.print(f"[dim]No running server found ({CONTAINER_NAME})[/dim]")


def is_running() -> bool:
    """Check if the server container is currently running."""
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", CONTAINER_NAME],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def get_logs(tail: int = 50) -> None:
    """Print recent container logs."""
    result = subprocess.run(
        ["docker", "logs", "--tail", str(tail), CONTAINER_NAME],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode == 0:
        output = result.stdout or result.stderr
        for line in output.splitlines():
            console.print(f"  [dim]{line}[/dim]")
    else:
        console.print(f"  [dim]No logs available for {CONTAINER_NAME}[/dim]")
