"""Installer: Docker verification, image pulling, GPU passthrough check, state directory setup."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from wt.analyzer.hardware import detect_gpu, detect_hardware, GPUInfo
from wt.converter.docker import (
    image_for_gpu,
    is_docker_available,
    pull_image,
    verify_gpu_passthrough,
)

console = Console()

# Default state directory
STATE_DIR = Path.home() / ".wt"
WORK_DIR = STATE_DIR / "work"


def run_install() -> bool:
    """Full installation flow: check Docker → detect GPU → pull image → verify → create state dir.

    Returns:
        True if installation completed successfully.
    """
    console.print(Panel("[bold]wt install[/bold] — Setting up your environment", style="blue"))
    console.print()

    # Step 1: Check Docker
    console.print("[bold]1.[/bold] Checking Docker...")
    docker_ok, docker_msg = is_docker_available()
    if not docker_ok:
        console.print(f"  [bold red]✗[/] {docker_msg}")
        console.print("  [dim]Install Docker and try again: wt install[/dim]")
        return False
    console.print(f"  [bold green]✓[/] {docker_msg}")
    console.print()

    # Step 2: Detect GPU
    console.print("[bold]2.[/bold] Detecting GPU...")
    gpu = detect_gpu()
    console.print(f"  [bold green]✓[/] {gpu.summary()}")
    console.print()

    # Step 3: Pull Docker image
    image = image_for_gpu(gpu)
    console.print(f"[bold]3.[/bold] Pulling llama.cpp image for your hardware...")
    console.print(f"  Image: [cyan]{image}[/cyan]")
    if not pull_image(image):
        console.print("  [bold red]✗[/] Image pull failed. Check your network connection.")
        return False
    console.print()

    # Step 4: Verify GPU passthrough
    if gpu.available and gpu.vendor != "apple":
        console.print("[bold]4.[/bold] Verifying GPU passthrough in Docker...")
        if verify_gpu_passthrough(gpu):
            console.print("  [bold green]✓[/] GPU accessible inside Docker container")
        else:
            console.print("  [bold yellow]⚠[/] GPU passthrough test failed.")
            _print_gpu_troubleshooting(gpu)
            console.print("  [dim]Continuing with CPU-only mode...[/dim]")
    else:
        console.print("[bold]4.[/bold] GPU passthrough: [dim]skipped (not applicable)[/dim]")
    console.print()

    # Step 5: Create state directory
    console.print("[bold]5.[/bold] Creating state directory...")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    console.print(f"  [bold green]✓[/] {STATE_DIR}")
    console.print()

    console.print(Panel("[bold green]Installation complete![/bold green]\n"
                        "Run [cyan]wt doctor[/cyan] to verify your setup.",
                        style="green"))
    return True


def run_doctor() -> bool:
    """Full system diagnostics: Docker, GPU, RAM, disk.

    Returns:
        True if all checks pass.
    """
    console.print(Panel("[bold]wt doctor[/bold] — System Diagnostics", style="blue"))
    console.print()
    all_ok = True

    # Docker
    console.print("[bold]Docker[/bold]")
    docker_ok, docker_msg = is_docker_available()
    if docker_ok:
        console.print(f"  [bold green]✓[/] {docker_msg}")
    else:
        console.print(f"  [bold red]✗[/] {docker_msg}")
        all_ok = False
    console.print()

    # Hardware
    hw = detect_hardware()

    console.print("[bold]GPU[/bold]")
    console.print(f"  {hw.gpu.summary()}")
    if hw.gpu.available:
        image = image_for_gpu(hw.gpu)
        console.print(f"  Docker image: [cyan]{image}[/cyan]")
    console.print()

    console.print("[bold]System[/bold]")
    console.print(f"  OS:        {hw.os_name} ({hw.arch})")
    console.print(f"  RAM:       {hw.ram_gb:.1f} GB")
    console.print(f"  Disk free: {hw.disk_free_gb:.1f} GB")
    console.print()

    # State directory
    console.print("[bold]State Directory[/bold]")
    if STATE_DIR.exists():
        console.print(f"  [bold green]✓[/] {STATE_DIR}")
        work_count = sum(1 for _ in WORK_DIR.iterdir()) if WORK_DIR.exists() else 0
        console.print(f"  Cached builds: {work_count}")
    else:
        console.print(f"  [bold yellow]⚠[/] Not found. Run [cyan]wt install[/cyan] first.")
        all_ok = False
    console.print()

    # GPU passthrough test (only if Docker is available and GPU exists)
    if docker_ok and hw.gpu.available and hw.gpu.vendor not in ("apple", "cpu"):
        console.print("[bold]GPU Passthrough[/bold]")
        if verify_gpu_passthrough(hw.gpu):
            console.print("  [bold green]✓[/] GPU accessible inside Docker")
        else:
            console.print("  [bold red]✗[/] GPU not accessible inside Docker")
            _print_gpu_troubleshooting(hw.gpu)
            all_ok = False
        console.print()

    # Summary
    if all_ok:
        console.print(Panel("[bold green]All checks passed![/bold green]", style="green"))
    else:
        console.print(Panel("[bold yellow]Some checks failed.[/bold yellow] See above for details.", style="yellow"))

    return all_ok


def _print_gpu_troubleshooting(gpu: GPUInfo) -> None:
    """Print GPU-specific troubleshooting guidance."""
    if gpu.vendor == "nvidia":
        console.print("  [dim]Install nvidia-container-toolkit:[/dim]")
        console.print("  [dim]  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/[/dim]")
        console.print("  [dim]Then restart Docker and run: wt install[/dim]")
    elif gpu.vendor == "amd":
        console.print("  [dim]Ensure ROCm Docker support is installed:[/dim]")
        console.print("  [dim]  https://rocm.docs.amd.com/projects/install-on-linux/[/dim]")
