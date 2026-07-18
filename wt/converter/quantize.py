"""GGUF quantization via Docker (llama-quantize)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rich.console import Console

from wt.analyzer.hardware import GPUInfo
from wt.converter.docker import (
    image_for_gpu,
    run_container,
    stream_process_output,
)

console = Console()


def run_quantize(
    input_path: Path,
    output_path: Path,
    quant_type: str,
    gpu: GPUInfo,
    image: str | None = None,
) -> Path:
    """Quantize an FP16 GGUF to the specified quantization type via Docker.

    Runs llama-quantize inside the llama.cpp Docker container.

    Args:
        input_path: Path to the FP16 GGUF file.
        output_path: Path for the quantized output GGUF.
        quant_type: Quantization type (e.g., Q4_K_M, Q8_0).
        gpu: Detected GPU info for image selection.
        image: Override Docker image (uses auto-detected if None).

    Returns:
        Path to the quantized GGUF file.

    Raises:
        RuntimeError: If quantization fails.
    """
    image = image or image_for_gpu(gpu)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Mount the workspace directory containing both input and output
    workspace = input_path.parent.resolve()
    workspace_str = str(workspace)

    input_name = input_path.name
    output_name = output_path.name

    volumes = {workspace_str: "/workspace"}

    cmd = [
        "--quantize",
        f"/workspace/{input_name}",
        f"/workspace/{output_name}",
        quant_type,
    ]

    console.print(f"[bold blue]Quantizing to {quant_type}...[/bold blue]")
    console.print(f"  Input:   {input_path}")
    console.print(f"  Output:  {output_path}")
    console.print(f"  Quant:   {quant_type}")
    console.print()

    process = run_container(
        image=image,
        cmd=cmd,
        volumes=volumes,
        gpu_flags=None,  # Quantization is CPU-bound
        detach=False,
        stream_output=True,
    )

    if isinstance(process, subprocess.Popen):
        exit_code = stream_process_output(process, prefix="quantize")
    else:
        exit_code = process.returncode
        if process.stdout:
            for line in process.stdout.splitlines():
                if line.strip():
                    console.print(f"  [dim]quantize[/dim] {line}")

    if exit_code != 0:
        raise RuntimeError(
            f"Quantization failed (exit code {exit_code}). "
            "Check the output above for details."
        )

    if not output_path.exists():
        raise RuntimeError(
            f"Quantization completed but output file not found: {output_path}"
        )

    size_gb = output_path.stat().st_size / (1024**3)
    console.print(f"\n[bold green]✓[/] Quantized GGUF created: {output_path} ({size_gb:.2f} GB)")
    return output_path
