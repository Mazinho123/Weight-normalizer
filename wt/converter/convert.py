"""HuggingFace → GGUF conversion via Docker (convert_hf_to_gguf.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rich.console import Console

from wt.analyzer.hardware import GPUInfo
from wt.converter.docker import (
    docker_flags_for_gpu,
    image_for_gpu,
    run_container,
    stream_process_output,
)

console = Console()


def run_conversion(
    source_dir: Path,
    output_path: Path,
    gpu: GPUInfo,
    image: str | None = None,
) -> Path:
    """Convert HuggingFace weights to FP16 GGUF via Docker.

    Runs convert_hf_to_gguf.py inside the llama.cpp Docker container.

    Args:
        source_dir: Directory containing the HuggingFace model files.
        output_path: Path for the output FP16 GGUF file.
        gpu: Detected GPU info for image selection.
        image: Override Docker image (uses auto-detected if None).

    Returns:
        Path to the generated FP16 GGUF file.

    Raises:
        RuntimeError: If conversion fails.
    """
    image = image or image_for_gpu(gpu)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source_resolved = str(source_dir.resolve())
    output_dir_resolved = str(output_path.parent.resolve())
    output_filename = output_path.name

    volumes = {
        source_resolved: "/input:ro",
        output_dir_resolved: "/output",
    }

    cmd = [
        "--convert",
        "/input",
        "--outfile", f"/output/{output_filename}",
    ]

    console.print("[bold blue]Converting to FP16 GGUF...[/bold blue]")
    console.print(f"  Source:  {source_dir}")
    console.print(f"  Output:  {output_path}")
    console.print(f"  Image:   {image}")
    console.print()

    process = run_container(
        image=image,
        cmd=cmd,
        volumes=volumes,
        gpu_flags=None,  # Conversion is CPU-bound
        detach=False,
        stream_output=True,
    )

    if isinstance(process, subprocess.Popen):
        exit_code = stream_process_output(process, prefix="convert")
    else:
        exit_code = process.returncode
        if process.stdout:
            for line in process.stdout.splitlines():
                if line.strip():
                    console.print(f"  [dim]convert[/dim] {line}")

    if exit_code != 0:
        raise RuntimeError(
            f"Conversion failed (exit code {exit_code}). "
            "Check the output above for details."
        )

    if not output_path.exists():
        raise RuntimeError(
            f"Conversion completed but output file not found: {output_path}"
        )

    size_gb = output_path.stat().st_size / (1024**3)
    console.print(f"\n[bold green]✓[/] FP16 GGUF created: {output_path} ({size_gb:.2f} GB)")
    return output_path
