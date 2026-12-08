"""wt CLI — Local Weight Tool: all commands wired to the pipeline.

Commands:
    install  - Check Docker, pull the right llama.cpp Docker image for your GPU
    doctor   - Full system diagnostics (Docker, GPU, RAM, disk)
    info     - Quick peek at weights + hardware summary
    plan     - Detailed step-by-step build plan with time/disk estimates
    build    - Full pipeline: extract -> analyze -> plan -> convert -> quantize -> output
    serve    - Serve a GGUF via Docker, OpenAI-compatible API on :8080
    stop     - Stop the running llama-server container
    list     - Show previously built models in cache
    clean    - Remove build artifacts
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from wt import __version__
from wt.remote import client as remote

app = typer.Typer(
    name="wt",
    help="Local Weight Tool: auto-convert model weights to optimized GGUF and serve.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()
app.add_typer(remote.workspace_app, name="workspace")
app.command("status")(remote.status)
app.command("fetch")(remote.fetch)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"wt version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(  # noqa: UP007
        None,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """wt — Local Weight Tool."""


# ─────────────────────────────────────────────────────────────────────────────
# wt install
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def install() -> None:
    """Check Docker, pull the right llama.cpp Docker image for your GPU."""
    from wt.installer.install import run_install

    success = run_install()
    raise typer.Exit(code=0 if success else 1)


# ─────────────────────────────────────────────────────────────────────────────
# wt doctor
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def doctor() -> None:
    """Full system diagnostics (Docker, GPU, RAM, disk)."""
    from wt.installer.install import run_doctor

    success = run_doctor()
    raise typer.Exit(code=0 if success else 1)


# ─────────────────────────────────────────────────────────────────────────────
# wt info <path>
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def info(
    path: Path = typer.Argument(..., help="Path to model weights (directory, archive, or .gguf)."),
) -> None:
    """Quick peek at weights + hardware summary.

    Extracts only config.json from archives for fast preview.
    """
    from wt.analyzer.hardware import detect_hardware
    from wt.analyzer.weights import analyze
    from wt.models.arch_map import get_gguf_arch, is_supported_arch

    try:
        model = analyze(path)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e

    hw = detect_hardware(path if path.is_dir() else path.parent)

    # Model info panel
    model_table = Table(show_header=False, box=None, padding=(0, 2))
    model_table.add_column(style="bold")
    model_table.add_column()
    model_table.add_row("Format", model.format.value)
    model_table.add_row("Architecture", model.arch)
    if model.num_params > 0:
        model_table.add_row("Parameters", f"~{model.params_b:.1f}B")
    if model.num_layers > 0:
        model_table.add_row("Layers", str(model.num_layers))
    if model.hidden_size > 0:
        model_table.add_row("Hidden size", str(model.hidden_size))
    model_table.add_row("Size", f"{model.size_gb:.2f} GB")
    if model.arch != "unknown":
        gguf_arch = get_gguf_arch(model.arch)
        if gguf_arch:
            model_table.add_row("GGUF arch", gguf_arch)
        model_table.add_row("Supported", "[green]Yes[/green]" if is_supported_arch(model.arch) else "[red]No[/red]")

    console.print(Panel(model_table, title="[bold]Model[/bold]", style="cyan"))
    console.print()

    # Hardware panel
    hw_table = Table(show_header=False, box=None, padding=(0, 2))
    hw_table.add_column(style="bold")
    hw_table.add_column()
    hw_table.add_row("GPU", hw.gpu.summary())
    hw_table.add_row("RAM", f"{hw.ram_gb:.1f} GB")
    hw_table.add_row("Disk free", f"{hw.disk_free_gb:.1f} GB")
    hw_table.add_row("OS", f"{hw.os_name} ({hw.arch})")

    console.print(Panel(hw_table, title="[bold]Hardware[/bold]", style="cyan"))


# ─────────────────────────────────────────────────────────────────────────────
# wt plan <path>
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def plan(
    path: Path = typer.Argument(..., help="Path to model weights (directory, archive, or .gguf)."),
) -> None:
    """Detailed step-by-step build plan with time/disk estimates."""
    from wt.analyzer.hardware import detect_hardware
    from wt.analyzer.weights import Format, analyze
    from wt.planner.rules import make_plan

    try:
        model = analyze(path)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e

    hw = detect_hardware(path if path.is_dir() else path.parent)
    build_plan = make_plan(model, hw)

    # Plan summary
    plan_table = Table(show_header=False, box=None, padding=(0, 2))
    plan_table.add_column(style="bold")
    plan_table.add_column()
    plan_table.add_row("Action", build_plan.action.value)
    plan_table.add_row("Quantization", build_plan.quant_type)
    plan_table.add_row("GPU layers", str(build_plan.n_gpu_layers))
    plan_table.add_row("Context size", str(build_plan.ctx_size))

    console.print(Panel(plan_table, title="[bold]Build Plan[/bold]", style="blue"))
    console.print()

    # Estimates
    est_table = Table(show_header=False, box=None, padding=(0, 2))
    est_table.add_column(style="bold")
    est_table.add_column()
    est_table.add_row("Output size", f"~{build_plan.final_size_gb:.2f} GB")
    est_table.add_row("Disk needed", f"~{build_plan.disk_needed_gb:.2f} GB (including intermediates)")
    if build_plan.estimated_time_hours >= 1.0:
        est_table.add_row("Est. time", f"~{build_plan.estimated_time_hours:.1f} hours")
    else:
        est_table.add_row("Est. time", f"~{build_plan.estimated_time_hours * 60:.0f} minutes")
    est_table.add_row("Disk free", f"{hw.disk_free_gb:.1f} GB")

    if build_plan.estimated_disk_needed > hw.disk_free:
        est_table.add_row("", "[bold yellow]⚠ May not have enough disk space[/bold yellow]")

    console.print(Panel(est_table, title="[bold]Estimates[/bold]", style="blue"))
    console.print()

    # Steps
    if model.format != Format.GGUF:
        console.print("[bold]Pipeline Steps:[/bold]")
        steps = []
        if model.format == Format.ARCHIVE:
            steps.append("1. Extract archive")
            steps.append(f"2. Convert to FP16 GGUF (convert_hf_to_gguf.py)")
            steps.append(f"3. Quantize to {build_plan.quant_type} (llama-quantize)")
            steps.append("4. Copy output + generate manifest")
        else:
            steps.append(f"1. Convert to FP16 GGUF (convert_hf_to_gguf.py)")
            steps.append(f"2. Quantize to {build_plan.quant_type} (llama-quantize)")
            steps.append("3. Copy output + generate manifest")

        for step in steps:
            console.print(f"  {step}")
        console.print()

    # Rationale
    if build_plan.rationale:
        console.print("[bold]Rationale:[/bold]")
        for r in build_plan.rationale:
            console.print(f"  • {r}")
        console.print()

    console.print(f"[dim]Run: wt build {path} [-o <output_dir>][/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# wt build <path>
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def build(
    path: str = typer.Argument(..., help="Local model path or hf://OWNER/MODEL for a remote build."),
    output: Optional[Path] = typer.Option(  # noqa: UP007
        None,
        "-o",
        "--output",
        help="Output directory for the quantized GGUF. Defaults to workspace.",
    ),
    workspace: Optional[str] = typer.Option(None, help="Remote workspace ID."),
    quant: Optional[str] = typer.Option(None, help="Remote quantization, e.g. Q4_K_M."),
    revision: Optional[str] = typer.Option(None, help="Remote Hub commit, tag or branch."),
    estimate_only: bool = typer.Option(False, "--estimate-only", help="Preview remote build resource estimates."),
) -> None:
    """Full pipeline: extract -> analyze -> plan -> convert -> quantize -> output.

    Supports resume: if interrupted, run the same command to continue.
    """
    if workspace:
        if output:
            raise typer.BadParameter("Use wt fetch to choose a local destination for a remote build.")
        remote.remote_build(path, workspace, quant, revision or "main", estimate_only)
        return
    if path.startswith("hf://") or quant or revision or estimate_only:
        raise typer.BadParameter("Remote builds require --workspace.")

    from wt.converter.pipeline import Pipeline

    try:
        pipeline = Pipeline(Path(path))
        result = pipeline.run(output_dir=output)
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e
    except KeyboardInterrupt:
        raise typer.Exit(code=130)
    except RuntimeError as e:
        console.print(f"\n[bold red]Build failed:[/] {e}")
        raise typer.Exit(code=1) from e


# ─────────────────────────────────────────────────────────────────────────────
# wt serve <path.gguf>
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def serve(
    path: Path = typer.Argument(..., help="Path to a .gguf model file."),
    port: int = typer.Option(8080, "-p", "--port", help="Host port for the server."),
    gpu_layers: Optional[int] = typer.Option(  # noqa: UP007
        None, "--gpu-layers", "-gl", help="Number of layers to offload to GPU."
    ),
    ctx_size: int = typer.Option(8192, "--ctx-size", "-c", help="Context size."),
) -> None:
    """Serve a GGUF via Docker, OpenAI-compatible API on :8080."""
    from wt.server.runner import start

    try:
        start(
            model_path=path,
            port=port,
            ctx_size=ctx_size,
            n_gpu_layers=gpu_layers,
        )
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e
    except ValueError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e
    except RuntimeError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e
    except TimeoutError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1) from e


# ─────────────────────────────────────────────────────────────────────────────
# wt stop
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def stop() -> None:
    """Stop the running llama-server container."""
    from wt.server.runner import stop as server_stop

    server_stop()


# ─────────────────────────────────────────────────────────────────────────────
# wt list
# ─────────────────────────────────────────────────────────────────────────────


@app.command(name="list")
def list_builds_cmd() -> None:
    """Show previously built models in cache."""
    from wt.converter.pipeline import list_builds

    builds = list_builds()

    if not builds:
        console.print("[dim]No cached builds found.[/dim]")
        console.print("[dim]Run: wt build <path> to create one.[/dim]")
        return

    table = Table(title="Cached Builds", show_lines=True)
    table.add_column("Source", style="cyan", max_width=50)
    table.add_column("Quant", style="green")
    table.add_column("Steps", style="yellow")
    table.add_column("Updated", style="dim")
    table.add_column("Workspace", style="dim", max_width=30)

    for b in builds:
        source = b.get("source_path", "unknown")
        plan_info = b.get("plan", {})
        quant = plan_info.get("quant_type", "—")
        steps = b.get("steps", {})

        # Count completed steps
        done_count = sum(1 for s in steps.values() if isinstance(s, dict) and s.get("done"))
        total_steps = sum(1 for s in steps.values() if isinstance(s, dict) and "done" in s)
        step_str = f"{done_count}/{total_steps}"

        updated = b.get("updated_at", "—")
        if "T" in updated:
            updated = updated.split("T")[0]

        workspace = b.get("workspace", "—")

        table.add_row(source, quant, step_str, updated, workspace)

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# wt clean <path>
# ─────────────────────────────────────────────────────────────────────────────


@app.command()
def clean(
    path: Path = typer.Argument(..., help="Path to the original source used in the build."),
) -> None:
    """Remove build artifacts for a specific source."""
    from wt.converter.pipeline import clean_build

    if not path.exists():
        console.print(f"[bold yellow]Warning:[/] Source path does not exist: {path}")
        console.print("[dim]Attempting to clean by path match...[/dim]")

    removed = clean_build(path)
    if not removed:
        console.print("[dim]No matching build found to clean.[/dim]")
        console.print("[dim]Run: wt list to see cached builds.[/dim]")
