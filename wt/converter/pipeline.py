"""Stateful build pipeline with resume support.

Manages the full conversion pipeline (extract → convert → quantize) with
persistent state that survives interruptions. Each source gets a unique
workspace under ~/.wt/work/<hash>/ with a .wt-state.json tracking progress.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from wt.analyzer.hardware import GPUInfo, detect_gpu, detect_hardware
from wt.analyzer.weights import Format, WeightInfo, analyze
from wt.converter.archive import extract as extract_archive, is_supported_archive
from wt.converter.convert import run_conversion
from wt.converter.docker import image_for_gpu
from wt.converter.quantize import run_quantize
from wt.planner.plan import Action, Plan
from wt.planner.rules import make_plan

console = Console()

STATE_DIR = Path.home() / ".wt"
WORK_DIR = STATE_DIR / "work"
STATE_FILENAME = ".wt-state.json"
MANIFEST_FILENAME = "manifest.json"


@dataclass
class StepState:
    """State of a single pipeline step."""

    done: bool = False
    path: str = ""
    output: str = ""
    size_bytes: int = 0


@dataclass
class BuildState:
    """Complete pipeline state for serialization/deserialization."""

    source_hash: str = ""
    source_path: str = ""
    plan: dict[str, Any] = field(default_factory=dict)
    steps: dict[str, dict[str, Any]] = field(default_factory=lambda: {
        "extracted": {"done": False},
        "converted": {"done": False},
        "quantized": {"done": False},
        "output": {"path": ""},
    })
    created_at: str = ""
    updated_at: str = ""

    def is_step_done(self, step: str) -> bool:
        return self.steps.get(step, {}).get("done", False)

    def mark_done(self, step: str, **kwargs: Any) -> None:
        if step not in self.steps:
            self.steps[step] = {}
        self.steps[step]["done"] = True
        self.steps[step].update(kwargs)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_hash": self.source_hash,
            "source_path": self.source_path,
            "plan": self.plan,
            "steps": self.steps,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildState:
        return cls(
            source_hash=data.get("source_hash", ""),
            source_path=data.get("source_path", ""),
            plan=data.get("plan", {}),
            steps=data.get("steps", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


class Pipeline:
    """Stateful build pipeline: extract → convert → quantize with resume.

    Usage:
        pipeline = Pipeline(source_path)
        output = pipeline.run(output_dir=Path("./output"))
    """

    def __init__(self, source: Path):
        self.source = source.resolve()
        self.source_hash = self._hash_source()
        self.workspace = WORK_DIR / self.source_hash[:16]
        self.state_file = self.workspace / STATE_FILENAME
        self.state = self._load_or_create_state()
        self._interrupted = False

    def run(self, output_dir: Path | None = None) -> Path:
        """Execute the full pipeline with resume support.

        Args:
            output_dir: Directory to copy the final GGUF to. If None, stays in workspace.

        Returns:
            Path to the final quantized GGUF file.
        """
        # Set up interrupt handler
        self._setup_signal_handler()

        try:
            return self._execute(output_dir)
        except KeyboardInterrupt:
            self._handle_interrupt()
            raise
        finally:
            self._restore_signal_handler()

    def _execute(self, output_dir: Path | None) -> Path:
        """Core pipeline execution."""
        console.print(Panel(
            f"[bold]Building:[/bold] {self.source}\n"
            f"[bold]Workspace:[/bold] {self.workspace}",
            title="wt build",
            style="blue",
        ))
        console.print()

        # Step 1: Analyze
        console.print("[bold]Step 1/4:[/bold] Analyzing weights...")
        model = analyze(self.source)
        console.print(f"  {model.summary()}")
        console.print()

        # Step 2: Plan
        console.print("[bold]Step 2/4:[/bold] Creating build plan...")
        hw = detect_hardware(self.workspace)
        plan = make_plan(model, hw)
        self.state.plan = {
            "quant_type": plan.quant_type,
            "n_gpu_layers": plan.n_gpu_layers,
            "ctx_size": plan.ctx_size,
        }
        self._save_state()
        console.print(f"  Quant: {plan.quant_type} | GPU layers: {plan.n_gpu_layers} | Ctx: {plan.ctx_size}")
        console.print()

        if plan.action == Action.SERVE:
            console.print("[bold green]✓[/] Input is already GGUF — no conversion needed.")
            console.print(f"  Serve with: [cyan]wt serve {self.source}[/cyan]")
            return self.source

        # Check disk space
        disk_free = detect_hardware(self.workspace).disk_free
        if plan.estimated_disk_needed > disk_free:
            console.print(
                f"[bold yellow]⚠ Warning:[/] Build needs ~{plan.disk_needed_gb:.1f} GB "
                f"but only {disk_free / (1024**3):.1f} GB free."
            )
            console.print("  [dim]Proceeding anyway — state will be saved if disk fills up.[/dim]")
            console.print()

        gpu = detect_gpu()
        image = image_for_gpu(gpu)

        # Step 3: Extract (if source is archive)
        source_dir = self._step_extract(model, plan)
        if self._interrupted:
            return Path()

        # Step 4: Convert (HF → FP16 GGUF)
        fp16_path = self._step_convert(source_dir, gpu, image)
        if self._interrupted:
            return Path()

        # Step 5: Quantize (FP16 → target quant)
        quant_filename = f"model-{plan.quant_type.lower()}.gguf"
        output_gguf = self._step_quantize(fp16_path, quant_filename, plan.quant_type, gpu, image)
        if self._interrupted:
            return Path()

        # Step 6: Copy to output directory
        final_path = self._step_output(output_gguf, output_dir, model, plan)

        # Write manifest
        self._write_manifest(final_path, model, plan)

        console.print()
        console.print(Panel(
            f"[bold green]Build complete![/bold green]\n\n"
            f"Output: [cyan]{final_path}[/cyan]\n"
            f"Size:   {final_path.stat().st_size / (1024**3):.2f} GB\n\n"
            f"Serve with: [cyan]wt serve {final_path}[/cyan]",
            style="green",
        ))

        return final_path

    def _step_extract(self, model: WeightInfo, plan: Plan) -> Path:
        """Extract archive if needed, or return source directory."""
        if model.format != Format.ARCHIVE:
            console.print("[bold]Step 3/4:[/bold] Extract: [dim]skipped (not an archive)[/dim]")
            console.print()
            return self.source

        extract_dir = self.workspace / "source"

        if self.state.is_step_done("extracted"):
            console.print("[bold]Step 3/4:[/bold] Extract: [dim]skipped (already done)[/dim]")
            extracted_path = extract_dir / self.state.steps["extracted"].get("path", "")
            if extracted_path.exists():
                console.print()
                return extracted_path
            # Path from state doesn't exist, re-extract
            console.print("  [yellow]Cached path missing, re-extracting...[/yellow]")

        console.print("[bold]Step 3/4:[/bold] Extracting archive...")
        result_dir = extract_archive(self.source, extract_dir)
        relative_path = result_dir.relative_to(extract_dir) if result_dir != extract_dir else Path(".")
        self.state.mark_done("extracted", path=str(relative_path))
        self._save_state()
        console.print()
        return result_dir

    def _step_convert(self, source_dir: Path, gpu: GPUInfo, image: str) -> Path:
        """Convert HuggingFace weights to FP16 GGUF."""
        fp16_path = self.workspace / "model-f16.gguf"

        if self.state.is_step_done("converted") and fp16_path.exists():
            size = fp16_path.stat().st_size
            console.print(
                f"[bold]Step 3/4:[/bold] Convert: [dim]skipped (already done, "
                f"{size / (1024**3):.2f} GB)[/dim]"
            )
            console.print()
            return fp16_path

        console.print("[bold]Step 3/4:[/bold] Converting to FP16 GGUF...")
        run_conversion(source_dir, fp16_path, gpu, image)
        self.state.mark_done(
            "converted",
            output="model-f16.gguf",
            size_bytes=fp16_path.stat().st_size,
        )
        self._save_state()
        console.print()
        return fp16_path

    def _step_quantize(
        self,
        fp16_path: Path,
        output_filename: str,
        quant_type: str,
        gpu: GPUInfo,
        image: str,
    ) -> Path:
        """Quantize FP16 GGUF to target quantization."""
        output_path = self.workspace / output_filename

        if self.state.is_step_done("quantized") and output_path.exists():
            size = output_path.stat().st_size
            console.print(
                f"[bold]Step 4/4:[/bold] Quantize: [dim]skipped (already done, "
                f"{size / (1024**3):.2f} GB)[/dim]"
            )
            console.print()
            return output_path

        console.print(f"[bold]Step 4/4:[/bold] Quantizing to {quant_type}...")
        run_quantize(fp16_path, output_path, quant_type, gpu, image)
        self.state.mark_done(
            "quantized",
            output=output_filename,
            size_bytes=output_path.stat().st_size,
        )
        self._save_state()
        console.print()
        return output_path

    def _step_output(
        self, quant_path: Path, output_dir: Path | None, model: WeightInfo, plan: Plan
    ) -> Path:
        """Copy final GGUF to output directory."""
        if output_dir is None:
            self.state.steps["output"]["path"] = str(quant_path)
            self._save_state()
            return quant_path

        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = output_dir / quant_path.name
        console.print(f"[bold]Copying output to:[/bold] {final_path}")
        shutil.copy2(quant_path, final_path)
        self.state.steps["output"]["path"] = str(final_path)
        self._save_state()
        return final_path

    def _write_manifest(self, output_path: Path, model: WeightInfo, plan: Plan) -> None:
        """Write a manifest.json alongside the output GGUF."""
        manifest = {
            "source": str(self.source),
            "source_hash": self.source_hash,
            "model_type": model.arch,
            "num_params": model.num_params,
            "num_layers": model.num_layers,
            "quant_type": plan.quant_type,
            "n_gpu_layers": plan.n_gpu_layers,
            "ctx_size": plan.ctx_size,
            "output_file": output_path.name,
            "output_size_bytes": output_path.stat().st_size,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = output_path.parent / MANIFEST_FILENAME
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        console.print(f"  Manifest: {manifest_path}")

    def _hash_source(self) -> str:
        """Compute a SHA-256 hash for workspace deduplication.

        For directories, hashes file names and sizes (fast).
        For files, hashes the first 64KB + file size (fast, unique enough).
        """
        h = hashlib.sha256()
        h.update(str(self.source).encode())

        if self.source.is_dir():
            for f in sorted(self.source.rglob("*")):
                if f.is_file():
                    h.update(f.name.encode())
                    h.update(str(f.stat().st_size).encode())
        elif self.source.is_file():
            h.update(str(self.source.stat().st_size).encode())
            with open(self.source, "rb") as f:
                h.update(f.read(65536))

        return h.hexdigest()

    def _load_or_create_state(self) -> BuildState:
        """Load existing state or create a new one."""
        self.workspace.mkdir(parents=True, exist_ok=True)

        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    data = json.load(f)
                state = BuildState.from_dict(data)
                # Verify source hasn't changed
                if state.source_hash == self.source_hash:
                    console.print(f"[dim]Resuming from saved state: {self.state_file}[/dim]")
                    return state
                else:
                    console.print("[yellow]Source changed — starting fresh build[/yellow]")
            except (json.JSONDecodeError, KeyError):
                console.print("[yellow]Corrupted state file — starting fresh build[/yellow]")

        return BuildState(
            source_hash=self.source_hash,
            source_path=str(self.source),
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def _save_state(self) -> None:
        """Persist current state to disk."""
        self.state.updated_at = datetime.now(timezone.utc).isoformat()
        with open(self.state_file, "w") as f:
            json.dump(self.state.to_dict(), f, indent=2)

    def _setup_signal_handler(self) -> None:
        """Install signal handler for graceful interrupt."""
        self._original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._sigint_handler)

    def _restore_signal_handler(self) -> None:
        """Restore original signal handler."""
        if hasattr(self, "_original_sigint"):
            signal.signal(signal.SIGINT, self._original_sigint)

    def _sigint_handler(self, signum: int, frame: Any) -> None:
        """Handle Ctrl+C gracefully."""
        self._interrupted = True
        self._handle_interrupt()
        raise KeyboardInterrupt

    def _handle_interrupt(self) -> None:
        """Save state and print resume instructions on interrupt."""
        self._save_state()
        console.print()
        console.print(Panel(
            "[bold yellow]Warning: Interrupted. Progress saved.[/bold yellow]\n\n"
            f"Resume with: [cyan]wt build {self.source}[/cyan]\n"
            f"Or clean with: [cyan]wt clean {self.source}[/cyan]",
            style="yellow",
        ))


def list_builds() -> list[dict[str, Any]]:
    """List all cached builds in the work directory.

    Returns:
        List of build state dictionaries.
    """
    builds = []
    if not WORK_DIR.exists():
        return builds

    for workspace in sorted(WORK_DIR.iterdir()):
        if not workspace.is_dir():
            continue
        state_file = workspace / STATE_FILENAME
        if state_file.exists():
            try:
                with open(state_file) as f:
                    data = json.load(f)
                data["workspace"] = str(workspace)
                builds.append(data)
            except (json.JSONDecodeError, KeyError):
                continue
    return builds


def clean_build(source: Path) -> bool:
    """Remove build artifacts for a specific source.

    Args:
        source: The original source path used in the build.

    Returns:
        True if artifacts were removed.
    """
    source = source.resolve()

    # Find workspace by trying to match source path
    if not WORK_DIR.exists():
        return False

    for workspace in WORK_DIR.iterdir():
        if not workspace.is_dir():
            continue
        state_file = workspace / STATE_FILENAME
        if state_file.exists():
            try:
                with open(state_file) as f:
                    data = json.load(f)
                if data.get("source_path") == str(source):
                    shutil.rmtree(workspace)
                    console.print(f"[bold green]✓[/] Removed: {workspace}")
                    return True
            except (json.JSONDecodeError, KeyError):
                continue

    # Try matching by hash
    h = hashlib.sha256()
    h.update(str(source).encode())
    if source.is_file():
        h.update(str(source.stat().st_size).encode())
        with open(source, "rb") as f:
            h.update(f.read(65536))
    workspace = WORK_DIR / h.hexdigest()[:16]
    if workspace.exists():
        shutil.rmtree(workspace)
        console.print(f"[bold green]✓[/] Removed: {workspace}")
        return True

    return False
