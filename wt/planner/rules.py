"""Quantization decision logic: quant type, GPU layers, context size, estimates."""

from __future__ import annotations

import math

from wt.analyzer.hardware import HardwareInfo
from wt.analyzer.weights import Format, WeightInfo
from wt.planner.plan import Action, Plan

# Size ratio relative to FP16 for each quantization type
QUANT_RATIOS: dict[str, float] = {
    "Q8_0": 0.50,
    "Q6_K": 0.38,
    "Q5_K_M": 0.31,
    "Q4_K_M": 0.25,
    "Q3_K_M": 0.19,
    "Q2_K": 0.13,
}

# Estimated time per GB of source weights for each quant type (in hours)
TIME_PER_GB: dict[str, float] = {
    "Q8_0": 0.02,
    "Q6_K": 0.03,
    "Q5_K_M": 0.03,
    "Q4_K_M": 0.04,
    "Q3_K_M": 0.05,
    "Q2_K": 0.06,
}

# Reserve 2 GB of VRAM for buffers and overhead
_VRAM_RESERVE = 2 * (1024**3)


def make_plan(model: WeightInfo, hw: HardwareInfo) -> Plan:
    """Generate an optimized build plan based on model characteristics and hardware.

    Decision tree:
    1. If already GGUF → serve directly
    2. Otherwise select quantization level based on model-size-to-VRAM ratio
    3. Calculate GPU layers based on available VRAM
    """
    rationale: list[str] = []

    # GGUF files can be served directly
    if model.format == Format.GGUF:
        rationale.append("Input is already GGUF — no conversion needed")
        return Plan(
            action=Action.SERVE,
            quant_type="none",
            n_gpu_layers=_compute_gpu_layers_gguf(model, hw, rationale),
            ctx_size=8192,
            estimated_final_size=model.total_bytes,
            estimated_disk_needed=0,
            estimated_time_hours=0,
            rationale=rationale,
        )

    model_bytes = model.total_bytes
    vram = hw.gpu.vram if hw.gpu.available else 0
    usable_vram = max(0, vram - _VRAM_RESERVE) if vram > 0 else 0

    # Ratio of model size to available VRAM determines quantization level
    ratio = model_bytes / usable_vram if usable_vram > 0 else float("inf")

    rationale.append(f"Model size: {model.size_gb:.2f} GB")
    if vram > 0:
        rationale.append(f"GPU VRAM: {hw.gpu.vram_gb:.1f} GB (usable: {usable_vram / (1024**3):.1f} GB)")
        rationale.append(f"Model/VRAM ratio: {ratio:.2f}")
    else:
        rationale.append("No GPU available — CPU-only mode")

    # Select quantization type
    quant, quant_rationale = _select_quant(ratio)
    rationale.append(quant_rationale)

    # Calculate GPU layers
    num_layers = model.num_layers or 32  # Default assumption
    n_gpu_layers = _compute_gpu_layers(
        model_bytes=model_bytes,
        quant_ratio=QUANT_RATIOS[quant],
        num_layers=num_layers,
        usable_vram=usable_vram,
        rationale=rationale,
    )

    # Estimate sizes and time
    estimated_final = model_bytes * QUANT_RATIOS[quant]
    # Disk needed: source + FP16 intermediate + quantized output
    estimated_disk = model_bytes + model_bytes + estimated_final
    estimated_time = (model_bytes / 1e9) * TIME_PER_GB.get(quant, 0.04)

    rationale.append(f"Estimated output: {estimated_final / (1024**3):.2f} GB")
    rationale.append(f"Temporary disk needed: {estimated_disk / (1024**3):.2f} GB")

    return Plan(
        action=Action.CONVERT_AND_QUANTIZE,
        quant_type=quant,
        n_gpu_layers=n_gpu_layers,
        ctx_size=8192,
        estimated_final_size=estimated_final,
        estimated_disk_needed=estimated_disk,
        estimated_time_hours=estimated_time,
        rationale=rationale,
    )


def _select_quant(ratio: float) -> tuple[str, str]:
    """Select quantization type based on model-to-VRAM ratio.

    Returns:
        Tuple of (quant_type, rationale_string).
    """
    if ratio <= 1.0:
        return "Q8_0", "Model fits in VRAM -> using Q8_0 for best quality"
    elif ratio <= 2.0:
        return "Q4_K_M", "Model ~2x VRAM -> using Q4_K_M for good quality/size balance"
    elif ratio <= 3.0:
        return "Q3_K_M", "Model ~3x VRAM -> using Q3_K_M for decent quality"
    elif ratio <= 5.0:
        return "Q2_K", "Model ~5x VRAM -> using Q2_K (aggressive quantization)"
    else:
        return "Q2_K", "Model much larger than VRAM -> using Q2_K with partial GPU offload"


def _compute_gpu_layers(
    model_bytes: int,
    quant_ratio: float,
    num_layers: int,
    usable_vram: int,
    rationale: list[str],
) -> int:
    """Calculate how many layers to offload to GPU."""
    if usable_vram <= 0:
        rationale.append("No GPU — all layers on CPU")
        return 0

    quantized_size = model_bytes * quant_ratio
    layer_size = (quantized_size / num_layers) * 1.1  # 10% overhead

    gpu_layers = int(usable_vram / layer_size)
    gpu_layers = max(1, min(gpu_layers, num_layers))

    if gpu_layers >= num_layers:
        rationale.append(f"All {num_layers} layers fit on GPU")
    else:
        rationale.append(f"Offloading {gpu_layers}/{num_layers} layers to GPU (partial offload)")

    return gpu_layers


def _compute_gpu_layers_gguf(
    model: WeightInfo,
    hw: HardwareInfo,
    rationale: list[str],
) -> int:
    """Calculate GPU layers for an existing GGUF file."""
    if not hw.gpu.available:
        rationale.append("No GPU — serving on CPU")
        return 0

    usable_vram = max(0, hw.gpu.vram - _VRAM_RESERVE)
    num_layers = model.num_layers or 32

    if model.total_bytes <= usable_vram:
        rationale.append(f"GGUF fits in VRAM — offloading all {num_layers} layers")
        return num_layers

    layer_size = (model.total_bytes / num_layers) * 1.1
    gpu_layers = int(usable_vram / layer_size)
    gpu_layers = max(1, min(gpu_layers, num_layers))
    rationale.append(f"Partial GGUF offload: {gpu_layers}/{num_layers} layers to GPU")
    return gpu_layers
