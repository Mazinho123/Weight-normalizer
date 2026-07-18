"""Tests for the planner module: quant selection and GPU layer calculation."""

from __future__ import annotations

import pytest

from wt.analyzer.hardware import GPUInfo, HardwareInfo
from wt.analyzer.weights import Format, WeightInfo
from wt.planner.plan import Action, Plan
from wt.planner.rules import QUANT_RATIOS, make_plan


def _make_model(
    total_bytes: int,
    num_layers: int = 32,
    fmt: Format = Format.SAFETENSORS,
) -> WeightInfo:
    """Helper to create a WeightInfo for testing."""
    from pathlib import Path
    return WeightInfo(
        format=fmt,
        path=Path("/test/model"),
        arch="llama",
        num_params=total_bytes // 2,
        num_layers=num_layers,
        hidden_size=4096,
        total_bytes=total_bytes,
    )


def _make_hw(vram_gb: float = 24.0, ram_gb: float = 32.0) -> HardwareInfo:
    """Helper to create a HardwareInfo for testing."""
    vram = int(vram_gb * (1024**3))
    gpu_available = vram_gb > 0
    return HardwareInfo(
        gpu=GPUInfo(
            vendor="nvidia" if gpu_available else "cpu",
            name="Test GPU",
            vram=vram,
            available=gpu_available,
        ),
        ram=int(ram_gb * (1024**3)),
        disk_free=500 * (1024**3),
    )


class TestQuantSelection:
    """Test quantization type selection for every ratio bracket."""

    def test_fits_in_vram_q8_0(self):
        """Model ≤ VRAM → Q8_0."""
        model = _make_model(total_bytes=10 * (1024**3))  # 10 GB
        hw = _make_hw(vram_gb=24.0)  # 24 GB VRAM
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q8_0"

    def test_double_vram_q4_k_m(self):
        """Model ~2x VRAM → Q4_K_M."""
        model = _make_model(total_bytes=30 * (1024**3))  # 30 GB
        hw = _make_hw(vram_gb=24.0)  # 24 GB VRAM, usable ~22 GB
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q4_K_M"

    def test_triple_vram_q3_k_m(self):
        """Model ~3x VRAM → Q3_K_M."""
        model = _make_model(total_bytes=60 * (1024**3))  # 60 GB
        hw = _make_hw(vram_gb=24.0)  # 24 GB VRAM
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q3_K_M"

    def test_five_x_vram_q2_k(self):
        """Model ~5x VRAM → Q2_K."""
        model = _make_model(total_bytes=100 * (1024**3))  # 100 GB
        hw = _make_hw(vram_gb=24.0)  # 24 GB VRAM
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q2_K"

    def test_huge_model_q2_k(self):
        """Model >> VRAM → Q2_K."""
        model = _make_model(total_bytes=400 * (1024**3))  # 400 GB
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q2_K"

    def test_no_gpu_q2_k(self):
        """No GPU → Q2_K (always ratio=inf)."""
        model = _make_model(total_bytes=10 * (1024**3))
        hw = _make_hw(vram_gb=0)
        plan = make_plan(model, hw)
        assert plan.quant_type == "Q2_K"

    def test_gguf_serve_directly(self):
        """GGUF → serve directly, no conversion."""
        model = _make_model(total_bytes=5 * (1024**3), fmt=Format.GGUF)
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert plan.action == Action.SERVE
        assert plan.quant_type == "none"


class TestGPULayers:
    """Test GPU layer calculation logic."""

    def test_all_layers_fit(self):
        """Small model should fit all layers on GPU."""
        model = _make_model(total_bytes=5 * (1024**3), num_layers=32)
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert plan.n_gpu_layers == 32

    def test_partial_offload(self):
        """Very large model should only partially offload even after quantization."""
        # 400GB model → Q2_K at 13% = ~52GB, which exceeds 22GB usable VRAM
        model = _make_model(total_bytes=400 * (1024**3), num_layers=80)
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert 0 < plan.n_gpu_layers < 80

    def test_no_gpu_zero_layers(self):
        """CPU-only should have zero GPU layers."""
        model = _make_model(total_bytes=10 * (1024**3))
        hw = _make_hw(vram_gb=0)
        plan = make_plan(model, hw)
        assert plan.n_gpu_layers == 0

    def test_gpu_layers_never_negative(self):
        """GPU layers should never be negative."""
        model = _make_model(total_bytes=500 * (1024**3), num_layers=120)
        hw = _make_hw(vram_gb=8.0)
        plan = make_plan(model, hw)
        assert plan.n_gpu_layers >= 0

    def test_gpu_layers_clamped_to_total(self):
        """GPU layers should never exceed total layers."""
        model = _make_model(total_bytes=1 * (1024**3), num_layers=10)
        hw = _make_hw(vram_gb=48.0)
        plan = make_plan(model, hw)
        assert plan.n_gpu_layers <= 10


class TestPlanEstimates:
    """Test plan estimates for size, disk, and time."""

    def test_estimates_positive(self):
        model = _make_model(total_bytes=14 * (1024**3))
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert plan.estimated_final_size > 0
        assert plan.estimated_disk_needed > 0
        assert plan.estimated_time_hours > 0

    def test_gguf_no_disk_needed(self):
        model = _make_model(total_bytes=5 * (1024**3), fmt=Format.GGUF)
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert plan.estimated_disk_needed == 0

    def test_rationale_populated(self):
        model = _make_model(total_bytes=14 * (1024**3))
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        assert len(plan.rationale) > 0

    def test_quant_ratios_valid(self):
        """All quant ratios should be between 0 and 1."""
        for quant, ratio in QUANT_RATIOS.items():
            assert 0 < ratio < 1, f"{quant} has invalid ratio {ratio}"

    def test_plan_summary(self):
        model = _make_model(total_bytes=14 * (1024**3))
        hw = _make_hw(vram_gb=24.0)
        plan = make_plan(model, hw)
        summary = plan.summary()
        assert "Quantization" in summary
        assert "GPU layers" in summary
