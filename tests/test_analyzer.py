"""Tests for the analyzer module: config parsing, weight detection, hardware detection."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from wt.analyzer.config import ModelConfig, parse_config
from wt.analyzer.hardware import GPUInfo, HardwareInfo, detect_gpu, detect_hardware
from wt.analyzer.weights import Format, WeightInfo, analyze


# ─────────────────────────────────────────────────────────────────────────────
# Config parsing tests
# ─────────────────────────────────────────────────────────────────────────────


class TestParseConfig:
    """Test config.json parsing across model families."""

    def test_llama_config(self):
        config = parse_config({
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 32000,
        })
        assert config.model_type == "llama"
        assert config.num_hidden_layers == 32
        assert config.hidden_size == 4096
        assert config.intermediate_size == 11008
        assert config.vocab_size == 32000
        assert config.estimated_params > 0

    def test_mistral_config(self):
        config = parse_config({
            "model_type": "mistral",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32000,
        })
        assert config.model_type == "mistral"
        assert config.num_key_value_heads == 8
        assert config.estimated_params > 0

    def test_qwen2_config(self):
        config = parse_config({
            "model_type": "qwen2",
            "num_hidden_layers": 24,
            "hidden_size": 2048,
            "intermediate_size": 5504,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "vocab_size": 151936,
        })
        assert config.model_type == "qwen2"
        assert config.estimated_params > 0

    def test_gemma_config(self):
        config = parse_config({
            "model_type": "gemma",
            "num_hidden_layers": 18,
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "vocab_size": 256000,
        })
        assert config.model_type == "gemma"
        assert config.estimated_params > 0

    def test_phi3_config(self):
        config = parse_config({
            "model_type": "phi3",
            "num_hidden_layers": 32,
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 32064,
        })
        assert config.model_type == "phi3"
        assert config.estimated_params > 0

    def test_empty_config(self):
        config = parse_config({})
        assert config.model_type == "unknown"
        assert config.num_hidden_layers == 0
        assert config.estimated_params == 0

    def test_partial_config(self):
        config = parse_config({"model_type": "llama"})
        assert config.model_type == "llama"
        assert config.estimated_params == 0

    def test_estimated_params_reasonable(self):
        """LLaMA-7B config should estimate roughly 7B params."""
        config = parse_config({
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 32000,
        })
        params_b = config.estimated_params / 1e9
        # Should be in the ballpark of 7B (±50% for estimation error)
        assert 3.0 < params_b < 14.0, f"Expected ~7B, got {params_b:.1f}B"


# ─────────────────────────────────────────────────────────────────────────────
# Weight analysis tests
# ─────────────────────────────────────────────────────────────────────────────


class TestWeightAnalysis:
    """Test weight format detection and analysis."""

    def test_analyze_directory(self, tmp_path):
        """Test analyzing a directory with safetensors and config."""
        # Create mock weight files
        config = {
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "vocab_size": 32000,
        }
        (tmp_path / "config.json").write_text(
            __import__("json").dumps(config)
        )
        # Create a dummy safetensors file
        (tmp_path / "model.safetensors").write_bytes(b"\x00" * 1024)

        result = analyze(tmp_path)
        assert result.format == Format.SAFETENSORS
        assert result.arch == "llama"
        assert result.num_layers == 4
        assert result.total_bytes == 1024

    def test_analyze_pytorch_directory(self, tmp_path):
        config = {"model_type": "mistral", "num_hidden_layers": 2, "hidden_size": 256}
        (tmp_path / "config.json").write_text(
            __import__("json").dumps(config)
        )
        (tmp_path / "pytorch_model.bin").write_bytes(b"\x00" * 2048)

        result = analyze(tmp_path)
        assert result.format == Format.PYTORCH
        assert result.arch == "mistral"

    def test_analyze_gguf(self, tmp_path):
        gguf_file = tmp_path / "model.gguf"
        gguf_file.write_bytes(b"\x00" * 512)

        result = analyze(gguf_file)
        assert result.format == Format.GGUF
        assert result.total_bytes == 512

    def test_analyze_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            analyze(Path("/nonexistent/path"))

    def test_analyze_unsupported_format(self, tmp_path):
        bad_file = tmp_path / "model.xyz"
        bad_file.write_bytes(b"\x00" * 10)

        with pytest.raises(ValueError, match="Unsupported format"):
            analyze(bad_file)

    def test_analyze_empty_directory(self, tmp_path):
        with pytest.raises(ValueError, match="No weight files"):
            analyze(tmp_path)

    def test_weight_info_properties(self):
        info = WeightInfo(
            format=Format.SAFETENSORS,
            path=Path("/test"),
            num_params=7_000_000_000,
            total_bytes=14_000_000_000,
        )
        assert abs(info.params_b - 7.0) < 0.01
        assert abs(info.size_gb - 14_000_000_000 / (1024**3)) < 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Hardware detection tests
# ─────────────────────────────────────────────────────────────────────────────


class TestHardwareDetection:
    """Test hardware detection with mocked system calls."""

    @patch("wt.analyzer.hardware.psutil")
    def test_detect_ram(self, mock_psutil):
        mock_psutil.virtual_memory.return_value = MagicMock(total=32 * (1024**3))

        from wt.analyzer.hardware import detect_ram
        ram = detect_ram()
        assert ram == 32 * (1024**3)

    def test_gpu_info_summary_no_gpu(self):
        gpu = GPUInfo(vendor="cpu", available=False)
        assert "No GPU" in gpu.summary()

    def test_gpu_info_summary_nvidia(self):
        gpu = GPUInfo(vendor="nvidia", name="RTX 4090", vram=24 * (1024**3), available=True)
        summary = gpu.summary()
        assert "RTX 4090" in summary
        assert "NVIDIA" in summary
        assert "24.0 GB" in summary

    def test_hardware_info_properties(self):
        hw = HardwareInfo(
            gpu=GPUInfo(vendor="cpu", available=False),
            ram=32 * (1024**3),
            disk_free=500 * (1024**3),
        )
        assert abs(hw.ram_gb - 32.0) < 0.1
        assert abs(hw.disk_free_gb - 500.0) < 0.1

    @patch("wt.analyzer.hardware._detect_nvidia", return_value=None)
    @patch("wt.analyzer.hardware._detect_amd", return_value=None)
    @patch("wt.analyzer.hardware._detect_apple", return_value=None)
    def test_detect_gpu_fallback(self, mock_apple, mock_amd, mock_nvidia):
        gpu = detect_gpu()
        assert gpu.vendor == "cpu"
        assert not gpu.available
