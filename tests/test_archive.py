"""Tests for archive handling: peek_config and extract."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from wt.converter.archive import (
    estimate_uncompressed_size,
    extract,
    is_supported_archive,
    peek_config,
)


@pytest.fixture
def sample_config() -> dict:
    return {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "vocab_size": 32000,
    }


class TestPeekConfig:
    """Test extracting config.json without full extraction."""

    def test_peek_zip(self, tmp_path, sample_config):
        zip_path = tmp_path / "model.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("model/config.json", json.dumps(sample_config))
            zf.writestr("model/weights.safetensors", b"\x00" * 100)

        config = peek_config(zip_path)
        assert config is not None
        assert config["model_type"] == "llama"
        assert config["num_hidden_layers"] == 32

    def test_peek_tar_gz(self, tmp_path, sample_config):
        tar_path = tmp_path / "model.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            config_bytes = json.dumps(sample_config).encode()
            import io
            info = tarfile.TarInfo(name="model/config.json")
            info.size = len(config_bytes)
            tf.addfile(info, io.BytesIO(config_bytes))

        config = peek_config(tar_path)
        assert config is not None
        assert config["model_type"] == "llama"

    def test_peek_tar_bz2(self, tmp_path, sample_config):
        tar_path = tmp_path / "model.tar.bz2"
        with tarfile.open(tar_path, "w:bz2") as tf:
            config_bytes = json.dumps(sample_config).encode()
            import io
            info = tarfile.TarInfo(name="config.json")
            info.size = len(config_bytes)
            tf.addfile(info, io.BytesIO(config_bytes))

        config = peek_config(tar_path)
        assert config is not None
        assert config["model_type"] == "llama"

    def test_peek_no_config(self, tmp_path):
        zip_path = tmp_path / "no_config.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("weights.bin", b"\x00" * 50)

        config = peek_config(zip_path)
        assert config is None

    def test_peek_corrupted_json(self, tmp_path):
        zip_path = tmp_path / "bad_config.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.json", "not valid json{{{")

        config = peek_config(zip_path)
        assert config is None

    def test_peek_nested_config(self, tmp_path, sample_config):
        """Config.json in a nested directory should still be found."""
        zip_path = tmp_path / "nested.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("deep/nested/dir/config.json", json.dumps(sample_config))

        config = peek_config(zip_path)
        assert config is not None
        assert config["model_type"] == "llama"


class TestExtract:
    """Test full archive extraction."""

    def test_extract_zip(self, tmp_path, sample_config):
        zip_path = tmp_path / "model.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("model/config.json", json.dumps(sample_config))
            zf.writestr("model/weights.safetensors", b"\x00" * 100)

        dest = tmp_path / "extracted"
        result = extract(zip_path, dest, progress=False)

        assert result.exists()
        # Should find config.json somewhere in the extracted tree
        config_files = list(dest.rglob("config.json"))
        assert len(config_files) > 0

    def test_extract_tar_gz(self, tmp_path, sample_config):
        tar_path = tmp_path / "model.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            config_bytes = json.dumps(sample_config).encode()
            import io
            info = tarfile.TarInfo(name="model/config.json")
            info.size = len(config_bytes)
            tf.addfile(info, io.BytesIO(config_bytes))

        dest = tmp_path / "extracted"
        result = extract(tar_path, dest, progress=False)
        assert result.exists()

    def test_extract_creates_dest(self, tmp_path, sample_config):
        zip_path = tmp_path / "model.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.json", json.dumps(sample_config))

        dest = tmp_path / "new" / "deep" / "dir"
        assert not dest.exists()
        extract(zip_path, dest, progress=False)
        assert dest.exists()


class TestEstimateSize:
    """Test uncompressed size estimation."""

    def test_estimate_zip(self, tmp_path):
        zip_path = tmp_path / "test.zip"
        data = b"\x00" * 1000
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("file1.bin", data)
            zf.writestr("file2.bin", data)

        size = estimate_uncompressed_size(zip_path)
        assert size >= 2000

    def test_estimate_tar(self, tmp_path):
        tar_path = tmp_path / "test.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            import io
            data = b"\x00" * 500
            info = tarfile.TarInfo(name="file.bin")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        size = estimate_uncompressed_size(tar_path)
        assert size >= 500


class TestSupportedArchive:
    """Test archive extension detection."""

    def test_zip(self):
        assert is_supported_archive(Path("model.zip"))

    def test_tar_gz(self):
        assert is_supported_archive(Path("model.tar.gz"))

    def test_tgz(self):
        assert is_supported_archive(Path("model.tgz"))

    def test_tar_bz2(self):
        assert is_supported_archive(Path("model.tar.bz2"))

    def test_not_supported(self):
        assert not is_supported_archive(Path("model.gguf"))
        assert not is_supported_archive(Path("model.txt"))
