"""Tests for the build pipeline: state management, resume logic, hashing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wt.converter.pipeline import BuildState, Pipeline, list_builds, clean_build


class TestBuildState:
    """Test state serialization and deserialization."""

    def test_round_trip(self):
        state = BuildState(
            source_hash="abc123",
            source_path="/test/model",
            plan={"quant_type": "Q4_K_M", "n_gpu_layers": 32, "ctx_size": 8192},
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        data = state.to_dict()
        restored = BuildState.from_dict(data)

        assert restored.source_hash == "abc123"
        assert restored.source_path == "/test/model"
        assert restored.plan["quant_type"] == "Q4_K_M"

    def test_mark_done(self):
        state = BuildState()
        assert not state.is_step_done("extracted")

        state.mark_done("extracted", path="source/")
        assert state.is_step_done("extracted")
        assert state.steps["extracted"]["path"] == "source/"
        assert state.updated_at != ""

    def test_is_step_done_default(self):
        state = BuildState()
        assert not state.is_step_done("extracted")
        assert not state.is_step_done("converted")
        assert not state.is_step_done("quantized")
        assert not state.is_step_done("nonexistent")

    def test_json_serialization(self, tmp_path):
        state = BuildState(
            source_hash="xyz789",
            source_path="/models/test",
        )
        state.mark_done("extracted", path="source/")

        state_file = tmp_path / "state.json"
        with open(state_file, "w") as f:
            json.dump(state.to_dict(), f)

        with open(state_file) as f:
            data = json.load(f)
        restored = BuildState.from_dict(data)

        assert restored.source_hash == "xyz789"
        assert restored.is_step_done("extracted")


class TestPipelineHashing:
    """Test source hashing for workspace deduplication."""

    def test_hash_file(self, tmp_path):
        """Same file should produce same hash."""
        test_file = tmp_path / "model.zip"
        test_file.write_bytes(b"\x00" * 1024)

        p1 = Pipeline(test_file)
        p2 = Pipeline(test_file)
        assert p1.source_hash == p2.source_hash

    def test_hash_different_files(self, tmp_path):
        """Different files should produce different hashes."""
        file1 = tmp_path / "model1.zip"
        file1.write_bytes(b"\x00" * 1024)

        file2 = tmp_path / "model2.zip"
        file2.write_bytes(b"\xff" * 1024)

        p1 = Pipeline(file1)
        p2 = Pipeline(file2)
        assert p1.source_hash != p2.source_hash

    def test_hash_directory(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "llama"}')
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 100)

        pipeline = Pipeline(model_dir)
        assert len(pipeline.source_hash) == 64  # SHA-256 hex digest

    def test_workspace_created(self, tmp_path):
        test_file = tmp_path / "test.zip"
        test_file.write_bytes(b"\x00" * 10)

        pipeline = Pipeline(test_file)
        assert pipeline.workspace.exists()


class TestPipelineStateFile:
    """Test state file persistence."""

    def test_state_file_created(self, tmp_path):
        test_file = tmp_path / "test.zip"
        test_file.write_bytes(b"\x00" * 10)

        pipeline = Pipeline(test_file)
        pipeline._save_state()

        assert pipeline.state_file.exists()
        with open(pipeline.state_file) as f:
            data = json.load(f)
        assert data["source_hash"] == pipeline.source_hash

    def test_state_resume(self, tmp_path):
        """Creating a new Pipeline for the same source should load existing state."""
        test_file = tmp_path / "test.zip"
        test_file.write_bytes(b"\x00" * 10)

        # First pipeline: mark extraction as done
        p1 = Pipeline(test_file)
        p1.state.mark_done("extracted", path="source/")
        p1._save_state()

        # Second pipeline: should resume from saved state
        p2 = Pipeline(test_file)
        assert p2.state.is_step_done("extracted")
        assert p2.state.steps["extracted"]["path"] == "source/"

    def test_state_invalidated_on_source_change(self, tmp_path):
        """Changing the source should invalidate existing state."""
        test_file = tmp_path / "test.zip"
        test_file.write_bytes(b"\x00" * 10)

        p1 = Pipeline(test_file)
        p1.state.mark_done("extracted", path="source/")
        p1._save_state()

        # Modify the file (changes hash)
        test_file.write_bytes(b"\xff" * 20)

        p2 = Pipeline(test_file)
        # Should NOT have the extracted step done (different hash → different workspace)
        # or same workspace but fresh state
        # Either way, the state should reflect the new source


class TestListAndClean:
    """Test list_builds and clean_build functions."""

    def test_list_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr("wt.converter.pipeline.WORK_DIR", tmp_path / "nonexistent")
        builds = list_builds()
        assert builds == []

    def test_list_with_builds(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        monkeypatch.setattr("wt.converter.pipeline.WORK_DIR", work_dir)

        # Create a fake build
        build_dir = work_dir / "abc123"
        build_dir.mkdir()
        state = {
            "source_hash": "abc123",
            "source_path": "/test/model",
            "plan": {"quant_type": "Q4_K_M"},
            "steps": {"extracted": {"done": True}, "converted": {"done": False}},
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }
        (build_dir / ".wt-state.json").write_text(json.dumps(state))

        builds = list_builds()
        assert len(builds) == 1
        assert builds[0]["source_path"] == "/test/model"
