"""Run with pip install -e '.[dev,operator]' and pip install 'moto[s3]' httpx."""

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from typer.testing import CliRunner

from wt.cli import app as cli
from wt.remote import client
from wt.remote.state import Conflict, State


def test_atomic_booking_limit(tmp_path):
    state = State(tmp_path)

    def book(i):
        try:
            return state.create(str(i), 1, 100, 1)
        except Conflict:
            return None

    with ThreadPoolExecutor(4) as pool:
        assert sum(bool(w) for w in pool.map(book, range(4))) == 1


def test_restart_preserves_queue_and_requires_cleanup_before_retry(tmp_path):
    state = State(tmp_path)
    ws = state.create("member", 1, 100, 2)["id"]
    second = state.create("member", 1, 100, 2)["id"]
    source = {"repo": "public/model", "revision": "a" * 40, "files": {}}
    job = state.submit(ws, "member", source, "Q4_K_M")
    queued = state.submit(second, "member", source, "Q8_0")
    assert state.take()["id"] == job
    restarted = State(tmp_path)
    restarted.interrupted()
    assert restarted.pending_cleanup() == [(job, ws)]
    assert restarted.take()["id"] == queued
    with pytest.raises(Conflict):
        restarted.submit(ws, "member", source, "Q4_K_M")
    restarted.cleaned(job)
    assert restarted.submit(ws, "member", source, "Q4_K_M") != job
    restarted.expire(second)
    assert not restarted.active(second)
    assert second not in restarted.expired()  # Let the active process stop before removing its source.
    restarted.finish(queued, "failed", "Workspace released.")
    assert second in restarted.expired()


def test_cli_fetch_validates_download(tmp_path, monkeypatch):
    content = b"GGUF"
    digest = hashlib.sha256(content).hexdigest()
    metadata = {"url": "fake", "size": 4, "sha256": "wrong"}
    monkeypatch.setattr(client, "request", lambda *a: metadata)
    monkeypatch.setattr(client, "urlopen", lambda *a, **kw: io.BytesIO(content))
    target = tmp_path / "model.gguf"
    args = ["fetch", "0" * 32, "--job", "1" * 32, "-o", str(target)]
    runner = CliRunner()
    assert runner.invoke(cli, args).exit_code == 1
    assert list(tmp_path.iterdir()) == []
    metadata["sha256"] = digest
    assert runner.invoke(cli, args).exit_code == 0
    assert target.read_bytes() == content
    assert runner.invoke(cli, args).exit_code == 1


@pytest.fixture
def operator(tmp_path, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("huggingface_hub")
    from fastapi.testclient import TestClient
    from wt.remote import server

    source = {"repo": "team/model", "revision": "a" * 40,
              "files": {"config.json": 2, "model.safetensors": 40}}
    monkeypatch.setattr(server, "resolve_source", lambda repo, revision: source.copy())
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="workspace-test")
        api = server.create_app(tmp_path, "workspace-test", {"first": "alice", "second": "bob"},
                                s3, run_worker=False)
        with TestClient(api) as http:
            yield http, s3, State(tmp_path), source


ALICE = {"Authorization": "Bearer first"}
BOB = {"Authorization": "Bearer second"}


def test_booking_build_reuse_expiry_and_isolation(operator):
    from wt.remote.storage import artifact_key, purge, source_prefix

    http, s3, state, source = operator
    req = {"hours": 2, "storage_gib": 1}
    assert http.post("/workspaces", json=req).status_code == 401
    ws = http.post("/workspaces", headers=ALICE, json=req).json()["id"]
    path = "/workspaces/" + ws
    build = {"repo": "team/model", "quant": "Q4_K_M"}
    assert http.get(path, headers=BOB).status_code == 404
    assert http.delete(path, headers=BOB).status_code == 404
    assert http.post(path + "/builds", headers=BOB, json=build).status_code == 404
    preview = http.post(path + "/builds?preview=true", headers=ALICE, json=build).json()
    assert preview["new_source_bytes"] == 42
    assert http.get(path, headers=ALICE).json()["jobs"] == []
    job = http.post(path + "/builds", headers=ALICE, json=build).json()["job"]
    assert http.post(path + "/builds", headers=ALICE, json=build).json()["job"] == job
    link = path + "/builds/" + job + "/download"
    assert http.get(link, headers=ALICE).status_code == 409
    assert http.get(link, headers=BOB).status_code == 404
    build["quant"] = "Q8_0"
    assert http.post(path + "/builds", headers=ALICE, json=build).status_code == 409
    assert state.take()["id"] == job
    assert state.take() is None
    bucket = "workspace-test"
    for name, size in source["files"].items():
        s3.put_object(Bucket=bucket, Key=source_prefix(ws, source) + name, Body=bytes(size))
    s3.put_object(Bucket=bucket, Key=artifact_key(ws, job), Body=b"GGUF")
    state.finish(job, "ready", size=4, sha256=hashlib.sha256(b"GGUF").hexdigest())
    assert http.get(link, headers=ALICE).json()["size"] == 4
    assert http.post(path + "/builds", headers=ALICE, json=build).json()["new_source_bytes"] == 0
    s3.put_object(Bucket=bucket, Key="other/original", Body=b"keep")
    assert http.delete(path, headers=ALICE).status_code == 200
    assert http.get(link, headers=ALICE).status_code == 404
    assert state.take() is None
    purge(s3, bucket, ws)
    state.forget(ws)
    assert [o["Key"] for o in s3.list_objects_v2(Bucket=bucket)["Contents"]] == ["other/original"]


def test_expiry_and_preflight_limits(operator):
    http, _, state, source = operator
    req = {"hours": 100000, "storage_gib": 1}
    assert http.post("/workspaces", headers=ALICE, json=req).status_code == 422
    req["hours"] = 1
    ws = http.post("/workspaces", headers=ALICE, json=req).json()["id"]
    path = "/workspaces/" + ws
    source["files"]["model.safetensors"] = 2**30
    build = {"repo": "team/model", "quant": "Q8_0"}
    assert http.post(path + "/builds", headers=ALICE, json=build).status_code == 409
    assert http.get(path, headers=ALICE).json()["jobs"] == []
    with state.connection() as db:
        db.execute("UPDATE workspaces SET expires=?", (int(time.time()) - 1,))
    assert state.expired() == [ws]
    assert http.get(path, headers=ALICE).status_code == 404

