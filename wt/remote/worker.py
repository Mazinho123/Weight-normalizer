"""One supervised build process. Runs inside the llama.cpp full CPU image."""

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .state import State
from .storage import abort_uploads, artifact_key, checksum, estimate, purge, require_capacity, s3_client, stage_source

log = logging.getLogger(__name__)


def scratch_for(root, job):
    path = (root / "scratch" / job).resolve()
    if path.parent != (root / "scratch").resolve():
        raise ValueError("Invalid scratch directory.")
    return path


def build(job, scratch, bucket, s3, tools_dir):
    source = json.loads(job["source"])
    workspace = {"id": job["workspace"], "quota_bytes": job["quota_bytes"]}
    plan = estimate(s3, bucket, workspace, source, job["quant"])
    require_capacity(plan, scratch)
    stage_source(s3, bucket, workspace["id"], source, scratch / "input")
    intermediate = scratch / "intermediate.gguf"
    output = scratch / "result.gguf"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("AWS_", "WT_", "HF_"))}
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    subprocess.run([sys.executable, str(tools_dir / "convert_hf_to_gguf.py"), str(scratch / "input"),
                    "--outtype", "f16", "--outfile", str(intermediate)], check=True, env=env)
    subprocess.run([str(tools_dir / "llama-quantize"), str(intermediate), str(output), job["quant"]],
                   check=True, env=env)
    size = output.stat().st_size
    with output.open("rb") as gguf:
        if gguf.read(4) != b"GGUF":
            raise ValueError("Converter produced an invalid GGUF.")
    if plan["stored_bytes"] + plan["new_source_bytes"] + size > workspace["quota_bytes"]:
        raise ValueError("Actual GGUF exceeds the workspace storage limit.")
    digest = checksum(output)
    key = artifact_key(workspace["id"], job["id"])
    s3.upload_file(str(output), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
    return {"size": size, "sha256": digest,
            "scratch_bytes": plan["source_bytes"] + intermediate.stat().st_size + size}


def child(root, job_id):
    scratch = scratch_for(root, job_id)
    with State(root).connection() as db:
        job = dict(db.execute("""SELECT j.*, w.quota_bytes FROM jobs j JOIN workspaces w
            ON w.id=j.workspace WHERE j.id=? AND j.status='running'""", (job_id,)).fetchone())
    try:
        result = build(job, scratch, os.environ["WT_BUCKET"], s3_client(),
                       Path(os.environ.get("WT_LLAMA_DIR", "/app")).resolve())
    except Exception as exc:
        log.exception("Build %s failed", job_id)
        result = {"error": str(exc) if isinstance(exc, ValueError) else "Build failed. See operator logs."}
    (scratch / "result.json").write_text(json.dumps(result), encoding="utf-8")


def supervise(state, root, s3, bucket, max_seconds, stop):
    """The image runs one supervisor. The API continues serving during builds."""
    process = None
    job = None

    def finish(reason=None):
        nonlocal process, job
        if process is not None and process.poll() is None:
            # Deployment is Linux. Include the converter and quantizer in cancellation.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        scratch = scratch_for(root, job["id"])
        result = {}
        report = scratch / "result.json"
        if reason is None and report.exists() and process.returncode == 0:
            try:
                result = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                reason = "Could not read the completed build report."
        if reason is None and "sha256" in result:
            state.finish(job["id"], "ready", size=result["size"], sha256=result["sha256"],
                         scratch_bytes=result["scratch_bytes"])
        else:
            state.finish(job["id"], "failed", reason or result.get("error", "Worker process exited."))
        process = job = None
        shutil.rmtree(scratch)

    # On container restart, old child processes are gone. Preserve reusable source objects.
    state.interrupted()
    scratch_root = root / "scratch"
    scratch_root.mkdir(exist_ok=True)
    for directory in scratch_root.iterdir():
        if directory.is_dir() and len(directory.name) == 32 and all(c in "0123456789abcdef" for c in directory.name):
            shutil.rmtree(scratch_for(root, directory.name))

    def cleanup():
        while not stop.is_set():
            try:
                for job_id, workspace in state.pending_cleanup():
                    try:
                        abort_uploads(s3, bucket, workspace)
                        s3.delete_object(Bucket=bucket, Key=artifact_key(workspace, job_id))
                        state.cleaned(job_id)
                    except Exception:
                        log.exception("Will retry incomplete build cleanup for %s", job_id)
                for workspace in state.expired():
                    try:
                        purge(s3, bucket, workspace)
                        state.forget(workspace)
                    except Exception:
                        log.exception("Will retry cleanup for workspace %s", workspace)
            except Exception:
                log.exception("Could not read cleanup queue")
            stop.wait(2)

    janitor = threading.Thread(target=cleanup)
    janitor.start()
    try:
        while not stop.is_set():
            try:
                if job and not state.active(job["workspace"]):
                    finish("Workspace expired or released.")
                elif job and time.monotonic() >= deadline:
                    finish("Build exceeded the operator runtime limit.")
                elif job and process.poll() is not None:
                    finish()
                if job is None:
                    job = state.take()
                    if job:
                        try:
                            scratch_for(root, job["id"]).mkdir()
                            process = subprocess.Popen(
                                [sys.executable, "-m", "wt.remote.worker", str(root), job["id"]],
                                start_new_session=True,
                                env={k: v for k, v in os.environ.items() if k != "WT_MEMBER_TOKENS"},
                            )
                            deadline = time.monotonic() + max_seconds
                        except Exception:
                            state.finish(job["id"], "failed", "Could not start build. See operator logs.")
                            job = process = None
                            raise
            except Exception:
                log.exception("Worker loop will retry")
            stop.wait(1)
    finally:
        if job:
            finish("Worker stopped. Resubmit to retry.")
        stop.set()
        janitor.join()


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2])

