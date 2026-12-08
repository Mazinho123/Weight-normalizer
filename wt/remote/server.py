"""Authenticated member API and the single-worker operator entry point."""

import hashlib
import hmac
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from filelock import FileLock
from huggingface_hub.utils import validate_repo_id
from pydantic import BaseModel, Field

from wt.planner.rules import QUANT_RATIOS
from .state import Conflict, State
from .storage import GIB, artifact_key, estimate, require_capacity, resolve_source, s3_client
from .worker import supervise


class Booking(BaseModel):
    hours: int = Field(ge=1)
    storage_gib: int = Field(ge=1)


class BuildRequest(BaseModel):
    repo: str = Field(min_length=1, max_length=96)
    revision: str = Field(default="main", min_length=1, max_length=128)
    quant: str = Field(max_length=12)


def booking_details(row):
    return {"id": row["id"], "quota_bytes": row["quota_bytes"],
            "expires_at": datetime.fromtimestamp(row["expires"], timezone.utc).isoformat()}


def token_map(raw):
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("WT_MEMBER_TOKENS must map member names to distinct random tokens.")
    result = {}
    for name, token in entries.items():
        if not name or not isinstance(token, str) or len(token) < 32 or token in result:
            raise ValueError("Issue distinct member tokens of at least 32 characters.")
        result[token] = name
    return result


def create_app(root, bucket, tokens, s3, *, run_worker=True):
    root = Path(root).resolve()
    state = State(root)
    max_hours = int(os.getenv("WT_MAX_HOURS", "48"))
    max_gib = int(os.getenv("WT_MAX_STORAGE_GIB", "32"))
    max_bookings = int(os.getenv("WT_MAX_WORKSPACES", "8"))
    max_seconds = int(os.getenv("WT_MAX_JOB_SECONDS", "3600"))
    if min(max_hours, max_gib, max_bookings, max_seconds) < 1:
        raise ValueError("Operator limits must be positive.")

    @asynccontextmanager
    async def lifespan(app):
        if not run_worker:
            yield
            return
        with FileLock(str(root / "operator.lock"), timeout=0):
            if s3.get_bucket_versioning(Bucket=bucket).get("Status"):
                raise ValueError("Use a dedicated, never-versioned scratch bucket.")
            stop = threading.Event()
            thread = threading.Thread(target=supervise, args=(state, root, s3, bucket, max_seconds, stop))
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join()

    app = FastAPI(title="Weight Tool workspaces", lifespan=lifespan)
    bearer = HTTPBearer(auto_error=False)
    digests = {hashlib.sha256(t.encode()).digest(): name for t, name in tokens.items()}

    def member(auth: HTTPAuthorizationCredentials = Depends(bearer)):
        if auth:
            incoming = hashlib.sha256(auth.credentials.encode()).digest()
            for digest, name in digests.items():
                if hmac.compare_digest(digest, incoming):
                    return name
        raise HTTPException(401, "Invalid member token.")

    def booking(wid, owner):
        try:
            return state.lookup(wid, owner)
        except KeyError:
            raise HTTPException(404, "Workspace unavailable.") from None

    @app.post("/workspaces", status_code=201)
    def create(req: Booking, owner=Depends(member)):
        if req.hours > max_hours or req.storage_gib > max_gib:
            raise HTTPException(422, f"Limits are {max_hours} hours and {max_gib} GiB per workspace.")
        try:
            return booking_details(state.create(owner, req.hours, req.storage_gib * GIB, max_bookings))
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/workspaces/{wid}")
    def status(wid: str, owner=Depends(member)):
        return {**booking_details(booking(wid, owner)), "jobs": state.jobs(wid)}

    @app.delete("/workspaces/{wid}")
    def release(wid: str, owner=Depends(member)):
        booking(wid, owner)
        state.expire(wid)
        return {"status": "cleanup scheduled"}

    @app.post("/workspaces/{wid}/builds")
    def submit(wid: str, req: BuildRequest, preview: bool = False, owner=Depends(member)):
        ws = booking(wid, owner)
        if req.quant not in QUANT_RATIOS:
            raise HTTPException(422, "Choose a quantization from " + ", ".join(QUANT_RATIOS))
        try:
            validate_repo_id(req.repo)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", req.revision) or req.revision in (".", ".."):
                raise ValueError("Use a commit SHA, tag or simple branch name.")
            source = resolve_source(req.repo, req.revision)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, "Cannot read public model metadata from the Hub.") from exc
        # Replay a submitted request even if its output has since filled the quota.
        if not preview:
            selection = (req.repo, source["revision"], req.quant)
            for job in state.jobs(wid):
                same_build = (job["repo"], job["revision"], job["quant"]) == selection
                if same_build and job["status"] in ("ready", "queued", "running"):
                    return {"job": job["id"], "revision": source["revision"], "status": job["status"]}
        plan = estimate(s3, bucket, ws, source, req.quant)
        response = {"revision": source["revision"], **plan}
        if preview:
            return response
        try:
            require_capacity(plan, root)
            job_id = state.submit(wid, owner, source, req.quant)
        except KeyError:
            raise HTTPException(404, "Workspace expired.") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"job": job_id, **response}

    @app.get("/workspaces/{wid}/builds/{jid}/download")
    def download(wid: str, jid: str, owner=Depends(member)):
        ws = booking(wid, owner)
        job = next((j for j in state.jobs(wid) if j["id"] == jid), None)
        if not job:
            raise HTTPException(404, "Unknown build.")
        if job["status"] != "ready":
            raise HTTPException(409, "Build is " + job["status"])
        seconds = min(300, int(ws["expires"] - time.time()))
        if seconds < 1:
            raise HTTPException(410, "Workspace expired.")
        url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": artifact_key(wid, jid)},
                                        ExpiresIn=seconds)
        return {"url": url, "size": job["size"], "sha256": job["sha256"]}

    return app


def configured_app():
    return create_app(Path(os.getenv("WT_STATE_DIR", "/data")), os.environ["WT_BUCKET"],
                      token_map(os.environ["WT_MEMBER_TOKENS"]), s3_client())

