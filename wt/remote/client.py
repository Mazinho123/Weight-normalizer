"""Member CLI. Uses the standard library and never needs AWS credentials."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import typer

workspace_app = typer.Typer(help="Book temporary storage on a shared build worker.", no_args_is_help=True)


def fail(message):
    typer.echo(message, err=True)
    raise typer.Exit(1)


def request(method, path, body=None):
    endpoint = os.getenv("WT_REMOTE_URL", "").rstrip("/")
    token = os.getenv("WT_REMOTE_TOKEN", "")
    parts = urlsplit(endpoint)
    if not parts.hostname or not token:
        fail("Set WT_REMOTE_URL and WT_REMOTE_TOKEN to your operator's endpoint and token.")
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")):
        fail("Use HTTPS for a remote operator, or HTTP through a localhost tunnel.")
    req = Request(endpoint + path, method=method, headers={
        "Authorization": "Bearer " + token, "Content-Type": "application/json",
    }, data=json.dumps(body).encode() if body is not None else None)
    try:
        with urlopen(req, timeout=90) as result:
            return json.load(result)
    except HTTPError as exc:
        try:
            detail = json.load(exc)["detail"]
        except (ValueError, KeyError):
            detail = exc.reason
        fail(f"Workspace service ({exc.code}): {detail}")
    except (URLError, OSError, ValueError) as exc:
        fail(f"Workspace service unavailable: {exc}")


def workspace_path(workspace):
    if not re.fullmatch("[0-9a-f]{32}", workspace):
        fail("Supply the workspace ID printed when booking.")
    return "/workspaces/" + workspace


def show(data):
    typer.echo(json.dumps(data, indent=2))


@workspace_app.command("create")
def create(hours: int = typer.Option(24, min=1), storage_gib: int = typer.Option(10, min=1)):
    """Reserve a private workspace and show its expiry in UTC."""
    show(request("POST", "/workspaces", {"hours": hours, "storage_gib": storage_gib}))


@workspace_app.command("release")
def release(workspace: str):
    """Close a booking early and schedule removal of its data."""
    show(request("DELETE", workspace_path(workspace)))


def remote_build(source, workspace, quant, revision, preview):
    if not source.startswith("hf://") or not quant:
        fail("Remote builds require hf://OWNER/MODEL and an explicit --quant.")
    path = workspace_path(workspace) + "/builds"
    show(request("POST", path + ("?preview=true" if preview else ""), {
        "repo": source[5:], "revision": revision, "quant": quant.upper(),
    }))


def status(workspace: str):
    """Show the booking and the state of each remote build."""
    show(request("GET", workspace_path(workspace)))


def fetch(workspace: str, job: str = typer.Option(..., help="Build ID from wt status."),
          output: Optional[Path] = typer.Option(None, "--output", "-o", help="Destination GGUF filename.")):
    """Download one finished GGUF and verify its size and SHA-256."""
    if not re.fullmatch("[0-9a-f]{32}", job):
        fail("Supply a valid build ID.")
    dest = output or Path(f"model-{job}.gguf")
    if dest.exists():
        fail(f"Destination already exists: {dest}")
    info = request("GET", workspace_path(workspace) + "/builds/" + job + "/download")
    temporary = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temporary = Path(out.name)
            with urlopen(info["url"], timeout=90) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    out.write(chunk)
                    digest.update(chunk)
            if out.tell() != info["size"] or digest.hexdigest() != info["sha256"]:
                fail("Downloaded object failed size or checksum verification.")
        os.link(temporary, dest)
    except (OSError, ValueError) as exc:
        fail(f"Download failed: {exc}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    typer.echo(str(dest))

