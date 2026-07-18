"""Health check polling for the llama-server container."""

from __future__ import annotations

import json
import time
import urllib.request
import urllib.error

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

console = Console()


def wait_for_health(
    port: int = 8080,
    host: str = "localhost",
    timeout: int = 300,
    interval: float = 1.0,
) -> bool:
    """Poll the /health endpoint until the server is ready.

    Args:
        port: Server port to check.
        host: Server hostname.
        timeout: Maximum seconds to wait.
        interval: Seconds between polls.

    Returns:
        True if server became healthy.

    Raises:
        TimeoutError: If server doesn't become ready within timeout.
    """
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Waiting for server to start..."),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Waiting", total=None)

        while time.time() < deadline:
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = resp.read().decode("utf-8")
                    data = json.loads(body)
                    if data.get("status") == "ok":
                        return True
            except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError):
                pass
            except Exception:
                pass

            time.sleep(interval)
            progress.update(task, advance=1)

    raise TimeoutError(
        f"Server did not become ready within {timeout}s at {url}. "
        "Check container logs with: docker logs wt-llama-server"
    )


def check_health(port: int = 8080, host: str = "localhost") -> bool:
    """Quick health check — returns True if server is healthy, False otherwise."""
    url = f"http://{host}:{port}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            body = resp.read().decode("utf-8")
            data = json.loads(body)
            return data.get("status") == "ok"
    except Exception:
        return False
