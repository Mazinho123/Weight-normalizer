"""Tests for the server module: health check and runner."""

from __future__ import annotations

import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest

from wt.server.health import check_health, wait_for_health


class _HealthHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler that returns health status."""

    healthy = True

    def do_GET(self):
        if self.path == "/health":
            status = "ok" if self.healthy else "loading"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": status}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # Suppress logs during tests


@pytest.fixture
def health_server():
    """Start a temporary HTTP server for health check testing."""
    server = HTTPServer(("localhost", 0), _HealthHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()


class TestHealthCheck:
    """Test health check polling."""

    def test_check_health_ok(self, health_server):
        _HealthHandler.healthy = True
        assert check_health(port=health_server) is True

    def test_check_health_not_ready(self, health_server):
        _HealthHandler.healthy = False
        assert check_health(port=health_server) is False

    def test_check_health_unreachable(self):
        # Use a port that's very unlikely to be in use
        assert check_health(port=19999) is False

    def test_wait_for_health_ok(self, health_server):
        _HealthHandler.healthy = True
        assert wait_for_health(port=health_server, timeout=5) is True

    def test_wait_for_health_timeout(self, health_server):
        _HealthHandler.healthy = False
        with pytest.raises(TimeoutError):
            wait_for_health(port=health_server, timeout=2, interval=0.5)


class TestServerRunner:
    """Test server runner with mocked Docker."""

    @patch("wt.server.runner.subprocess.run")
    def test_stop(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from wt.server.runner import stop
        stop()
        mock_run.assert_called_once()
        # Should call docker rm -f
        call_args = mock_run.call_args[0][0]
        assert "docker" in call_args
        assert "rm" in call_args

    @patch("wt.server.runner.subprocess.run")
    def test_is_running_true(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="true\n")
        from wt.server.runner import is_running
        assert is_running() is True

    @patch("wt.server.runner.subprocess.run")
    def test_is_running_false(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="")
        from wt.server.runner import is_running
        assert is_running() is False
