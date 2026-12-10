"""Free-tier tool tests: healthcheck, read_logs allowlist, proposals."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent.approvals import ApprovalStore
from agent.tools import (
    ToolContext,
    answer_from_docs,
    dispatch_tool,
    healthcheck,
    propose_deploy,
    propose_run_command,
    read_logs,
)
from config import Settings


class _OKHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def http_server():
    server = HTTPServer(("127.0.0.1", 0), _OKHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_healthcheck_reports_up_and_down(http_server):
    results = healthcheck([f"{http_server}/health", f"{http_server}/nope", "http://127.0.0.1:1/"])
    by_url = {r["url"]: r for r in results}
    assert by_url[f"{http_server}/health"]["ok"] is True
    assert by_url[f"{http_server}/health"]["status"] == 200
    assert by_url[f"{http_server}/nope"]["ok"] is False
    assert by_url[f"{http_server}/nope"]["status"] == 404
    assert by_url["http://127.0.0.1:1/"]["ok"] is False


def test_read_logs_allows_only_configured_paths(tmp_path):
    allowed = tmp_path / "app.log"
    allowed.write_text("line1\nline2\nline3\n")
    other = tmp_path / "secret.log"
    other.write_text("do not read this\n")

    results = read_logs([str(allowed)], allowed_paths=[str(allowed)])
    assert "line3" in results[0]["lines"]

    results = read_logs([str(other)], allowed_paths=[str(allowed)])
    assert "refused" in results[0]["error"]
    assert "do not read" not in str(results)


def test_read_logs_tails_to_requested_lines(tmp_path):
    log = tmp_path / "app.log"
    log.write_text("\n".join(f"line{i}" for i in range(100)))
    results = read_logs([str(log)], allowed_paths=[str(log)], lines=5)
    assert "line99" in results[0]["lines"]
    assert "line0\n" not in results[0]["lines"]


def test_dispatch_rejects_unknown_and_forbidden_tools(tmp_path):
    settings = Settings()
    store = ApprovalStore(str(tmp_path / "a.db"))
    ctx = ToolContext(settings, store)
    assert "not allowed" in dispatch_tool("execute_action", {}, ctx, "U1", "C1")["error"]
    assert "not allowed" in dispatch_tool("shell", {}, ctx, "U1", "C1")["error"]
    store.close()


def test_propose_deploy_and_run_command_only_create_pending(tmp_path):
    store = ApprovalStore(str(tmp_path / "a.db"))
    deploy = propose_deploy(
        "api", store, "U1", "C1", deploy_command_template="deploy.sh {service}"
    )
    assert deploy["status"] == "pending"
    assert deploy["command"] == ["deploy.sh", "api"]
    cmd = propose_run_command("systemctl status api", store, "U1", "C1")
    assert cmd["status"] == "pending"
    assert cmd["command"] == ["systemctl", "status", "api"]
    assert len(store.list_pending()) == 2
    store.close()


def test_propose_deploy_without_template_is_refused(tmp_path):
    store = ApprovalStore(str(tmp_path / "a.db"))
    with pytest.raises(ValueError, match="DEPLOY_COMMAND_TEMPLATE"):
        propose_deploy("api", store, "U1", "C1")
    assert store.list_pending() == []
    store.close()


def test_answer_from_docs_dont_know_case(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Topic\n\nCats are cute.\n")
    result = answer_from_docs("how do I deploy to production", docs_dir=str(docs))
    assert result["found"] is False
    assert "don't know based on the docs" in result["text"].lower()
    assert result["citations"] == []
