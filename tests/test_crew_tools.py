"""Offline tests for the 4 strictly read-only CrewAI tools."""

import base64
import json
from datetime import datetime, timezone

from agent.crew.tools.firebase_sync_tool import (
    build_firebase_sync_tool,
    fetch_firebase_sync_logs,
    resolve_firebase_project_id,
)
from agent.crew.tools.gcp_log_tool import _build_log_filter, fetch_gcp_logs
from agent.crew.tools.kb_tool import search_knowledge_base
from agent.crew.tools.readonly_db_tool import run_order_fraud_checks, run_readonly_sql
from agent.crew.tools.repo_read_tool import ReadOnlyRepoClient, run_repo_read_action
from config import Settings
from fakes import make_db


class _FakeEntry:
    def __init__(self, severity, message, ts, service="pos-api"):
        self.severity = severity
        self.payload = {"message": message}
        self.timestamp = ts
        self.log_name = f"projects/demo/logs/{service}"
        self.resource = type("Res", (), {"labels": {"service_name": service}})()


class _FakeLogClient:
    def __init__(self, entries):
        self.entries = entries
        self.calls = []

    def list_entries(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.entries)


def test_gcp_log_tool_filter_escaping_and_results():
    now = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
    flt = _build_log_filter(
        service_name="pos-api",
        severity="warning",
        hours=2,
        query_filter='timeout "vendor"\nDROP',
        now=now,
    )
    assert "severity>=WARNING" in flt
    assert 'timestamp>="2026-11-25T08:00:00Z"' in flt
    assert 'resource.labels.service_name="pos-api"' in flt
    assert "\n" not in flt

    client = _FakeLogClient(
        [_FakeEntry("ERROR", "Traceback: KeyError 'order_id'", now)]
    )
    out = json.loads(
        fetch_gcp_logs(service_name="pos-api", hours=2, limit=5, client=client, now=now)
    )
    assert out["ok"] is True
    assert out["count"] == 1
    assert "KeyError" in out["entries"][0]["message"]


def test_gcp_log_tool_rejects_bad_service_name():
    out = json.loads(fetch_gcp_logs(service_name="bad service; DROP", client=_FakeLogClient([])))
    assert out["ok"] is False
    assert "invalid service_name" in out["error"]


def test_readonly_db_tool_executes_select_with_redaction_and_blocks_writes():
    def handler(sql, params):
        return [
            {
                "id": params.get("order_id", "ORD-1"),
                "email": "secret@example.com",
                "status": "pending",
            }
        ]

    db, _ = make_db(handler, redacted_columns=["email"])
    settings = Settings(db_max_rows=50)

    ok_out = json.loads(
        run_readonly_sql(
            "SELECT id, email, status FROM orders WHERE id = %(order_id)s",
            params_json='{"order_id": "ORD-1"}',
            db=db,
            settings=settings,
        )
    )
    assert ok_out["ok"] is True
    assert ok_out["row_count"] == 1
    assert ok_out["rows"][0]["email"] == "[redacted]"

    # Mutating SQL, multi-statement semicolons, and bad params are blocked.
    for bad_sql in (
        "UPDATE orders SET status='paid' WHERE id='ORD-1'",
        "DELETE FROM orders WHERE id='ORD-1'",
        "SELECT * FROM orders; DROP TABLE orders",
    ):
        bad_out = json.loads(run_readonly_sql(bad_sql, db=db, settings=settings))
        assert bad_out["ok"] is False
        assert "SQL rejected" in bad_out["error"]

    bad_params = json.loads(
        run_readonly_sql("SELECT id FROM orders", params_json="[1,2]", db=db, settings=settings)
    )
    assert bad_params["ok"] is False
    assert "JSON object" in bad_params["error"]


def test_order_fraud_check_tool_runs_checks():
    def handler(sql, params):
        if "1 AS found" in sql:
            return [{"found": 1}]
        if "SELECT id, customer_id" in sql:
            return [{"id": "ORD-10", "status": "pending", "email": "a@b.com"}]
        return []

    db, _ = make_db(handler, redacted_columns=["email"])
    settings = Settings(checks_path="checks.yaml", order_table="orders")
    out = json.loads(run_order_fraud_checks("ORD-10", settings=settings, db=db))
    assert out["ok"] is True
    assert out["lookup"]["found"] is True
    assert out["checks"]["passed"] is True


def test_kb_tool_returns_cited_chunks():
    out = json.loads(search_knowledge_base("High HTTP 5xx Cloud Run", docs_dir="knowledge"))
    assert out["found"] is True
    assert len(out["citations"]) >= 1


def test_repo_read_tool_read_only_and_blocks_mutations():
    calls = []

    class _FakeResp:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def fake_request(method, url, headers=None, params=None, timeout=15):
        calls.append((method, url, params))
        if url.endswith("/contents/app/handler.py"):
            content = base64.b64encode(b"line1\nline2\nline3\n").decode("ascii")
            return _FakeResp({"content": content})
        if "/search/code" in url:
            return _FakeResp({"items": [{"path": "app/handler.py", "name": "handler.py"}]})
        return _FakeResp([{"name": "handler.py", "path": "app/handler.py", "type": "file"}])

    client = ReadOnlyRepoClient(
        provider="github",
        repo="org/service",
        token="ghp_ro_test",
        request_fn=fake_request,
    )

    read_out = json.loads(
        run_repo_read_action(
            "read_file",
            path="app/handler.py",
            start_line=2,
            end_line=3,
            client=client,
        )
    )
    assert read_out["ok"] is True
    assert read_out["content"] == "2: line2\n3: line3"
    assert all(m == "GET" for m, _, _ in calls)

    search_out = json.loads(
        run_repo_read_action("search_code", query="rate_limit", client=client)
    )
    assert search_out["ok"] is True
    assert search_out["matches"][0]["path"] == "app/handler.py"

    # Path traversal is blocked.
    traversal = json.loads(
        run_repo_read_action("read_file", path="../secrets.txt", client=client)
    )
    assert traversal["ok"] is False
    assert "unsafe repository path" in traversal["error"]

    # Any branch/PR/write action is strictly refused.
    for forbidden in ("create_branch", "open_pr", "merge", "commit", "write_file"):
        refused = json.loads(run_repo_read_action(forbidden, client=client))
        assert refused["ok"] is False
        assert "strictly read-only" in refused["error"]


class _FakeFirestoreSnap:
    def __init__(self, doc_id: str, path: str, data: dict | None):
        self.id = doc_id
        self._data = data
        self.exists = data is not None
        self.reference = type("Ref", (), {"path": path})()

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class _FakeFirestoreQuery:
    def __init__(self, docs: list[_FakeFirestoreSnap]):
        self._docs = docs
        self._filters: list[tuple[str, str, object]] = []
        self._limit: int | None = None

    def where(self, field: str, op: str, value: object):
        clone = _FakeFirestoreQuery(self._docs)
        clone._filters = list(self._filters) + [(field, op, value)]
        clone._limit = self._limit
        return clone

    def limit(self, count: int):
        clone = _FakeFirestoreQuery(self._docs)
        clone._filters = list(self._filters)
        clone._limit = count
        return clone

    def stream(self):
        out = []
        for doc in self._docs:
            data = doc.to_dict() or {}
            if all(op == "==" and data.get(f) == v for f, op, v in self._filters):
                out.append(doc)
        if self._limit is not None:
            out = out[: self._limit]
        return iter(out)


class _FakeFirestoreCollection(_FakeFirestoreQuery):
    def __init__(self, prefix: str, docs: list[_FakeFirestoreSnap]):
        super().__init__(docs)
        self._prefix = prefix

    def document(self, doc_id: str):
        path = f"{self._prefix}/{doc_id}"
        sub_prefix = path

        class _DocRef:
            def __init__(self, all_docs):
                self._all_docs = all_docs

            def get(self):
                for d in self._all_docs:
                    if d.reference.path == path:
                        return d
                return _FakeFirestoreSnap(doc_id, path, None)

            def collection(self, sub_name: str):
                full_sub = f"{sub_prefix}/{sub_name}"
                matching = [
                    d for d in self._all_docs if d.reference.path.startswith(full_sub + "/")
                ]
                return _FakeFirestoreCollection(full_sub, matching)

        return _DocRef(self._docs)


class _FakeFirestoreClient:
    def __init__(self, docs: list[_FakeFirestoreSnap]):
        self._docs = docs

    def collection(self, name: str):
        return _FakeFirestoreCollection(name, self._docs)

    def collection_group(self, name: str):
        matching = [
            d for d in self._docs if f"/{name}/" in d.reference.path
        ]
        return _FakeFirestoreQuery(matching)


def _sample_firebase_client():
    ts = datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc)
    return _FakeFirestoreClient(
        [
            _FakeFirestoreSnap(
                "uuid-dead-1",
                "outlets/42/transactions/uuid-dead-1",
                {
                    "localOrderID": "uuid-dead-1",
                    "outletID": 42,
                    "customerName": "Budi Rahasia",
                    "customerPhone": "08123456789",
                    "grandTotal": 150000,
                    "isSynced": False,
                    "isDeadLetter": True,
                    "syncAttempts": 3,
                    "lastSyncError": "HTTP 400: invalid voucher code",
                    "transactionDetailsJson": "[{\"huge\": true}]",
                    "createdAt": ts,
                },
            ),
            _FakeFirestoreSnap(
                "uuid-ok-2",
                "outlets/42/transactions/uuid-ok-2",
                {
                    "localOrderID": "uuid-ok-2",
                    "outletID": 42,
                    "isSynced": True,
                    "isDeadLetter": False,
                    "syncAttempts": 1,
                },
            ),
            _FakeFirestoreSnap(
                "q-fail-1",
                "outlets/99/transaction_queue/q-fail-1",
                {
                    "offlineTransactionUuid": "q-fail-1",
                    "orderUuid": "uuid-order-99",
                    "totalAmount": 75000,
                    "isSynced": False,
                    "retryCount": 2,
                    "createdAt": ts,
                },
            ),
        ]
    )


def test_firebase_sync_tool_modes_redaction_and_validation():
    client = _sample_firebase_client()

    # Default "all" mode returns dead letters + unsynced transaction_queue, PII redacted, blobs omitted.
    all_out = json.loads(
        fetch_firebase_sync_logs(
            mode="all",
            project_id="your-gcp-project",
            database="(default)",
            client=client,
        )
    )
    assert all_out["ok"] is True
    assert all_out["project_id"] == "your-gcp-project"
    assert all_out["database"] == "(default)"
    assert all_out["counts"] == {"dead_letters": 1, "transaction_queue": 1}
    assert all_out["count"] == 2
    dead_entry = all_out["entries"][0]
    assert dead_entry["doc_id"] == "uuid-dead-1"
    assert dead_entry["customerName"] == "[redacted]"
    assert dead_entry["customerPhone"] == "[redacted]"
    assert "transactionDetailsJson" not in dead_entry
    assert "HTTP 400" in dead_entry["lastSyncError"]

    # Scoped by outlet_id=42 only returns outlet 42 dead letters (excludes outlet 99 queue).
    outlet_out = json.loads(
        fetch_firebase_sync_logs(mode="all", outlet_id="42", client=client)
    )
    assert outlet_out["ok"] is True
    assert outlet_out["counts"] == {"dead_letters": 1, "transaction_queue": 0}

    # Order lookup by UUID across collection groups.
    order_out = json.loads(
        fetch_firebase_sync_logs(mode="order", order_id="uuid-order-99", client=client)
    )
    assert order_out["ok"] is True
    assert order_out["count"] == 1
    assert order_out["entries"][0]["collection"] == "transaction_queue"

    # Validation rejects unsafe outlet_id / bad mode / missing order_id.
    assert json.loads(fetch_firebase_sync_logs(mode="drop", client=client))["ok"] is False
    assert json.loads(fetch_firebase_sync_logs(outlet_id="../etc", client=client))["ok"] is False
    assert json.loads(fetch_firebase_sync_logs(mode="order", client=client))["ok"] is False


def test_firebase_project_id_fallback_and_tool_wrapper(tmp_path):
    from agent.approvals import ApprovalStore
    from agent.tools import ToolContext, dispatch_tool

    # Fallback order: firebase_project_id -> gcp_logging_project_id -> gcp_project_id.
    assert resolve_firebase_project_id(
        Settings(firebase_project_id="fb-proj", gcp_logging_project_id="log-proj", gcp_project_id="gcp-proj")
    ) == "fb-proj"
    assert resolve_firebase_project_id(
        Settings(firebase_project_id="", gcp_logging_project_id="log-proj", gcp_project_id="gcp-proj")
    ) == "log-proj"
    assert resolve_firebase_project_id(
        Settings(firebase_project_id="", gcp_logging_project_id="", gcp_project_id="gcp-proj")
    ) == "gcp-proj"

    settings = Settings(firebase_project_id="your-gcp-project", firebase_firestore_database="(default)")
    tool = build_firebase_sync_tool(settings, client=_sample_firebase_client())
    res = json.loads(tool._run(mode="dead_letters"))
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["project_id"] == "your-gcp-project"

    # Direct free-tier tool dispatch works outside CrewAI too.
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    ctx = ToolContext(settings, store, firebase_client=_sample_firebase_client())
    dispatched = dispatch_tool("check_firebase_sync", {"mode": "transaction_queue"}, ctx, "U1", "C1")
    assert dispatched["ok"] is True
    assert dispatched["count"] == 1
    assert dispatched["entries"][0]["doc_id"] == "q-fail-1"
