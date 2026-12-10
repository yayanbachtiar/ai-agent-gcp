"""Read-only database tests: validation, parameterization, limits, redaction.

No real Postgres is needed: tests inject a fake ``connect`` callable into
``Database`` (or a stub object with a ``query`` method for the tools).
"""

import pytest

from agent.db import (
    Database,
    DatabaseError,
    NotConfiguredError,
    redact_rows,
    validate_select,
)
from fakes import make_db


# ---------------------------------------------------------------------------
# validate_select
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM orders WHERE id = %(order_id)s",
        "select * from orders limit 10",
        "  SELECT 1",
        "WITH recent AS (SELECT * FROM orders) SELECT * FROM recent",
    ],
)
def test_validate_select_accepts_plain_selects(sql):
    assert "SELECT" in validate_select(sql, 100).upper()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO orders VALUES (1)",
        "UPDATE orders SET status = 'x'",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "ALTER TABLE orders ADD COLUMN x INT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE orders",
        "COPY orders TO '/tmp/x.csv'",
        "GRANT SELECT ON orders TO public",
        "VACUUM orders",
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * INTO new_table FROM orders",
        "SELECT * FROM orders FOR UPDATE",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM information_schema.tables",
        "SELECT pg_sleep(5)",
        "WITH x AS (SELECT 1) INSERT INTO orders SELECT * FROM x",
    ],
)
def test_validate_select_rejects_writes_ddl_and_catalogs(sql):
    with pytest.raises(ValueError):
        validate_select(sql, 100)


def test_validate_select_ignores_keywords_inside_string_literals():
    # "delete" inside a string literal must not trigger a rejection.
    sql = "SELECT * FROM orders WHERE note = 'please delete this note'"
    assert validate_select(sql, 100).startswith("SELECT")


def test_validate_select_appends_and_caps_limit():
    assert validate_select("SELECT * FROM orders", 100).endswith(" LIMIT 100")
    assert validate_select("SELECT * FROM orders LIMIT 10", 100).endswith("LIMIT 10")
    capped = validate_select("SELECT * FROM orders LIMIT 1000", 100)
    assert capped.endswith("LIMIT 100")
    with pytest.raises(ValueError):
        validate_select("SELECT * FROM orders LIMIT ALL", 100)


def test_validate_select_rejects_empty_and_non_select():
    with pytest.raises(ValueError):
        validate_select("", 100)
    with pytest.raises(ValueError):
        validate_select("EXPLAIN SELECT 1", 100)


# ---------------------------------------------------------------------------
# Database.query — parameterization, limits, redaction, errors
# ---------------------------------------------------------------------------

def test_query_binds_parameters_instead_of_interpolating():
    injection = "1' OR '1'='1"
    seen: dict = {}

    def handler(sql, params):
        seen["sql"] = sql
        seen["params"] = params
        return [{"id": 1}]

    db, _ = make_db(handler)
    rows = db.query(
        "SELECT * FROM orders WHERE id = %(order_id)s", {"order_id": injection}
    )
    assert rows == [{"id": 1}]
    assert "%(order_id)s" in seen["sql"]
    assert seen["params"] == {"order_id": injection}
    assert "OR '1'='1" not in seen["sql"]


def test_query_enforces_max_rows_and_redacts():
    rows_in = [
        {"id": i, "email": f"user{i}@example.com", "total": 10}
        for i in range(150)
    ]
    db, _ = make_db(lambda sql, params: rows_in, max_rows=100,
                    redacted_columns=["email"])
    rows = db.query("SELECT * FROM orders")
    assert len(rows) == 100
    assert all(row["email"] == "[redacted]" for row in rows)
    assert rows[0]["id"] == 0


def test_redact_rows_case_insensitive_and_substring():
    rows = redact_rows(
        [{"ID": 1, "customer_email": "a@b.c", "Phone": "0812", "total": 5}],
        ["email", "phone"],
    )
    assert rows[0]["customer_email"] == "[redacted]"
    assert rows[0]["Phone"] == "[redacted]"
    assert rows[0]["total"] == 5
    assert rows[0]["ID"] == 1


def test_default_connect_is_read_only(monkeypatch):
    import psycopg

    captured: dict = {}

    class StubConn:
        def cursor(self, **kwargs):
            raise AssertionError("should not be called in this test")

        def close(self):
            pass

    def fake_pg_connect(dsn, **kwargs):
        captured.update(kwargs)
        captured["dsn"] = dsn
        return StubConn()

    monkeypatch.setattr(psycopg, "connect", fake_pg_connect)
    from agent.db import _default_connect

    _default_connect("postgresql://u:p@host/db", 5000, db_type="postgres")
    assert captured["read_only"] is True
    assert captured["autocommit"] is True
    assert "statement_timeout=5000" in captured["options"]
    assert "default_transaction_read_only=on" in captured["options"]


def test_database_not_configured():
    db = Database("")
    assert db.is_configured is False
    with pytest.raises(NotConfiguredError):
        db.query("SELECT 1")


def test_connection_failure_is_wrapped_without_dsn():
    def boom(dsn, **kwargs):
        raise RuntimeError("network unreachable")

    db = Database("mysql://secret-user:secret-pass@host/db", connect=boom)
    with pytest.raises(DatabaseError) as excinfo:
        db.query("SELECT 1")
    assert "secret-pass" not in str(excinfo.value)
    assert "secret-user" not in str(excinfo.value)


def test_query_failure_is_wrapped():
    def handler(sql, params):
        raise RuntimeError("column does not exist")

    db, _ = make_db(handler)
    with pytest.raises(DatabaseError):
        db.query("SELECT nope FROM orders")
