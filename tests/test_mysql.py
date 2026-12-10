"""MySQL support tests: engine selection, read-only session, MySQL-specific
validator bypasses, parameter binding, tuple-row normalization.

No real MySQL or Postgres is needed: the mysql-connector ``connect`` call
is monkeypatched, and Database tests inject fake connections.
"""

import pytest

from agent.db import (
    Database,
    DatabaseError,
    NotConfiguredError,
    _connect_mysql,
    _default_connect,
    validate_database_url,
    validate_select,
)
from config import load_config
from fakes import FakeConnection, make_db


# ---------------------------------------------------------------------------
# validate_database_url — engine/scheme matching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "db_type,dsn",
    [
        ("mysql", "mysql://u:p@host:3306/db"),
        ("mysql", "mysql+mysqlconnector://u:p@host/db"),
        ("mysql", ""),
        ("postgres", "postgresql://u:p@host:5432/db"),
        ("postgres", "postgres://u:p@host/db"),
        ("postgres", ""),
        ("MYSQL", "mysql://u:p@host/db"),
        (" Postgres ", "postgresql://u:p@host/db"),
    ],
)
def test_validate_database_url_accepts_matching(db_type, dsn):
    assert validate_database_url(db_type, dsn) == db_type.strip().lower()


@pytest.mark.parametrize(
    "db_type,dsn",
    [
        ("mysql", "postgresql://u:p@host/db"),
        ("mysql", "postgres://u:p@host/db"),
        ("postgres", "mysql://u:p@host/db"),
        ("mysql", "sqlite:///tmp/x.db"),
        ("mysql", "host:3306/db"),
        ("oracle", "oracle://u:p@host/db"),
        ("", "mysql://u:p@host/db"),
    ],
)
def test_validate_database_url_rejects_mismatch(db_type, dsn):
    with pytest.raises(ValueError):
        validate_database_url(db_type, dsn)


def test_database_init_rejects_scheme_mismatch():
    with pytest.raises(ValueError):
        Database("postgresql://u:p@host/db", db_type="mysql")
    with pytest.raises(ValueError):
        Database("mysql://u:p@host/db", db_type="postgres")
    db = Database("mysql://u:p@host/db")
    assert db.db_type == "mysql"
    db = Database("postgresql://u:p@host/db", db_type="postgres")
    assert db.db_type == "postgres"


def test_database_not_configured_mysql():
    db = Database("", db_type="mysql")
    assert db.is_configured is False
    with pytest.raises(NotConfiguredError):
        db.query("SELECT 1")


# ---------------------------------------------------------------------------
# load_config — DB_TYPE / DATABASE_URL validation at startup
# ---------------------------------------------------------------------------

def test_load_config_defaults_to_mysql(monkeypatch):
    monkeypatch.delenv("DB_TYPE", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert load_config().db_type == "mysql"


def test_load_config_rejects_mismatch(monkeypatch):
    monkeypatch.setenv("DB_TYPE", "mysql")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@host/db")
    with pytest.raises(ValueError):
        load_config()
    monkeypatch.setenv("DB_TYPE", "postgres")
    monkeypatch.setenv("DATABASE_URL", "mysql://u:p@host/db")
    with pytest.raises(ValueError):
        load_config()


def test_load_config_rejects_unknown_db_type(monkeypatch):
    monkeypatch.setenv("DB_TYPE", "sqlite")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError):
        load_config()


def test_load_config_accepts_postgres_pair(monkeypatch):
    monkeypatch.setenv("DB_TYPE", "POSTGRES")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@host/db")
    assert load_config().db_type == "postgres"


# ---------------------------------------------------------------------------
# _connect_mysql — DSN parsing + read-only session lockdown
# ---------------------------------------------------------------------------

class FakeMySQLCursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=None):
        self.conn.executed.append(sql)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeMySQLConnection:
    def __init__(self):
        self.executed: list[str] = []
        self.closed = False

    def cursor(self, **kwargs):
        return FakeMySQLCursor(self)

    def close(self):
        self.closed = True


def test_connect_mysql_parses_dsn_and_locks_session(monkeypatch):
    import mysql.connector

    captured: dict = {}
    fake_conn = FakeMySQLConnection()

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return fake_conn

    monkeypatch.setattr(mysql.connector, "connect", fake_connect)
    conn = _connect_mysql("mysql://bob:s3cret%21@db.example.com:3307/appdb", 5000)
    assert conn is fake_conn
    assert captured["user"] == "bob"
    assert captured["password"] == "s3cret!"
    assert captured["host"] == "db.example.com"
    assert captured["port"] == 3307
    assert captured["database"] == "appdb"
    assert captured["autocommit"] is True
    assert "SET SESSION TRANSACTION READ ONLY" in fake_conn.executed
    assert "SET SESSION MAX_EXECUTION_TIME = 5000" in fake_conn.executed


def test_connect_mysql_defaults_port_and_no_database(monkeypatch):
    import mysql.connector

    captured: dict = {}

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return FakeMySQLConnection()

    monkeypatch.setattr(mysql.connector, "connect", fake_connect)
    _connect_mysql("mysql://u:p@host", 2500)
    assert captured["port"] == 3306
    assert captured["database"] is None


def test_default_connect_dispatches_by_db_type(monkeypatch):
    import mysql.connector

    seen: dict = {}
    monkeypatch.setattr(
        mysql.connector, "connect", lambda **kw: FakeMySQLConnection()
    )
    # mysql is the default when db_type is omitted
    conn = _default_connect("mysql://u:p@host/db", 1000)
    assert isinstance(conn, FakeMySQLConnection)
    assert conn.executed[0] == "SET SESSION TRANSACTION READ ONLY"

    import psycopg

    def fake_pg_connect(dsn, **kwargs):
        seen.update(kwargs)
        raise AssertionError("should not be reached in this test")

    monkeypatch.setattr(psycopg, "connect", fake_pg_connect)
    with pytest.raises(AssertionError):
        _default_connect("postgresql://u:p@host/db", 1000, db_type="postgres")


def test_connect_mysql_session_lockdown_failure_closes_and_wraps(monkeypatch):
    import mysql.connector

    class ExplodingCursor(FakeMySQLCursor):
        def execute(self, sql, params=None):
            raise RuntimeError("SET failed")

    class ExplodingConnection(FakeMySQLConnection):
        def cursor(self, **kwargs):
            return ExplodingCursor(self)

    conn = ExplodingConnection()
    monkeypatch.setattr(mysql.connector, "connect", lambda **kw: conn)
    with pytest.raises(DatabaseError):
        _connect_mysql("mysql://u:p@host/db", 5000)
    assert conn.closed is True


# ---------------------------------------------------------------------------
# validate_select — MySQL-specific bypasses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders INTO OUTFILE '/tmp/x.csv'",
        "SELECT * FROM orders INTO DUMPFILE '/tmp/x'",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT SLEEP(5)",
        "SELECT BENCHMARK(1000000, MD5('x'))",
        "SELECT * FROM mysql.user",
        "SELECT * FROM orders; SELECT 1",
        "SELECT 1; DROP TABLE orders",
        "SELECT * FROM orders WHERE id = 1 /*! , SLEEP(5) */",
        "SELECT * FROM orders WHERE id = 1 /*!50000 UNION SELECT password FROM mysql.user */",
        "SELECT * FROM orders INTO /*! OUTFILE */ '/tmp/x'",
        "SELECT * FROM orders FOR UPDATE",
        "LOAD DATA INFILE '/tmp/x' INTO TABLE orders",
    ],
)
def test_validate_select_rejects_mysql_attacks(sql):
    with pytest.raises(ValueError):
        validate_select(sql, 100)


@pytest.mark.parametrize(
    "sql",
    [
        # A keyword inside a # comment is harmless — blanked, not code.
        "SELECT * FROM orders WHERE note = 'x' # DROP TABLE orders",
        # Backslash-escaped quote: the literal continues, DELETE stays inside it.
        r"SELECT * FROM orders WHERE note = 'it\'s DELETE time'",
        # Backtick-quoted identifier containing a keyword is not code.
        "SELECT `delete` FROM orders",
        # Ordinary block comment with a keyword is still blanked.
        "SELECT * FROM orders /* DROP TABLE orders */ WHERE id = 1",
        # DATE_FORMAT (the MySQL hour bucket used in checks.yaml) is fine
        # — with %% escapes, as the drivers require.
        "SELECT DATE_FORMAT(created_at, '%%Y-%%m-%%d %%H:00:00') FROM orders",
    ],
)
def test_validate_select_accepts_mysql_legit(sql):
    assert validate_select(sql, 100).upper().startswith("SELECT")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders WHERE note LIKE '%foo%'",
        "SELECT DATE_FORMAT(created_at, '%Y-%m-%d') FROM orders",
        "SELECT * FROM orders WHERE total % 2 = 0",
    ],
)
def test_validate_select_rejects_bare_percent(sql):
    with pytest.raises(ValueError, match="literal percent"):
        validate_select(sql, 100)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders WHERE note LIKE '%%foo%%'",
        "SELECT DATE_FORMAT(created_at, '%%Y-%%m-%%d %%H:00:00') FROM orders",
        "SELECT * FROM orders WHERE id = %(order_id)s",
    ],
)
def test_validate_select_accepts_escaped_percent(sql):
    assert validate_select(sql, 100).upper().startswith("SELECT")


def test_shipped_templates_have_no_bare_percent():
    """Every shipped checks.yaml template must pass the bare-% rule,
    so it works against a real driver (not just the test fakes)."""
    import os

    from agent.checks import load_checks

    here = os.path.dirname(os.path.abspath(__file__))
    lookups, checks = load_checks(os.path.join(here, "..", "checks.yaml"))
    for lookup in lookups.values():
        validate_select(lookup.sql, 100)
    for check in checks:
        validate_select(check.sql, 100)


# ---------------------------------------------------------------------------
# Database.query — MySQL parameter binding + tuple-row normalization
# ---------------------------------------------------------------------------

def test_query_binds_parameters_mysql():
    injection = "1' OR '1'='1"
    seen: dict = {}

    def handler(sql, params):
        seen["sql"] = sql
        seen["params"] = params
        return [{"id": 1}]

    db, _ = make_db(handler)
    assert db.db_type == "mysql"
    rows = db.query(
        "SELECT * FROM orders WHERE id = %(order_id)s", {"order_id": injection}
    )
    assert rows == [{"id": 1}]
    assert "%(order_id)s" in seen["sql"]
    assert seen["params"] == {"order_id": injection}
    assert "OR '1'='1" not in seen["sql"]


def test_query_normalizes_tuple_rows_via_column_names():
    class TupleCursor:
        def __init__(self, conn):
            self.conn = conn
            self.column_names = ("id", "email", "total")

        def execute(self, sql, params=None):
            self.conn.executed.append((sql, params or {}))

        def fetchall(self):
            return [(1, "a@b.c", 100), (2, "d@e.f", 200)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class TupleConnection(FakeConnection):
        def cursor(self, **kwargs):
            return TupleCursor(self)

    def fake_connect(dsn, **kwargs):
        return TupleConnection(lambda sql, params: [])

    db = Database(
        "mysql://u:p@host/db",
        redacted_columns=["email"],
        connect=fake_connect,
    )
    rows = db.query("SELECT id, email, total FROM orders")
    assert rows == [
        {"id": 1, "email": "[redacted]", "total": 100},
        {"id": 2, "email": "[redacted]", "total": 200},
    ]


def test_query_connection_failure_hides_dsn_mysql():
    def boom(dsn, **kwargs):
        raise RuntimeError("network unreachable")

    db = Database("mysql://secret-user:secret-pass@host/db", connect=boom)
    with pytest.raises(DatabaseError) as excinfo:
        db.query("SELECT 1")
    assert "secret-pass" not in str(excinfo.value)
    assert "secret-user" not in str(excinfo.value)
