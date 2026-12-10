"""Shared fakes for DB tests (not a test module itself).

Import with ``from fakes import FakeConnection, make_db`` — pytest puts
the tests/ directory on sys.path (no __init__.py in this folder).
"""

from agent.db import Database


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows: list[dict] = []

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params or {}))
        self._rows = self.conn.handler(sql, params or {})

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeConnection:
    def __init__(self, handler):
        self.handler = handler
        self.executed: list[tuple] = []
        self.closed = False

    def cursor(self, **kwargs):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def make_db(handler, **kwargs):
    """Build a Database whose connect() returns a FakeConnection.

    Returns ``(db, record)`` where ``record`` captures the DSN and the
    kwargs the Database passed to connect().
    """
    record: dict = {}

    def fake_connect(dsn, **connect_kwargs):
        record["dsn"] = dsn
        record["kwargs"] = connect_kwargs
        return FakeConnection(handler)

    db = Database("mysql://u:p@host/db", connect=fake_connect, **kwargs)
    return db, record
