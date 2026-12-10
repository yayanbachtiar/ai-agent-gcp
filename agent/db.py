"""Read-only database access for order lookups and fraud checks.

Two engines, one safety model — **MySQL is the default** (``DB_TYPE=mysql``),
PostgreSQL stays available as ``DB_TYPE=postgres``. ``DATABASE_URL`` must
use the scheme matching ``DB_TYPE`` (``mysql://`` / ``postgresql://``);
a mismatch fails loudly at startup.

Safety model — defense in depth, because SQL here is driven by text from
a client Slack channel:

1. **Validation first**: only a single ``SELECT`` (or ``WITH ... SELECT``)
   is accepted. Anything else — INSERT/UPDATE/DELETE/DDL/DROP/COPY,
   multiple statements, semicolons, ``SELECT ... INTO``, ``FOR UPDATE`` —
   is rejected *before* it reaches the database. MySQL-specific escapes
   are closed too: ``INTO OUTFILE``/``DUMPFILE``, ``LOAD_FILE()``,
   ``SLEEP()``/``BENCHMARK()``, access to the ``mysql`` system schema,
   and ``/*! ... */`` executable comments (their content is scanned as
   code, not blanked as a comment).
2. **Read-only connection**: MySQL gets ``SET SESSION TRANSACTION READ
   ONLY`` + ``SET SESSION MAX_EXECUTION_TIME``; Postgres gets
   ``read_only=True`` plus ``default_transaction_read_only=on`` and a
   statement timeout — so even a bug in validation cannot write.
3. **Bound parameters only**: every value is passed as a bound parameter
   (``%(name)s`` — both drivers use pyformat placeholders). User input is
   never interpolated into SQL, so SQL injection from the client channel
   is impossible by construction.
4. **Row LIMIT always enforced** (appended when missing, capped when too big).
5. **PII redaction**: configured columns are replaced with ``[redacted]``
   before any row leaves this module for Slack.
6. **No secrets in errors**: connection/query failures are wrapped in
   :class:`DatabaseError` whose message never contains the DSN.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class DatabaseError(RuntimeError):
    """A database problem, safe to show to the operator (never contains the DSN)."""


class NotConfiguredError(DatabaseError):
    """Raised when DATABASE_URL is not set."""


# ---------------------------------------------------------------------------
# Engine selection + DATABASE_URL scheme validation
# ---------------------------------------------------------------------------

# Schemes accepted per engine (checked against DATABASE_URL at startup and
# again when a Database is built).
_DB_SCHEMES = {
    "mysql": ("mysql://", "mysql+mysqlconnector://"),
    "postgres": ("postgresql://", "postgres://"),
}


def validate_database_url(db_type: str, dsn: str) -> str:
    """Validate that *db_type* is known and *dsn* uses a matching scheme.

    Returns the normalized db_type. An empty DSN is valid (database simply
    not configured). Raises :class:`ValueError` on an unknown engine or a
    scheme/engine mismatch.
    """
    db_type = (db_type or "").strip().lower()
    if db_type not in _DB_SCHEMES:
        raise ValueError(
            f"unknown DB_TYPE {db_type!r} (must be 'mysql' or 'postgres')"
        )
    if not dsn:
        return db_type
    scheme = dsn.split("://", 1)[0].lower() if "://" in dsn else ""
    expected = [s[: -len("://")] for s in _DB_SCHEMES[db_type]]
    if scheme not in expected:
        raise ValueError(
            f"DATABASE_URL scheme {scheme + '://' if scheme else '(none)'!r} "
            f"does not match DB_TYPE {db_type!r} "
            f"(expected one of {sorted(_DB_SCHEMES[db_type])})"
        )
    return db_type


# ---------------------------------------------------------------------------
# SELECT-only validation
# ---------------------------------------------------------------------------

# Keywords that must never appear (as whole words) in an accepted query.
# Checked against the query with string literals, quoted identifiers and
# comments blanked out, so a word inside e.g. 'please delete this note'
# does not trigger a false rejection.
_FORBIDDEN_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE",
    "COPY", "GRANT", "REVOKE", "VACUUM", "ANALYZE", "CALL", "DO",
    "EXECUTE", "PREPARE", "DEALLOCATE", "COMMENT", "INTO", "LOCK",
    "LISTEN", "NOTIFY", "SET", "SHOW", "RESET", "DISCARD", "START",
    "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "CLUSTER", "REINDEX",
    "REFRESH", "SECURITY", "LOAD_FILE", "OUTFILE", "DUMPFILE", "LOAD",
    "HANDLER", "INSTALL", "UNINSTALL", "SHUTDOWN",
)
_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE
)
_FOR_UPDATE_RE = re.compile(r"\bFOR\s+(UPDATE|SHARE|NO\s+KEY\s+UPDATE)\b", re.IGNORECASE)
# Direct access to system catalogs / dangerous functions is never needed
# for order lookups (Postgres catalogs, MySQL system schema + functions
# used for file access or time-based exfiltration).
_CATALOG_RE = re.compile(
    r"\b(pg_[a-zA-Z_][a-zA-Z0-9_]*|information_schema|pg_sleep|dblink|current_setting"
    r"|load_file|sleep|benchmark)\b",
    re.IGNORECASE,
)
_MYSQL_SCHEMA_RE = re.compile(r"\bmysql\s*\.\s*[a-zA-Z_]", re.IGNORECASE)
# A '%' is only legal as part of a placeholder (``%(name)s``, ``%s`` /
# ``%b`` / ``%t``) or as an escaped literal ``%%``. Anything else is a
# bare percent that breaks both drivers' pyformat parsing. Checked
# against the RAW sql — a % inside a string literal (e.g. DATE_FORMAT)
# reaches the driver too. Implementation: strip the legal sequences,
# then any '%' left is bare.
_VALID_PERCENT_RE = re.compile(r"%%|%\([^)]+\)s|%[sbt]", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)
_LIMIT_ANY_RE = re.compile(r"\bLIMIT\b", re.IGNORECASE)


def _blank_literals(sql: str) -> str:
    """Return *sql* with string literals, quoted identifiers and comments
    replaced by spaces (length preserved, so positions still line up).

    MySQL rules are honored alongside Postgres ones:
    - ``'...'`` strings: ``''`` and ``\\'`` are escapes, not terminators.
    - ``"..."`` strings/identifiers and backtick `` `...` `` identifiers
      (`` `` `` is an escaped backtick).
    - ``--`` and ``#`` line comments, ``/* ... */`` block comments.
    - ``/*! ... */`` is a MySQL *executable* comment: its content runs,
      so it is scanned as code, NOT blanked as a comment.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":  # single-quoted string; '' and \' are escapes
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == '"':  # double-quoted string / identifier
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if sql[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "`":  # MySQL backtick-quoted identifier; `` is an escape
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "`":
                    if i + 1 < n and sql[i + 1] == "`":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":  # -- line comment
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "#":  # MySQL # line comment
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            if i + 2 < n and sql[i + 2] == "!":
                # MySQL executable comment /*! ... */ — content EXECUTES,
                # so scan it as code instead of blanking it.
                out.append("/")
                out.append("*")
                i += 2
                continue
            out.append("  ")
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                out.append(" ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _enforce_limit(sql: str, max_rows: int) -> str:
    """Append ``LIMIT max_rows`` when missing; cap an existing LIMIT."""
    match = _LIMIT_RE.search(sql)
    if match:
        if int(match.group(1)) > max_rows:
            return sql[: match.start(1)] + str(max_rows) + sql[match.end(1):]
        return sql
    if _LIMIT_ANY_RE.search(sql):
        # LIMIT ALL or LIMIT <parameter> — refuse rather than guess.
        raise ValueError("LIMIT without a numeric value is not allowed")
    return sql.rstrip() + f" LIMIT {max_rows}"


def validate_select(sql: str, max_rows: int) -> str:
    """Validate that *sql* is a single safe SELECT and enforce the row limit.

    Returns the (possibly LIMIT-augmented) SQL. Raises :class:`ValueError`
    for anything that is not a single read-only SELECT.
    """
    if not sql or not sql.strip():
        raise ValueError("empty SQL")
    if ";" in sql:
        # A semicolon means a statement terminator / second statement.
        # Legitimate single SELECTs in this project never need one.
        raise ValueError("semicolons are not allowed (single statement only)")
    stripped = sql.strip()
    if not re.match(r"(?i)^(SELECT|WITH)\b", stripped):
        raise ValueError("only SELECT (or WITH ... SELECT) statements are allowed")
    blanked = _blank_literals(sql)
    forbidden = _FORBIDDEN_RE.search(blanked)
    if forbidden:
        raise ValueError(f"forbidden keyword in SQL: {forbidden.group(1).upper()}")
    if _FOR_UPDATE_RE.search(blanked):
        raise ValueError("FOR UPDATE / FOR SHARE is not allowed (read-only)")
    if _CATALOG_RE.search(blanked):
        raise ValueError("access to system catalogs is not allowed")
    if _MYSQL_SCHEMA_RE.search(blanked):
        raise ValueError("access to the mysql system schema is not allowed")
    if "%" in _VALID_PERCENT_RE.sub("", sql):
        raise ValueError(
            "bare '%' in SQL — use '%%' for a literal percent sign "
            "(both drivers use pyformat placeholders)"
        )
    return _enforce_limit(stripped, max_rows)


# ---------------------------------------------------------------------------
# PII redaction
# ---------------------------------------------------------------------------

REDACTED_VALUE = "[redacted]"


def redact_rows(rows: list[dict], redacted_columns: list[str]) -> list[dict]:
    """Return copies of *rows* with configured columns replaced.

    Column matching is case-insensitive. A column is redacted when its name
    matches an entry exactly, or when an entry is a substring of the name
    (so ``email`` also covers ``customer_email``).
    """
    if not redacted_columns:
        return [dict(row) for row in rows]
    needles = [c.strip().lower() for c in redacted_columns if c.strip()]
    redacted: list[dict] = []
    for row in rows:
        copy = dict(row)
        for key in list(copy):
            lowered = key.lower()
            if any(needle in lowered for needle in needles):
                copy[key] = REDACTED_VALUE
        redacted.append(copy)
    return redacted


# ---------------------------------------------------------------------------
# Read-only connections (one per engine; drivers imported lazily)
# ---------------------------------------------------------------------------

def _connect_postgres(dsn: str, statement_timeout_ms: int, **kwargs):
    """Open a read-only psycopg connection."""
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:  # pragma: no cover - psycopg is in requirements
        raise DatabaseError(
            "psycopg is not installed (pip install -r requirements.txt)"
        ) from exc
    options = (
        f"-c statement_timeout={statement_timeout_ms} "
        "-c default_transaction_read_only=on"
    )
    return psycopg.connect(
        dsn,
        read_only=True,
        autocommit=True,
        options=options,
        row_factory=dict_row,
        **kwargs,
    )


def _connect_mysql(dsn: str, statement_timeout_ms: int, **kwargs):
    """Open a read-only mysql-connector-python connection.

    The DSN (``mysql://user:pass@host:port/db``) is parsed — never passed
    to the driver as a string — and the session is locked down with
    ``SET SESSION TRANSACTION READ ONLY`` plus ``SET SESSION
    MAX_EXECUTION_TIME`` (MySQL 5.7.8+). ``autocommit=True`` so each
    SELECT runs in its own read-only transaction.
    """
    try:
        import mysql.connector
    except ImportError as exc:  # pragma: no cover - driver is in requirements
        raise DatabaseError(
            "mysql-connector-python is not installed "
            "(pip install -r requirements.txt)"
        ) from exc
    from urllib.parse import unquote, urlparse

    try:
        parsed = urlparse(dsn)
        conn = mysql.connector.connect(
            user=unquote(parsed.username or ""),
            password=unquote(parsed.password or ""),
            host=parsed.hostname or "localhost",
            port=parsed.port or 3306,
            database=unquote(parsed.path.lstrip("/")) or None,
            autocommit=True,
        )
    except Exception as exc:
        raise DatabaseError(f"could not connect to database: {exc}") from exc
    try:
        cur = conn.cursor()
        try:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute(
                f"SET SESSION MAX_EXECUTION_TIME = {int(statement_timeout_ms)}"
            )
        finally:
            cur.close()
    except Exception as exc:
        try:
            conn.close()
        except Exception:
            pass
        raise DatabaseError(f"could not lock down read-only session: {exc}") from exc
    return conn


def _default_connect(dsn: str, statement_timeout_ms: int = 5000, db_type: str = "mysql", **kwargs):
    """Open a read-only connection for *db_type* (``mysql`` default)."""
    db_type = validate_database_url(db_type, dsn)
    if db_type == "mysql":
        return _connect_mysql(dsn, statement_timeout_ms, **kwargs)
    return _connect_postgres(dsn, statement_timeout_ms, **kwargs)


class Database:
    """A read-only database connection for predefined queries.

    ``db_type`` is ``mysql`` (default) or ``postgres``; ``DATABASE_URL``
    must use the matching scheme. ``connect`` is injectable
    (``connect(dsn, **kwargs) -> connection``) so tests can use a fake
    connection without a real server.
    """

    def __init__(
        self,
        dsn: str,
        statement_timeout_ms: int = 5000,
        max_rows: int = 100,
        redacted_columns: list[str] | None = None,
        connect=None,
        db_type: str = "mysql",
    ):
        self._db_type = validate_database_url(db_type, dsn)
        self._dsn = dsn or ""
        self._timeout_ms = statement_timeout_ms
        self._max_rows = max_rows
        self._redacted_columns = list(redacted_columns or [])
        self._connect = connect or _default_connect

    @property
    def is_configured(self) -> bool:
        """True when a DSN is set (does not test the connection)."""
        return bool(self._dsn)

    @property
    def db_type(self) -> str:
        """The engine in use: 'mysql' or 'postgres'."""
        return self._db_type

    def query(self, sql: str, params: dict | None = None) -> list[dict]:
        """Run a validated SELECT with bound parameters; return redacted rows.

        Raises :class:`NotConfiguredError` when no DSN is set, or
        :class:`DatabaseError` for validation / connection / query failures.
        """
        if not self._dsn:
            raise NotConfiguredError(
                "database is not configured (DATABASE_URL is empty)"
            )
        safe_sql = validate_select(sql, self._max_rows)
        try:
            conn = self._connect(
                self._dsn,
                db_type=self._db_type,
                statement_timeout_ms=self._timeout_ms,
            )
        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseError(f"could not connect to database: {exc}") from exc
        try:
            with conn.cursor() as cur:
                cur.execute(safe_sql, params or {})
                rows = cur.fetchall()
                # mysql-connector returns tuples by default; normalize to
                # dicts with the cursor's column names (psycopg dict_row
                # and the test fakes already return dicts).
                if rows and not isinstance(rows[0], dict):
                    columns = getattr(cur, "column_names", None)
                    if columns is None:
                        columns = [f"col_{i}" for i in range(len(rows[0]))]
                    rows = [dict(zip(columns, row)) for row in rows]
        except Exception as exc:
            raise DatabaseError(f"query failed: {exc}") from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
        # Defense in depth: cap rows in Python too, then redact.
        return redact_rows(list(rows[: self._max_rows]), self._redacted_columns)

    def _run_internal_readonly(self, sql: str, params: dict | None = None) -> list[dict]:
        """Execute a hardcoded internal schema-inspection query (never user-supplied SQL)."""
        if not self._dsn:
            raise NotConfiguredError("database is not configured (DATABASE_URL is empty)")
        try:
            conn = self._connect(
                self._dsn,
                db_type=self._db_type,
                statement_timeout_ms=self._timeout_ms,
            )
        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseError(f"could not connect to database: {exc}") from exc
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params or {})
                rows = cur.fetchall()
                if rows and not isinstance(rows[0], dict):
                    columns = getattr(cur, "column_names", None)
                    if columns is None:
                        columns = [f"col_{i}" for i in range(len(rows[0]))]
                    rows = [dict(zip(columns, row)) for row in rows]
        except Exception as exc:
            raise DatabaseError(f"query failed: {exc}") from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return list(rows[: self._max_rows])

    def list_tables(self, limit: int = 50) -> list[str]:
        """Return table names in the current database/schema."""
        cap = max(1, min(int(limit or 50), 100))
        if self._db_type == "postgres":
            sql = (
                "SELECT table_name FROM information_schema.tables "
                f"WHERE table_schema = 'public' ORDER BY table_name LIMIT {cap}"
            )
        else:
            sql = (
                "SELECT table_name FROM information_schema.tables "
                f"WHERE table_schema = DATABASE() ORDER BY table_name LIMIT {cap}"
            )
        rows = self._run_internal_readonly(sql)
        out: list[str] = []
        for row in rows:
            val = row.get("table_name") or row.get("TABLE_NAME")
            if val:
                out.append(str(val))
        return out[:cap]

    def describe_table(self, table: str) -> list[dict]:
        """Return column metadata for a single validated table identifier."""
        clean_table = (table or "").strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$", clean_table):
            raise ValueError(f"invalid table name {table!r}")
        if self._db_type == "postgres":
            sql = (
                "SELECT column_name, data_type, is_nullable "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = %(table)s "
                "ORDER BY ordinal_position LIMIT 100"
            )
        else:
            sql = (
                "SELECT column_name, data_type, is_nullable "
                "FROM information_schema.columns "
                "WHERE table_schema = DATABASE() AND table_name = %(table)s "
                "ORDER BY ordinal_position LIMIT 100"
            )
        return self._run_internal_readonly(sql, {"table": clean_table})
