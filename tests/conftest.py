"""Shared pytest fixtures.

Integration tests run against a THROWAWAY database (never the live
``synapse-db``, which holds ~192 active notes). The ``throwaway_db`` fixture creates a fresh
database named ``synapse_test`` on the same server, runs ``init_db`` against
it, yields a connection, and drops it on teardown. Tests that need the DB are
skipped cleanly when the server is unreachable.
"""

from __future__ import annotations

import pytest

TEST_DB_NAME = "synapse_test"


@pytest.fixture()
def throwaway_db(monkeypatch):
    """Yield a pgvector-registered connection to a fresh throwaway database.

    Skips the test if the Postgres server cannot be reached.
    """
    import psycopg
    from pgvector.psycopg import register_vector

    from synapse import db
    from synapse.config import get_settings

    settings = get_settings()
    # Connect to the default 'synapse' db to (re)create the throwaway db.
    admin_dsn = (
        f"postgresql://{settings.db_user}:{settings.db_password}"
        f"@{settings.db_host}:{settings.db_port}/{settings.db_name}"
    )
    try:
        admin = psycopg.connect(admin_dsn, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres server not reachable (start `docker compose up -d`).")

    try:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB_NAME}")
    finally:
        admin.close()

    test_dsn = (
        f"postgresql://{settings.db_user}:{settings.db_password}"
        f"@{settings.db_host}:{settings.db_port}/{TEST_DB_NAME}"
    )

    # Point db helpers at the throwaway db for the duration of the test.
    def _raw_connect() -> psycopg.Connection:
        return psycopg.connect(test_dsn)

    def _connect() -> psycopg.Connection:
        conn = psycopg.connect(test_dsn)
        register_vector(conn)
        return conn

    monkeypatch.setattr(db, "_raw_connect", _raw_connect)
    monkeypatch.setattr(db, "connect", _connect)

    db.init_db()
    conn = _connect()
    try:
        yield conn
    finally:
        conn.close()
        admin = psycopg.connect(admin_dsn, autocommit=True)
        try:
            admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME} WITH (FORCE)")
        finally:
            admin.close()
