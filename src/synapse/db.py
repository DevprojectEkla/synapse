"""Database connection helpers and schema initialization.

Uses psycopg3 with the pgvector adapter so that Python ``list[float]`` values
bind to Postgres ``vector`` columns. :func:`init_db` creates the full schema
and is safe to run repeatedly.
"""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from .config import get_settings

# Exact, idempotent schema. See plan.md — do not reorder the statements.
_INIT_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;  -- gen_random_uuid()

CREATE TABLE IF NOT EXISTS notes (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    type text NOT NULL CHECK (type IN
        ('decision','procedure','gotcha','glossary','relation','bug_resolution','fact')),
    title text NOT NULL,
    content text NOT NULL,
    repos text[] NOT NULL DEFAULT '{}',
    tags  text[] NOT NULL DEFAULT '{}',
    status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','deprecated','archived')),
    confidence smallint NOT NULL DEFAULT 3 CHECK (confidence BETWEEN 1 AND 5),
    source text NOT NULL DEFAULT 'kiro-session',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    last_verified_at timestamptz,
    supersedes uuid REFERENCES notes(id),
    embedding vector(768)
);

CREATE TABLE IF NOT EXISTS note_links (
    from_note uuid NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    to_note   uuid NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    relation  text NOT NULL,
    PRIMARY KEY (from_note, to_note, relation)
);

CREATE INDEX IF NOT EXISTS notes_embedding_hnsw
    ON notes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS notes_repos_gin ON notes USING gin (repos);
CREATE INDEX IF NOT EXISTS notes_tags_gin  ON notes USING gin (tags);
"""


def _raw_connect() -> psycopg.Connection:
    """Open a psycopg3 connection without registering the pgvector adapter.

    Used by :func:`init_db`, which must run before the ``vector`` extension
    (and therefore the ``vector`` type) necessarily exists.

    Raises:
        RuntimeError: if the database cannot be reached, with a hint to start
            the Docker container.
    """
    settings = get_settings()
    try:
        return psycopg.connect(settings.dsn)
    except psycopg.OperationalError as exc:
        raise RuntimeError(
            f"Could not connect to Postgres at {settings.db_host}:{settings.db_port}. "
            "Start the database with `docker compose up -d` and confirm host "
            "port 5433 is reachable."
        ) from exc


def connect() -> psycopg.Connection:
    """Open a psycopg3 connection and register the pgvector adapter.

    Requires the ``vector`` extension to already exist (run :func:`init_db`
    first). Raises:
        RuntimeError: if the database cannot be reached, with a hint to start
            the Docker container.
    """
    conn = _raw_connect()
    register_vector(conn)
    return conn


def init_db(conn: psycopg.Connection | None = None) -> None:
    """Create the synapse schema if it does not already exist.

    Runs the full DDL in a single transaction. Idempotent: every statement
    uses ``IF NOT EXISTS`` so repeated calls are no-ops. The connection does
    not register the pgvector adapter, since the ``vector`` type may not exist
    until this function creates the extension.

    Args:
        conn: an existing connection to use; if ``None`` a new one is opened
            (and closed) via a plain connection.
    """
    own_conn = conn is None
    conn = conn or _raw_connect()
    try:
        with conn.transaction():
            conn.execute(_INIT_SQL)
    finally:
        if own_conn:
            conn.close()
