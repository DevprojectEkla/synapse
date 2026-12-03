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

-- ============================================================
-- Appended for file-index + note-freshness. ORDER IS SIGNIFICANT.
-- The whole string runs in one transaction, so every object a later
-- statement depends on must already exist when it runs:
--   1) extension + column (dependencies) FIRST
--   2) tables
--   3) indexes LAST (the trigram index depends on pg_trgm from step 1)
-- Never move the trigram index above CREATE EXTENSION pg_trgm — on a fresh DB
-- that raises "operator class gin_trgm_ops does not exist" and rolls back the
-- whole init-db transaction.
-- ============================================================

-- (1) dependencies first
CREATE EXTENSION IF NOT EXISTS pg_trgm;  -- gin_trgm_ops for memory_locate
ALTER TABLE notes ADD COLUMN IF NOT EXISTS last_verified_at timestamptz;
-- The space a note belongs to (see synapse.space). '' = unassigned (notes from before spaces):
-- `synapse assign-space` moves them into one.
ALTER TABLE notes ADD COLUMN IF NOT EXISTS space text NOT NULL DEFAULT '';

-- (2) tables
CREATE TABLE IF NOT EXISTS files (
    id           bigserial PRIMARY KEY,
    root         text NOT NULL,              -- normalized absolute root dir
    repo         text NOT NULL,              -- top-level subdir under root ('.' = root itself)
    rel_path     text NOT NULL,              -- path relative to root (POSIX separators)
    abs_path     text NOT NULL,              -- normalized absolute path
    content_hash text NOT NULL,              -- sha256 hex of file bytes
    size         bigint NOT NULL,
    mtime        double precision NOT NULL,  -- st_mtime (epoch seconds, sub-second)
    indexed_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (root, rel_path)
);

CREATE TABLE IF NOT EXISTS note_sources (
    id           bigserial PRIMARY KEY,
    note_id      uuid NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    repo         text NOT NULL,
    rel_path     text NOT NULL,
    content_hash text,                       -- NULL = resolvable-later (not yet indexed)
    hashed_at    timestamptz,                -- NULL when content_hash is NULL
    UNIQUE (note_id, repo, rel_path)
);

-- (3) indexes last (trigram index is intentionally the final statement)
CREATE INDEX IF NOT EXISTS files_repo_idx        ON files (repo);
CREATE INDEX IF NOT EXISTS files_repo_rel_idx    ON files (repo, rel_path);
CREATE INDEX IF NOT EXISTS files_abs_idx         ON files (abs_path);
CREATE INDEX IF NOT EXISTS note_sources_note_idx ON note_sources (note_id);
CREATE INDEX IF NOT EXISTS note_sources_file_idx ON note_sources (repo, rel_path);
CREATE INDEX IF NOT EXISTS files_rel_trgm_idx    ON files USING gin (rel_path gin_trgm_ops);
CREATE INDEX IF NOT EXISTS notes_space_idx       ON notes (space);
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
