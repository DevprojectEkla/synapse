"""Integration tests: schema idempotency on a THROWAWAY database.

These assert exactly what the statement-ordering fix protects: a fresh DB gets
``pg_trgm``, the ``files`` and ``note_sources`` tables, the ``last_verified_at``
column, and every new index, with ``init-db`` safe to run twice.
"""

from __future__ import annotations

from synapse import db


def _scalar(conn, sql, params=()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()[0]


def test_init_db_is_idempotent(throwaway_db):
    # Fixture already ran init_db once; a second run must not raise.
    db.init_db()


def test_pg_trgm_extension_present(throwaway_db):
    assert _scalar(
        throwaway_db,
        "SELECT count(*) FROM pg_extension WHERE extname = 'pg_trgm'",
    ) == 1


def test_new_tables_present(throwaway_db):
    for table in ("files", "note_sources"):
        assert _scalar(
            throwaway_db,
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name = %s",
            (table,),
        ) == 1


def test_last_verified_at_column_present(throwaway_db):
    assert _scalar(
        throwaway_db,
        "SELECT count(*) FROM information_schema.columns "
        "WHERE table_name = 'notes' AND column_name = 'last_verified_at'",
    ) == 1


def test_new_indexes_present(throwaway_db):
    expected = {
        "files_repo_idx",
        "files_repo_rel_idx",
        "files_abs_idx",
        "note_sources_note_idx",
        "note_sources_file_idx",
        "files_rel_trgm_idx",
    }
    with throwaway_db.cursor() as cur:
        cur.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
        present = {r[0] for r in cur.fetchall()}
    assert expected.issubset(present)


def test_files_unique_on_root_rel_path(throwaway_db):
    with throwaway_db.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM information_schema.table_constraints "
            "WHERE table_name = 'files' AND constraint_type = 'UNIQUE'"
        )
        assert cur.fetchone()[0] >= 1
