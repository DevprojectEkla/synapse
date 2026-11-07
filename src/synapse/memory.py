"""Core business logic for the synapse memory layer.

Every public function accepts an optional psycopg connection; when none is
given one is opened (and closed) via :func:`synapse.db.connect`. Return types
are the pydantic models from :mod:`synapse.models`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector
from psycopg.rows import dict_row

from . import db
from .config import get_settings
from .embedding import embed
from .models import (
    AddResult,
    Note,
    NoteStatus,
    NoteType,
    SearchResult,
)

# Columns selected when hydrating a Note (embedding is never returned).
_NOTE_COLUMNS = (
    "id, type, title, content, repos, tags, status, confidence, source, "
    "created_at, updated_at, last_verified_at, supersedes"
)


def _row_to_note(row: dict[str, Any]) -> Note:
    """Build a :class:`Note` from a ``dict_row`` mapping."""
    return Note.model_validate(row)


def _as_list(values: Iterable[str] | None) -> list[str]:
    """Normalize an optional iterable of strings to a list."""
    return list(values) if values else []


def add(
    type: NoteType | str,
    title: str,
    content: str,
    repos: Sequence[str] = (),
    tags: Sequence[str] = (),
    confidence: int = 3,
    source: str = "kiro-session",
    conn: psycopg.Connection | None = None,
) -> AddResult:
    """Add a note, skipping it when an active near-duplicate already exists.

    The embedding of ``f"{title}\\n{content}"`` is compared (cosine) against
    existing ``active`` notes. If the nearest note's similarity
    (``1 - distance``) is at or above ``settings.similarity_threshold`` the add
    is skipped and the result points at that duplicate; otherwise the note is
    inserted and returned.
    """
    settings = get_settings()
    type_value = type.value if isinstance(type, NoteType) else str(type)
    vector = Vector(embed(f"{title}\n{content}"))

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, 1 - (embedding <=> %s) AS similarity "
                "FROM notes WHERE status = 'active' AND embedding IS NOT NULL "
                "ORDER BY embedding <=> %s LIMIT 1",
                (vector, vector),
            )
            nearest = cur.fetchone()
            if nearest is not None and nearest["similarity"] >= settings.similarity_threshold:
                conn.rollback()
                return AddResult(
                    near_duplicate_id=nearest["id"],
                    similarity=float(nearest["similarity"]),
                    suggestion=(
                        "A near-identical active note already exists. Use "
                        "update() to refine it, or link()/deprecate() to relate "
                        "or supersede it, rather than adding a duplicate."
                    ),
                )

            cur.execute(
                "INSERT INTO notes "
                "(type, title, content, repos, tags, confidence, source, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                f"RETURNING {_NOTE_COLUMNS}",
                (
                    type_value,
                    title,
                    content,
                    _as_list(repos),
                    _as_list(tags),
                    confidence,
                    source,
                    vector,
                ),
            )
            created = _row_to_note(cur.fetchone())
        conn.commit()
        return AddResult(created=created)
    finally:
        if own_conn:
            conn.close()


def search(
    query: str,
    repos: Sequence[str] | None = None,
    types: Sequence[NoteType | str] | None = None,
    tags: Sequence[str] | None = None,
    limit: int = 10,
    conn: psycopg.Connection | None = None,
) -> list[SearchResult]:
    """Semantic search over active notes, ordered by cosine similarity.

    Optional ``repos``/``tags`` filters use array-overlap (``&&``) and
    ``types`` filters on ``type = ANY(...)``.
    """
    vector = Vector(embed(query))

    where = ["status = 'active'", "embedding IS NOT NULL"]
    params: list[Any] = []
    if repos:
        where.append("repos && %s")
        params.append(list(repos))
    if tags:
        where.append("tags && %s")
        params.append(list(tags))
    if types:
        where.append("type = ANY(%s)")
        params.append([t.value if isinstance(t, NoteType) else str(t) for t in types])

    sql = (
        f"SELECT {_NOTE_COLUMNS}, 1 - (embedding <=> %s) AS similarity "
        f"FROM notes WHERE {' AND '.join(where)} "
        "ORDER BY embedding <=> %s LIMIT %s"
    )
    # The embedding vector is referenced in the SELECT and ORDER BY clauses.
    bind: list[Any] = [vector, *params, vector, limit]

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, bind)
            rows = cur.fetchall()
        results: list[SearchResult] = []
        for row in rows:
            similarity = float(row.pop("similarity"))
            results.append(SearchResult(note=_row_to_note(row), similarity=similarity))
        return results
    finally:
        if own_conn:
            conn.close()


_UPDATABLE_FIELDS = {
    "type",
    "title",
    "content",
    "repos",
    "tags",
    "status",
    "confidence",
    "source",
}


def update(
    id: UUID | str,
    conn: psycopg.Connection | None = None,
    **fields: Any,
) -> Note:
    """Update the given fields of a note, re-embedding when text changes.

    ``updated_at`` and ``last_verified_at`` are always set to ``now()``. If
    ``title`` or ``content`` change, the embedding is recomputed from the new
    values.
    """
    unknown = set(fields) - _UPDATABLE_FIELDS
    if unknown:
        raise ValueError(f"Unknown note field(s): {sorted(unknown)}")

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            assignments: list[str] = []
            params: list[Any] = []
            for name, value in fields.items():
                if name == "type" and isinstance(value, NoteType):
                    value = value.value
                if name == "status" and isinstance(value, NoteStatus):
                    value = value.value
                if name in ("repos", "tags") and value is not None:
                    value = list(value)
                assignments.append(f"{name} = %s")
                params.append(value)

            if "title" in fields or "content" in fields:
                cur.execute(
                    "SELECT title, content FROM notes WHERE id = %s", (str(id),)
                )
                current = cur.fetchone()
                if current is None:
                    raise ValueError(f"Note {id} not found")
                new_title = fields.get("title", current["title"])
                new_content = fields.get("content", current["content"])
                assignments.append("embedding = %s")
                params.append(Vector(embed(f"{new_title}\n{new_content}")))

            assignments.append("updated_at = now()")
            assignments.append("last_verified_at = now()")

            params.append(str(id))
            cur.execute(
                f"UPDATE notes SET {', '.join(assignments)} "
                f"WHERE id = %s RETURNING {_NOTE_COLUMNS}",
                params,
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Note {id} not found")
            note = _row_to_note(row)
        conn.commit()
        return note
    finally:
        if own_conn:
            conn.close()


def get_context(
    repo: str,
    limit: int = 50,
    conn: psycopg.Connection | None = None,
) -> list[Note]:
    """Return active notes for ``repo`` ordered for context loading.

    Ordered by ``type``, then ``confidence`` descending, then most recently
    updated first.
    """
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"SELECT {_NOTE_COLUMNS} FROM notes "
                "WHERE status = 'active' AND %s = ANY(repos) "
                "ORDER BY type, confidence DESC, updated_at DESC LIMIT %s",
                (repo, limit),
            )
            rows = cur.fetchall()
        return [_row_to_note(row) for row in rows]
    finally:
        if own_conn:
            conn.close()


def link(
    from_id: UUID | str,
    to_id: UUID | str,
    relation: str,
    conn: psycopg.Connection | None = None,
) -> None:
    """Create a directed link between two notes (idempotent)."""
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        conn.execute(
            "INSERT INTO note_links (from_note, to_note, relation) "
            "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            (str(from_id), str(to_id), relation),
        )
        conn.commit()
    finally:
        if own_conn:
            conn.close()


def deprecate(
    id: UUID | str,
    reason: str | None = None,
    superseded_by: UUID | str | None = None,
    conn: psycopg.Connection | None = None,
) -> Note:
    """Mark a note as deprecated, optionally wiring the superseding note.

    When ``superseded_by`` is given, that note's ``supersedes`` column is set
    to ``id`` and a ``refines`` link is added from the new note to this one.
    ``reason`` is appended to the deprecated note's content for traceability.
    """
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            if reason:
                cur.execute(
                    "UPDATE notes SET status = 'deprecated', updated_at = now(), "
                    "content = content || E'\\n\\n[deprecated] ' || %s "
                    f"WHERE id = %s RETURNING {_NOTE_COLUMNS}",
                    (reason, str(id)),
                )
            else:
                cur.execute(
                    "UPDATE notes SET status = 'deprecated', updated_at = now() "
                    f"WHERE id = %s RETURNING {_NOTE_COLUMNS}",
                    (str(id),),
                )
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Note {id} not found")
            note = _row_to_note(row)

            if superseded_by is not None:
                cur.execute(
                    "UPDATE notes SET supersedes = %s, updated_at = now() "
                    "WHERE id = %s",
                    (str(id), str(superseded_by)),
                )
                cur.execute(
                    "INSERT INTO note_links (from_note, to_note, relation) "
                    "VALUES (%s, %s, 'refines') ON CONFLICT DO NOTHING",
                    (str(superseded_by), str(id)),
                )
        conn.commit()
        return note
    finally:
        if own_conn:
            conn.close()


def stats(conn: psycopg.Connection | None = None) -> dict[str, Any]:
    """Return aggregate counts: by type, by repo, by status, and unverified."""
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT type, count(*) AS n FROM notes GROUP BY type ORDER BY type"
            )
            by_type = {r["type"]: r["n"] for r in cur.fetchall()}

            cur.execute(
                "SELECT repo, count(*) AS n FROM notes, unnest(repos) AS repo "
                "GROUP BY repo ORDER BY repo"
            )
            by_repo = {r["repo"]: r["n"] for r in cur.fetchall()}

            cur.execute(
                "SELECT status, count(*) AS n FROM notes GROUP BY status ORDER BY status"
            )
            by_status = {r["status"]: r["n"] for r in cur.fetchall()}

            cur.execute("SELECT count(*) AS n FROM notes")
            total = cur.fetchone()["n"]

            cur.execute("SELECT count(*) AS n FROM notes WHERE last_verified_at IS NULL")
            unverified = cur.fetchone()["n"]

        return {
            "total": total,
            "by_type": by_type,
            "by_repo": by_repo,
            "by_status": by_status,
            "unverified": unverified,
        }
    finally:
        if own_conn:
            conn.close()


def export(conn: psycopg.Connection | None = None) -> dict[str, Any]:
    """Return a JSON-serializable dump of all notes and links.

    Embeddings are not included: they are recomputed by :func:`import_`.
    """
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT {_NOTE_COLUMNS} FROM notes ORDER BY created_at")
            notes = [_row_to_note(row).model_dump(mode="json") for row in cur.fetchall()]

            cur.execute(
                "SELECT from_note, to_note, relation FROM note_links "
                "ORDER BY from_note, to_note, relation"
            )
            links = [
                {
                    "from_note": str(r["from_note"]),
                    "to_note": str(r["to_note"]),
                    "relation": r["relation"],
                }
                for r in cur.fetchall()
            ]
        return {
            "notes": notes,
            "links": links,
            "embeddings": "recomputed-on-import",
        }
    finally:
        if own_conn:
            conn.close()


def import_(data: dict[str, Any], conn: psycopg.Connection | None = None) -> dict[str, int]:
    """Import an :func:`export` payload, preserving ids and recomputing embeddings.

    Existing rows with the same id are left unchanged (``ON CONFLICT DO
    NOTHING``). Returns counts of inserted notes and links.
    """
    notes = data.get("notes", [])
    links = data.get("links", [])

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        inserted_notes = 0
        with conn.cursor() as cur:
            # First pass: insert every note with supersedes NULL so the
            # self-referencing FK cannot be violated by insertion order.
            for note in notes:
                vector = Vector(embed(f"{note['title']}\n{note['content']}"))
                cur.execute(
                    "INSERT INTO notes "
                    "(id, type, title, content, repos, tags, status, confidence, "
                    "source, created_at, updated_at, last_verified_at, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (id) DO NOTHING",
                    (
                        note["id"],
                        note["type"],
                        note["title"],
                        note["content"],
                        _as_list(note.get("repos")),
                        _as_list(note.get("tags")),
                        note.get("status", "active"),
                        note.get("confidence", 3),
                        note.get("source", "kiro-session"),
                        note.get("created_at"),
                        note.get("updated_at"),
                        note.get("last_verified_at"),
                        vector,
                    ),
                )
                inserted_notes += cur.rowcount

            # Second pass: wire up supersedes now that all ids exist.
            for note in notes:
                if note.get("supersedes"):
                    cur.execute(
                        "UPDATE notes SET supersedes = %s WHERE id = %s",
                        (note["supersedes"], note["id"]),
                    )

            inserted_links = 0
            for lnk in links:
                cur.execute(
                    "INSERT INTO note_links (from_note, to_note, relation) "
                    "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    (lnk["from_note"], lnk["to_note"], lnk["relation"]),
                )
                inserted_links += cur.rowcount
        conn.commit()
        return {"notes": inserted_notes, "links": inserted_links}
    finally:
        if own_conn:
            conn.close()
