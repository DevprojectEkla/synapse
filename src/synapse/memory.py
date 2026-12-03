"""Core business logic for the synapse memory layer.

Every public function accepts an optional psycopg connection; when none is
given one is opened (and closed) via :func:`synapse.db.connect`. Return types
are the pydantic models from :mod:`synapse.models`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector
from psycopg.rows import dict_row

from . import db, indexer
from . import space as spacemod
from .config import _normalize_path, get_settings
from .embedding import embed
from .models import (
    AddResult,
    Freshness,
    LocateResult,
    Note,
    NoteFreshness,
    NoteSource,
    NoteStatus,
    NoteType,
    NoteWithFreshness,
    SearchResult,
    SourceRef,
)

# Columns selected when hydrating a Note (embedding is never returned).
_NOTE_COLUMNS = (
    "id, type, title, content, repos, tags, status, confidence, source, space, "
    "created_at, updated_at, last_verified_at, supersedes"
)


def _row_to_note(row: dict[str, Any]) -> Note:
    """Build a :class:`Note` from a ``dict_row`` mapping."""
    return Note.model_validate(row)


def _as_list(values: Iterable[str] | None) -> list[str]:
    """Normalize an optional iterable of strings to a list."""
    return list(values) if values else []


# --- Freshness (read-time, never stored) -------------------------------------


def _rollup(sources: list[NoteSource], current: dict[tuple[str, str], str | None]) -> NoteFreshness:
    """Roll a note's sources up to a single freshness state.

    ``sources`` are :class:`NoteSource` instances carrying the stored hash;
    ``current`` maps ``(repo, rel_path) -> current indexed hash`` (``None`` when
    the file is not in the index). Precedence, applied per source then combined:

    * ``fresh`` — the note has ≥ 1 source and *every* source's stored hash
      equals the current indexed hash;
    * ``stale`` — at least one source's current hash **differs** from the stored
      hash (this **dominates** ``unknown`` — a known change is the actionable
      signal and must never be buried);
    * ``unknown`` — the note has no sources, or (absent any stale source) at
      least one source is unresolvable (no stored hash, or file not indexed).
    """
    if not sources:
        return NoteFreshness(state=Freshness.UNKNOWN)

    enriched: list[NoteSource] = []
    any_stale = False
    any_unknown = False
    for s in sources:
        cur_hash = current.get((s.repo, s.rel_path))
        if s.content_hash is None or cur_hash is None:
            state = Freshness.UNKNOWN
            any_unknown = True
        elif cur_hash == s.content_hash:
            state = Freshness.FRESH
        else:
            state = Freshness.STALE
            any_stale = True
        enriched.append(s.model_copy(update={"current_hash": cur_hash, "state": state}))

    if any_stale:
        overall = Freshness.STALE
    elif any_unknown:
        overall = Freshness.UNKNOWN
    else:
        overall = Freshness.FRESH
    stale_paths = [e.rel_path for e in enriched if e.state == Freshness.STALE]
    return NoteFreshness(state=overall, sources=enriched, stale_paths=stale_paths)


def _freshness_for_notes(
    cur: psycopg.Cursor, note_ids: list[str]
) -> dict[str, NoteFreshness]:
    """Compute freshness for a batch of notes in exactly TWO queries.

    Query 1 fetches every source for the batch (``WHERE note_id = ANY(...)``).
    Query 2 fetches the current indexed hash for the distinct ``(repo,
    rel_path)`` pairs via a VALUES-join against ``files``, taking the
    deterministic winner (lowest ``root`` lexicographically) with
    ``DISTINCT ON (repo, rel_path) ... ORDER BY repo, rel_path, root``. The
    roll-up happens in Python, so the query count is constant regardless of how
    many notes or sources are involved and the load-bearing ``search`` SQL is
    never touched.
    """
    out: dict[str, NoteFreshness] = {
        nid: NoteFreshness(state=Freshness.UNKNOWN) for nid in note_ids
    }
    if not note_ids:
        return out

    # The note's space is the root its files are indexed under: a same-named repo in another space is another file.
    cur.execute(
        "SELECT s.note_id, n.space, s.repo, s.rel_path, s.content_hash, s.hashed_at "
        "FROM note_sources s JOIN notes n ON n.id = s.note_id WHERE s.note_id = ANY(%s) "
        "ORDER BY s.note_id, s.repo, s.rel_path",
        (note_ids,),
    )
    rows = cur.fetchall()
    if not rows:
        return out

    triples = sorted({(r["space"], r["repo"], r["rel_path"]) for r in rows})
    current = _current_hashes_for_triples(cur, triples)

    grouped: dict[str, tuple[str, list[NoteSource]]] = {}
    for r in rows:
        grouped.setdefault(str(r["note_id"]), (r["space"], []))[1].append(
            NoteSource(
                repo=r["repo"],
                rel_path=r["rel_path"],
                content_hash=r["content_hash"],
                hashed_at=r["hashed_at"],
            )
        )
    for nid, (note_space, srcs) in grouped.items():
        out[nid] = _rollup(srcs, current.get(note_space, {}))
    return out


def _current_hashes_for_triples(
    cur: psycopg.Cursor, triples: list[tuple[str, str, str]]
) -> dict[str, dict[tuple[str, str], str | None]]:
    """Current indexed hashes for ``(space, repo, rel_path)`` triples, in one query, grouped by space.

    A file counts only under its note's space (``files.root = space``). An unassigned note (``space = ''``) keeps
    the historical rule: any root, the lowest one winning (``DISTINCT ON ... ORDER BY ..., f.root``).
    """
    current: dict[str, dict[tuple[str, str], str | None]] = {}
    if not triples:
        return current

    from psycopg import sql

    values = sql.SQL(", ").join(sql.SQL("(%s, %s, %s)") for _ in triples)
    params: list[str] = []
    for space_, repo, rel_path in triples:
        params.extend((space_, repo, rel_path))
    query = sql.SQL(
        "SELECT DISTINCT ON (p.space, f.repo, f.rel_path) p.space, f.repo, f.rel_path, f.content_hash "
        "FROM files f JOIN (VALUES {values}) AS p(space, repo, rel_path) "
        "ON f.repo = p.repo AND f.rel_path = p.rel_path AND (p.space = '' OR f.root = p.space) "
        "ORDER BY p.space, f.repo, f.rel_path, f.root"
    ).format(values=values)
    cur.execute(query, params)
    for fr in cur.fetchall():
        current.setdefault(fr["space"], {})[(fr["repo"], fr["rel_path"])] = fr["content_hash"]
    return current


def _current_hash_for(cur: psycopg.Cursor, repo: str, rel_path: str, space_: str = "") -> str | None:
    """Return the current indexed hash for one ``(repo, rel_path)`` of a space.

    Used only on the single-note paths (``verify``, ``get_note``); the list
    paths use the batched :func:`_freshness_for_notes`. For an unassigned note (``space_ = ''``) any root counts,
    the lowest one winning.
    """
    cur.execute(
        "SELECT content_hash FROM files WHERE repo = %s AND rel_path = %s "
        "AND (%s = '' OR root = %s) ORDER BY root LIMIT 1",
        (repo, rel_path, space_, space_),
    )
    row = cur.fetchone()
    return row["content_hash"] if row is not None else None


# --- Source resolution (add / update / verify) -------------------------------


def _coerce_source_refs(sources: Iterable[SourceRef | dict[str, Any]]) -> list[SourceRef]:
    """Coerce raw dicts/models into :class:`SourceRef` instances."""
    refs: list[SourceRef] = []
    for item in sources:
        refs.append(item if isinstance(item, SourceRef) else SourceRef.model_validate(item))
    return refs


def _resolve_source(cur: psycopg.Cursor, ref: SourceRef, space_: str = "") -> dict[str, Any]:
    """Resolve one caller-supplied source to ``{repo, rel_path, content_hash, hashed_at}``.

    Handles the two accepted shapes:

    * ``{repo, rel_path}`` — normalized to POSIX, leading ``/`` stripped;
    * ``{path}`` — normalized via :func:`_normalize_path`, matched to an indexed
      ``abs_path`` or, failing that, attributed to the first configured root it
      is contained in (``repo`` = first segment, ``"."`` when directly under the
      root).

    synapse computes the hash itself from the index: when a ``files`` row exists
    for the pair, its ``content_hash`` and ``hashed_at = now()`` are returned;
    when the pair is not yet indexed, ``content_hash``/``hashed_at`` are ``None``
    (*resolvable-later*). A plain ``{path}`` outside every configured root and
    not in the index is rejected with :class:`ValueError` — a path we cannot
    attribute to a repo is almost always a caller mistake, not a silent guess.

    With a space (``space_``), a path is resolved inside that space only: a file of another space is outside.
    """
    repo: str | None
    rel_path: str | None

    if ref.repo and ref.rel_path:
        repo = ref.repo
        rel_path = ref.rel_path.lstrip("/")
        rel_path = Path(rel_path).as_posix()
    elif ref.path:
        norm = _normalize_path(ref.path)
        cur.execute(
            "SELECT repo, rel_path FROM files WHERE abs_path = %s AND (%s = '' OR root = %s) "
            "ORDER BY root LIMIT 1",
            (norm, space_, space_),
        )
        found = cur.fetchone()
        if found is not None:
            repo, rel_path = found["repo"], found["rel_path"]
        else:
            repo, rel_path = _attribute_path_to_root(norm, [space_] if space_ else None)
            if repo is None:
                raise ValueError(
                    f"Source path is outside all configured repo roots and not "
                    f"indexed: {ref.path!r}. Provide {{repo, rel_path}} or add the "
                    f"root to SYNAPSE_REPO_ROOTS."
                )
    else:
        raise ValueError(
            "Each source must provide either {repo, rel_path} or {path}; "
            f"got {ref.model_dump(exclude_none=True)!r}."
        )

    content_hash = _current_hash_for(cur, repo, rel_path, space_)
    if content_hash is None and _index_cited(cur, space_, repo, rel_path):
        content_hash = _current_hash_for(cur, repo, rel_path, space_)
    hashed_at = datetime.now(timezone.utc) if content_hash is not None else None
    return {
        "repo": repo,
        "rel_path": rel_path,
        "content_hash": content_hash,
        "hashed_at": hashed_at,
    }


def _index_cited(cur: psycopg.Cursor, space_: str, repo: str, rel_path: str) -> bool:
    """Index (or refresh) one file a note cites, in the note's space. True when the index now holds it.

    A note's sources then resolve without a full ``index-repos``. Only a file of the note's own space, on disk,
    with an indexable name (the same allowlist, size and binary rules as the indexer) is indexed. An unassigned
    note (no space) has no root to anchor the file to: nothing is indexed.
    """
    if not space_:
        return False
    first = rel_path.split("/", 1)[0] if "/" in rel_path else "."
    if first != repo:  # rel_path is relative to the root and starts with the repo (the indexer's contract)
        return False
    abs_path = _normalize_path(str(Path(space_) / rel_path))
    if not Path(abs_path).is_relative_to(Path(space_)) or not Path(abs_path).is_file():
        return False
    if Path(abs_path).is_symlink() or not indexer.is_indexable_name(Path(abs_path).name):
        return False
    record = indexer.FileRecord(root=space_, repo=repo, rel_path=rel_path, abs_path=abs_path)
    try:
        status = indexer.index_file(cur, record)
    except OSError:
        return False
    return status in (indexer.ADDED, indexer.CHANGED, indexer.UNCHANGED)


def _attribute_path_to_root(
    norm_path: str, roots: list[str] | None = None
) -> tuple[str | None, str | None]:
    """Attribute a normalized absolute path to the first containing root.

    Returns ``(repo, rel_path)`` or ``(None, None)`` when the path is under no
    root. ``repo`` is the first path segment under the root, or ``"."`` when the
    file sits directly in the root. ``roots`` defaults to the configured roots;
    a note's own space is passed instead when there is one.
    """
    target = Path(norm_path)
    for root in roots if roots is not None else get_settings().effective_repo_roots:
        root_path = Path(root)
        if target.is_relative_to(root_path):
            rel_path = target.relative_to(root_path).as_posix()
            repo = rel_path.split("/", 1)[0] if "/" in rel_path else "."
            return repo, rel_path
    return None, None


def _replace_sources(
    cur: psycopg.Cursor, note_id: str, refs: list[SourceRef], space_: str = ""
) -> list[dict[str, Any]]:
    """Replace a note's source set with the resolved ``refs`` (delete-then-insert).

    Returns a report list, one entry per source, each
    ``{repo, rel_path, resolved}`` where ``resolved is False`` marks a
    resolvable-later source (file not yet in the index).
    """
    cur.execute("DELETE FROM note_sources WHERE note_id = %s", (note_id,))
    return _insert_sources(cur, note_id, refs, space_)


def _insert_sources(
    cur: psycopg.Cursor, note_id: str, refs: list[SourceRef], space_: str = ""
) -> list[dict[str, Any]]:
    """Upsert resolved ``refs`` for ``note_id`` (resolved in the note's space); return a per-source report."""
    report: list[dict[str, Any]] = []
    for ref in refs:
        resolved = _resolve_source(cur, ref, space_)
        cur.execute(
            "INSERT INTO note_sources (note_id, repo, rel_path, content_hash, hashed_at) "
            "VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (note_id, repo, rel_path) DO UPDATE SET "
            "content_hash = EXCLUDED.content_hash, hashed_at = EXCLUDED.hashed_at",
            (
                note_id,
                resolved["repo"],
                resolved["rel_path"],
                resolved["content_hash"],
                resolved["hashed_at"],
            ),
        )
        report.append(
            {
                "repo": resolved["repo"],
                "rel_path": resolved["rel_path"],
                "resolved": resolved["content_hash"] is not None,
            }
        )
    return report


def add(
    type: NoteType | str,
    title: str,
    content: str,
    repos: Sequence[str] = (),
    tags: Sequence[str] = (),
    confidence: int = 3,
    source: str = "kiro-session",
    sources: Sequence[SourceRef | dict[str, Any]] | None = None,
    conn: psycopg.Connection | None = None,
) -> AddResult:
    """Add a note, skipping it when an active near-duplicate already exists.

    The embedding of ``f"{title}\\n{content}"`` is compared (cosine) against
    existing ``active`` notes. If the nearest note's similarity
    (``1 - distance``) is at or above ``settings.similarity_threshold`` the add
    is skipped and the result points at that duplicate; otherwise the note is
    inserted and returned.

    ``source`` (singular) is the free-form provenance string stored on the
    ``notes.source`` column. ``sources`` (plural) is a distinct, optional list
    of file anchors — each ``{repo, rel_path}`` or ``{path}`` — written to the
    ``note_sources`` table so the note's freshness can be tracked. synapse
    computes every hash itself from the file index; callers never supply a hash.
    Sources are written only after the note row exists and in the same
    transaction, so a near-duplicate rollback leaves no orphan sources.
    """
    settings = get_settings()
    source_refs = _coerce_source_refs(sources) if sources else []
    type_value = type.value if isinstance(type, NoteType) else str(type)
    vector = Vector(embed(f"{title}\n{content}"))

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            scope = spacemod.current(cur)
            space_ = scope.write_space
            repo_list = _as_list(repos)
            if scope.write_repo and scope.write_repo not in repo_list:
                repo_list.append(scope.write_repo)  # a workspace opened on one repo: its notes carry that repo
            # Near-duplicates are looked for in the note's own space only: a note of another space neither blocks
            # this one nor is revealed (its id) by the answer.
            cur.execute(
                "SELECT id, 1 - (embedding <=> %s) AS similarity "
                "FROM notes WHERE status = 'active' AND embedding IS NOT NULL "
                "AND (%s OR space = %s) "
                "ORDER BY embedding <=> %s LIMIT 1",
                (vector, scope.unscoped, space_, vector),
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
                "(type, title, content, repos, tags, confidence, source, space, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                f"RETURNING {_NOTE_COLUMNS}",
                (
                    type_value,
                    title,
                    content,
                    repo_list,
                    _as_list(tags),
                    confidence,
                    source,
                    space_,
                    vector,
                ),
            )
            created = _row_to_note(cur.fetchone())
            source_report = (
                _insert_sources(cur, str(created.id), source_refs, space_) if source_refs else []
            )
        conn.commit()
        return AddResult(created=created, sources=source_report)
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
    """Semantic search over the active notes of this process's spaces, ordered by cosine similarity.

    Optional ``repos``/``tags`` filters use array-overlap (``&&``) and
    ``types`` filters on ``type = ANY(...)``.
    """
    return _search(query, repos, types, tags, limit, conn, every_space=False)


def search_all(
    query: str,
    repos: Sequence[str] | None = None,
    types: Sequence[NoteType | str] | None = None,
    tags: Sequence[str] | None = None,
    limit: int = 10,
    conn: psycopg.Connection | None = None,
) -> list[SearchResult]:
    """The same search across every space (unassigned notes excepted). Read only: nothing here writes.

    Offered over MCP only when ``SYNAPSE_CROSS_SPACE`` is on; each result's note carries its ``space``.
    """
    return _search(query, repos, types, tags, limit, conn, every_space=True)


def _search(
    query: str,
    repos: Sequence[str] | None,
    types: Sequence[NoteType | str] | None,
    tags: Sequence[str] | None,
    limit: int,
    conn: psycopg.Connection | None,
    every_space: bool,
) -> list[SearchResult]:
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

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            if every_space:
                where.append("space <> ''")
            else:
                clause, scope_params = spacemod.current(cur).clause()
                where.append(clause)
                params.extend(scope_params)
            sql = (
                f"SELECT {_NOTE_COLUMNS}, 1 - (embedding <=> %s) AS similarity "
                f"FROM notes WHERE {' AND '.join(where)} "
                "ORDER BY embedding <=> %s LIMIT %s"
            )
            # The embedding vector is referenced in the SELECT and ORDER BY clauses.
            bind: list[Any] = [vector, *params, vector, limit]
            cur.execute(sql, bind)
            rows = cur.fetchall()
            notes = [(float(row.pop("similarity")), _row_to_note(row)) for row in rows]
            # Batched freshness: two queries for the whole result set, never
            # one-per-note (keeps the delicate double-vector SELECT untouched).
            freshness = _freshness_for_notes(cur, [str(note.id) for _, note in notes])
        return [
            SearchResult(
                note=note,
                similarity=similarity,
                freshness=freshness.get(str(note.id)),
            )
            for similarity, note in notes
        ]
    finally:
        if own_conn:
            conn.close()


def _require_visible(cur: psycopg.Cursor, *ids: UUID | str) -> str:
    """Raise unless every id is a note this process may WRITE (update, link, deprecate, verify).

    A note of a space it cannot read is reported exactly like a missing one (``not found``), so its existence is
    not revealed. A note of a read-only space (``SYNAPSE_READ_SPACES``) is visible anyway: the error says it is read
    only. Returns the space of the first note (where its sources resolve).
    """
    wanted = list(dict.fromkeys(_validate_uuid(i) for i in ids))
    scope = spacemod.current(cur)
    read_clause, read_params = scope.clause()
    write_clause, write_params = scope.write_clause()
    cur.execute(
        f"SELECT id, space, ({write_clause}) AS writable FROM notes WHERE id = ANY(%s::uuid[]) AND {read_clause}",
        (*write_params, wanted, *read_params),
    )
    found = {str(r["id"]): (r["space"], r["writable"]) for r in cur.fetchall()}
    for i in wanted:
        if i not in found:
            raise ValueError(f"Note {i} not found")
        if not found[i][1]:
            raise ValueError(f"Note {i} belongs to the space {found[i][0]}, read only from here")
    return found[wanted[0]][0]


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
    sources: Sequence[SourceRef | dict[str, Any]] | None = None,
    **fields: Any,
) -> Note:
    """Update the given fields of a note, re-embedding when text changes.

    ``updated_at`` and ``last_verified_at`` are always set to ``now()``. If
    ``title`` or ``content`` change, the embedding is recomputed from the new
    values.

    ``sources`` (file anchors, distinct from the scalar ``source`` provenance
    field) is a first-class parameter handled explicitly — it is never routed
    through ``**fields`` and ``_UPDATABLE_FIELDS`` is unchanged. Passing a list
    **replaces** the note's entire source set (delete-then-insert in the same
    transaction); passing ``None`` leaves the existing set untouched. synapse
    computes every source hash itself; callers never supply one.
    """
    unknown = set(fields) - _UPDATABLE_FIELDS
    if unknown:
        raise ValueError(f"Unknown note field(s): {sorted(unknown)}")

    source_refs = _coerce_source_refs(sources) if sources is not None else None

    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            note_space = _require_visible(cur, id)  # a note's space never changes: no field for it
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

            if source_refs is not None:
                _replace_sources(cur, str(note.id), source_refs, note_space)
        conn.commit()
        return note
    finally:
        if own_conn:
            conn.close()


def get_context(
    repo: str,
    limit: int = 50,
    conn: psycopg.Connection | None = None,
) -> list[NoteWithFreshness]:
    """Return active notes for ``repo``, each with its freshness, for context loading.

    Ordered by ``type``, then ``confidence`` descending, then most recently
    updated first. Each note is paired with its read-time freshness (computed in
    two batched queries over the whole result set); a note with no sources reads
    ``unknown``.
    """
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            clause, scope_params = spacemod.current(cur).clause()
            cur.execute(
                f"SELECT {_NOTE_COLUMNS} FROM notes "
                f"WHERE status = 'active' AND %s = ANY(repos) AND {clause} "
                "ORDER BY type, confidence DESC, updated_at DESC LIMIT %s",
                (repo, *scope_params, limit),
            )
            notes = [_row_to_note(row) for row in cur.fetchall()]
            freshness = _freshness_for_notes(cur, [str(n.id) for n in notes])
        return [
            NoteWithFreshness(
                note=n,
                freshness=freshness.get(str(n.id), NoteFreshness(state=Freshness.UNKNOWN)),
            )
            for n in notes
        ]
    finally:
        if own_conn:
            conn.close()


def get_notes(
    ids: Sequence[UUID | str],
    conn: psycopg.Connection | None = None,
) -> list[NoteWithFreshness]:
    """Return the full notes for ``ids`` (any status), each with its freshness.

    Used to expand compact search/context results on demand. Unknown ids are
    silently skipped; the order of ``ids`` is preserved.
    """
    wanted = [str(i) for i in ids]
    if not wanted:
        return []
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            clause, scope_params = spacemod.current(cur).clause()  # another space's id is "unknown"
            cur.execute(
                f"SELECT {_NOTE_COLUMNS} FROM notes WHERE id = ANY(%s::uuid[]) AND {clause}",
                (wanted, *scope_params),
            )
            by_id = {str(n.id): n for n in (_row_to_note(r) for r in cur.fetchall())}
            freshness = _freshness_for_notes(cur, list(by_id))
        return [
            NoteWithFreshness(
                note=by_id[i],
                freshness=freshness.get(i, NoteFreshness(state=Freshness.UNKNOWN)),
            )
            for i in wanted
            if i in by_id
        ]
    finally:
        if own_conn:
            conn.close()


def _like_escape(s: str) -> str:
    """Escape LIKE/ILIKE metacharacters for a literal substring match.

    Escapes ``\\``, ``%`` and ``_`` so a query is matched literally; the caller
    wraps the result as ``f"%{escaped}%"`` and binds it with an explicit
    ``ESCAPE '\\'`` clause (Postgres only honors a custom escape char when the
    clause is present).
    """
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def locate(
    query: str,
    repo: str | None = None,
    limit: int = 20,
    conn: psycopg.Connection | None = None,
) -> list[LocateResult]:
    """Find indexed files whose relative path contains ``query`` (case-insensitive).

    ``query`` is matched as a literal substring of ``rel_path`` (filename,
    directory, or any path segment, so multi-segment queries like
    ``billing/migrations`` work). Results are de-duplicated by ``abs_path``
    (same physical file under overlapping roots collapses to one) and ordered
    shortest relative path first, then lexicographically. Returns at most
    ``limit`` hits.
    """
    pattern = f"%{_like_escape(query)}%"
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            clause, scope_params = spacemod.current(cur).file_clause()  # files of this process's spaces only
            cur.execute(
                "SELECT DISTINCT ON (abs_path) repo, rel_path, abs_path "
                "FROM files "
                "WHERE rel_path ILIKE %s ESCAPE '\\' "
                f"AND (%s::text IS NULL OR repo = %s) AND {clause} "
                "ORDER BY abs_path, length(rel_path), rel_path "
                "LIMIT %s",
                (pattern, repo, repo, *scope_params, limit),
            )
            rows = cur.fetchall()
        return [LocateResult(**row) for row in rows]
    finally:
        if own_conn:
            conn.close()


def _freshness_for_single(cur: psycopg.Cursor, note_id: str, space_: str = "") -> NoteFreshness:
    """Compute freshness for one note (of ``space_``) using the per-pair single-source lookup."""
    cur.execute(
        "SELECT repo, rel_path, content_hash, hashed_at FROM note_sources "
        "WHERE note_id = %s ORDER BY repo, rel_path",
        (note_id,),
    )
    rows = cur.fetchall()
    if not rows:
        return NoteFreshness(state=Freshness.UNKNOWN)
    sources = [
        NoteSource(
            repo=r["repo"],
            rel_path=r["rel_path"],
            content_hash=r["content_hash"],
            hashed_at=r["hashed_at"],
        )
        for r in rows
    ]
    current = {
        (s.repo, s.rel_path): _current_hash_for(cur, s.repo, s.rel_path, space_) for s in sources
    }
    return _rollup(sources, current)


def get_note(id: UUID | str, conn: psycopg.Connection | None = None) -> NoteWithFreshness:
    """Return a single note by id with its sources and read-time freshness.

    Raises :class:`ValueError` if the id is not a valid UUID or no such note
    exists.
    """
    note_id = _validate_uuid(id)
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            clause, scope_params = spacemod.current(cur).clause()
            cur.execute(
                f"SELECT {_NOTE_COLUMNS} FROM notes WHERE id = %s AND {clause}", (note_id, *scope_params)
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Note {id} not found")
            note = _row_to_note(row)
            freshness = _freshness_for_single(cur, note_id, note.space)
        return NoteWithFreshness(note=note, freshness=freshness)
    finally:
        if own_conn:
            conn.close()


def verify(id: UUID | str, conn: psycopg.Connection | None = None) -> NoteWithFreshness:
    """Re-hash a note's sources from the index and stamp ``last_verified_at``.

    For each source, the current indexed hash is looked up and stored (with
    ``hashed_at = now()``); a source whose file is not in the index keeps a
    ``NULL`` hash (resolvable-later). ``notes.last_verified_at`` is set to now.
    Returns the note with refreshed freshness — ``fresh`` when every source
    resolved, ``unknown`` when some source files are still missing. Run
    ``index-repos`` first if files changed on disk.
    """
    note_id = _validate_uuid(id)
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            note_space = _require_visible(cur, note_id)

            cur.execute(
                "SELECT repo, rel_path FROM note_sources WHERE note_id = %s",
                (note_id,),
            )
            for src in cur.fetchall():
                # Refresh the file in the index first (incremental): verifying must compare with the file as it
                # is now, not as the last index-repos saw it.
                _index_cited(cur, note_space, src["repo"], src["rel_path"])
                current = _current_hash_for(cur, src["repo"], src["rel_path"], note_space)
                if current is not None:
                    cur.execute(
                        "UPDATE note_sources SET content_hash = %s, hashed_at = now() "
                        "WHERE note_id = %s AND repo = %s AND rel_path = %s",
                        (current, note_id, src["repo"], src["rel_path"]),
                    )

            cur.execute(
                f"UPDATE notes SET last_verified_at = now() WHERE id = %s "
                f"RETURNING {_NOTE_COLUMNS}",
                (note_id,),
            )
            note = _row_to_note(cur.fetchone())
            freshness = _freshness_for_single(cur, note_id, note_space)
        conn.commit()
        return NoteWithFreshness(note=note, freshness=freshness)
    finally:
        if own_conn:
            conn.close()


def _validate_uuid(id: UUID | str) -> str:
    """Return the canonical string form of ``id``, raising on an invalid UUID."""
    if isinstance(id, UUID):
        return str(id)
    try:
        return str(UUID(str(id)))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid note id (not a UUID): {id!r}") from exc


def link(
    from_id: UUID | str,
    to_id: UUID | str,
    relation: str,
    conn: psycopg.Connection | None = None,
) -> None:
    """Create a directed link between two notes (idempotent). Both must be notes of this process's spaces."""
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            _require_visible(cur, from_id, to_id)
            cur.execute(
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
            if superseded_by is not None:
                _require_visible(cur, id, superseded_by)
            else:
                _require_visible(cur, id)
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
    """Return aggregate counts of this process's spaces: by type, by repo, by status, and unverified."""
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            scope = spacemod.current(cur)
            clause, p = scope.clause()
            cur.execute(
                f"SELECT type, count(*) AS n FROM notes WHERE {clause} GROUP BY type ORDER BY type", p
            )
            by_type = {r["type"]: r["n"] for r in cur.fetchall()}

            cur.execute(
                "SELECT repo, count(*) AS n FROM notes, unnest(repos) AS repo "
                f"WHERE {clause} GROUP BY repo ORDER BY repo",
                p,
            )
            by_repo = {r["repo"]: r["n"] for r in cur.fetchall()}

            cur.execute(
                f"SELECT status, count(*) AS n FROM notes WHERE {clause} GROUP BY status ORDER BY status", p
            )
            by_status = {r["status"]: r["n"] for r in cur.fetchall()}

            cur.execute(f"SELECT count(*) AS n FROM notes WHERE {clause}", p)
            total = cur.fetchone()["n"]

            cur.execute(f"SELECT count(*) AS n FROM notes WHERE last_verified_at IS NULL AND {clause}", p)
            unverified = cur.fetchone()["n"]

        return {
            "spaces": scope.spaces,  # [] = unscoped (no root configured): every note
            "read_spaces": list(scope.readable),  # counted too, read only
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
                    "source, space, created_at, updated_at, last_verified_at, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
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
                        note.get("space", ""),  # an export from before spaces: unassigned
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


# --- Spaces (administration, CLI only) -----------------------------------------


def list_spaces(conn: psycopg.Connection | None = None) -> list[dict[str, Any]]:
    """Every space with its note counts (all statuses and active), unassigned notes included as ``''``."""
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT space, count(*) AS notes, count(*) FILTER (WHERE status = 'active') AS active "
                "FROM notes GROUP BY space ORDER BY space"
            )
            return list(cur.fetchall())
    finally:
        if own_conn:
            conn.close()


def assign_space(
    space_: str,
    repos: Sequence[str] | None = None,
    conn: psycopg.Connection | None = None,
) -> int:
    """Move unassigned notes (``space = ''``) into ``space_`` (a normalized root path). Returns how many moved.

    With ``repos``, only the unassigned notes tagged with one of them move: notes from several roots can be sorted
    out one space at a time. Notes that already have a space are never moved.
    """
    target = _normalize_path(space_)
    if not target:
        raise ValueError("assign_space needs a space (an absolute root path)")
    own_conn = conn is None
    conn = conn or db.connect()
    try:
        with conn.cursor() as cur:
            if repos:
                cur.execute(
                    "UPDATE notes SET space = %s WHERE space = '' AND repos && %s", (target, list(repos))
                )
            else:
                cur.execute("UPDATE notes SET space = %s WHERE space = ''", (target,))
            moved = cur.rowcount
        conn.commit()
        spacemod.reset_cache()  # a root that was "new" may now be a known space
        return moved
    finally:
        if own_conn:
            conn.close()
