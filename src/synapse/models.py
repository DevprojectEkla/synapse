"""Domain models for synapse notes and links.

These pydantic models mirror the Postgres schema created by
:func:`synapse.db.init_db` and are the return types of the core business
logic in :mod:`synapse.memory`.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class NoteType(str, Enum):
    """The kind of knowledge a note captures."""

    DECISION = "decision"
    PROCEDURE = "procedure"
    GOTCHA = "gotcha"
    GLOSSARY = "glossary"
    RELATION = "relation"
    BUG_RESOLUTION = "bug_resolution"
    FACT = "fact"


class NoteStatus(str, Enum):
    """Lifecycle status of a note."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


class LinkRelation(str, Enum):
    """Well-known relation types between notes.

    The ``note_links.relation`` column is free-form text; these are the
    canonical values but callers may use other strings.
    """

    RELATES_TO = "relates_to"
    CONTRADICTS = "contradicts"
    REFINES = "refines"


class Note(BaseModel):
    """A single piece of durable project knowledge.

    The ``embedding`` vector is intentionally excluded from the model: it is
    an implementation detail of similarity search and is never serialized.
    """

    id: UUID
    type: NoteType
    title: str
    content: str
    repos: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    status: NoteStatus = NoteStatus.ACTIVE
    confidence: int = 3
    source: str = "kiro-session"
    created_at: datetime
    updated_at: datetime
    last_verified_at: datetime | None = None
    supersedes: UUID | None = None


class NoteLink(BaseModel):
    """A directed relation between two notes."""

    from_note: UUID
    to_note: UUID
    relation: str


class Freshness(str, Enum):
    """Read-time freshness of a note relative to its source files."""

    FRESH = "fresh"
    STALE = "stale"
    UNKNOWN = "unknown"


class IndexedFile(BaseModel):
    """A file recorded in the repo index (mirrors a ``files`` row)."""

    root: str
    repo: str
    rel_path: str
    abs_path: str
    content_hash: str
    size: int
    mtime: float
    indexed_at: datetime


class LocateResult(BaseModel):
    """A file-index hit for ``memory_locate`` / ``synapse locate``."""

    repo: str
    rel_path: str
    abs_path: str


class NoteSource(BaseModel):
    """A file a note is anchored to.

    ``content_hash``/``hashed_at`` are captured at write or verify time and
    stored; ``current_hash`` and ``state`` are filled at read time only and are
    never persisted. ``content_hash is None`` means the source is
    *resolvable-later* (its file was not in the index when the source was
    recorded).
    """

    repo: str
    rel_path: str
    content_hash: str | None = None  # None => resolvable-later
    hashed_at: datetime | None = None
    current_hash: str | None = None  # filled at read time (not stored)
    state: Freshness = Freshness.UNKNOWN  # per-source, computed at read time


class NoteFreshness(BaseModel):
    """Freshness envelope attached to a note in read results."""

    state: Freshness
    sources: list[NoteSource] = Field(default_factory=list)
    stale_paths: list[str] = Field(default_factory=list)  # rel_paths that changed


class SourceRef(BaseModel):
    """A caller-supplied source on ``add``/``update``.

    Either ``{repo, rel_path}`` (a direct index reference) or ``{path}`` (a
    plain path resolved against the configured roots / index). synapse always
    computes the hash itself — callers never supply one.
    """

    repo: str | None = None
    rel_path: str | None = None
    path: str | None = None  # convenience: resolved against the index


class SearchResult(BaseModel):
    """A note returned by semantic search, with its similarity score.

    ``freshness`` is populated at read time from the note's sources (``None``
    only if freshness was not computed).
    """

    note: Note
    similarity: float
    freshness: NoteFreshness | None = None


class NoteWithFreshness(BaseModel):
    """A note paired with its read-time freshness envelope."""

    note: Note
    freshness: NoteFreshness


class AddResult(BaseModel):
    """Outcome of :func:`synapse.memory.add`.

    Either ``created`` holds a freshly inserted note, or the add was skipped
    because an active near-duplicate already exists (``near_duplicate_id``,
    ``similarity`` and a human-readable ``suggestion`` are then set).
    """

    created: Note | None = None
    near_duplicate_id: UUID | None = None
    similarity: float | None = None
    suggestion: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
