"""Domain models for synapse notes and links.

These pydantic models mirror the Postgres schema created by
:func:`synapse.db.init_db` and are the return types of the core business
logic in :mod:`synapse.memory`.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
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


class SearchResult(BaseModel):
    """A note returned by semantic search, with its similarity score."""

    note: Note
    similarity: float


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
