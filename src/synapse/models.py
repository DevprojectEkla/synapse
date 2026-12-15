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
    space: str = ""  # the root directory this note belongs to ('' = unassigned); see synapse.space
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


class UsageEvent(BaseModel):
    """One logged MCP tool call (one JSONL line in the usage log)."""

    timestamp: str
    tool: str
    args_summary: dict[str, Any] = Field(default_factory=dict)
    result_count: int | None = None
    note_ids: list[str] = Field(default_factory=list)
    latency_ms: float
    ok: bool
    # Size of the JSON the tool returned to the client (what lands in the agent's context). None on events
    # logged before this field existed. Tokens are estimated from it in the report (see eval.report).
    result_chars: int | None = None


class EvalCase(BaseModel):
    """A single retrieval eval case: a query and the note ids it should find."""

    label: str = ""
    query: str
    expected: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    """A versioned collection of eval cases."""

    version: str
    cases: list[EvalCase] = Field(default_factory=list)


class CaseResult(BaseModel):
    """Per-case retrieval metrics for one eval run."""

    label: str
    query: str
    expected: list[str]
    retrieved: list[str]
    precision_at_k: dict[int, float] = Field(default_factory=dict)
    recall_at_k: dict[int, float] = Field(default_factory=dict)
    mrr: float = 0.0
    dataset_error: str | None = None


class EvalAggregate(BaseModel):
    """Aggregated retrieval metrics across all cases of a run."""

    ks: list[int] = Field(default_factory=list)
    precision_at_k: dict[int, float] = Field(default_factory=dict)
    recall_at_k: dict[int, float] = Field(default_factory=dict)
    mrr: float = 0.0
    n_cases: int = 0
    n_errors: int = 0
    dataset_version: str


class EvalRun(BaseModel):
    """A full eval run: aggregate plus every per-case result."""

    timestamp: str
    aggregate: EvalAggregate
    cases: list[CaseResult] = Field(default_factory=list)


class ToolUsage(BaseModel):
    """Per-tool usage stats inside a report."""

    count: int = 0
    latency_ms_median: float = 0.0
    latency_ms_p95: float = 0.0
    # Characters served to the agent, and the token estimate derived from them (events that carry a size only).
    result_chars_total: int = 0
    approx_tokens_total: int = 0


class ReportUsage(BaseModel):
    """Usage-log summary block of a report."""

    total_calls: int = 0
    per_tool: dict[str, ToolUsage] = Field(default_factory=dict)
    search_hit_rate: float | None = None
    skipped_log_lines: int = 0


class ReportRetrieval(BaseModel):
    """Retrieval-trend block of a report."""

    latest: EvalAggregate | None = None
    previous_timestamp: str | None = None
    delta: dict[str, float] | None = None


class ReportSources(BaseModel):
    """Which log files backed a report and whether they existed."""

    usage_log: str
    usage_log_present: bool
    history: str
    history_present: bool


class ReportData(BaseModel):
    """Single source of truth backing both the report table and ``--json``."""

    generated_at: str
    window: str | None = None
    usage: ReportUsage = Field(default_factory=ReportUsage)
    retrieval: ReportRetrieval = Field(default_factory=ReportRetrieval)
    sources: ReportSources
