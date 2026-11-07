"""Official-SDK MCP stdio server exposing the synapse memory tools.

Each tool is a thin wrapper over :mod:`synapse.memory` returning
JSON-serializable dicts (pydantic models are converted via
``model_dump(mode="json")``). The tool docstrings are surfaced to the MCP
client (Kiro) as the tool descriptions, so they are written for that audience.

Note on the MCP SDK version: the installed ``mcp`` package is 2.x, where the
old ``FastMCP`` class (``mcp.server.fastmcp``) was renamed to ``MCPServer``
(``mcp.server.mcpserver``). The decorator-based tool API, the stdio transport
and ``run()`` signature are otherwise unchanged, so this module targets the 2.x
``MCPServer`` directly.
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from . import memory
from .models import AddResult, Note

mcp = MCPServer("synapse")


def _note_dict(note: Note) -> dict[str, Any]:
    """Serialize a :class:`Note` to a JSON-friendly dict."""
    return note.model_dump(mode="json")


def _add_result_dict(result: AddResult) -> dict[str, Any]:
    """Serialize an :class:`AddResult`, flagging the near-duplicate case."""
    if result.created is not None:
        return {"status": "created", "note": _note_dict(result.created)}
    return {
        "status": "near_duplicate",
        "near_duplicate_id": str(result.near_duplicate_id),
        "similarity": result.similarity,
        "suggestion": result.suggestion,
    }


@mcp.tool()
def memory_search(
    query: str,
    repos: list[str] | None = None,
    types: list[str] | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Semantically search stored project knowledge.

    Call this BEFORE exploring a repo from scratch to reuse what was learned in
    previous sessions. Returns the most relevant active notes ordered by cosine
    similarity, each with a ``similarity`` score in ``[0, 1]``. Optionally
    filter by ``repos`` and/or ``tags`` (array overlap) and by note ``types``.
    """
    results = memory.search(query, repos=repos, types=types, tags=tags, limit=limit)
    return [
        {"note": _note_dict(r.note), "similarity": r.similarity} for r in results
    ]


@mcp.tool()
def memory_add(
    type: str,
    title: str,
    content: str,
    repos: list[str] | None = None,
    tags: list[str] | None = None,
    confidence: int = 3,
) -> dict[str, Any]:
    """Store a durable, non-trivial piece of project knowledge.

    ``type`` is one of decision, procedure, gotcha, glossary, relation,
    bug_resolution, fact. ``confidence`` is 1-5 (default 3). If an active
    near-duplicate already exists the note is NOT inserted; instead the result
    reports ``status="near_duplicate"`` with the existing note id and a
    suggestion to update/link/deprecate it. On success ``status="created"`` and
    the new note is returned.
    """
    result = memory.add(
        type,
        title,
        content,
        repos=repos or (),
        tags=tags or (),
        confidence=confidence,
    )
    return _add_result_dict(result)


@mcp.tool()
def memory_update(
    id: str,
    title: str | None = None,
    content: str | None = None,
    repos: list[str] | None = None,
    tags: list[str] | None = None,
    confidence: int | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Refine an existing note by id, changing only the provided fields.

    When ``title`` or ``content`` change the embedding is recomputed so future
    searches reflect the new text. ``updated_at`` and ``last_verified_at`` are
    bumped to now. Returns the updated note.
    """
    fields: dict[str, Any] = {}
    if title is not None:
        fields["title"] = title
    if content is not None:
        fields["content"] = content
    if repos is not None:
        fields["repos"] = repos
    if tags is not None:
        fields["tags"] = tags
    if confidence is not None:
        fields["confidence"] = confidence
    if status is not None:
        fields["status"] = status
    note = memory.update(id, **fields)
    return _note_dict(note)


@mcp.tool()
def memory_get_context(repo: str, limit: int = 50) -> list[dict[str, Any]]:
    """Load the active knowledge base for a single repo.

    Call this when starting work on ``repo`` to recover prior context. Returns
    active notes for that repo ordered by type, then confidence (high first),
    then most recently updated.
    """
    notes = memory.get_context(repo, limit=limit)
    return [_note_dict(n) for n in notes]


@mcp.tool()
def memory_link(from_id: str, to_id: str, relation: str) -> dict[str, Any]:
    """Create a directed relation between two notes (idempotent).

    ``relation`` is free-form; canonical values are relates_to, contradicts and
    refines. Useful for recording that one note supersedes, refines or
    contradicts another.
    """
    memory.link(from_id, to_id, relation)
    return {
        "status": "linked",
        "from_id": str(from_id),
        "to_id": str(to_id),
        "relation": relation,
    }


@mcp.tool()
def memory_deprecate(
    id: str,
    reason: str | None = None,
    superseded_by: str | None = None,
) -> dict[str, Any]:
    """Mark a note as deprecated so it no longer surfaces in search/context.

    Optionally record a ``reason`` (appended to the note content) and the id of
    the note that ``superseded_by`` it; when given, that note's ``supersedes``
    pointer is set and a ``refines`` link is added. Returns the deprecated note.
    """
    note = memory.deprecate(id, reason=reason, superseded_by=superseded_by)
    return _note_dict(note)


@mcp.tool()
def memory_stats() -> dict[str, Any]:
    """Return aggregate counts of the knowledge base.

    Includes totals by note type, by repo, by status, and the number of
    unverified notes. Cheap to call for a quick health overview.
    """
    return memory.stats()


def run() -> None:
    """Run the MCP server over stdio (entry point for ``synapse serve-mcp``)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    run()
