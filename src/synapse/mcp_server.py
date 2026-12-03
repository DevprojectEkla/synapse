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

import json
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

from . import memory
from .config import get_settings
from .models import AddResult, Note, NoteFreshness

mcp = MCPServer("synapse")


# Response-size controls. Large tool results get dropped by MCP clients, which
# then fall back to scanning the repo -- defeating the point of synapse. So
# list-returning tools are compact by default and capped by a character budget.
SUMMARY_CHARS = 300
DEFAULT_MAX_CHARS = 12000


def _compact_note_dict(note: Note) -> dict[str, Any]:
    """Serialize a note with its content truncated to ``SUMMARY_CHARS``."""
    d = _note_dict(note)
    content = d.get("content") or ""
    if len(content) > SUMMARY_CHARS:
        d["content"] = content[:SUMMARY_CHARS].rstrip() + (
            f"... [truncated, {len(content)} chars; call memory_get with this id]"
        )
        d["content_truncated"] = True
    return d


def _compact_freshness(freshness: NoteFreshness | None) -> dict[str, Any] | None:
    """Freshness without the per-source list (state + stale paths only)."""
    if freshness is None:
        return None
    return {"state": freshness.state.value, "stale_paths": list(freshness.stale_paths)}


def _apply_budget(
    items: list[dict[str, Any]], max_chars: int
) -> list[dict[str, Any]]:
    """Keep leading items while their JSON size fits ``max_chars``.

    Always keeps at least one item. When items are dropped, a trailing marker
    ``{"truncated": true, "omitted": n, "hint": ...}`` is appended.
    """
    kept: list[dict[str, Any]] = []
    used = 0
    for item in items:
        size = len(json.dumps(item, default=str))
        if kept and used + size > max_chars:
            break
        kept.append(item)
        used += size
    omitted = len(items) - len(kept)
    if omitted:
        kept.append(
            {
                "truncated": True,
                "omitted": omitted,
                "hint": (
                    "Response size cap reached. Narrow the query (repos/types/"
                    "tags/limit), raise max_chars, or fetch specific notes with "
                    "memory_get."
                ),
            }
        )
    return kept


def _note_dict(note: Note) -> dict[str, Any]:
    """Serialize a :class:`Note` to a JSON-friendly dict."""
    return note.model_dump(mode="json")


def _freshness_dict(freshness: NoteFreshness | None) -> dict[str, Any] | None:
    """Serialize a :class:`NoteFreshness` to a compact JSON-friendly dict."""
    if freshness is None:
        return None
    return {
        "state": freshness.state.value,
        "stale_paths": list(freshness.stale_paths),
        "sources": [
            {
                "repo": s.repo,
                "rel_path": s.rel_path,
                "state": s.state.value,
                "hashed_at": s.hashed_at.isoformat() if s.hashed_at else None,
            }
            for s in freshness.sources
        ],
    }


def _add_result_dict(result: AddResult) -> dict[str, Any]:
    """Serialize an :class:`AddResult`, flagging the near-duplicate case."""
    if result.created is not None:
        return {
            "status": "created",
            "note": _note_dict(result.created),
            "sources": result.sources,
        }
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
    detail: str = "summary",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Semantically search stored project knowledge.

    Call this BEFORE exploring a repo from scratch to reuse what was learned in
    previous sessions. Returns the most relevant active notes ordered by cosine
    similarity, each with a ``similarity`` score in ``[0, 1]``. Optionally
    filter by ``repos`` and/or ``tags`` (array overlap) and by note ``types``.

    Output is compact by default (``detail="summary"``: content truncated to a
    short excerpt, freshness reduced to state + stale paths) and capped at
    ``max_chars`` characters so the response is never dropped by the client.
    Use ``memory_get`` with a note id for the full content, or pass
    ``detail="full"``. A trailing ``{"truncated": true}`` item means results
    were cut by the size cap.
    """
    results = memory.search(query, repos=repos, types=types, tags=tags, limit=limit)
    return _search_items(results, detail, max_chars)


def _search_items(results: list[Any], detail: str, max_chars: int) -> list[dict[str, Any]]:
    full = detail == "full"
    note_fn: Callable[[Note], dict[str, Any]] = _note_dict if full else _compact_note_dict
    fresh_fn = _freshness_dict if full else _compact_freshness
    items = [
        {
            "note": note_fn(r.note),
            "similarity": r.similarity,
            "freshness": fresh_fn(r.freshness),
        }
        for r in results
    ]
    return _apply_budget(items, max_chars)


def memory_search_all(
    query: str,
    repos: list[str] | None = None,
    types: list[str] | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
    detail: str = "summary",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Search the knowledge of EVERY space, not only this workspace's. Read only.

    Use it only when the user asks to look beyond the current workspace (other projects, other teams): notes
    are normally confined to the current space and ``memory_search`` is the right tool. Each note carries its
    ``space`` (the root directory it belongs to): say where a finding comes from. Nothing found here can be
    updated, linked or deprecated from this workspace. Same output shape as ``memory_search``.
    """
    results = memory.search_all(query, repos=repos, types=types, tags=tags, limit=limit)
    return _search_items(results, detail, max_chars)


# Offered only to a client that opted in (SYNAPSE_CROSS_SPACE=on): otherwise the tool does not exist at all.
if get_settings().cross_space:
    mcp.tool()(memory_search_all)


@mcp.tool()
def memory_add(
    type: str,
    title: str,
    content: str,
    repos: list[str] | None = None,
    tags: list[str] | None = None,
    confidence: int = 3,
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Store a durable, non-trivial piece of project knowledge.

    ``type`` is one of decision, procedure, gotcha, glossary, relation,
    bug_resolution, fact. ``confidence`` is 1-5 (default 3). If an active
    near-duplicate already exists the note is NOT inserted; instead the result
    reports ``status="near_duplicate"`` with the existing note id and a
    suggestion to update/link/deprecate it. On success ``status="created"`` and
    the new note is returned.

    Optionally anchor the note to the code it describes with ``sources``: a list
    of ``{"repo": "...", "rel_path": "..."}`` or ``{"path": "..."}`` entries.
    synapse resolves each against the file index and computes its content
    hash — you NEVER pass a hash. Each entry in the returned ``sources`` block
    carries a ``resolved`` flag (``false`` means the file is not yet indexed, so
    the note reads ``unknown`` until ``synapse index-repos`` / ``memory_verify``
    picks it up). Run ``synapse index-repos`` first so paths resolve.
    """
    result = memory.add(
        type,
        title,
        content,
        repos=repos or (),
        tags=tags or (),
        confidence=confidence,
        sources=sources,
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
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Refine an existing note by id, changing only the provided fields.

    When ``title`` or ``content`` change the embedding is recomputed so future
    searches reflect the new text. ``updated_at`` and ``last_verified_at`` are
    bumped to now. Returns the updated note.

    ``sources`` (file anchors, distinct from the note's stored provenance) is a
    list of ``{"repo": "...", "rel_path": "..."}`` or ``{"path": "..."}``
    entries; passing it **replaces** the note's entire source set, and passing
    nothing leaves the set untouched. synapse computes every hash itself from
    the file index — you never pass a hash.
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
    note = memory.update(id, sources=sources, **fields)
    return _note_dict(note)


@mcp.tool()
def memory_get_context(
    repo: str,
    limit: int = 20,
    detail: str = "summary",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Load the active knowledge base for a single repo.

    Call this when starting work on ``repo`` to recover prior context. Returns
    active notes for that repo ordered by type, then confidence (high first),
    then most recently updated.

    Output is compact by default (``detail="summary"``: content truncated to a
    short excerpt) and capped at ``max_chars`` characters so it is never
    dropped by the client. Expand individual notes with ``memory_get``; a
    trailing ``{"truncated": true}`` item means results were cut by the cap.
    """
    results = memory.get_context(repo, limit=limit)
    full = detail == "full"
    note_fn: Callable[[Note], dict[str, Any]] = _note_dict if full else _compact_note_dict
    fresh_fn = _freshness_dict if full else _compact_freshness
    items = [
        {**note_fn(nwf.note), "freshness": fresh_fn(nwf.freshness)} for nwf in results
    ]
    return _apply_budget(items, max_chars)


@mcp.tool()
def memory_get(ids: list[str]) -> list[dict[str, Any]]:
    """Fetch the FULL content of specific notes by id.

    Use after ``memory_search`` / ``memory_get_context`` returned a truncated
    excerpt and you need the whole note. Pass only the few ids you need.
    """
    return [
        {**_note_dict(nwf.note), "freshness": _freshness_dict(nwf.freshness)}
        for nwf in memory.get_notes(ids)
    ]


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


@mcp.tool()
def memory_locate(
    query: str, repo: str | None = None, limit: int = 20
) -> list[dict[str, Any]]:
    """Find files in the indexed repos by path/filename substring.

    Use this to answer "where is X?" WITHOUT grepping the disk: it searches the
    persistent file index built by ``synapse index-repos``. Matches ``query`` as
    a case-insensitive substring of the relative path (so filename, directory,
    or any path segment all match). Optionally restrict to one ``repo``. Returns
    up to ``limit`` matches, each ``{repo, rel_path, abs_path}``, shortest
    relative path first.
    """
    results = memory.locate(query, repo=repo, limit=limit)
    return [r.model_dump(mode="json") for r in results]


@mcp.tool()
def memory_verify(id: str) -> dict[str, Any]:
    """Re-confirm a note against the current code.

    Re-resolves and re-hashes every source file of the note from the file index,
    updates each source's stored hash + timestamp, and sets the note's
    ``last_verified_at`` to now. Returns the note with refreshed freshness:
    ``fresh`` if all sources resolved and match the just-captured hashes, or
    ``unknown`` if some source files are missing from the index. Run
    ``synapse index-repos`` first if files changed on disk. synapse computes the
    hashes — you never pass a hash.
    """
    nwf = memory.verify(id)
    return {**_note_dict(nwf.note), "freshness": _freshness_dict(nwf.freshness)}


@mcp.tool()
def memory_index() -> dict[str, Any]:
    """Index (or refresh) the files of THIS workspace's space, for ``memory_locate`` and note freshness.

    Call it when ``memory_locate`` finds nothing in a project that obviously has files, or once at the start of
    work on a space that was never indexed. Incremental: only new or changed files are read again, deleted ones
    are dropped. Never touches another space. Each repo's ``.gitignore`` is honored and git worktrees (copies of
    another repo) are skipped. Returns totals: files, added, changed, unchanged, removed, skipped, errors.
    """
    from . import indexer, space

    return indexer.index_scope(space.current())


try:
    from . import mcp_log

    mcp_log.install(mcp)
except Exception:
    pass


def run(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the MCP server (entry point for ``synapse serve-mcp``).

    ``stdio``: one private process per client (Kiro). ``http``: a shared daemon speaking streamable HTTP at
    ``http://<host>:<port>/mcp``, for several clients at once."""
    if transport == "http":
        mcp.run(transport="streamable-http", host=host, port=port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    run()
