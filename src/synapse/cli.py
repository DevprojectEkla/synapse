"""Command-line interface for synapse.

A thin typer front-end over :mod:`synapse.memory` / :mod:`synapse.db`. Database
and model errors are caught and reported as concise messages (exit code 1)
rather than tracebacks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from . import db, memory
from .models import Freshness, NoteFreshness

# Colors for the three freshness states.
_FRESHNESS_COLOR = {
    Freshness.FRESH: typer.colors.GREEN,
    Freshness.STALE: typer.colors.YELLOW,
    Freshness.UNKNOWN: typer.colors.WHITE,
}


def _freshness_badge(freshness: NoteFreshness | None) -> str:
    """Return a ``[state]`` badge string for a freshness envelope."""
    state = freshness.state if freshness is not None else Freshness.UNKNOWN
    return f"[{state.value}]"

app = typer.Typer(
    name="synapse",
    help="Cross-session project memory for Kiro (CLI + MCP server).",
    no_args_is_help=True,
    add_completion=False,
)


def _fail(message: str) -> None:
    """Print an error to stderr and exit with status 1."""
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@app.command("init-db")
def init_db() -> None:
    """Create the synapse schema (idempotent)."""
    try:
        db.init_db()
    except Exception as exc:  # noqa: BLE001 — surface a clean message, not a traceback
        _fail(str(exc))
    typer.secho("Database schema initialized.", fg=typer.colors.GREEN)


@app.command("serve-mcp")
def serve_mcp() -> None:
    """Run the MCP stdio server (used by Kiro)."""
    from . import mcp_server

    mcp_server.run()


@app.command("add")
def add(
    type: str = typer.Option(..., "--type", help="Note type: decision, procedure, gotcha, glossary, relation, bug_resolution, fact."),
    title: str = typer.Option(..., "--title", help="Short, specific title."),
    content: str = typer.Option(..., "--content", help="The knowledge to store."),
    repo: list[str] = typer.Option([], "--repo", help="Repo this note relates to (repeatable)."),
    tag: list[str] = typer.Option([], "--tag", help="Free-form tag (repeatable)."),
    confidence: int = typer.Option(3, "--confidence", min=1, max=5, help="Confidence 1-5."),
    source: str = typer.Option("kiro-session", "--source", help="Where this note came from."),
) -> None:
    """Add a note; skipped if an active near-duplicate already exists."""
    try:
        result = memory.add(
            type,
            title,
            content,
            repos=repo,
            tags=tag,
            confidence=confidence,
            source=source,
        )
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    if result.created is not None:
        typer.secho(f"Created note {result.created.id}", fg=typer.colors.GREEN)
    else:
        typer.secho(
            f"Near-duplicate of {result.near_duplicate_id} "
            f"(similarity {result.similarity:.3f}) — not added.",
            fg=typer.colors.YELLOW,
        )
        typer.echo(result.suggestion)


@app.command("search")
def search(
    query: str = typer.Argument(..., help="Natural-language search query."),
    repo: list[str] = typer.Option([], "--repo", help="Filter by repo (repeatable)."),
    type: list[str] = typer.Option([], "--type", help="Filter by note type (repeatable)."),
    limit: int = typer.Option(10, "--limit", min=1, help="Maximum number of results."),
) -> None:
    """Semantic search over active notes."""
    try:
        results = memory.search(
            query,
            repos=repo or None,
            types=type or None,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    if not results:
        typer.echo("No results.")
        return

    for r in results:
        note = r.note
        repos = ", ".join(note.repos) if note.repos else "-"
        badge = _freshness_badge(r.freshness)
        typer.secho(
            f"[{r.similarity:.3f}] {badge} {note.type.value}  {note.title}",
            fg=typer.colors.CYAN,
        )
        typer.echo(f"    id={note.id}  repos={repos}")
        if r.freshness is not None and r.freshness.state == Freshness.STALE:
            typer.secho(
                f"    stale sources: {', '.join(r.freshness.stale_paths)}",
                fg=typer.colors.YELLOW,
            )
        typer.echo(f"    {note.content}")


@app.command("index-repos")
def index_repos() -> None:
    """Scan the configured repo roots and refresh the file index."""
    from . import indexer

    try:
        result = indexer.index_repos()
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    roots = result.get("roots") or []
    if not roots:
        typer.secho(
            result.get("note", "No repo roots configured. Set SYNAPSE_REPO_ROOTS."),
            fg=typer.colors.YELLOW,
        )
        return

    counts: dict[str, dict[str, int]] = result.get("counts", {})
    typer.secho("Indexed repos:", fg=typer.colors.CYAN)
    header = f"{'repo':<28} {'added':>6} {'changed':>8} {'unchanged':>10} {'removed':>8} {'skipped':>8}"
    typer.echo(header)
    totals = {"added": 0, "changed": 0, "unchanged": 0, "removed": 0, "skipped": 0}
    for repo in sorted(counts):
        c = counts[repo]
        for key in totals:
            totals[key] += c.get(key, 0)
        typer.echo(
            f"{repo:<28} {c.get('added', 0):>6} {c.get('changed', 0):>8} "
            f"{c.get('unchanged', 0):>10} {c.get('removed', 0):>8} {c.get('skipped', 0):>8}"
        )
    typer.secho(
        f"{'TOTAL':<28} {totals['added']:>6} {totals['changed']:>8} "
        f"{totals['unchanged']:>10} {totals['removed']:>8} {totals['skipped']:>8}",
        fg=typer.colors.GREEN,
    )
    typer.echo("Roots scanned:")
    for root in roots:
        typer.echo(f"  {root}")


@app.command("locate")
def locate(
    query: str = typer.Argument(..., help="Path/filename substring to find."),
    repo: Optional[str] = typer.Option(None, "--repo", help="Restrict to one repo."),
    limit: int = typer.Option(20, "--limit", min=1, help="Maximum number of results."),
) -> None:
    """Find indexed files whose relative path contains the query."""
    try:
        results = memory.locate(query, repo=repo, limit=limit)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    if not results:
        typer.echo("No matches.")
        return

    for hit in results:
        typer.secho(f"{hit.repo}  {hit.rel_path}", fg=typer.colors.CYAN)
        typer.echo(f"    {hit.abs_path}")


@app.command("verify")
def verify(
    id: str = typer.Argument(..., help="Note id (UUID) to re-verify."),
) -> None:
    """Re-hash a note's sources from the index and stamp last_verified_at."""
    try:
        nwf = memory.verify(id)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    note = nwf.note
    typer.secho(f"Verified {note.id}  {note.title}", fg=typer.colors.GREEN)
    typer.echo(f"    last_verified_at={note.last_verified_at}")
    typer.echo(f"    freshness={nwf.freshness.state.value}")
    unknown = [s.rel_path for s in nwf.freshness.sources if s.state == Freshness.UNKNOWN]
    if unknown:
        typer.secho(
            f"    still unknown (not indexed): {', '.join(unknown)}",
            fg=typer.colors.YELLOW,
        )


@app.command("show")
def show(
    id: str = typer.Argument(..., help="Note id (UUID) to display."),
) -> None:
    """Print a single note in full with its sources and freshness."""
    try:
        nwf = memory.get_note(id)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    note = nwf.note
    repos = ", ".join(note.repos) if note.repos else "-"
    tags = ", ".join(note.tags) if note.tags else "-"
    badge = _freshness_badge(nwf.freshness)
    typer.secho(f"{badge} {note.type.value}  {note.title}", fg=typer.colors.CYAN)
    typer.echo(f"    id={note.id}  status={note.status.value}  confidence={note.confidence}")
    typer.echo(f"    repos={repos}  tags={tags}")
    typer.echo(f"    created={note.created_at}  updated={note.updated_at}")
    typer.echo(f"    last_verified_at={note.last_verified_at}")
    typer.echo("")
    typer.echo(note.content)
    typer.echo("")
    if nwf.freshness.sources:
        typer.secho("Sources:", fg=typer.colors.CYAN)
        symbol = {Freshness.FRESH: "✓", Freshness.STALE: "✗", Freshness.UNKNOWN: "?"}
        for s in nwf.freshness.sources:
            typer.secho(
                f"    {symbol[s.state]} [{s.state.value}] {s.repo}  {s.rel_path}"
                f"  (hashed_at={s.hashed_at})",
                fg=_FRESHNESS_COLOR[s.state],
            )
    else:
        typer.echo("Sources: none (freshness unknown)")


@app.command("list")
def list_notes(
    repo: str = typer.Option(..., "--repo", help="Repo to load the briefing for."),
    type: list[str] = typer.Option([], "--type", help="Filter by note type (repeatable)."),
    limit: int = typer.Option(50, "--limit", min=1, help="Maximum number of notes."),
) -> None:
    """Show the per-repo briefing (get_context) with a freshness badge per note."""
    try:
        results = memory.get_context(repo, limit=limit)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    wanted = set(type)
    if wanted:
        results = [nwf for nwf in results if nwf.note.type.value in wanted]

    if not results:
        typer.echo(f"No active notes for repo '{repo}'.")
        return

    for nwf in results:
        note = nwf.note
        badge = _freshness_badge(nwf.freshness)
        typer.secho(
            f"{badge} {note.type.value}  {note.title}",
            fg=_FRESHNESS_COLOR[nwf.freshness.state],
        )
        typer.echo(f"    id={note.id}")
        if nwf.freshness.state == Freshness.STALE:
            typer.secho(
                f"    stale sources: {', '.join(nwf.freshness.stale_paths)}",
                fg=typer.colors.YELLOW,
            )


@app.command("stats")
def stats() -> None:
    """Print aggregate counts of the knowledge base."""
    try:
        data = memory.stats()
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    typer.echo(json.dumps(data, indent=2, sort_keys=True))


@app.command("export")
def export(
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output file (defaults to stdout)."
    ),
) -> None:
    """Export all notes and links as JSON (embeddings excluded)."""
    try:
        data = memory.export()
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    payload = json.dumps(data, indent=2)
    if out is None:
        typer.echo(payload)
    else:
        out.write_text(payload, encoding="utf-8")
        typer.secho(f"Exported to {out}", fg=typer.colors.GREEN)


@app.command("import")
def import_(
    path: Path = typer.Argument(..., help="Path to a JSON file produced by export."),
) -> None:
    """Import notes and links from a JSON export (recomputes embeddings)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _fail(f"File not found: {path}")
    except json.JSONDecodeError as exc:
        _fail(f"Invalid JSON in {path}: {exc}")

    try:
        counts = memory.import_(data)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))

    typer.secho(
        f"Imported {counts['notes']} note(s) and {counts['links']} link(s).",
        fg=typer.colors.GREEN,
    )


if __name__ == "__main__":  # pragma: no cover
    app()
