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
        typer.secho(
            f"[{r.similarity:.3f}] {note.type.value}  {note.title}",
            fg=typer.colors.CYAN,
        )
        typer.echo(f"    id={note.id}  repos={repos}")
        typer.echo(f"    {note.content}")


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
