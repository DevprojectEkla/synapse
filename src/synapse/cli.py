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
def serve_mcp(
    transport: str = typer.Option("stdio", "--transport", help="stdio (one process per client, e.g. Kiro) or http (shared daemon)."),
    host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on (http only)."),
    port: int = typer.Option(8765, "--port", help="Port to listen on (http only)."),
    allow_remote: bool = typer.Option(False, "--allow-remote", help="Allow a non-loopback host. There is NO authentication."),
    directory: Optional[Path] = typer.Option(None, "--directory", help="Folder holding the .env settings (default: the current one)."),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Append the server's output to this file (for services without a console)."),
) -> None:
    """Run the MCP server: over stdio (used by Kiro) or as a shared HTTP daemon."""
    import os
    import sys

    from . import config, mcp_server, service

    if transport not in ("stdio", "http"):
        typer.secho("--transport must be stdio or http.", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    if transport == "http" and not service.is_loopback(host) and not allow_remote:
        typer.secho(
            f"Refusing to listen on {host}: the server has no authentication, anyone who can reach it could read "
            "and edit the memory. Use 127.0.0.1, or pass --allow-remote if you know what you are doing.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(2)
    if directory is not None:
        if not directory.is_dir():
            typer.secho(f"--directory: {directory} is not a folder.", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        os.chdir(directory)  # settings are read from `.env` in the working directory
        config.get_settings.cache_clear()
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # Services started without a console (Windows pythonw, launchd) have nowhere to print.
        sys.stdout = sys.stderr = log_file.open("a", buffering=1, encoding="utf-8")
    mcp_server.run(transport, host, port)


@app.command("install-service")
def install_service(
    host: str = typer.Option("127.0.0.1", "--host", help="Address the daemon listens on."),
    port: int = typer.Option(8765, "--port", help="Port the daemon listens on."),
    directory: Path = typer.Option(Path.cwd(), "--directory", help="Folder holding the .env settings (default: here)."),
    no_start: bool = typer.Option(False, "--no-start", help="Only write the service definition, do not register and start it."),
) -> None:
    """Install the MCP server as a user service shared by Kiro and any other MCP client.

    Linux: systemd user unit. macOS: launchd LaunchAgent. Windows: Task Scheduler task at logon.
    """
    from . import service

    if not service.is_loopback(host):
        typer.secho("Only loopback addresses are supported by install-service (no authentication).", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    kind = service.platform_kind()
    path = service.install(directory.resolve(), host, port, start=not no_start)
    typer.secho(f"Service definition written ({kind}): {path}", fg=typer.colors.GREEN)
    typer.echo(f"Clients connect to http://{host}:{port}/mcp")
    log = service.log_path()
    typer.echo(f"Log: {log}" if log else "Log: journalctl --user -u synapse-mcp")
    if no_start:
        typer.echo(f"Start it with: {service.manual_start_hint(kind, path)}")


@app.command("uninstall-service")
def uninstall_service() -> None:
    """Stop the shared MCP daemon and remove its service definition (the database is left alone)."""
    from . import service

    path = service.uninstall()
    typer.secho(f"Service removed: {path}", fg=typer.colors.GREEN)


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


@app.command("spaces")
def spaces() -> None:
    """List the spaces (root directories) and their notes. '' = unassigned (notes from before spaces)."""
    try:
        rows = memory.list_spaces()
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    if not rows:
        typer.echo("No notes.")
    for r in rows:
        name = r["space"] or "(unassigned)"
        typer.echo(f"{name}\t{r['active']} active / {r['notes']} notes")


@app.command("assign-space")
def assign_space(
    space: str = typer.Argument(..., help="The root directory the notes belong to, e.g. ~/work."),
    repo: list[str] = typer.Option(None, "--repo", help="Only unassigned notes tagged with this repo (repeatable)."),
) -> None:
    """Move unassigned notes into a space. Notes that already have one are never moved."""
    try:
        moved = memory.assign_space(space, repos=repo or None)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    typer.echo(f"{moved} note(s) moved to {space}.")


@app.command("eval-run")
def eval_run(
    dataset: Path = typer.Option(
        Path("eval/dataset.json"), "--dataset", help="Path to the eval dataset JSON."
    ),
    k: list[int] = typer.Option([1, 3, 5], "--k", help="k value for precision/recall (repeatable)."),
    json_out: bool = typer.Option(False, "--json", help="Dump the full run as JSON."),
    no_history: bool = typer.Option(False, "--no-history", help="Do not append to run history."),
) -> None:
    """Replay the eval dataset through read-only search and report retrieval metrics."""
    from .eval import history as eval_history
    from .eval.dataset import load_dataset
    from .eval.harness import run_eval

    ks = sorted(set(k)) or [1, 3, 5]

    try:
        ds = load_dataset(dataset)
    except FileNotFoundError:
        _fail(f"Dataset not found: {dataset}")
    except (json.JSONDecodeError, ValueError) as exc:
        _fail(f"Invalid dataset JSON in {dataset}: {exc}")

    try:
        run = run_eval(ds, ks)
    except Exception as exc:  # noqa: BLE001
        _fail(f"{exc} (is the DB up? try `docker compose up -d`)")

    if json_out:
        typer.echo(json.dumps(run.model_dump(mode="json"), indent=2))
    else:
        for case in run.cases:
            if case.dataset_error is not None:
                typer.secho(
                    f"[dataset error] {case.label or case.query}: {case.dataset_error}",
                    fg=typer.colors.YELLOW,
                )
                continue
            typer.secho(f"{case.label or case.query}", fg=typer.colors.CYAN)
            pk = "  ".join(f"P@{kk}={case.precision_at_k[kk]:.3f}" for kk in ks)
            rk = "  ".join(f"R@{kk}={case.recall_at_k[kk]:.3f}" for kk in ks)
            typer.echo(f"    {pk}  MRR={case.mrr:.3f}")
            typer.echo(f"    {rk}")
        agg = run.aggregate
        typer.secho(
            f"\nAggregate (dataset {agg.dataset_version}, "
            f"{agg.n_cases} scored, {agg.n_errors} errors):",
            fg=typer.colors.GREEN,
        )
        pk = "  ".join(f"P@{kk}={agg.precision_at_k[kk]:.3f}" for kk in ks)
        rk = "  ".join(f"R@{kk}={agg.recall_at_k[kk]:.3f}" for kk in ks)
        typer.echo(f"    {pk}  MRR={agg.mrr:.3f}")
        typer.echo(f"    {rk}")

    if not no_history:
        try:
            eval_history.append_run(run)
        except Exception as exc:  # noqa: BLE001
            _fail(f"Failed to write run history: {exc}")


PICK_LIMIT = 10


def _interactive_pick(query: str) -> list[str]:
    """Run a read-only search and let the user pick expected ids by number."""
    from . import memory
    from .eval import authoring

    try:
        results = memory.search(query, limit=PICK_LIMIT)
    except Exception as exc:  # noqa: BLE001
        _fail(f"{exc} (is the DB up? try `docker compose up -d`)")

    if not results:
        typer.echo("No search results for this query.")
        return []

    for rank, r in enumerate(results, start=1):
        note = r.note
        typer.secho(
            f"  {rank}. [{r.similarity:.3f}] {note.type.value}  {note.title}",
            fg=typer.colors.CYAN,
        )
        typer.echo(f"      id={note.id}")

    for _ in range(3):
        raw = typer.prompt("Pick number(s)")
        tokens = [t for t in raw.replace(",", " ").split() if t]
        try:
            ranks = [int(t) for t in tokens]
        except ValueError:
            typer.secho("Enter number(s) from the list.", fg=typer.colors.YELLOW, err=True)
            continue
        if not ranks or any(r < 1 or r > len(results) for r in ranks):
            typer.secho("Out-of-range selection.", fg=typer.colors.YELLOW, err=True)
            continue
        picked = [str(results[r - 1].note.id) for r in ranks]
        return authoring.dedupe_preserve_order(picked)

    return []


@app.command("eval-add")
def eval_add(
    query: str = typer.Option(..., "--query", help="Natural-language query for the case."),
    expect: list[str] = typer.Option([], "--expect", help="Expected note id (repeatable)."),
    pick: bool = typer.Option(False, "--pick", help="Pick expected notes from live search results."),
    label: str = typer.Option("", "--label", help="Short label (derived from the query if omitted)."),
    dataset: Path = typer.Option(
        Path("eval/dataset.json"), "--dataset", help="Path to the eval dataset JSON."
    ),
) -> None:
    """Append one case to the eval dataset (expected ids via --expect or --pick)."""
    from . import memory
    from .eval import authoring
    from .eval.dataset import load_dataset

    if bool(expect) == pick:
        _fail("provide exactly one of --expect or --pick")

    if expect:
        expected = authoring.dedupe_preserve_order(expect)
    else:
        expected = _interactive_pick(query)

    chosen = label.strip() or authoring.derive_label(query)
    if not chosen:
        chosen = typer.prompt("Label").strip()
    if not chosen:
        _fail("a label is required")

    try:
        case = authoring.build_case(query, expected, chosen)
    except authoring.AuthoringError as exc:
        _fail(str(exc))

    try:
        ds = load_dataset(dataset)
    except FileNotFoundError:
        _fail(f"Dataset not found: {dataset}")
    except (json.JSONDecodeError, ValueError) as exc:
        _fail(f"Invalid dataset JSON in {dataset}: {exc}")

    if authoring.query_exists(ds, query):
        typer.secho(
            "warning: a case with this query already exists",
            fg=typer.colors.YELLOW,
            err=True,
        )

    if expect:
        try:
            results = memory.search(query, limit=PICK_LIMIT)
            hit_ids = {str(r.note.id) for r in results}
            for eid in expected:
                if eid not in hit_ids:
                    typer.secho(
                        f"warning: expected id {eid} is not in the top {PICK_LIMIT} "
                        "search hits for this query",
                        fg=typer.colors.YELLOW,
                        err=True,
                    )
        except Exception:  # noqa: BLE001
            typer.secho(
                "note: skipping expected-id check (DB unreachable)",
                fg=typer.colors.YELLOW,
                err=True,
            )

    try:
        result = authoring.append_case(dataset, case)
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as exc:
        _fail(str(exc))

    typer.secho("Added case:", fg=typer.colors.GREEN)
    typer.echo(f"    label={case.label}")
    typer.echo(f"    query={case.query}")
    typer.echo(f"    expected={', '.join(case.expected)}")
    typer.echo(f"    version={result.version}")


@app.command("eval-suggest")
def eval_suggest(
    limit: int = typer.Option(10, "--limit", min=1, help="Max suggestions to show."),
    json_out: bool = typer.Option(False, "--json", help="Emit suggestions as JSON."),
    dataset: Path = typer.Option(
        Path("eval/dataset.json"),
        "--dataset",
        help="Dataset used to exclude already-covered queries.",
    ),
) -> None:
    """Rank past usage queries worth a dataset case (zero-result misses first)."""
    from .eval import suggest, usagelog
    from .eval.dataset import load_dataset
    from .models import EvalDataset

    events = usagelog.read_events()
    if not events:
        typer.echo("No usage logged yet.")
        return

    try:
        ds = load_dataset(dataset)
    except FileNotFoundError:
        ds = EvalDataset(version="", cases=[])

    suggestions = suggest.rank_suggestions(events, ds, limit=limit)

    if json_out:
        typer.echo(json.dumps(suggestions, indent=2))
        return

    if not suggestions:
        typer.echo("No suggestions: every logged query is already covered.")
        return

    for s in suggestions:
        typer.secho(s["query"], fg=typer.colors.CYAN)
        typer.echo(
            f"    {s['reason']}  count={s['count']}  last_seen={s['last_seen']}"
        )
        typer.echo(f'    synapse eval-add --query "{s["query"]}" --pick')


@app.command("report")
def report(
    window: str = typer.Option("7d", "--window", help="Usage window, e.g. 7d / 24h / 30d."),
    json_out: bool = typer.Option(False, "--json", help="Dump the full report as JSON."),
) -> None:
    """Summarize usage logging and retrieval-eval trends (read-only)."""
    from datetime import datetime, timezone

    from .eval import paths
    from .eval.report import build_report

    def _read_jsonl(path: Path) -> tuple[list[dict], int, bool]:
        if not path.exists():
            return [], 0, False
        records: list[dict] = []
        skipped = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
        return records, skipped, True

    usage_path = paths.usage_log_path()
    history_path = paths.eval_history_path()
    usage_events, skipped, usage_present = _read_jsonl(usage_path)
    history_records, _, history_present = _read_jsonl(history_path)

    try:
        data = build_report(
            usage_events,
            history_records,
            window,
            datetime.now(timezone.utc),
            skipped_log_lines=skipped,
            usage_log=str(usage_path),
            usage_log_present=usage_present,
            history=str(history_path),
            history_present=history_present,
        )
    except ValueError as exc:
        _fail(f"{exc}")

    if json_out:
        typer.echo(json.dumps(data.model_dump(mode="json"), indent=2))
        return

    typer.secho(
        f"Usage (window {data.window}) — {data.usage.total_calls} call(s)",
        fg=typer.colors.GREEN,
    )
    if data.usage.per_tool:
        header = f"{'tool':<22} {'count':>6} {'median ms':>10} {'p95 ms':>10} {'~tokens served':>15}"
        typer.echo(header)
        for tool in sorted(data.usage.per_tool):
            t = data.usage.per_tool[tool]
            typer.echo(f"{tool:<22} {t.count:>6} {t.latency_ms_median:>10.1f} {t.latency_ms_p95:>10.1f} {t.approx_tokens_total:>15}")
    else:
        typer.echo("    No usage logged yet.")
    if data.usage.search_hit_rate is not None:
        typer.echo(f"    search hit rate: {data.usage.search_hit_rate:.3f}")
    if data.usage.skipped_log_lines:
        typer.secho(
            f"    skipped {data.usage.skipped_log_lines} unparseable log line(s).",
            fg=typer.colors.YELLOW,
        )

    typer.secho("\nRetrieval", fg=typer.colors.GREEN)
    if data.retrieval.latest is None:
        typer.echo("    No eval runs yet.")
    else:
        agg = data.retrieval.latest
        typer.echo(f"    dataset {agg.dataset_version}, {agg.n_cases} scored, {agg.n_errors} errors")
        pk = "  ".join(f"P@{kk}={agg.precision_at_k.get(kk, 0.0):.3f}" for kk in agg.ks)
        rk = "  ".join(f"R@{kk}={agg.recall_at_k.get(kk, 0.0):.3f}" for kk in agg.ks)
        typer.echo(f"    {pk}  MRR={agg.mrr:.3f}")
        typer.echo(f"    {rk}")
        if data.retrieval.delta is not None:
            parts = "  ".join(f"{name}={value:+.3f}" for name, value in sorted(data.retrieval.delta.items()))
            typer.echo(f"    delta vs {data.retrieval.previous_timestamp}: {parts}")
        else:
            typer.echo("    (only one run; no delta yet)")

    typer.secho("\nSources", fg=typer.colors.CYAN)
    typer.echo(f"    usage log: {data.sources.usage_log} (present={data.sources.usage_log_present})")
    typer.echo(f"    history:   {data.sources.history} (present={data.sources.history_present})")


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
