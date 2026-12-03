"""Spaces: which notes a synapse process may see and write.

A **space** is a root directory (normalized absolute path) whose immediate children are repos, e.g.
``/Users/me/work`` or ``/Users/me/perso``. Every note belongs to exactly one space (``notes.space``). A synapse
process is confined to the spaces of its configured roots (``SYNAPSE_REPO_ROOTS``): Kiro started with the root
``/Users/me/work`` never reads nor writes a note of ``/Users/me/perso``, whatever its agent asks. The isolation is
enforced here, in SQL, not by the client's good behaviour.

A configured root is resolved to a scope entry once per process:

* the root **is** a known space: the whole space;
* the root lies **inside** a known space (a workspace opened on one repo, ``/Users/me/perso/app``): that space,
  restricted to notes tagged with the repo (``app``);
* otherwise: a new space, the root itself.

Known spaces are the ones that already hold notes or indexed files.

No configured root at all is the **unscoped** mode of a bare CLI: every note is visible and new notes are left
unassigned (``space = ''``). ``synapse assign-space`` moves unassigned notes into a space.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import psycopg

from .config import _normalize_path, get_settings

UNASSIGNED = ""


@dataclass(frozen=True)
class Entry:
    space: str
    repo: str | None = None  # a workspace opened on one repo of the space


@dataclass(frozen=True)
class Scope:
    entries: tuple[Entry, ...] = ()
    readable: tuple[str, ...] = ()  # extra spaces read only (SYNAPSE_READ_SPACES), never written

    @property
    def unscoped(self) -> bool:
        return not self.entries

    @property
    def spaces(self) -> list[str]:
        return list(dict.fromkeys(e.space for e in self.entries))

    @property
    def write_space(self) -> str:
        """Where new notes go: the first configured root's space (unassigned when unscoped)."""
        return self.entries[0].space if self.entries else UNASSIGNED

    @property
    def write_repo(self) -> str | None:
        return self.entries[0].repo if self.entries else None

    def clause(self, space_col: str = "space", repos_col: str = "repos") -> tuple[str, list[Any]]:
        """A SQL condition (and its parameters) true for the notes this scope may READ: its own spaces and the
        read-only ones."""
        clause, params = self.write_clause(space_col, repos_col)
        if self.unscoped or not self.readable:
            return clause, params
        return f"({clause} OR {space_col} = ANY(%s))", [*params, list(self.readable)]

    def write_clause(self, space_col: str = "space", repos_col: str = "repos") -> tuple[str, list[Any]]:
        """The notes this scope may WRITE (update, link, deprecate, verify): its own spaces only."""
        if self.unscoped:
            return "TRUE", []
        parts, params = [], []
        for e in self.entries:
            if e.repo is None:
                parts.append(f"{space_col} = %s")
                params.append(e.space)
            else:
                parts.append(f"({space_col} = %s AND %s = ANY({repos_col}))")
                params.extend([e.space, e.repo])
        return "(" + " OR ".join(parts) + ")", params

    def file_clause(self, root_col: str = "root", repo_col: str = "repo") -> tuple[str, list[Any]]:
        """The same confinement for the file index (``files.root`` is a space), read-only spaces included."""
        if self.unscoped:
            return "TRUE", []
        parts, params = [], []
        for e in self.entries:
            if e.repo is None:
                parts.append(f"{root_col} = %s")
                params.append(e.space)
            else:
                parts.append(f"({root_col} = %s AND {repo_col} = %s)")
                params.extend([e.space, e.repo])
        if self.readable:
            parts.append(f"{root_col} = ANY(%s)")
            params.append(list(self.readable))
        return "(" + " OR ".join(parts) + ")", params


def resolve(roots: list[str], known: set[str], read_spaces: list[str] | None = None) -> Scope:
    """Pure resolution of configured roots against the known spaces (see the module docstring). ``read_spaces``
    are whole spaces read in addition (a space that is also written stays writable)."""
    entries: list[Entry] = []
    for root in roots:
        if root in known:
            entry = Entry(root)
        else:
            path = PurePosixPath(root)
            parents = [s for s in known if path.is_relative_to(PurePosixPath(s)) and s != root]
            if parents:
                space = max(parents, key=len)  # the closest enclosing space
                entry = Entry(space, path.relative_to(PurePosixPath(space)).parts[0])
            else:
                entry = Entry(root)
        if entry not in entries:
            entries.append(entry)
    own = {e.space for e in entries if e.repo is None}
    readable = tuple(dict.fromkeys(s for s in (read_spaces or []) if s not in own))
    return Scope(tuple(entries), readable if entries else ())


_cache: dict[tuple[str, ...], Scope] = {}


def current(cur: psycopg.Cursor | None = None) -> Scope:
    """The scope of this process, resolved once per set of roots (spaces do not move while it runs)."""
    settings = get_settings()
    roots = tuple(settings.effective_repo_roots)
    if not roots:
        return Scope()
    read_spaces = tuple(_normalize_path(s) for s in settings.read_spaces)
    key = (*roots, "\0read", *read_spaces)
    if key in _cache:
        return _cache[key]
    if cur is None:  # resolution needs the database; callers inside a transaction pass their cursor
        from . import db

        with db.connect() as conn, conn.cursor() as c:
            scope = resolve(list(roots), _known_spaces(c), list(read_spaces))
    else:
        scope = resolve(list(roots), _known_spaces(cur), list(read_spaces))
    _cache[key] = scope
    return scope


def _known_spaces(cur: psycopg.Cursor) -> set[str]:
    cur.execute(
        "SELECT space FROM notes WHERE space <> '' GROUP BY space UNION SELECT root FROM files GROUP BY root"
    )
    rows = cur.fetchall()
    return {r["space"] if isinstance(r, dict) else r[0] for r in rows}


def reset_cache() -> None:
    """Forget resolved scopes (tests, or after ``assign-space``)."""
    _cache.clear()
