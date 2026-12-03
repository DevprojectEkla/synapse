"""Multi-root file indexer (LIGHT, file-level only).

Walks the configured repo roots and records every code/doc file as a row in
the ``files`` table: ``(root, repo, rel_path, abs_path, content_hash, size,
mtime, indexed_at)``. This backs ``memory_locate`` ("where is X?") and the
note-freshness check (comparing a note's stored source hash against the current
indexed hash), so an agent never has to grep the disk to answer either.

This is explicitly file-level only: no symbol parsing, no tree-sitter, no
code-chunk embeddings — those are out of scope for v1.

The module depends only on :mod:`synapse.config` plus the stdlib and
``pathspec``; it follows the ``own_conn`` persistence pattern used by
:mod:`synapse.memory`. It is a quiet library (it logs, it never prints); the
CLI owns user-facing output.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .config import _normalize_path, get_settings

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    import psycopg

logger = logging.getLogger("synapse.indexer")

# --- Allowlist of files to index (extend freely) ---------------------------

# Matched by ``Path(name).suffix`` (the LAST dotted component only). Multi-dotted
# names (``.env.example``) and extensionless names (``Dockerfile``) do NOT belong
# here — put those in CODE_DOC_FILENAMES, matched by exact name instead.
CODE_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py", ".go", ".js", ".ts", ".tsx", ".jsx", ".rs", ".java", ".kt",
        ".rb", ".php", ".c", ".h", ".cpp", ".hpp", ".cs", ".scala", ".swift",
        ".sql", ".cql", ".proto", ".graphql",
        ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".conf",
        ".md", ".rst", ".txt", ".adoc",
        ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat",
        ".tf", ".tfvars", ".hcl",
    }
)

# Full filenames always indexed regardless of the extension rule. Matched by
# EXACT NAME, so ``.env.example`` (whose Path.suffix is ".example") and
# extensionless names (Dockerfile) both belong here.
CODE_DOC_FILENAMES: frozenset[str] = frozenset(
    {
        "Dockerfile", "Makefile", "Justfile", "Procfile", ".gitignore",
        ".dockerignore", "go.mod", "go.sum", "requirements.txt",
        ".env.example",
    }
)

# Directories always pruned from the walk, regardless of .gitignore.
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", "node_modules", ".venv", "venv", "__pycache__", ".ruff_cache",
        ".mypy_cache", ".pytest_cache", "dist", "build", ".next", ".turbo",
        ".gradle", "target", "vendor", ".idea", ".vscode", ".terraform",
        "site-packages", ".cache", "coverage", ".nyc_output",
    }
)

# Tolerance (seconds) when comparing a stored mtime (round-tripped through
# Postgres ``double precision``) to the current ``st_mtime``.
MTIME_EPSILON = 1e-6

# Bytes read for the binary sniff.
_BINARY_SNIFF_BYTES = 8192

# Streaming chunk size for sha256.
_HASH_CHUNK_BYTES = 65536

# Per-file index_file outcomes.
ADDED = "added"  # no prior row -> inserted
CHANGED = "changed"  # prior row existed, content differed -> updated
UNCHANGED = "unchanged"  # size/mtime matched -> only indexed_at bumped
SKIPPED_LARGE = "skipped_large"
SKIPPED_BINARY = "skipped_binary"

# One-time warning guard for a missing pathspec dependency.
_pathspec_warned = False


@dataclass(frozen=True)
class FileRecord:
    """A file discovered by :func:`scan_root` (pre-hash, no DB involvement)."""

    root: str
    repo: str
    rel_path: str
    abs_path: str


# --- Allowlist ---------------------------------------------------------------


def is_indexable_name(name: str) -> bool:
    """Return whether a bare filename is eligible for indexing.

    A name is indexable if it is an exact match in :data:`CODE_DOC_FILENAMES`
    or its :attr:`pathlib.Path.suffix` is in :data:`CODE_DOC_EXTENSIONS`. Note
    that ``suffix`` is only the last dotted component, so ``archive.tar.gz`` has
    suffix ``.gz`` — multi-dotted exact names must live in the filename set.
    """
    return name in CODE_DOC_FILENAMES or Path(name).suffix in CODE_DOC_EXTENSIONS


# --- Gitignore ---------------------------------------------------------------


def load_root_gitignore(root: str):
    """Compile a directory's ``.gitignore`` (+ ``.git/info/exclude``) to a spec.

    Used for the root and for each repo directly under it (see :func:`scan_root`). Returns a
    ``pathspec.PathSpec`` (gitwildmatch) or ``None`` when ``pathspec`` is unavailable or there are no
    patterns. Deeper per-directory ``.gitignore`` files are not read; :data:`SKIP_DIRS` always applies
    on top and takes precedence.
    """
    global _pathspec_warned
    try:
        import pathspec
    except ImportError:
        if not _pathspec_warned:
            logger.info(
                "pathspec not installed; .gitignore patterns are ignored and only "
                "SKIP_DIRS + the extension allowlist filter the walk."
            )
            _pathspec_warned = True
        return None

    lines: list[str] = []
    for rel in (".gitignore", ".git/info/exclude"):
        candidate = Path(root) / rel
        try:
            if candidate.is_file():
                lines.extend(candidate.read_text(encoding="utf-8", errors="ignore").splitlines())
        except OSError:  # pragma: no cover - unreadable ignore file is non-fatal
            continue
    if not lines:
        return None
    # pathspec >= 1.0 renamed the gitignore pattern factory from the (now
    # deprecated) "gitwildmatch" to "gitignore"; fall back for older versions.
    try:
        return pathspec.PathSpec.from_lines("gitignore", lines)
    except (ValueError, KeyError, LookupError):
        return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def is_linked_worktree(directory: str) -> bool:
    """Whether ``directory`` is a linked git worktree (``git worktree add``): a copy of another repo's files.

    A worktree's ``.git`` is a FILE pointing into the main repo's ``.git/worktrees/<name>``. A submodule also has
    a ``.git`` file, but it points into ``.git/modules/``: it is part of the project and stays indexed.
    """
    marker = os.path.join(directory, ".git")
    if not os.path.isfile(marker):
        return False
    try:
        with open(marker, encoding="utf-8", errors="ignore") as handle:
            first = handle.readline().strip()
    except OSError:
        return False
    return first.startswith("gitdir:") and "/worktrees/" in first.replace("\\", "/")


def gitignored(spec, root: str, abs_path: str, *, is_dir: bool) -> bool:
    """Return whether ``abs_path`` is excluded by the root ``spec``.

    Matching is done on the path **relative to the root** (POSIX separators);
    a trailing ``/`` is appended for directories so directory-only patterns
    match. Returns ``False`` when there is no spec.
    """
    if spec is None:
        return False
    try:
        rel = Path(abs_path).relative_to(root).as_posix()
    except ValueError:  # pragma: no cover - abs_path always under root here
        return False
    if is_dir:
        rel += "/"
    return spec.match_file(rel)


# --- Binary / hashing --------------------------------------------------------


def is_probably_binary(path: str) -> bool:
    """Heuristically decide whether a file is binary (git-style).

    Reads the first 8 KiB and returns ``True`` iff that chunk contains a NUL
    byte **or** cannot be decoded as UTF-8. Latin-1 is deliberately not used as
    a fallback: it can never fail to decode and would defeat the check. The
    extension allowlist is the primary gate; this is a cheap backstop for
    mislabeled files. An unreadable file is treated as binary (so it is skipped
    rather than hashed).
    """
    try:
        with open(path, "rb") as handle:
            chunk = handle.read(_BINARY_SNIFF_BYTES)
    except OSError:
        return True
    if b"\x00" in chunk:
        return True
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def sha256_of_file(path: str) -> str:
    """Return the hex sha256 of a file, streamed in 64 KiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- Walk (pure: filesystem -> records, no DB) -------------------------------


def scan_root(root: str, only_repo: str | None = None) -> Iterator[FileRecord]:
    """Yield a :class:`FileRecord` for every indexable file under ``root``.

    Pure: it touches the filesystem but never the database, so the walk,
    allowlist and gitignore logic are unit-testable with just a ``tmp_path``
    tree. ``root`` is normalized; a non-existent or non-directory root logs a
    warning and yields nothing.

    ``repo`` is the first path segment of ``rel_path`` under the root, or ``"."``
    for a file sitting directly in the root (the root-is-a-repo case). Symlinked
    directories are never traversed (``followlinks=False``) and symlinked files
    are skipped.
    """
    root = _normalize_path(root)
    if not Path(root).is_dir():
        logger.warning("Repo root does not exist or is not a directory, skipping: %s", root)
        return

    settings = get_settings()
    respect = settings.respect_gitignore
    spec = load_root_gitignore(root) if respect else None
    repo_specs: dict[str, object] = {}  # each repo's own .gitignore, matched relative to the repo

    def ignored(abs_path: str, *, is_dir: bool) -> bool:
        if gitignored(spec, root, abs_path, is_dir=is_dir):
            return True
        if not respect:
            return False
        rel = Path(abs_path).relative_to(root).parts
        if len(rel) < 2:  # the repo directory itself, or a file directly in the root
            return False
        repo_dir = os.path.join(root, rel[0])
        if rel[0] not in repo_specs:
            repo_specs[rel[0]] = load_root_gitignore(repo_dir)
        return gitignored(repo_specs[rel[0]], repo_dir, abs_path, is_dir=is_dir)

    # One repo only: walk its directory, paths stay relative to the root (repo = first segment).
    start = os.path.join(root, only_repo) if only_repo else root
    if not Path(start).is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
        # Prune in place so os.walk does not descend into skipped dirs.
        dirnames[:] = [
            d
            for d in dirnames
            if d not in SKIP_DIRS
            and not is_linked_worktree(os.path.join(dirpath, d))
            and not ignored(os.path.join(dirpath, d), is_dir=True)
        ]
        for fname in filenames:
            abs_path = os.path.join(dirpath, fname)
            if Path(abs_path).is_symlink():
                continue
            if not is_indexable_name(fname):
                continue
            if ignored(abs_path, is_dir=False):
                continue
            rel_path = Path(abs_path).relative_to(root).as_posix()
            repo = rel_path.split("/", 1)[0] if "/" in rel_path else "."
            yield FileRecord(
                root=root,
                repo=repo,
                rel_path=rel_path,
                abs_path=_normalize_path(abs_path),
            )


# --- Persistence -------------------------------------------------------------


def index_file(cur: psycopg.Cursor, record: FileRecord) -> str:
    """Index a single file, re-hashing only when size/mtime changed.

    Returns one of :data:`ADDED`, :data:`CHANGED`, :data:`UNCHANGED`,
    :data:`SKIPPED_LARGE` or :data:`SKIPPED_BINARY`. A file that vanished
    between the walk and the stat (TOCTOU) raises :class:`FileNotFoundError`;
    the caller counts and skips it.

    Fast-path: when a row already exists and its stored ``size`` matches and its
    stored ``mtime`` is within :data:`MTIME_EPSILON` of the current ``st_mtime``,
    the content is assumed unchanged and only ``indexed_at`` is bumped — no
    re-hash. New vs changed is decided from whether a prior row existed, not a
    fragile status-tag peek.
    """
    settings = get_settings()
    st = os.stat(record.abs_path)  # FileNotFoundError propagates to the caller
    if st.st_size > settings.index_max_file_bytes:
        return SKIPPED_LARGE

    cur.execute(
        "SELECT size, mtime, content_hash FROM files WHERE root = %s AND rel_path = %s",
        (record.root, record.rel_path),
    )
    existing = cur.fetchone()
    if (
        existing is not None
        and existing["size"] == st.st_size
        and abs(existing["mtime"] - st.st_mtime) <= MTIME_EPSILON
    ):
        cur.execute(
            "UPDATE files SET indexed_at = now() WHERE root = %s AND rel_path = %s",
            (record.root, record.rel_path),
        )
        return UNCHANGED

    if is_probably_binary(record.abs_path):
        return SKIPPED_BINARY

    digest = sha256_of_file(record.abs_path)
    cur.execute(
        "INSERT INTO files "
        "(root, repo, rel_path, abs_path, content_hash, size, mtime, indexed_at) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, now()) "
        "ON CONFLICT (root, rel_path) DO UPDATE SET "
        "repo = EXCLUDED.repo, abs_path = EXCLUDED.abs_path, "
        "content_hash = EXCLUDED.content_hash, size = EXCLUDED.size, "
        "mtime = EXCLUDED.mtime, indexed_at = now()",
        (
            record.root,
            record.repo,
            record.rel_path,
            record.abs_path,
            digest,
            st.st_size,
            st.st_mtime,
        ),
    )
    return CHANGED if existing is not None else ADDED


def _empty_counts() -> dict[str, int]:
    """Return a fresh per-repo counter dict."""
    return {
        "added": 0,
        "changed": 0,
        "unchanged": 0,
        "removed": 0,
        "skipped": 0,
        "errors": 0,
    }


def index_repos(conn: psycopg.Connection | None = None) -> dict[str, object]:
    """Scan every configured root, upsert files, and reconcile deletions.

    Walks :attr:`synapse.config.Settings.effective_repo_roots`. For each root it
    indexes every discovered file and then deletes any ``files`` rows for that
    root whose ``rel_path`` was not seen this run (per-root scope, so one root's
    sweep never deletes another's rows). Uses the ``own_conn`` pattern and runs
    in a single transaction.

    Returns ``{"roots": [...], "counts": {repo: {added, changed, unchanged,
    removed, skipped, errors}}}``; when no roots are configured it returns a
    friendly no-op dict instead of raising.
    """
    settings = get_settings()
    roots = settings.effective_repo_roots
    if not roots:
        return {
            "roots": [],
            "counts": {},
            "note": "No repo roots configured. Set SYNAPSE_REPO_ROOTS.",
        }

    counts: dict[str, dict[str, int]] = {}

    own_conn = conn is None
    conn = conn or db_connect()
    try:
        with conn.cursor(row_factory=_dict_row()) as cur, conn.transaction():
            for root in roots:
                root_counts, removed = _index_root(cur, root)
                for repo, c in root_counts.items():
                    merged = counts.setdefault(repo, _empty_counts())
                    for key, value in c.items():
                        merged[key] += value
                # Attribute removals by repo is ambiguous once files are gone;
                # fold them into a synthetic bucket keyed by root for the report.
                if removed:
                    counts.setdefault(f"(removed under {root})", _empty_counts())[
                        "removed"
                    ] += removed
    finally:
        if own_conn:
            conn.close()

    return {"roots": roots, "counts": counts}


def _reconcile_deletions(
    cur: psycopg.Cursor, root: str, seen_rel: set[str], repo: str | None = None
) -> int:
    """Delete ``files`` rows under ``root`` (only ``repo``'s when given) whose ``rel_path`` was not seen.

    Returns the number of rows removed.
    """
    cur.execute(
        "DELETE FROM files WHERE root = %s AND rel_path <> ALL(%s) AND (%s::text IS NULL OR repo = %s)",
        (root, list(seen_rel), repo, repo),
    )
    return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0


def _index_root(
    cur: psycopg.Cursor, root: str, only_repo: str | None = None
) -> tuple[dict[str, dict[str, int]], int]:
    """Index one root (or one repo of it); return per-repo counts and the number of rows removed."""
    counts: dict[str, dict[str, int]] = {}
    seen_rel: set[str] = set()
    for record in scan_root(root, only_repo=only_repo):
        repo_counts = counts.setdefault(record.repo, _empty_counts())
        try:
            status = index_file(cur, record)
        except FileNotFoundError:
            # Vanished mid-walk (TOCTOU): treat as absent, let the deletion sweep reclaim any stale row.
            continue
        except OSError:
            repo_counts["errors"] += 1
            logger.warning("Unreadable file, skipped: %s", record.abs_path)
            continue
        if status in (ADDED, CHANGED, UNCHANGED):
            repo_counts[status] += 1
            seen_rel.add(record.rel_path)
        else:  # SKIPPED_LARGE / SKIPPED_BINARY
            repo_counts["skipped"] += 1
    removed = _reconcile_deletions(cur, _normalize_path(root), seen_rel, only_repo)
    return counts, removed


def index_scope(scope, conn: psycopg.Connection | None = None) -> dict[str, object]:
    """Index the files of a process's OWN spaces (a :class:`synapse.space.Scope`): what ``memory_index`` runs.

    Read-only spaces and other spaces are never touched. A scope entry limited to one repo (a workspace opened
    on one repo) indexes, and reconciles deletions in, that repo only. Incremental like :func:`index_repos`.
    Returns totals: ``{"spaces": [...], "files", "added", "changed", "unchanged", "removed", "skipped", "errors"}``.
    """
    if scope.unscoped:
        raise ValueError("No repo root configured: nothing to index (set SYNAPSE_REPO_ROOTS).")
    totals: dict[str, object] = {"spaces": scope.spaces, **_empty_counts()}
    own_conn = conn is None
    conn = conn or db_connect()
    try:
        with conn.cursor(row_factory=_dict_row()) as cur, conn.transaction():
            for entry in scope.entries:
                counts, removed = _index_root(cur, entry.space, entry.repo)
                totals["removed"] += removed
                for c in counts.values():
                    for key, value in c.items():
                        totals[key] += value
    finally:
        if own_conn:
            conn.close()
    totals["files"] = totals["added"] + totals["changed"] + totals["unchanged"]
    return totals


# --- Thin DB indirection (keeps this module importable without a live DB) ----


def db_connect() -> psycopg.Connection:
    """Open a pgvector-registered connection (deferred import of :mod:`db`)."""
    from . import db

    return db.connect()


def _dict_row():
    """Return the psycopg ``dict_row`` factory (deferred import)."""
    from psycopg.rows import dict_row

    return dict_row
