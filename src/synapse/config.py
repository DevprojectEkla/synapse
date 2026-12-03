"""Application configuration.

Settings are loaded from environment variables (prefix ``SYNAPSE_``) and an
optional ``.env`` file via pydantic-settings.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Split raw env strings on commas and newlines (never on whitespace: macOS
# paths routinely contain spaces).
_ROOTS_SPLIT_RE = re.compile(r"[,\n]")


def _normalize_path(p: str) -> str:
    """Canonicalize a filesystem path for apples-to-apples comparison.

    Expands ``~``, resolves ``.``/``..`` and symlinked parents, and returns an
    absolute path **whether or not it currently exists** (``strict=False``).
    This is the single normalizer used for both configured roots and any
    caller-supplied path, so every containment test compares like with like.
    """
    return str(Path(p).expanduser().resolve(strict=False))


class Settings(BaseSettings):
    """Runtime configuration for synapse.

    All fields can be overridden with environment variables using the
    ``SYNAPSE_`` prefix, e.g. ``SYNAPSE_DB_PORT=5433``.
    """

    model_config = SettingsConfigDict(
        env_prefix="SYNAPSE_",
        env_file=".env",
        extra="ignore",
    )

    # --- Database ---
    db_host: str = "localhost"
    db_port: int = 5433
    db_name: str = "synapse"
    db_user: str = "synapse"
    db_password: str = "synapse"

    # --- Embeddings ---
    embedding_model: str = "jinaai/jina-embeddings-v2-base-code"
    embedding_dim: int = 768
    fastembed_cache_dir: str | None = None

    # --- Behaviour ---
    similarity_threshold: float = 0.90
    # --- Spaces (see synapse.space) ---
    # Offer the memory_search_all tool: a read-only search across every space. Off by default, so a client that
    # does not opt in can never reach another space's notes.
    cross_space: bool = False  # SYNAPSE_CROSS_SPACE
    # Other spaces this process may READ, in addition to its roots' (e.g. a shared knowledge space): their notes
    # show up in search, context and memory_get with their `space`, but cannot be written, linked or deprecated.
    # Same forms as SYNAPSE_REPO_ROOTS.
    read_spaces: Annotated[list[str], NoDecode] = Field(default_factory=list)  # SYNAPSE_READ_SPACES

    # --- Repo roots / file index ---
    # A root is a PARENT directory whose immediate children are repos; see the
    # indexer module and ``.env.example`` for the repo-derivation contract.
    # NoDecode: pydantic-settings would JSON-decode a list field before the validator below, rejecting the plain
    # path and comma forms; the validator parses every form itself (JSON included).
    repo_roots: Annotated[list[str], NoDecode] = Field(default_factory=list)  # SYNAPSE_REPO_ROOTS
    repo_root: str | None = None  # SYNAPSE_REPO_ROOT (back-compat, single root)
    index_max_file_bytes: int = 2_000_000  # SYNAPSE_INDEX_MAX_FILE_BYTES
    respect_gitignore: bool = True  # SYNAPSE_RESPECT_GITIGNORE

    # --- Eval / usage tracking ---
    usage_log_path: str | None = None  # SYNAPSE_USAGE_LOG_PATH
    eval_history_path: str | None = None  # SYNAPSE_EVAL_HISTORY_PATH
    usage_logging_enabled: bool = True  # SYNAPSE_USAGE_LOGGING_ENABLED

    @field_validator("repo_roots", "read_spaces", mode="before")
    @classmethod
    def _parse_repo_roots(cls, value: object) -> object:
        """Parse ``SYNAPSE_REPO_ROOTS`` from env, tolerant of human input.

        Accepts (in order of preference):

        * a JSON array (the canonical, unambiguous form pydantic-settings
          expects), e.g. ``["/a","/b"]``;
        * a comma- or newline-separated list, e.g. ``/a,/b``;
        * an ``os.pathsep``-separated list (``:`` on POSIX, ``;`` on Windows).

        A value that is already a list (set programmatically, or decoded by
        pydantic's JSON pass) is returned unchanged. Paths are **not**
        normalized here — normalization happens once in
        :attr:`effective_repo_roots` so roots and incoming paths share a single
        normalizer.
        """
        if isinstance(value, list):
            return value
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            return json.loads(text)
        parts: list[str] = []
        for segment in _ROOTS_SPLIT_RE.split(text):
            segment = segment.strip()
            if not segment:
                continue
            if os.pathsep in segment:
                parts.extend(p.strip() for p in segment.split(os.pathsep) if p.strip())
            else:
                parts.append(segment)
        return parts

    @property
    def dsn(self) -> str:
        """Return a ``postgresql://`` connection string built from DB fields."""
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def effective_repo_roots(self) -> list[str]:
        """Return the merged, normalized, de-duplicated list of repo roots.

        Combines the back-compat single :attr:`repo_root` (first, if set) with
        :attr:`repo_roots`, normalizes each via :func:`_normalize_path`, and
        drops duplicates while preserving order.
        """
        roots: list[str] = []
        raw_roots = ([self.repo_root] if self.repo_root else []) + list(self.repo_roots)
        for raw in raw_roots:
            norm = _normalize_path(raw)
            if norm and norm not in roots:
                roots.append(norm)
        return roots


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()
