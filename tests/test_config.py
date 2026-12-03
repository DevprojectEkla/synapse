"""Pure unit tests for config parsing and path normalization (no DB/network)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from synapse.config import Settings, _normalize_path


def _settings(**kwargs) -> Settings:
    # Avoid reading a developer .env; pass fields explicitly.
    return Settings(_env_file=None, **kwargs)


def test_repo_roots_json_array():
    s = _settings(repo_roots='["/a/b", "/c/d"]')
    assert s.repo_roots == ["/a/b", "/c/d"]


def test_repo_roots_comma_separated():
    s = _settings(repo_roots="/a/b,/c/d")
    assert s.repo_roots == ["/a/b", "/c/d"]


def test_repo_roots_newline_separated():
    s = _settings(repo_roots="/a/b\n/c/d\n")
    assert s.repo_roots == ["/a/b", "/c/d"]


def test_repo_roots_ospathsep_separated():
    raw = os.pathsep.join(["/a/b", "/c/d"])
    s = _settings(repo_roots=raw)
    assert s.repo_roots == ["/a/b", "/c/d"]


def test_repo_roots_empty_string():
    s = _settings(repo_roots="")
    assert s.repo_roots == []


def test_repo_roots_list_passthrough():
    s = _settings(repo_roots=["/a", "/b"])
    assert s.repo_roots == ["/a", "/b"]


def test_effective_repo_roots_merges_backcompat_and_dedups(tmp_path):
    a = tmp_path / "A"
    b = tmp_path / "B"
    a.mkdir()
    b.mkdir()
    s = _settings(repo_root=str(a), repo_roots=[str(b), str(a)])
    effective = s.effective_repo_roots
    # back-compat root first, then unique roots, duplicate (a) dropped.
    assert effective == [_normalize_path(str(a)), _normalize_path(str(b))]


def test_normalize_path_expands_and_resolves():
    norm = _normalize_path("~/some/../place")
    assert Path(norm).is_absolute()
    assert ".." not in norm


def test_normalize_path_containment_is_relative_to(tmp_path):
    root = tmp_path / "root"
    (root / "repo").mkdir(parents=True)
    f = root / "repo" / "file.py"
    f.write_text("x", encoding="utf-8")
    norm_root = Path(_normalize_path(str(root)))
    norm_file = Path(_normalize_path(str(f)))
    assert norm_file.is_relative_to(norm_root)
    # False-prefix trap: /root-sibling is NOT under /root.
    sibling = Path(_normalize_path(str(tmp_path / "root-sibling")))
    assert not sibling.is_relative_to(norm_root)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("/a/b", ["/a/b"]),  # a plain path: what a client gives when the root is its workspace
        ("/a, /b", ["/a", "/b"]),
        ('["/a", "/b"]', ["/a", "/b"]),
        ("/Users/me/My Projects", ["/Users/me/My Projects"]),  # spaces are not separators
    ],
)
def test_repo_roots_from_the_environment_in_every_documented_form(monkeypatch, raw, expected):
    """Through the environment (as MCP clients set it), not only as a keyword: every form .env.example shows."""
    monkeypatch.setenv("SYNAPSE_REPO_ROOTS", raw)
    assert Settings(_env_file=None).repo_roots == expected
