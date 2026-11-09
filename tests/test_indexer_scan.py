"""Pure unit tests for the indexer walk, allowlist, binary/large detection,
gitignore handling, repo-derivation and the fast-path decision (no DB)."""

from __future__ import annotations

import os

import pytest

from synapse import indexer
from synapse.config import _normalize_path


def test_is_indexable_name_extensions():
    assert indexer.is_indexable_name("main.py")
    assert indexer.is_indexable_name("schema.sql")
    assert not indexer.is_indexable_name("photo.png")
    # multi-dotted name: suffix is only the LAST component.
    assert not indexer.is_indexable_name("archive.tar.gz")


def test_is_indexable_name_exact_filenames():
    assert indexer.is_indexable_name("Dockerfile")
    assert indexer.is_indexable_name("go.mod")
    # .env.example lives in the filename set (suffix would be ".example").
    assert indexer.is_indexable_name(".env.example")


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scan_root_repo_derivation_parent_root(tmp_path):
    _write(tmp_path / "billing" / "migrations.go", "package main")
    records = list(indexer.scan_root(str(tmp_path)))
    assert len(records) == 1
    rec = records[0]
    assert rec.repo == "billing"
    assert rec.rel_path == "billing/migrations.go"
    assert rec.abs_path == _normalize_path(str(tmp_path / "billing" / "migrations.go"))


def test_scan_root_repo_derivation_root_is_repo(tmp_path):
    # A file directly under the root -> repo "."
    _write(tmp_path / "migrations.go", "package main")
    records = list(indexer.scan_root(str(tmp_path)))
    assert len(records) == 1
    assert records[0].repo == "."
    assert records[0].rel_path == "migrations.go"


def test_scan_root_prunes_skip_dirs(tmp_path):
    _write(tmp_path / "repo" / "keep.py")
    _write(tmp_path / "repo" / "node_modules" / "dep.js")
    _write(tmp_path / "repo" / ".git" / "config.py")
    rels = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "repo/keep.py" in rels
    assert not any("node_modules" in r for r in rels)
    assert not any(".git" in r for r in rels)


def test_scan_root_skips_non_indexable(tmp_path):
    _write(tmp_path / "repo" / "keep.py")
    _write(tmp_path / "repo" / "image.png", "notpng")
    rels = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert rels == {"repo/keep.py"}


def test_scan_root_skips_symlink_files(tmp_path):
    target = tmp_path / "repo" / "real.py"
    _write(target)
    link = tmp_path / "repo" / "link.py"
    os.symlink(target, link)
    rels = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "repo/real.py" in rels
    assert "repo/link.py" not in rels


def test_scan_root_respects_gitignore(tmp_path, monkeypatch):
    pytest.importorskip("pathspec")
    _write(tmp_path / ".gitignore", "ignored.py\n")
    _write(tmp_path / "repo" / "keep.py")
    _write(tmp_path / "ignored.py")
    rels = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "repo/keep.py" in rels
    assert "ignored.py" not in rels


def test_scan_root_missing_root_returns_empty(tmp_path):
    assert list(indexer.scan_root(str(tmp_path / "does-not-exist"))) == []


def test_is_probably_binary_nul_byte(tmp_path):
    f = tmp_path / "bin.sql"
    f.write_bytes(b"SELECT 1;\x00rest")
    assert indexer.is_probably_binary(str(f))


def test_is_probably_binary_invalid_utf8_latin1(tmp_path):
    # Valid Latin-1 but invalid UTF-8 (0xE9 'é' alone) -> treated as binary.
    f = tmp_path / "latin.txt"
    f.write_bytes(b"caf\xe9")
    assert indexer.is_probably_binary(str(f))


def test_is_probably_binary_plain_text(tmp_path):
    f = tmp_path / "ok.py"
    f.write_text("print('héllo')", encoding="utf-8")
    assert not indexer.is_probably_binary(str(f))


class _FakeCursor:
    """Minimal cursor stub recording SQL and returning a canned existing row."""

    def __init__(self, existing=None):
        self._existing = existing
        self.executed: list[tuple[str, tuple]] = []
        self._last = None

    def execute(self, sql, params=()):
        self.executed.append((sql, params))
        if sql.startswith("SELECT size, mtime"):
            self._last = self._existing
        else:
            self._last = None

    def fetchone(self):
        return self._last


def test_index_file_fast_path_unchanged_skips_rehash(tmp_path):
    f = tmp_path / "repo" / "a.py"
    _write(f, "content")
    record = indexer.FileRecord(
        root=str(tmp_path),
        repo="repo",
        rel_path="repo/a.py",
        abs_path=str(f),
    )
    st = os.stat(f)
    existing = {"size": st.st_size, "mtime": st.st_mtime, "content_hash": "cached"}
    cur = _FakeCursor(existing=existing)
    status = indexer.index_file(cur, record)
    assert status == indexer.UNCHANGED
    # Only SELECT + the indexed_at bump UPDATE ran; no INSERT (no re-hash).
    assert any(s.startswith("UPDATE files SET indexed_at") for s, _ in cur.executed)
    assert not any(s.startswith("INSERT INTO files") for s, _ in cur.executed)


def test_index_file_changed_triggers_insert(tmp_path):
    f = tmp_path / "repo" / "a.py"
    _write(f, "content")
    record = indexer.FileRecord(
        root=str(tmp_path), repo="repo", rel_path="repo/a.py", abs_path=str(f)
    )
    existing = {"size": 999, "mtime": 0.0, "content_hash": "old"}
    cur = _FakeCursor(existing=existing)
    status = indexer.index_file(cur, record)
    assert status == indexer.CHANGED
    assert any(s.startswith("INSERT INTO files") for s, _ in cur.executed)


def test_index_file_new_triggers_added(tmp_path):
    f = tmp_path / "repo" / "a.py"
    _write(f, "content")
    record = indexer.FileRecord(
        root=str(tmp_path), repo="repo", rel_path="repo/a.py", abs_path=str(f)
    )
    cur = _FakeCursor(existing=None)
    status = indexer.index_file(cur, record)
    assert status == indexer.ADDED


def test_index_file_large_skipped(tmp_path, monkeypatch):
    f = tmp_path / "repo" / "big.py"
    _write(f, "x" * 100)
    record = indexer.FileRecord(
        root=str(tmp_path), repo="repo", rel_path="repo/big.py", abs_path=str(f)
    )
    monkeypatch.setattr(
        indexer.get_settings(), "index_max_file_bytes", 10, raising=False
    )
    cur = _FakeCursor(existing=None)
    assert indexer.index_file(cur, record) == indexer.SKIPPED_LARGE
