"""Integration tests for the freshness cycle on a THROWAWAY database.

Covers: index a fixture tree, add(sources) -> search shows ``fresh``, mutate +
re-index -> ``stale``, verify -> ``fresh`` again, no-sources note -> ``unknown``,
source not in index -> resolvable-later/``unknown``, and that batched freshness
is exactly two queries regardless of note/source count.
"""

from __future__ import annotations

import pytest

from synapse import indexer, memory
from synapse.config import get_settings
from synapse.models import Freshness


@pytest.fixture()
def repo_tree(tmp_path, monkeypatch):
    """Create a fixture repo tree and point the settings singleton at it."""
    (tmp_path / "proj").mkdir()
    f = tmp_path / "proj" / "app.py"
    f.write_text("print('v1')\n", encoding="utf-8")
    settings = get_settings()
    monkeypatch.setattr(settings, "repo_root", None, raising=False)
    monkeypatch.setattr(settings, "repo_roots", [str(tmp_path)], raising=False)
    return tmp_path, f


def _query_count(conn):
    """Return a counter that tallies executed statements on a wrapped cursor."""

    class _Counting:
        def __init__(self, inner):
            self._inner = inner
            self.count = 0

        def execute(self, *a, **k):
            self.count += 1
            return self._inner.execute(*a, **k)

        def fetchall(self):
            return self._inner.fetchall()

        def fetchone(self):
            return self._inner.fetchone()

    return _Counting


def test_full_freshness_cycle(throwaway_db, repo_tree):
    tmp_path, f = repo_tree
    # Index the tree into the throwaway db.
    indexer.index_repos(conn=throwaway_db)

    # Add a note anchored to the file -> fresh.
    # rel_path is relative to the ROOT (includes the repo segment), per the
    # indexer's repo-derivation contract.
    result = memory.add(
        "fact",
        "app entrypoint",
        "the app prints a version banner",
        repos=["proj"],
        sources=[{"repo": "proj", "rel_path": "proj/app.py"}],
        conn=throwaway_db,
    )
    assert result.created is not None
    assert result.sources == [
        {"repo": "proj", "rel_path": "proj/app.py", "resolved": True}
    ]
    note_id = result.created.id

    nwf = memory.get_note(note_id, conn=throwaway_db)
    assert nwf.freshness.state == Freshness.FRESH

    results = memory.search("version banner", conn=throwaway_db)
    match = [r for r in results if r.note.id == note_id]
    assert match and match[0].freshness.state == Freshness.FRESH

    # Mutate the file + re-index -> stale.
    f.write_text("print('v2 changed')\n", encoding="utf-8")
    indexer.index_repos(conn=throwaway_db)
    nwf = memory.get_note(note_id, conn=throwaway_db)
    assert nwf.freshness.state == Freshness.STALE
    assert nwf.freshness.stale_paths == ["proj/app.py"]

    # Verify -> fresh again.
    nwf = memory.verify(note_id, conn=throwaway_db)
    assert nwf.freshness.state == Freshness.FRESH
    assert nwf.note.last_verified_at is not None


def test_no_sources_note_is_unknown(throwaway_db, repo_tree):
    result = memory.add(
        "fact",
        "a sourceless observation",
        "no files anchored here",
        repos=["proj"],
        conn=throwaway_db,
    )
    nwf = memory.get_note(result.created.id, conn=throwaway_db)
    assert nwf.freshness.state == Freshness.UNKNOWN


def test_source_not_in_index_is_resolvable_later(throwaway_db, repo_tree):
    # File not indexed -> stored resolvable-later, reads unknown.
    result = memory.add(
        "fact",
        "points at an unindexed file",
        "the target file has not been indexed yet",
        repos=["proj"],
        sources=[{"repo": "proj", "rel_path": "proj/not_indexed.py"}],
        conn=throwaway_db,
    )
    assert result.sources == [
        {"repo": "proj", "rel_path": "proj/not_indexed.py", "resolved": False}
    ]
    nwf = memory.get_note(result.created.id, conn=throwaway_db)
    assert nwf.freshness.state == Freshness.UNKNOWN


def test_batched_freshness_is_two_queries(throwaway_db, repo_tree):
    tmp_path, f = repo_tree
    # Add a second file so there are multiple distinct sources.
    g = tmp_path / "proj" / "util.py"
    g.write_text("x = 1\n", encoding="utf-8")
    indexer.index_repos(conn=throwaway_db)

    distinct_bodies = [
        "the database migration runner applies schema changes on boot",
        "pagination uses keyset cursors over the created_at index",
        "the auth middleware rejects expired bearer tokens with a 401",
    ]
    ids = []
    for i, body in enumerate(distinct_bodies):
        r = memory.add(
            "fact",
            f"distinct subject {i}: {body[:20]}",
            body,
            repos=["proj"],
            sources=[
                {"repo": "proj", "rel_path": "proj/app.py"},
                {"repo": "proj", "rel_path": "proj/util.py"},
            ],
            conn=throwaway_db,
        )
        assert r.created is not None, "unexpected near-duplicate; bodies too similar"
        ids.append(str(r.created.id))

    counting_factory = _query_count(throwaway_db)
    with throwaway_db.cursor(row_factory=_dict_row()) as inner:
        counter = counting_factory(inner)
        memory._freshness_for_notes(counter, ids)
        # Two queries regardless of 3 notes x 2 sources.
        assert counter.count == 2


def _dict_row():
    from psycopg.rows import dict_row

    return dict_row


def test_locate_finds_indexed_files(throwaway_db, repo_tree):
    indexer.index_repos(conn=throwaway_db)
    hits = memory.locate("app", conn=throwaway_db)
    assert any(h.rel_path == "proj/app.py" for h in hits)
    # repo filter
    hits_scoped = memory.locate("app", repo="proj", conn=throwaway_db)
    assert hits_scoped and all(h.repo == "proj" for h in hits_scoped)
    assert memory.locate("app", repo="nonexistent", conn=throwaway_db) == []
