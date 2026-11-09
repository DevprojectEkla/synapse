"""Pure unit tests for freshness roll-up and LIKE escaping (no DB)."""

from __future__ import annotations

from synapse.memory import _like_escape, _rollup
from synapse.models import Freshness, NoteSource


def _src(repo="r", rel_path="a.py", content_hash="h"):
    return NoteSource(repo=repo, rel_path=rel_path, content_hash=content_hash)


def test_rollup_no_sources_is_unknown():
    fr = _rollup([], {})
    assert fr.state == Freshness.UNKNOWN
    assert fr.sources == []


def test_rollup_all_match_is_fresh():
    sources = [_src(rel_path="a.py", content_hash="h1"), _src(rel_path="b.py", content_hash="h2")]
    current = {("r", "a.py"): "h1", ("r", "b.py"): "h2"}
    fr = _rollup(sources, current)
    assert fr.state == Freshness.FRESH
    assert fr.stale_paths == []
    assert all(s.state == Freshness.FRESH for s in fr.sources)


def test_rollup_any_differ_is_stale():
    sources = [_src(rel_path="a.py", content_hash="h1"), _src(rel_path="b.py", content_hash="h2")]
    current = {("r", "a.py"): "h1", ("r", "b.py"): "CHANGED"}
    fr = _rollup(sources, current)
    assert fr.state == Freshness.STALE
    assert fr.stale_paths == ["b.py"]


def test_rollup_stale_dominates_unknown():
    # One source changed (stale), one source missing from the index (unknown).
    sources = [_src(rel_path="a.py", content_hash="h1"), _src(rel_path="b.py", content_hash="h2")]
    current = {("r", "a.py"): "CHANGED", ("r", "b.py"): None}
    fr = _rollup(sources, current)
    assert fr.state == Freshness.STALE
    assert fr.stale_paths == ["a.py"]


def test_rollup_unknown_when_file_missing_and_no_stale():
    sources = [_src(rel_path="a.py", content_hash="h1")]
    current = {("r", "a.py"): None}  # not indexed
    fr = _rollup(sources, current)
    assert fr.state == Freshness.UNKNOWN


def test_rollup_unknown_when_stored_hash_missing():
    sources = [NoteSource(repo="r", rel_path="a.py", content_hash=None)]  # resolvable-later
    current = {("r", "a.py"): "h1"}
    fr = _rollup(sources, current)
    assert fr.state == Freshness.UNKNOWN


def test_like_escape():
    assert _like_escape("a%b_c\\d") == "a\\%b\\_c\\\\d"
    assert _like_escape("plain") == "plain"
