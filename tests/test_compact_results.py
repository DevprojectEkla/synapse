"""Compact, size-capped MCP results and ``memory_get`` to expand them.

Large tool results are dropped by MCP clients, which then scan the repo instead. ``memory_search`` and
``memory_get_context`` are compact by default and capped by a character budget; ``memory_get`` returns full notes.
"""

from __future__ import annotations

import json
import types
import uuid

import pytest

from synapse import mcp_server, memory
from synapse.config import get_settings


@pytest.fixture(autouse=True)
def no_near_duplicate_skip(monkeypatch):
    """These notes look alike on purpose: none must be skipped as a near-duplicate."""
    monkeypatch.setattr(get_settings(), "similarity_threshold", 1.01, raising=False)


# --------------------------------------------------------------------------- unit: budget and truncation
def test_the_budget_keeps_leading_items_and_says_how_many_were_omitted():
    items = [{"i": n, "text": "x" * 100} for n in range(10)]
    size = len(json.dumps(items[0]))
    kept = mcp_server._apply_budget(items, max_chars=3 * size + size // 2)
    assert [k["i"] for k in kept[:-1]] == [0, 1, 2]
    assert kept[-1]["truncated"] is True and kept[-1]["omitted"] == 7 and "memory_get" in kept[-1]["hint"]


def test_the_budget_always_keeps_one_item_and_adds_no_marker_when_all_fit():
    big = [{"text": "x" * 1000}, {"text": "y"}]
    kept = mcp_server._apply_budget(big, max_chars=10)
    assert kept[0] == big[0] and kept[1]["omitted"] == 1
    small = [{"a": 1}, {"b": 2}]
    assert mcp_server._apply_budget(small, max_chars=1000) == small


def test_a_long_note_is_cut_with_a_pointer_to_memory_get(monkeypatch):
    long = {"id": "n1", "content": "word " * 200}
    monkeypatch.setattr(mcp_server, "_note_dict", lambda note: dict(note.data))
    d = mcp_server._compact_note_dict(types.SimpleNamespace(data=long))
    assert d["content_truncated"] is True
    assert d["content"].startswith("word word") and "call memory_get with this id" in d["content"]
    assert len(d["content"]) < mcp_server.SUMMARY_CHARS + 80
    short = mcp_server._compact_note_dict(types.SimpleNamespace(data={"id": "n2", "content": "short"}))
    assert short == {"id": "n2", "content": "short"}


# --------------------------------------------------------------------------- integration: throwaway database
def _add(title, content, conn):
    return memory.add("fact", title, content, repos=["proj"], conn=conn).created.id


def test_get_notes_keeps_the_order_asked_and_skips_unknown_ids(throwaway_db):
    a = _add("first note", "alpha content", throwaway_db)
    b = _add("second note", "beta content", throwaway_db)
    got = memory.get_notes([b, str(uuid.uuid4()), a], conn=throwaway_db)
    assert [n.note.id for n in got] == [b, a]
    assert memory.get_notes([], conn=throwaway_db) == []


def test_the_tools_are_compact_by_default_and_memory_get_expands(throwaway_db):
    content = "the deploy script needs the VPN; " * 40  # well past SUMMARY_CHARS
    note_id = _add("deploy needs the VPN", content, throwaway_db)

    context = mcp_server.memory_get_context("proj")
    entry = next(e for e in context if e.get("id") == str(note_id))
    assert entry["content_truncated"] is True and len(entry["content"]) < len(content)
    assert set(entry["freshness"]) == {"state", "stale_paths"}

    found = mcp_server.memory_search("deploy VPN", repos=["proj"])
    assert found[0]["note"]["content_truncated"] is True

    full = mcp_server.memory_get([str(note_id)])
    assert full[0]["content"] == content and "content_truncated" not in full[0]

    detailed = mcp_server.memory_get_context("proj", detail="full")
    assert next(e for e in detailed if e.get("id") == str(note_id))["content"] == content


def test_results_respect_the_size_cap(throwaway_db):
    for n in range(12):
        _add(f"note {n}", f"topic {n} " + "filler " * 60, throwaway_db)
    capped = mcp_server.memory_get_context("proj", max_chars=1500)
    assert capped[-1]["truncated"] is True
    assert len(json.dumps(capped[:-1], default=str)) <= 1500 + 600  # the first item is always kept
