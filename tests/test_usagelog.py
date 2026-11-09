"""Unit tests for the usage logger and arg summarizer (no DB)."""

from __future__ import annotations

import builtins
import json

import pytest

from synapse import mcp_log
from synapse.eval import paths, usagelog


def test_append_event_writes_one_parseable_line(tmp_path, monkeypatch):
    log = tmp_path / "usage.jsonl"
    monkeypatch.setattr(paths, "usage_log_path", lambda: log)

    usagelog.append_event({"tool": "memory_stats", "ok": True})

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"tool": "memory_stats", "ok": True}


def test_append_event_swallows_unwritable_path(tmp_path, monkeypatch):
    # Point the log at a path whose parent is a file, so mkdir/open fail.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(paths, "usage_log_path", lambda: blocker / "usage.jsonl")

    assert usagelog.append_event({"tool": "x"}) is None


def test_append_event_swallows_open_error(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "usage_log_path", lambda: tmp_path / "usage.jsonl")

    def _boom(*args, **kwargs):
        raise OSError("nope")

    monkeypatch.setattr(builtins, "open", _boom)
    assert usagelog.append_event({"tool": "x"}) is None


def test_summarize_args_memory_add_excludes_text():
    summary = mcp_log.summarize_args(
        "memory_add",
        {"type": "fact", "title": "secret title", "content": "secret body"},
    )
    assert summary["title_len"] == len("secret title")
    assert summary["content_len"] == len("secret body")
    assert "secret title" not in json.dumps(summary)
    assert "secret body" not in json.dumps(summary)


@pytest.mark.parametrize("tool", ["memory_search", "memory_locate"])
def test_summarize_args_query_truncated_with_limit(tool):
    summary = mcp_log.summarize_args(tool, {"query": "q" * 500, "limit": 7})
    assert summary["limit"] == 7
    assert len(summary["query"]) == 200
