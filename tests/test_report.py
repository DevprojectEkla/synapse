"""Unit tests for the pure report aggregation (no DB, no file IO)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from synapse.eval.report import build_report

NOW = datetime(2026, 11, 9, 17, 0, 0, tzinfo=timezone.utc)


def _event(tool, latency, result_count=None, ts=None, ok=True):
    return {
        "timestamp": (ts or NOW).isoformat(),
        "tool": tool,
        "args_summary": {},
        "result_count": result_count,
        "note_ids": [],
        "latency_ms": latency,
        "ok": ok,
    }


def _history(timestamp, p1, p3, p5, mrr):
    return {
        "timestamp": timestamp,
        "ks": [1, 3, 5],
        "precision_at_k": {"1": p1, "3": p3, "5": p5},
        "recall_at_k": {"1": p1, "3": p3, "5": p5},
        "mrr": mrr,
        "n_cases": 5,
        "n_errors": 0,
        "dataset_version": "2026.11.09",
    }


def test_per_tool_counts_median_p95():
    events = [
        _event("memory_search", 10.0, result_count=3),
        _event("memory_search", 20.0, result_count=0),
        _event("memory_search", 30.0, result_count=1),
        _event("memory_add", 100.0),
    ]
    data = build_report(events, [], "7d", NOW)
    assert data.usage.total_calls == 4
    search = data.usage.per_tool["memory_search"]
    assert search.count == 3
    assert search.latency_ms_median == 20.0
    assert search.latency_ms_p95 == 30.0
    assert data.usage.per_tool["memory_add"].count == 1


def test_search_hit_rate():
    events = [
        _event("memory_search", 10.0, result_count=3),
        _event("memory_search", 20.0, result_count=0),
        _event("memory_search", 30.0, result_count=1),
        _event("memory_search", 40.0, result_count=None),
    ]
    data = build_report(events, [], "7d", NOW)
    assert data.usage.search_hit_rate == 0.5


def test_window_excludes_old_events():
    recent = _event("memory_search", 10.0, result_count=1, ts=NOW - timedelta(hours=1))
    old = _event("memory_search", 99.0, result_count=1, ts=NOW - timedelta(days=30))
    data = build_report([recent, old], [], "7d", NOW)
    assert data.usage.total_calls == 1
    assert data.usage.per_tool["memory_search"].count == 1


def test_latest_and_delta():
    history = [
        _history("2026-11-08T10:00:00+00:00", 0.8, 0.4, 0.4, 0.8),
        _history("2026-11-09T16:40:00+00:00", 0.8, 0.53, 0.4, 0.86),
    ]
    data = build_report([], history, "7d", NOW)
    assert data.retrieval.latest is not None
    assert data.retrieval.latest.precision_at_k[3] == 0.53
    assert data.retrieval.previous_timestamp == "2026-11-08T10:00:00+00:00"
    assert data.retrieval.delta is not None
    assert data.retrieval.delta["precision_at_k@3"] == pytest.approx(0.13)
    assert data.retrieval.delta["mrr"] == pytest.approx(0.06)


def test_single_run_has_no_delta():
    history = [_history("2026-11-09T16:40:00+00:00", 0.8, 0.5, 0.4, 0.86)]
    data = build_report([], history, "7d", NOW)
    assert data.retrieval.latest is not None
    assert data.retrieval.delta is None
    assert data.retrieval.previous_timestamp is None


def test_all_empty_is_valid_mostly_null():
    data = build_report([], [], "7d", NOW)
    assert data.usage.total_calls == 0
    assert data.usage.per_tool == {}
    assert data.usage.search_hit_rate is None
    assert data.retrieval.latest is None
    assert data.sources.usage_log_present is False
    assert data.sources.history_present is False
    assert data.model_dump(mode="json")


def test_skipped_lines_passed_through():
    data = build_report([], [], "7d", NOW, skipped_log_lines=4)
    assert data.usage.skipped_log_lines == 4


def test_bad_window_raises():
    with pytest.raises(ValueError):
        build_report([], [], "7days", NOW)
    with pytest.raises(ValueError):
        build_report([], [], "", NOW)


def test_tokens_served_are_estimated_from_result_chars_and_skip_old_events():
    sized = {**_event("memory_get_context", 5.0), "result_chars": 4000}
    legacy = _event("memory_get_context", 5.0)  # logged before the size existed
    data = build_report([sized, legacy], [], "7d", NOW)

    tool = data.usage.per_tool["memory_get_context"]
    assert tool.count == 2
    assert tool.result_chars_total == 4000
    assert tool.approx_tokens_total == 1000
