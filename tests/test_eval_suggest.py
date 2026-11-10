"""Pure unit tests for usage-query suggestion ranking and the log reader."""

from __future__ import annotations

import json

from synapse.eval import paths, suggest, usagelog
from synapse.models import EvalDataset, EvalCase

_EMPTY = EvalDataset(version="t", cases=[])


def _event(query, *, tool="memory_search", result_count=3, ok=True, timestamp="2026-01-01T00:00:00+00:00"):
    return {
        "timestamp": timestamp,
        "tool": tool,
        "args_summary": {"query": query},
        "result_count": result_count,
        "note_ids": [],
        "latency_ms": 1.0,
        "ok": ok,
    }


def test_empty_events_empty_output():
    assert suggest.rank_suggestions([], _EMPTY) == []


def test_zero_result_ranks_above_always_hit():
    events = [
        _event("hits every time", result_count=5),
        _event("hits every time", result_count=5),
        _event("found nothing", result_count=0),
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert out[0]["query"] == "found nothing"
    assert out[0]["zero_result"] is True
    assert out[0]["reason"] == "0 results"
    assert out[0]["count"] == 1


def test_memory_locate_zero_result_is_hard_miss():
    events = [
        _event("some search that hits", result_count=4),
        _event("locate miss", tool="memory_locate", result_count=0),
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert out[0]["query"] == "locate miss"
    assert out[0]["zero_result"] is True


def test_recurrence_ordering_within_bucket():
    events = [
        _event("rare query", result_count=2),
        _event("common query", result_count=2),
        _event("common query", result_count=2),
        _event("common query", result_count=2),
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert out[0]["query"] == "common query"
    assert out[0]["count"] == 3
    assert out[1]["query"] == "rare query"


def test_last_seen_is_max_timestamp():
    events = [
        _event("q", timestamp="2026-01-01T00:00:00+00:00"),
        _event("q", timestamp="2026-05-05T00:00:00+00:00"),
        _event("q", timestamp="2026-03-03T00:00:00+00:00"),
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert out[0]["last_seen"] == "2026-05-05T00:00:00+00:00"


def test_equal_count_breaks_on_last_seen_then_text_deterministic():
    events = [
        _event("alpha", timestamp="2026-01-01T00:00:00+00:00"),
        _event("beta", timestamp="2026-02-02T00:00:00+00:00"),
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert out[0]["query"] == "beta"
    assert out[1]["query"] == "alpha"
    assert suggest.rank_suggestions(events, _EMPTY) == out


def test_covered_queries_excluded():
    ds = EvalDataset(
        version="t",
        cases=[EvalCase(label="l", query="Already Covered", expected=["x"])],
    )
    events = [_event("already covered"), _event("fresh query", result_count=0)]
    out = suggest.rank_suggestions(events, ds)
    assert [s["query"] for s in out] == ["fresh query"]


def test_limit_slices_after_sort():
    events = []
    for i in range(5):
        events.append(_event(f"query {i}", result_count=i))
    events.append(_event("zero miss", result_count=0))
    out = suggest.rank_suggestions(events, _EMPTY, limit=1)
    assert len(out) == 1
    assert out[0]["query"] == "zero miss"


def test_non_query_tools_and_errors_ignored():
    events = [
        _event("good query", result_count=0),
        _event("ignored add", tool="memory_add"),
        _event("errored", ok=False, result_count=0),
        {"tool": "memory_search", "ok": True, "args_summary": {}, "result_count": 0, "timestamp": "t"},
    ]
    out = suggest.rank_suggestions(events, _EMPTY)
    assert [s["query"] for s in out] == ["good query"]


def test_suggestions_serialize_to_json_with_documented_keys():
    out = suggest.rank_suggestions([_event("q", result_count=0)], _EMPTY)
    dumped = json.loads(json.dumps(out))
    assert set(dumped[0]) == {"query", "reason", "count", "zero_result", "last_seen"}


def test_read_events_returns_empty_for_absent_file(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "usage_log_path", lambda: tmp_path / "nope.jsonl")
    assert usagelog.read_events() == []


def test_read_events_skips_blank_and_unparseable(tmp_path, monkeypatch):
    log = tmp_path / "usage.jsonl"
    log.write_text(
        '{"tool": "memory_search", "ok": true}\n'
        "\n"
        "not valid json\n"
        '   \n'
        '{"tool": "memory_locate", "ok": false}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(paths, "usage_log_path", lambda: log)
    events = usagelog.read_events()
    assert len(events) == 2
    assert events[0]["tool"] == "memory_search"
    assert events[1]["tool"] == "memory_locate"
