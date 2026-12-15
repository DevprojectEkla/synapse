"""Unit tests for the instrument wrapper and install() (no DB)."""

from __future__ import annotations

import pytest

from synapse import mcp_log
from synapse.eval import usagelog


@pytest.fixture(autouse=True)
def _silence_log(monkeypatch):
    monkeypatch.setattr(usagelog, "append_event", lambda event: None)


def test_instrument_returns_identical_result(monkeypatch):
    sentinel = object()
    seen = {}

    def inner(**kwargs):
        return sentinel

    def record(tool, kwargs, result, ok, latency_ms):
        seen.update(ok=ok, result=result)

    monkeypatch.setattr(mcp_log, "_emit", record)
    wrapped = mcp_log.instrument("memory_stats", inner)

    assert wrapped() is sentinel
    assert seen["ok"] is True
    assert seen["result"] is sentinel


def test_instrument_propagates_exception_with_ok_false(monkeypatch):
    boom = RuntimeError("boom")
    seen = {}

    def inner(**kwargs):
        raise boom

    def record(tool, kwargs, result, ok, latency_ms):
        seen.update(ok=ok)

    monkeypatch.setattr(mcp_log, "_emit", record)
    wrapped = mcp_log.instrument("memory_search", inner)

    with pytest.raises(RuntimeError) as exc:
        wrapped(query="x")
    assert exc.value is boom
    assert seen["ok"] is False


def test_instrument_unaffected_by_logging_error(monkeypatch):
    sentinel = object()

    def inner(**kwargs):
        return sentinel

    def boom(*args, **kwargs):
        raise RuntimeError("log blew up")

    monkeypatch.setattr(mcp_log, "_emit", boom)
    wrapped = mcp_log.instrument("memory_stats", inner)

    assert wrapped() is sentinel

    def raising(**kwargs):
        raise ValueError("tool failed")

    wrapped_err = mcp_log.instrument("memory_stats", raising)
    with pytest.raises(ValueError):
        wrapped_err()


def test_install_is_idempotent():
    from synapse.mcp_server import mcp

    mcp_log.install(mcp)
    fns_first = {n: t.fn for n, t in mcp._tool_manager._tools.items()}
    mcp_log.install(mcp)
    fns_second = {n: t.fn for n, t in mcp._tool_manager._tools.items()}
    assert fns_first == fns_second


def test_install_leaves_schemas_and_tool_set_intact():
    from synapse.mcp_server import mcp

    before = {
        n: (t.description, t.parameters)
        for n, t in mcp._tool_manager._tools.items()
    }
    mcp_log.install(mcp)
    after = {
        n: (t.description, t.parameters)
        for n, t in mcp._tool_manager._tools.items()
    }
    assert after == before
    assert len(after) == 11


def test_emit_records_the_size_served_to_the_agent(monkeypatch):
    events = []
    monkeypatch.setattr(usagelog, "append_event", events.append)
    result = [{"note": {"id": "a", "content": "x" * 100}}]

    mcp_log._emit("memory_search", {"query": "q"}, result, True, 1.0)

    assert events[0]["result_chars"] == len(__import__("json").dumps(result))


def test_emit_records_no_size_for_a_failed_call(monkeypatch):
    events = []
    monkeypatch.setattr(usagelog, "append_event", events.append)

    mcp_log._emit("memory_search", {"query": "q"}, None, False, 1.0)

    assert events[0]["result_chars"] is None
