"""Adapter that logs one usage event per MCP tool call.

``install(mcp)`` wraps each registered tool's ``Tool.fn`` in place with a sync
instrument that records latency and a privacy-safe summary of args/result. Note
content is never logged. Wrapping, summarizing and writing can never break or
alter a tool call.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Callable

from . import config
from .eval import usagelog
from .models import UsageEvent

_QUERY_TOOLS = {"memory_search", "memory_locate"}


def summarize_args(tool_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return a privacy-safe summary of a tool call's arguments."""
    if tool_name in _QUERY_TOOLS:
        summary: dict[str, Any] = {
            "query": str(kwargs.get("query", ""))[:200],
            "limit": kwargs.get("limit"),
        }
        for key in ("repos", "types", "tags", "repo"):
            if kwargs.get(key) is not None:
                summary[key] = kwargs[key]
        return summary
    if tool_name == "memory_add":
        return {
            "type": kwargs.get("type"),
            "title_len": len(kwargs.get("title") or ""),
            "content_len": len(kwargs.get("content") or ""),
            "n_sources": len(kwargs.get("sources") or []),
        }
    if tool_name == "memory_update":
        fields = [
            k
            for k in ("title", "content", "repos", "tags", "confidence", "status")
            if kwargs.get(k) is not None
        ]
        return {
            "id": kwargs.get("id"),
            "fields": fields,
            "n_sources": len(kwargs.get("sources") or []),
        }
    if tool_name in ("memory_deprecate", "memory_verify"):
        return {"id": kwargs.get("id")}
    if tool_name == "memory_get":
        return {"n_ids": len(kwargs.get("ids") or [])}
    if tool_name == "memory_get_context":
        return {"repo": kwargs.get("repo"), "limit": kwargs.get("limit")}
    if tool_name == "memory_link":
        return {
            "from_id": kwargs.get("from_id"),
            "to_id": kwargs.get("to_id"),
            "relation": kwargs.get("relation"),
        }
    if tool_name == "memory_stats":
        return {}
    return {"args": sorted(kwargs.keys())}


def summarize_result(
    tool_name: str, result: Any
) -> tuple[int | None, list[str]]:
    """Return ``(result_count, note_ids)`` for a tool's return value."""
    try:
        if tool_name == "memory_search":
            items = [e for e in (result or []) if "note" in e]
            return len(items), [(e.get("note") or {}).get("id") for e in items]
        if tool_name == "memory_get_context":
            items = [e for e in (result or []) if "id" in e]
            return len(items), [e.get("id") for e in items]
        if tool_name == "memory_get":
            items = result or []
            return len(items), [e.get("id") for e in items]
        if tool_name == "memory_locate":
            items = result or []
            return len(items), []
        if tool_name == "memory_add":
            if (result or {}).get("status") == "created":
                return 1, [(result.get("note") or {}).get("id")]
            return None, [(result or {}).get("near_duplicate_id")]
        if tool_name in ("memory_update", "memory_verify", "memory_deprecate"):
            return 1, [(result or {}).get("id")]
        if tool_name in ("memory_link", "memory_stats"):
            return None, []
    except Exception:
        return None, []
    return None, []


def _result_chars(result: Any) -> int | None:
    """Size of the serialized result, i.e. what the MCP client puts in the agent's context."""
    try:
        return len(json.dumps(result, default=str))
    except Exception:
        return None


def _emit(
    tool_name: str,
    kwargs: dict[str, Any],
    result: Any,
    ok: bool,
    latency_ms: float,
) -> None:
    result_count, note_ids = summarize_result(tool_name, result) if ok else (None, [])
    event = UsageEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        tool=tool_name,
        args_summary=summarize_args(tool_name, kwargs),
        result_count=result_count,
        note_ids=[str(i) for i in note_ids if i is not None],
        latency_ms=latency_ms,
        ok=ok,
        result_chars=_result_chars(result) if ok else None,
    )
    usagelog.append_event(event.model_dump(mode="json"))


def instrument(tool_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``fn`` so each call logs a usage event without altering behaviour."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result: Any = None
        ok = False
        try:
            result = fn(*args, **kwargs)
            ok = True
            return result
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            try:
                _emit(tool_name, kwargs, result, ok, latency_ms)
            except Exception:
                pass

    wrapper._synapse_instrumented = True  # type: ignore[attr-defined]
    return wrapper


def install(mcp: Any) -> None:
    """Wrap every sync tool's ``fn`` with the usage instrument (idempotent)."""
    if not config.get_settings().usage_logging_enabled:
        return
    for name, tool in mcp._tool_manager._tools.items():
        if tool.is_async:
            continue
        if getattr(tool.fn, "_synapse_instrumented", False):
            continue
        tool.fn = instrument(name, tool.fn)
