"""Pure aggregation of brick-1 usage events and brick-2 history into ReportData.

No file or DB IO: callers hand already-parsed lists of dicts. The resulting
ReportData is the single contract behind both the CLI table and ``--json``.
"""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timedelta

from ..models import (
    EvalAggregate,
    ReportData,
    ReportRetrieval,
    ReportSources,
    ReportUsage,
    ToolUsage,
)
from .history import _int_keys

# Rough rule of thumb for English/code text with common tokenizers. An estimate, not a measurement: use it to
# compare configurations with each other, not as a billing figure.
CHARS_PER_TOKEN = 4

_WINDOW_RE = re.compile(r"^(\d+)([dh])$")


def _window_cutoff(window: str, now: datetime) -> datetime:
    """Parse a ``\\d+[dh]`` window into a cutoff relative to ``now``."""
    match = _WINDOW_RE.match(window.strip())
    if not match:
        raise ValueError(f"invalid window '{window}' (expected e.g. 7d, 24h, 30d)")
    amount = int(match.group(1))
    unit = match.group(2)
    delta = timedelta(days=amount) if unit == "d" else timedelta(hours=amount)
    return now - delta


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = max(1, -(-95 * len(ordered) // 100))
    return float(ordered[rank - 1])


def _parse_ts(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _usage_block(
    usage_events: list[dict],
    cutoff: datetime,
    skipped_log_lines: int,
) -> ReportUsage:
    in_window: list[dict] = []
    for event in usage_events:
        ts = _parse_ts(event.get("timestamp"))
        if ts is None or ts < cutoff:
            continue
        in_window.append(event)

    latencies: dict[str, list[float]] = {}
    for event in in_window:
        tool = event.get("tool")
        if not isinstance(tool, str):
            continue
        latencies.setdefault(tool, []).append(float(event.get("latency_ms") or 0.0))

    served: dict[str, int] = {}
    for event in in_window:
        chars = event.get("result_chars")
        if isinstance(event.get("tool"), str) and isinstance(chars, int):
            served[event["tool"]] = served.get(event["tool"], 0) + chars

    per_tool = {
        tool: ToolUsage(
            count=len(values),
            latency_ms_median=round(statistics.median(values), 1),
            latency_ms_p95=round(_p95(values), 1),
            result_chars_total=served.get(tool, 0),
            approx_tokens_total=served.get(tool, 0) // CHARS_PER_TOKEN,
        )
        for tool, values in latencies.items()
        if values
    }

    searches = [e for e in in_window if e.get("tool") == "memory_search"]
    if searches:
        hits = sum(1 for e in searches if (e.get("result_count") or 0) >= 1)
        search_hit_rate: float | None = hits / len(searches)
    else:
        search_hit_rate = None

    return ReportUsage(
        total_calls=len(in_window),
        per_tool=per_tool,
        search_hit_rate=search_hit_rate,
        skipped_log_lines=skipped_log_lines,
    )


def _retrieval_block(history_records: list[dict]) -> ReportRetrieval:
    if not history_records:
        return ReportRetrieval()

    latest_raw = history_records[-1]
    latest = EvalAggregate.model_validate(
        {
            **latest_raw,
            "precision_at_k": _int_keys(latest_raw.get("precision_at_k", {})),
            "recall_at_k": _int_keys(latest_raw.get("recall_at_k", {})),
        }
    )

    if len(history_records) < 2:
        return ReportRetrieval(latest=latest, previous_timestamp=None, delta=None)

    prev_raw = history_records[-2]
    prev_precision = _int_keys(prev_raw.get("precision_at_k", {}))
    prev_recall = _int_keys(prev_raw.get("recall_at_k", {}))

    delta: dict[str, float] = {}
    for k, value in latest.precision_at_k.items():
        if k in prev_precision:
            delta[f"precision_at_k@{k}"] = round(value - prev_precision[k], 6)
    for k, value in latest.recall_at_k.items():
        if k in prev_recall:
            delta[f"recall_at_k@{k}"] = round(value - prev_recall[k], 6)
    delta["mrr"] = round(latest.mrr - float(prev_raw.get("mrr") or 0.0), 6)

    return ReportRetrieval(
        latest=latest,
        previous_timestamp=prev_raw.get("timestamp"),
        delta=delta,
    )


def build_report(
    usage_events: list[dict],
    history_records: list[dict],
    window: str,
    now: datetime,
    *,
    skipped_log_lines: int = 0,
    usage_log: str = "",
    usage_log_present: bool = False,
    history: str = "",
    history_present: bool = False,
) -> ReportData:
    """Aggregate usage + history into the ReportData contract (pure, no IO)."""
    cutoff = _window_cutoff(window, now)
    return ReportData(
        generated_at=now.isoformat(),
        window=window,
        usage=_usage_block(usage_events, cutoff, skipped_log_lines),
        retrieval=_retrieval_block(history_records),
        sources=ReportSources(
            usage_log=usage_log,
            usage_log_present=usage_log_present,
            history=history,
            history_present=history_present,
        ),
    )
