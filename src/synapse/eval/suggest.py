"""Pure ranking of past usage queries into dataset-case suggestions.

Reads only fields that exist on ``models.UsageEvent`` and ranks zero-result
hard misses highest, then by recurrence, excluding queries already covered by
the dataset.
"""

from __future__ import annotations

from ..models import EvalDataset

_QUERY_TOOLS = frozenset({"memory_search", "memory_locate"})


def _normalize(q: str) -> str:
    return q.strip().casefold()


def covered_queries(dataset: EvalDataset) -> frozenset[str]:
    """Normalized set of queries already present as dataset cases."""
    return frozenset(_normalize(case.query) for case in dataset.cases)


def rank_suggestions(
    events: list[dict], dataset: EvalDataset, limit: int = 10
) -> list[dict]:
    """Rank past query events into dataset-case suggestions (highest value first)."""
    covered = covered_queries(dataset)
    groups: dict[str, dict] = {}
    for event in events:
        if event.get("tool") not in _QUERY_TOOLS:
            continue
        if not event.get("ok"):
            continue
        query = event.get("args_summary", {}).get("query")
        if not query:
            continue
        key = _normalize(query)
        if key in covered:
            continue
        timestamp = event.get("timestamp") or ""
        zero = event.get("result_count") == 0
        group = groups.get(key)
        if group is None:
            groups[key] = {
                "key": key,
                "query": query,
                "count": 1,
                "zero_result": zero,
                "last_seen": timestamp,
            }
        else:
            group["count"] += 1
            group["zero_result"] = group["zero_result"] or zero
            if timestamp > group["last_seen"]:
                group["last_seen"] = timestamp

    ordered = sorted(
        groups.values(),
        key=lambda g: (g["zero_result"], g["count"], g["last_seen"], g["key"]),
        reverse=True,
    )

    suggestions = []
    for group in ordered[:limit]:
        zero = group["zero_result"]
        suggestions.append(
            {
                "query": group["query"],
                "reason": "0 results" if zero else f"seen {group['count']}×",
                "count": group["count"],
                "zero_result": zero,
                "last_seen": group["last_seen"],
            }
        )
    return suggestions
