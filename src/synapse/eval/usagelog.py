"""Best-effort append-only writer for the usage log (one JSONL line per call).

Every failure is swallowed: logging must never break or alter a tool call.
"""

from __future__ import annotations

import json

from . import paths


def append_event(event: dict) -> None:
    try:
        path = paths.usage_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def read_events() -> list[dict]:
    """Read usage events from the log, skipping blank and unparseable lines."""
    path = paths.usage_log_path()
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
