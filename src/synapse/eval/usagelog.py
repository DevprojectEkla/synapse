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
