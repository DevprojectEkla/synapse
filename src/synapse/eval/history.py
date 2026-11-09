"""Append-only JSONL history of eval runs (one aggregate per line)."""

from __future__ import annotations

import json

from ..models import EvalRun
from .paths import eval_history_path


def _int_keys(d: dict) -> dict:
    """Coerce string-keyed k maps ("1"/"3"/"5") back to int keys."""
    return {int(k): v for k, v in d.items()}


def append_run(run: EvalRun) -> None:
    """Append one run record; a write failure propagates (explicit user action)."""
    record = run.aggregate.model_dump(mode="json")
    record["timestamp"] = run.timestamp
    path = eval_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def read_history() -> list[dict]:
    path = eval_history_path()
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
