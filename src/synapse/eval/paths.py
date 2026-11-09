"""Resolution of the eval/ directory and its runtime log files.

A relative override resolves against the repo ``eval/`` directory, never the
process working directory, so the paths are stable wherever synapse is launched.
"""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings


def _repo_eval_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "eval"


def _resolve(raw: str | None, default_name: str) -> Path:
    if not raw:
        return _repo_eval_dir() / default_name
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return _repo_eval_dir() / raw


def usage_log_path() -> Path:
    return _resolve(get_settings().usage_log_path, "usage.jsonl")


def eval_history_path() -> Path:
    return _resolve(get_settings().eval_history_path, "history.jsonl")
