"""Pure dataset-authoring helpers: build a case, append it, bump the version.

The only side effect is a full rewrite of the dataset JSON in
:func:`append_case`; every other function is pure. The renderer reproduces the
repo's on-disk format (2-space indent, inline ``expected`` arrays, trailing
newline) so an append yields a clean one-case diff.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from ..models import EvalCase, EvalDataset
from .dataset import load_dataset

_WHITESPACE = re.compile(r"\s+")


class AuthoringError(Exception):
    """Raised for a hard-reject authoring condition (empty expected)."""


def today_version(today: date | None = None) -> str:
    """Return the date-based dataset version string, e.g. '2026.11.09'."""
    d = today or date.today()
    return f"{d.year:04d}.{d.month:02d}.{d.day:02d}"


def dedupe_preserve_order(ids: list[str]) -> list[str]:
    """Return ids first-seen-order de-duplicated."""
    seen: set[str] = set()
    out: list[str] = []
    for value in ids:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def derive_label(query: str, max_len: int = 60) -> str:
    """Return a deterministic, length-bounded label derived from the query."""
    collapsed = _WHITESPACE.sub(" ", query).strip()
    if len(collapsed) <= max_len:
        return collapsed
    window = collapsed[:max_len]
    cut = window.rfind(" ")
    if cut > 0:
        return window[:cut].rstrip()
    return window.rstrip()


def build_case(query: str, expected: list[str], label: str = "") -> EvalCase:
    """Construct a validated EvalCase; raise AuthoringError if expected is empty."""
    deduped = dedupe_preserve_order(expected)
    if not deduped:
        raise AuthoringError("expected must contain at least one note id")
    return EvalCase(label=label, query=query, expected=deduped)


def render_dataset(dataset: EvalDataset) -> str:
    """Serialize a dataset to the repo's exact on-disk format (inline expected arrays)."""
    lines = ["{", f'  "version": {json.dumps(dataset.version, ensure_ascii=False)},']
    if not dataset.cases:
        lines.append('  "cases": []')
        lines.append("}")
        return "\n".join(lines) + "\n"
    lines.append('  "cases": [')
    rendered_cases = []
    for case in dataset.cases:
        block = (
            "    {\n"
            f'      "label": {json.dumps(case.label, ensure_ascii=False)},\n'
            f'      "query": {json.dumps(case.query, ensure_ascii=False)},\n'
            f'      "expected": {json.dumps(case.expected, ensure_ascii=False)}\n'
            "    }"
        )
        rendered_cases.append(block)
    lines.append(",\n".join(rendered_cases))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def append_case(path: Path, case: EvalCase, today: date | None = None) -> EvalDataset:
    """Append a case to the dataset at path, bump version to today, write, return the result.

    Preserves existing cases and their order (new case last) and the file's
    exact format (2-space indent, inline expected arrays, trailing newline).
    """
    current = load_dataset(path)
    result = EvalDataset(
        version=today_version(today),
        cases=[*current.cases, case],
    )
    path.write_text(render_dataset(result), encoding="utf-8")
    return result


def query_exists(dataset: EvalDataset, query: str) -> bool:
    """True if any existing case has the same normalized query."""
    target = query.strip().casefold()
    return any(case.query.strip().casefold() == target for case in dataset.cases)
