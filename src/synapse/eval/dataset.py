"""Load and validate the retrieval eval dataset from a JSON file."""

from __future__ import annotations

import json
from pathlib import Path

from ..models import EvalDataset


def load_dataset(path: Path) -> EvalDataset:
    """Read and validate an eval dataset; a bad expected id does not abort the load."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)
