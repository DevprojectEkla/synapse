"""Pure retrieval metrics: precision@k, recall@k, and MRR.

No database or I/O; these operate purely on lists/sets of note ids.
"""

from __future__ import annotations


def precision_at_k(retrieved: list[str], expected: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = len(set(retrieved[:k]) & expected)
    return hits / k


def recall_at_k(retrieved: list[str], expected: set[str], k: int) -> float:
    hits = len(set(retrieved[:k]) & expected)
    return hits / len(expected)


def mrr(retrieved: list[str], expected: set[str]) -> float:
    for rank, note_id in enumerate(retrieved, start=1):
        if note_id in expected:
            return 1.0 / rank
    return 0.0
