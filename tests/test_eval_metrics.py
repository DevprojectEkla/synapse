"""Unit tests for the pure retrieval metrics (no DB)."""

from __future__ import annotations

from synapse.eval.metrics import mrr, precision_at_k, recall_at_k


def test_perfect_hit_at_rank_one():
    retrieved = ["a", "b", "c"]
    expected = {"a"}
    assert precision_at_k(retrieved, expected, 1) == 1.0
    assert recall_at_k(retrieved, expected, 1) == 1.0
    assert mrr(retrieved, expected) == 1.0


def test_zero_results_scores_zero():
    retrieved: list[str] = []
    expected = {"a"}
    assert precision_at_k(retrieved, expected, 5) == 0.0
    assert recall_at_k(retrieved, expected, 5) == 0.0
    assert mrr(retrieved, expected) == 0.0


def test_multi_expected_set_intersection():
    retrieved = ["a", "x", "b", "y"]
    expected = {"a", "b", "c"}
    assert precision_at_k(retrieved, expected, 4) == 0.5
    assert recall_at_k(retrieved, expected, 4) == 2 / 3


def test_k_larger_than_result_list():
    retrieved = ["a", "b"]
    expected = {"b"}
    assert precision_at_k(retrieved, expected, 5) == 1 / 5
    assert recall_at_k(retrieved, expected, 5) == 1.0
    assert mrr(retrieved, expected) == 0.5
