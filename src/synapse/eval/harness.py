"""Read-only retrieval eval runner.

Replays each dataset case through ``memory.search`` only — never any mutation
path — and scores precision@k/recall@k/MRR per case, then aggregates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from statistics import mean
from uuid import UUID

from .. import memory
from ..models import CaseResult, EvalAggregate, EvalCase, EvalDataset, EvalRun
from .metrics import mrr, precision_at_k, recall_at_k


def _case_error(case: EvalCase, ks: list[int], message: str) -> CaseResult:
    return CaseResult(
        label=case.label,
        query=case.query,
        expected=case.expected,
        retrieved=[],
        precision_at_k={k: 0.0 for k in ks},
        recall_at_k={k: 0.0 for k in ks},
        mrr=0.0,
        dataset_error=message,
    )


def _validate_expected(case: EvalCase) -> str | None:
    if not case.expected:
        return "no expected ids"
    for note_id in case.expected:
        try:
            UUID(note_id)
        except (ValueError, AttributeError, TypeError):
            return f"malformed expected id: {note_id!r}"
    return None


def run_eval(dataset: EvalDataset, ks: list[int], conn=None) -> EvalRun:
    """Score every well-formed case via read-only search and aggregate the run."""
    results: list[CaseResult] = []
    scored: list[CaseResult] = []
    limit = max(ks)

    for case in dataset.cases:
        error = _validate_expected(case)
        if error is not None:
            results.append(_case_error(case, ks, error))
            continue

        expected = set(case.expected)
        hits = memory.search(case.query, limit=limit, conn=conn)
        retrieved = [str(r.note.id) for r in hits]

        result = CaseResult(
            label=case.label,
            query=case.query,
            expected=case.expected,
            retrieved=retrieved,
            precision_at_k={k: precision_at_k(retrieved, expected, k) for k in ks},
            recall_at_k={k: recall_at_k(retrieved, expected, k) for k in ks},
            mrr=mrr(retrieved, expected),
        )
        results.append(result)
        scored.append(result)

    if scored:
        agg_precision = {k: mean(r.precision_at_k[k] for r in scored) for k in ks}
        agg_recall = {k: mean(r.recall_at_k[k] for r in scored) for k in ks}
        agg_mrr = mean(r.mrr for r in scored)
    else:
        agg_precision = {k: 0.0 for k in ks}
        agg_recall = {k: 0.0 for k in ks}
        agg_mrr = 0.0

    aggregate = EvalAggregate(
        ks=ks,
        precision_at_k=agg_precision,
        recall_at_k=agg_recall,
        mrr=agg_mrr,
        n_cases=len(scored),
        n_errors=len(results) - len(scored),
        dataset_version=dataset.version,
    )
    return EvalRun(
        timestamp=datetime.now(timezone.utc).isoformat(),
        aggregate=aggregate,
        cases=results,
    )
