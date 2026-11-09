"""Integration test for the read-only eval harness on a THROWAWAY database.

Seeds a few notes, runs the harness against them, and proves the harness is
strictly read-only two independent ways: row counts are unchanged and no
mutating SQL verb is ever executed.
"""

from __future__ import annotations

import re

from synapse import memory
from synapse.eval.harness import run_eval
from synapse.models import EvalCase, EvalDataset

_MUTATION_RE = re.compile(r"^\s*(insert|update|delete|drop|alter|truncate|create)\b", re.IGNORECASE)


def _recording_cursor(conn):
    """Wrap a connection so every executed SQL string is recorded for inspection."""

    recorded: list[str] = []
    real_cursor = conn.cursor

    class _RecordingCursor:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *a, **k):
            recorded.append(str(sql))
            return self._inner.execute(sql, *a, **k)

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def cursor(*a, **k):
        return _RecordingCursor(real_cursor(*a, **k))

    conn.cursor = cursor
    return recorded


def _counts(conn) -> dict[str, int]:
    out: dict[str, int] = {}
    for table in ("notes", "note_links", "note_sources"):
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table}")
            out[table] = cur.fetchone()[0]
    return out


def test_run_eval_is_read_only(throwaway_db):
    seeded = [
        memory.add(
            "fact",
            "alpha subject about postgres connection pooling",
            "how synapse opens and reuses a postgres connection for queries",
            repos=["proj"],
            conn=throwaway_db,
        ),
        memory.add(
            "procedure",
            "beta subject about running the test suite",
            "run pytest with uv to execute the full synapse test suite",
            repos=["proj"],
            conn=throwaway_db,
        ),
        memory.add(
            "gotcha",
            "gamma subject about embedding dimensions",
            "the fastembed model produces fixed-dimension vectors for pgvector",
            repos=["proj"],
            conn=throwaway_db,
        ),
    ]
    ids = [str(r.created.id) for r in seeded]
    assert all(ids)

    dataset = EvalDataset(
        version="test",
        cases=[
            EvalCase(label="pooling", query="postgres connection pooling", expected=[ids[0]]),
            EvalCase(label="tests", query="run the test suite with pytest", expected=[ids[1]]),
            EvalCase(label="embeddings", query="embedding vector dimensions pgvector", expected=[ids[2]]),
        ],
    )

    before = _counts(throwaway_db)
    recorded = _recording_cursor(throwaway_db)

    run = run_eval(dataset, [1, 3, 5], conn=throwaway_db)

    after = _counts(throwaway_db)
    assert before == after

    mutations = [sql for sql in recorded if _MUTATION_RE.match(sql)]
    assert not mutations, f"harness issued mutating SQL: {mutations}"

    assert run.aggregate.n_cases == 3
    assert run.aggregate.n_errors == 0
    assert run.aggregate.ks == [1, 3, 5]
    assert set(run.aggregate.precision_at_k) == {1, 3, 5}
    assert len(run.cases) == 3
    for case in run.cases:
        assert set(case.precision_at_k) == {1, 3, 5}
        assert case.dataset_error is None


def test_malformed_expected_id_is_dataset_error(throwaway_db):
    good = memory.add(
        "fact",
        "delta subject about caching",
        "synapse caches the settings singleton for the process lifetime",
        repos=["proj"],
        conn=throwaway_db,
    )
    dataset = EvalDataset(
        version="test",
        cases=[
            EvalCase(label="bad", query="anything", expected=["not-a-uuid"]),
            EvalCase(label="good", query="settings caching", expected=[str(good.created.id)]),
        ],
    )

    run = run_eval(dataset, [1, 3, 5], conn=throwaway_db)

    assert run.aggregate.n_errors == 1
    assert run.aggregate.n_cases == 1
    bad = next(c for c in run.cases if c.label == "bad")
    assert bad.dataset_error is not None
    ok = next(c for c in run.cases if c.label == "good")
    assert ok.dataset_error is None
