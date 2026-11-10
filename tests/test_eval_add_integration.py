"""Integration tests for `synapse eval-add` against a THROWAWAY database.

The throwaway_db fixture monkeypatches db.connect so memory.search inside the
command hits synapse_test, never the live DB. Every case writes only to a
tmp_path dataset copy, so the committed eval/dataset.json is never touched.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from synapse import memory
from synapse.cli import app
from synapse.eval.dataset import load_dataset

runner = CliRunner()

_SEED_DATASET = '{\n  "version": "2026.11.09",\n  "cases": []\n}\n'


def _seed(conn):
    created = []
    for type_, title, content in [
        ("fact", "alpha postgres connection pooling", "how synapse opens and reuses a postgres connection"),
        ("procedure", "beta running the test suite", "run pytest with uv to execute the synapse test suite"),
        ("gotcha", "gamma embedding dimensions", "fastembed produces fixed-dimension vectors for pgvector"),
    ]:
        r = memory.add(type_, title, content, repos=["proj"], conn=conn)
        created.append(r.created)
    return created


def test_expect_warns_when_id_not_in_top_hits(throwaway_db, tmp_path):
    notes = _seed(throwaway_db)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(_SEED_DATASET, encoding="utf-8")

    bogus = "00000000-0000-0000-0000-000000000000"
    result = runner.invoke(
        app,
        ["eval-add", "--query", "postgres connection pooling", "--expect", bogus, "--dataset", str(dataset)],
    )
    assert result.exit_code == 0, result.output
    assert f"expected id {bogus} is not in the top" in result.output

    ds = load_dataset(dataset)
    assert ds.cases[-1].expected == [bogus]


def test_expect_no_warning_when_id_in_top_hits(throwaway_db, tmp_path):
    notes = _seed(throwaway_db)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(_SEED_DATASET, encoding="utf-8")

    good_id = str(notes[0].id)
    result = runner.invoke(
        app,
        ["eval-add", "--query", "postgres connection pooling", "--expect", good_id, "--dataset", str(dataset)],
    )
    assert result.exit_code == 0, result.output
    assert "is not in the top" not in result.output

    ds = load_dataset(dataset)
    assert ds.cases[-1].expected == [good_id]


def test_pick_records_selected_note_id(throwaway_db, tmp_path):
    notes = _seed(throwaway_db)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(_SEED_DATASET, encoding="utf-8")

    result = runner.invoke(
        app,
        ["eval-add", "--query", "postgres connection pooling", "--pick", "--dataset", str(dataset)],
        input="1\n",
    )
    assert result.exit_code == 0, result.output

    ds = load_dataset(dataset)
    assert len(ds.cases) == 1
    recorded = ds.cases[-1].expected
    assert len(recorded) == 1
    assert recorded[0] in {str(n.id) for n in notes}


def test_pick_empty_results_hard_rejects(throwaway_db, tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(_SEED_DATASET, encoding="utf-8")
    original = dataset.read_text(encoding="utf-8")

    result = runner.invoke(
        app,
        ["eval-add", "--query", "anything at all", "--pick", "--dataset", str(dataset)],
        input="1\n",
    )
    assert result.exit_code != 0
    assert "No search results" in result.output
    assert dataset.read_text(encoding="utf-8") == original
