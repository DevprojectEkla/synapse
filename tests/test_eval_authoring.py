"""Pure unit tests for eval dataset authoring (no DB, no usage log)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from synapse.eval import authoring
from synapse.eval.dataset import load_dataset
from synapse.models import EvalCase, EvalDataset

_REAL_DATASET = Path(__file__).resolve().parents[1] / "eval" / "dataset.json"


def test_today_version_zero_padded():
    assert authoring.today_version(date(2026, 1, 9)) == "2026.01.09"
    assert authoring.today_version(date(2026, 11, 9)) == "2026.11.09"


def test_derive_label_collapses_whitespace_and_strips():
    assert authoring.derive_label("  how   does\tsynapse  work ") == "how does synapse work"


def test_derive_label_bounds_length_on_word_boundary():
    query = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    label = authoring.derive_label(query, max_len=20)
    assert len(label) <= 20
    assert not label.endswith(" ")
    assert " " not in label[-1:]


def test_derive_label_never_empty_for_nonempty_input():
    assert authoring.derive_label("x") == "x"
    assert authoring.derive_label("a" * 200, max_len=10) == "a" * 10


def test_derive_label_deterministic():
    q = "repeatable query text here"
    assert authoring.derive_label(q) == authoring.derive_label(q)


def test_dedupe_preserve_order():
    assert authoring.dedupe_preserve_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_build_case_rejects_empty_expected():
    with pytest.raises(authoring.AuthoringError):
        authoring.build_case("q", [], "label")


def test_build_case_dedupes_expected():
    case = authoring.build_case("q", ["x", "x", "y"], "label")
    assert case.expected == ["x", "y"]
    assert case.label == "label"
    assert case.query == "q"


def test_render_dataset_reproduces_real_file_bytes():
    original = _REAL_DATASET.read_text(encoding="utf-8")
    rendered = authoring.render_dataset(load_dataset(_REAL_DATASET))
    assert rendered == original


def test_render_dataset_empty_cases():
    rendered = authoring.render_dataset(EvalDataset(version="2026.11.09", cases=[]))
    assert json.loads(rendered) == {"version": "2026.11.09", "cases": []}


def test_render_dataset_handles_brackets_and_non_ascii():
    case = EvalCase(
        label='weird "label" éà',
        query='how to handle [brackets] and "quotes" and café',
        expected=["id-1"],
    )
    ds = EvalDataset(version="2026.11.09", cases=[case])
    rendered = authoring.render_dataset(ds)
    parsed = json.loads(rendered)
    assert parsed["cases"][0]["query"] == 'how to handle [brackets] and "quotes" and café'
    assert parsed["cases"][0]["expected"] == ["id-1"]
    assert '"expected": ["id-1"]' in rendered


def test_append_case_preserves_cases_and_bumps_version(tmp_path):
    copy = tmp_path / "dataset.json"
    original_text = _REAL_DATASET.read_text(encoding="utf-8")
    copy.write_text(original_text, encoding="utf-8")

    before = load_dataset(copy)
    new_case = authoring.build_case("a brand new query", ["new-id-1"], "new label")
    result = authoring.append_case(copy, new_case, today=date(2027, 3, 4))

    assert result.version == "2027.03.04"
    assert len(result.cases) == len(before.cases) + 1
    assert [c.query for c in result.cases[:-1]] == [c.query for c in before.cases]
    assert result.cases[-1].query == "a brand new query"
    assert result.cases[-1].expected == ["new-id-1"]

    reparsed = load_dataset(copy)
    assert reparsed.model_dump() == result.model_dump()


def test_append_case_diff_touches_only_version_and_new_case(tmp_path):
    copy = tmp_path / "dataset.json"
    original_text = _REAL_DATASET.read_text(encoding="utf-8")
    copy.write_text(original_text, encoding="utf-8")

    new_case = authoring.build_case("another query", ["id-z"], "zlabel")
    authoring.append_case(copy, new_case, today=date(2027, 3, 4))

    before_lines = original_text.splitlines()
    after_lines = copy.read_text(encoding="utf-8").splitlines()

    assert after_lines[1] != before_lines[1]
    assert after_lines[1].strip().startswith('"version"')

    import difflib

    changed = [
        line
        for line in difflib.unified_diff(before_lines, after_lines, lineterm="", n=0)
        if line and line[0] in "+-" and not line.startswith(("+++", "---"))
    ]
    added = [line[1:] for line in changed if line.startswith("+")]
    removed = [line[1:] for line in changed if line.startswith("-")]

    assert any('"version"' in line for line in removed)
    assert any('"version": "2027.03.04"' in line for line in added)
    assert any("another query" in line for line in added)
    assert any("zlabel" in line for line in added)
    for line in added:
        assert '"version"' in line or "another query" in line or "zlabel" in line or line.strip() in (
            '{',
            '},',
            '}',
            '"expected": ["id-z"]',
        )


def test_query_exists_is_trim_and_case_insensitive():
    ds = EvalDataset(
        version="v",
        cases=[EvalCase(label="l", query="How Does Synapse Work", expected=["x"])],
    )
    assert authoring.query_exists(ds, "  how does synapse work  ")
    assert not authoring.query_exists(ds, "unrelated query")
