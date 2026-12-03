"""Indexing what a space really holds: each repo's .gitignore, no worktree copies, cited files indexed on demand,
and memory_index confined to the process's own spaces."""

from __future__ import annotations

import subprocess

import pytest

from synapse import indexer, memory, space
from synapse.config import _normalize_path, get_settings
from synapse.models import Freshness


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


# --------------------------------------------------------------------------- the walk (no database)
def test_each_repos_own_gitignore_is_honored(tmp_path):
    repo = tmp_path / "lab"
    (repo / ".uv-cache" / "pkg").mkdir(parents=True)
    (repo / ".uv-cache" / "pkg" / "mod.py").write_text("x = 1\n")
    (repo / "notes.log.md").write_text("generated\n")
    (repo / "main.py").write_text("print(1)\n")
    (repo / ".gitignore").write_text(".uv-cache/\n*.log.md\n")
    rel = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "lab/main.py" in rel and "lab/.gitignore" in rel
    assert not any(".uv-cache" in p for p in rel) and "lab/notes.log.md" not in rel


def test_a_repos_gitignore_does_not_leak_to_its_neighbours(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / ".gitignore").write_text("build.py\n")
    (tmp_path / "a" / "build.py").write_text("")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "build.py").write_text("")
    rel = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "a/build.py" not in rel and "b/build.py" in rel


def test_git_worktrees_are_skipped_but_submodule_style_dirs_are_kept(tmp_path):
    main = tmp_path / "app"
    main.mkdir()
    _git("init", "-q", cwd=main)
    (main / "app.py").write_text("print('main')\n")
    _git("add", "app.py", cwd=main)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init", cwd=main)
    work = tmp_path / "app-worktree"
    work.mkdir()
    _git("worktree", "add", "-q", str(work / "app--task"), cwd=main)
    sub = tmp_path / "other" / "vendored"
    sub.mkdir(parents=True)
    (sub / ".git").write_text("gitdir: ../../.git/modules/vendored\n")  # how a submodule looks
    (sub / "lib.py").write_text("")
    rel = {r.rel_path for r in indexer.scan_root(str(tmp_path))}
    assert "app/app.py" in rel
    assert not any(p.startswith("app-worktree/") for p in rel)  # the worktree copy of app
    assert "other/vendored/lib.py" in rel
    assert indexer.is_linked_worktree(str(work / "app--task")) and not indexer.is_linked_worktree(str(sub))


# --------------------------------------------------------------------------- the database
@pytest.fixture()
def two_spaces(tmp_path, monkeypatch, throwaway_db):
    work, perso = tmp_path / "work", tmp_path / "perso"
    for root in (work, perso):
        for repo in ("app", "lib"):
            (root / repo).mkdir(parents=True)
            (root / repo / "main.py").write_text(f"print('{root.name} {repo}')\n", encoding="utf-8")
    settings = get_settings()
    monkeypatch.setattr(settings, "repo_root", None, raising=False)
    monkeypatch.setattr(settings, "read_spaces", [], raising=False)

    def become(*roots):
        monkeypatch.setattr(settings, "repo_roots", [str(r) for r in roots], raising=False)
        space.reset_cache()

    yield work, perso, become
    space.reset_cache()


def _roots(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT root, repo, count(*) FROM files GROUP BY root, repo ORDER BY root, repo")
        return cur.fetchall()


def test_memory_index_indexes_only_the_process_spaces(two_spaces, throwaway_db):
    work, perso, become = two_spaces
    become(perso)
    totals = indexer.index_scope(space.current(), conn=throwaway_db)
    assert totals["files"] == 2 and totals["added"] == 2 and totals["spaces"] == [_normalize_path(str(perso))]
    assert {r[0] for r in _roots(throwaway_db)} == {_normalize_path(str(perso))}  # work untouched
    again = indexer.index_scope(space.current(), conn=throwaway_db)
    assert again["unchanged"] == 2 and again["added"] == 0  # incremental


def test_a_one_repo_workspace_indexes_and_prunes_that_repo_only(two_spaces, throwaway_db):
    work, perso, become = two_spaces
    become(work)
    indexer.index_scope(space.current(), conn=throwaway_db)
    become(work / "app")  # inside the now-known space `work`: the repo `app` only
    (work / "lib" / "main.py").unlink()  # gone, but not this workspace's business
    (work / "app" / "extra.py").write_text("")
    totals = indexer.index_scope(space.current(), conn=throwaway_db)
    assert totals["added"] == 1 and totals["removed"] == 0
    assert (_normalize_path(str(work)), "lib", 1) in _roots(throwaway_db)


def test_an_unscoped_process_cannot_index_through_memory_index():
    with pytest.raises(ValueError, match="No repo root"):
        indexer.index_scope(space.Scope())


def test_a_cited_file_is_indexed_on_the_spot(two_spaces, throwaway_db):
    work, perso, become = two_spaces
    become(perso)  # never indexed
    result = memory.add(
        "fact",
        "perso entry point",
        "app/main.py prints the banner",
        repos=["app"],
        sources=[{"repo": "app", "rel_path": "app/main.py"}, {"path": str(perso / "lib" / "main.py")}],
        conn=throwaway_db,
    )
    assert [s["resolved"] for s in result.sources] == [True, True]
    assert memory.get_note(result.created.id, conn=throwaway_db).freshness.state == Freshness.FRESH
    assert {r[0] for r in _roots(throwaway_db)} == {_normalize_path(str(perso))}


def test_a_file_of_another_space_is_never_indexed_for_a_note(two_spaces, throwaway_db):
    work, perso, become = two_spaces
    become(perso)
    with pytest.raises(ValueError, match="outside"):
        memory.add("fact", "sneaky", "cites a work file", sources=[{"path": str(work / "app" / "main.py")}], conn=throwaway_db)
    throwaway_db.rollback()
    note = memory.add(
        "fact", "wrong repo", "rel_path does not start with the repo", sources=[{"repo": "app", "rel_path": "lib/main.py"}], conn=throwaway_db
    )
    assert note.sources[0]["resolved"] is False  # not indexed under a repo it does not belong to
    assert _roots(throwaway_db) == []


def test_verify_compares_with_the_file_as_it_is_now(two_spaces, throwaway_db):
    work, perso, become = two_spaces
    become(perso)
    note = memory.add(
        "fact", "banner", "app prints a banner", sources=[{"repo": "app", "rel_path": "app/main.py"}], conn=throwaway_db
    ).created
    (perso / "app" / "main.py").write_text("print('a new banner, longer')\n", encoding="utf-8")
    verified = memory.verify(note.id, conn=throwaway_db)
    assert verified.freshness.state == Freshness.FRESH
    stored = verified.freshness.sources[0].content_hash
    assert stored == indexer.sha256_of_file(str(perso / "app" / "main.py"))  # the new content, not the old index
