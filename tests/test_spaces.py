"""Spaces: a synapse process sees and writes the notes of its roots' spaces only.

The isolation is the point: a client started on the "work" root must never read, find, modify or even detect a
note of the "perso" root, whatever its agent asks. Integration tests run on the throwaway database.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest

from synapse import indexer, memory, space
from synapse.config import _normalize_path, get_settings
from synapse.models import Freshness


# --------------------------------------------------------------------------- pure resolution
def test_a_root_that_is_a_known_space_is_the_whole_space():
    scope = space.resolve(["/w"], {"/w", "/p"})
    assert scope.entries == (space.Entry("/w"),) and scope.write_space == "/w" and scope.write_repo is None


def test_a_root_inside_a_known_space_is_that_space_limited_to_the_repo():
    scope = space.resolve(["/p/app/src"], {"/p", "/w"})
    assert scope.entries == (space.Entry("/p", "app"),) and scope.write_repo == "app"
    nested = space.resolve(["/p/team/app"], {"/p", "/p/team"})
    assert nested.entries == (space.Entry("/p/team", "app"),)  # the closest enclosing space


def test_an_unknown_root_is_a_new_space_and_no_root_is_unscoped():
    assert space.resolve(["/new"], {"/w"}).entries == (space.Entry("/new"),)
    assert space.resolve(["/w", "/w"], {"/w"}).entries == (space.Entry("/w"),)
    assert space.Scope().unscoped and space.Scope().clause() == ("TRUE", [])
    clause, params = space.resolve(["/w", "/p/app"], {"/w", "/p"}).clause()
    assert clause == "(space = %s OR (space = %s AND %s = ANY(repos)))" and params == ["/w", "/p", "app"]


# --------------------------------------------------------------------------- two real spaces
@pytest.fixture()
def spaces(tmp_path, monkeypatch, throwaway_db):
    """Two roots, each with one repo `app` holding the same file path, and a way to become either."""
    work, perso = tmp_path / "work", tmp_path / "perso"
    for root, text in ((work, "print('work')\n"), (perso, "print('perso')\n")):
        (root / "app").mkdir(parents=True)
        (root / "app" / "main.py").write_text(text, encoding="utf-8")
    settings = get_settings()
    monkeypatch.setattr(settings, "repo_root", None, raising=False)
    monkeypatch.setattr(settings, "similarity_threshold", 0.99, raising=False)

    def become(*roots):
        monkeypatch.setattr(settings, "repo_roots", [str(r) for r in roots], raising=False)
        space.reset_cache()

    become(work, perso)
    indexer.index_repos(conn=throwaway_db)  # both roots indexed: the same repo/rel_path exists twice
    yield work, perso, become
    space.reset_cache()


def _add(title, content, conn, **kw):
    result = memory.add("fact", title, content, repos=["app"], conn=conn, **kw)
    assert result.created is not None, result
    return result.created


def test_a_note_is_written_in_its_process_space(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    note = _add("work deploy", "the work app deploys with make ship", throwaway_db)
    assert note.space == _normalize_path(str(work))


def test_another_space_cannot_find_read_or_count_a_note(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    secret = _add("work secret routine", "the work app rotates its tokens every friday", throwaway_db)
    become(perso)

    assert [r for r in memory.search("rotates tokens friday", conn=throwaway_db)] == []
    assert memory.get_context("app", conn=throwaway_db) == []
    assert memory.get_notes([secret.id], conn=throwaway_db) == []
    with pytest.raises(ValueError, match="not found"):
        memory.get_note(secret.id, conn=throwaway_db)
    assert memory.stats(conn=throwaway_db)["total"] == 0


def test_another_space_cannot_modify_link_deprecate_or_verify_a_note(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    theirs = _add("work note", "the work app uses postgres 16", throwaway_db)
    become(perso)
    mine = _add("perso note", "the perso app uses sqlite", throwaway_db)

    for attempt in (
        lambda: memory.update(theirs.id, conn=throwaway_db, title="hijacked"),
        lambda: memory.link(mine.id, theirs.id, "relates", conn=throwaway_db),
        lambda: memory.deprecate(theirs.id, reason="gone", conn=throwaway_db),
        lambda: memory.deprecate(mine.id, superseded_by=theirs.id, conn=throwaway_db),
        lambda: memory.verify(theirs.id, conn=throwaway_db),
    ):
        with pytest.raises(ValueError, match="not found"):
            attempt()
    throwaway_db.rollback()
    become(work)
    assert memory.get_note(theirs.id, conn=throwaway_db).note.title == "work note"  # untouched


def test_a_near_duplicate_in_another_space_neither_blocks_nor_leaks(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    first = _add("same routine", "run the migrations before the deploy", throwaway_db)
    become(perso)
    result = memory.add("fact", "same routine", "run the migrations before the deploy", repos=["app"], conn=throwaway_db)
    assert result.created is not None and result.near_duplicate_id is None
    assert result.created.id != first.id


def test_files_and_freshness_stay_in_their_space(spaces, throwaway_db):
    work, perso, become = spaces
    become(perso)
    note = _add("perso entry point", "app/main.py prints perso", throwaway_db, sources=[{"repo": "app", "rel_path": "app/main.py"}])
    assert memory.get_note(note.id, conn=throwaway_db).freshness.state == Freshness.FRESH
    hits = memory.locate("main.py", conn=throwaway_db)
    assert [h.abs_path for h in hits] == [_normalize_path(str(perso / "app" / "main.py"))]

    (work / "app" / "main.py").write_text("print('work changed')\n", encoding="utf-8")  # the OTHER space's file
    become(work, perso)
    indexer.index_repos(conn=throwaway_db)
    become(perso)
    assert memory.get_note(note.id, conn=throwaway_db).freshness.state == Freshness.FRESH
    [found] = [r for r in memory.search("perso entry point", conn=throwaway_db) if r.note.id == note.id]
    assert found.freshness.state == Freshness.FRESH


def test_a_workspace_opened_on_one_repo_sees_that_repo_of_its_space(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    app = _add("app note", "the app ships on mondays", throwaway_db)
    other = memory.add("fact", "lib note", "the lib is vendored", repos=["lib"], conn=throwaway_db).created
    become(work / "app")
    ids = {n.note.id for n in memory.get_notes([app.id, other.id], conn=throwaway_db)}
    assert ids == {app.id}
    added = memory.add("fact", "from the repo workspace", "written while only app was open", conn=throwaway_db).created
    assert added.space == _normalize_path(str(work)) and "app" in added.repos


def test_the_cross_space_search_is_read_only_and_says_where_notes_come_from(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    note = _add("work cache", "the work app caches sessions in redis", throwaway_db)
    become(perso)
    [hit] = [r for r in memory.search_all("caches sessions redis", conn=throwaway_db) if r.note.id == note.id]
    assert hit.note.space == _normalize_path(str(work))
    with pytest.raises(ValueError, match="not found"):
        memory.update(note.id, conn=throwaway_db, title="still not writable")


def test_unassigned_notes_are_visible_to_no_space_until_assigned(spaces, throwaway_db, monkeypatch):
    work, perso, become = spaces
    become()  # no root: the unscoped CLI
    legacy = memory.add("fact", "legacy note", "written before spaces existed", repos=["app"], conn=throwaway_db).created
    assert legacy.space == ""
    become(work)
    assert memory.get_notes([legacy.id], conn=throwaway_db) == []
    assert not [r for r in memory.search_all("written before spaces", conn=throwaway_db) if r.note.id == legacy.id]
    assert memory.assign_space(str(work), conn=throwaway_db) == 1
    become(work)
    assert [n.note.id for n in memory.get_notes([legacy.id], conn=throwaway_db)] == [legacy.id]
    assert memory.assign_space(str(perso), conn=throwaway_db) == 0  # already in a space: never moved
    listed = {r["space"]: r["notes"] for r in memory.list_spaces(conn=throwaway_db)}
    assert listed.get(_normalize_path(str(work))) == 1


def test_an_unknown_id_and_another_spaces_id_get_the_same_answer(spaces, throwaway_db):
    work, perso, become = spaces
    become(work)
    theirs = _add("work only", "a fact of the work space", throwaway_db)
    become(perso)
    messages = []
    for target in (theirs.id, uuid.uuid4()):
        with pytest.raises(ValueError) as err:
            memory.get_note(target, conn=throwaway_db)
        messages.append(str(err.value).replace(str(target), "<id>"))
    assert messages[0] == messages[1]


# --------------------------------------------------------------------------- the MCP tool exists only on opt-in
def _tool_names(env_extra: dict[str, str]) -> set[str]:
    code = "from synapse import mcp_server; print(','.join(sorted(mcp_server.mcp._tool_manager._tools)))"
    env = {**os.environ, **env_extra}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0, out.stderr
    return set(out.stdout.strip().split(","))


def test_memory_search_all_does_not_exist_unless_the_client_opts_in():
    assert "memory_search_all" not in _tool_names({"SYNAPSE_CROSS_SPACE": "off"})
    assert "memory_search_all" in _tool_names({"SYNAPSE_CROSS_SPACE": "on"})


# --------------------------------------------------------------------------- read-only shared spaces
def test_resolution_keeps_read_spaces_apart_from_written_ones():
    scope = space.resolve(["/w"], {"/w", "/shared"}, ["/shared", "/w", "/shared"])
    assert scope.readable == ("/shared",)  # its own space is written, not "read only"
    clause, params = scope.clause()
    assert clause == "((space = %s) OR space = ANY(%s))" and params == ["/w", ["/shared"]]
    assert scope.write_clause() == ("(space = %s)", ["/w"])
    assert space.resolve([], set(), ["/shared"]).readable == ()  # the unscoped CLI already sees everything


@pytest.fixture()
def shared(spaces, tmp_path, monkeypatch, throwaway_db):
    """A third root, `shared`, readable by the others when listed in SYNAPSE_READ_SPACES."""
    work, perso, become = spaces
    shared_root = tmp_path / "shared"
    (shared_root / "app").mkdir(parents=True)
    settings = get_settings()

    def become_reading(roots, read=()):
        monkeypatch.setattr(settings, "read_spaces", [str(r) for r in read], raising=False)
        become(*roots)

    become_reading([shared_root])
    note = _add("shared convention", "every service logs json lines to stdout", throwaway_db)
    yield work, perso, shared_root, note, become_reading
    monkeypatch.setattr(settings, "read_spaces", [], raising=False)


def test_a_read_space_is_found_with_its_provenance(shared, throwaway_db):
    work, perso, shared_root, note, become_reading = shared
    become_reading([perso], read=[shared_root])
    [hit] = [r for r in memory.search("services log json stdout", conn=throwaway_db) if r.note.id == note.id]
    assert hit.note.space == _normalize_path(str(shared_root))
    assert [n.note.id for n in memory.get_notes([note.id], conn=throwaway_db)] == [note.id]
    assert memory.get_note(note.id, conn=throwaway_db).note.title == "shared convention"
    stats = memory.stats(conn=throwaway_db)
    assert stats["read_spaces"] == [_normalize_path(str(shared_root))] and stats["total"] == 1


def test_a_read_space_cannot_be_written_and_says_so(shared, throwaway_db):
    work, perso, shared_root, note, become_reading = shared
    become_reading([perso], read=[shared_root])
    mine = _add("perso logging", "the perso app logs to a file", throwaway_db)
    for attempt in (
        lambda: memory.update(note.id, conn=throwaway_db, title="edited from perso"),
        lambda: memory.deprecate(note.id, reason="nope", conn=throwaway_db),
        lambda: memory.link(mine.id, note.id, "relates", conn=throwaway_db),
        lambda: memory.verify(note.id, conn=throwaway_db),
    ):
        with pytest.raises(ValueError, match="read only"):
            attempt()
    throwaway_db.rollback()
    assert mine.space == _normalize_path(str(perso))  # new notes still go to the process's own space


def test_a_space_that_is_not_listed_stays_invisible(shared, throwaway_db):
    work, perso, shared_root, note, become_reading = shared
    become_reading([work])  # no SYNAPSE_READ_SPACES
    assert memory.get_notes([note.id], conn=throwaway_db) == []
    with pytest.raises(ValueError, match="not found"):
        memory.update(note.id, conn=throwaway_db, title="x")
    throwaway_db.rollback()
    become_reading([perso], read=[shared_root])
    theirs = _add("perso only", "a perso secret", throwaway_db)
    become_reading([work], read=[shared_root])  # reading `shared` does not open `perso`
    assert memory.get_notes([theirs.id], conn=throwaway_db) == []
