"""
A backup is for a dead disk and a new machine, so the folder it comes back to is
not the folder it was made from.

The index used to hold absolute paths. Restored anywhere else it listed every
file as missing and, beside that, the same files as orphans. Paths are now kept
relative to the index, a restore points the index at its files where they
landed, and an index from before either change is brought along when it opens.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing

import yaml

from _fixtures import (
    CLIENT_CALL,
    COACHING_SESSION,
    FAMILY_DINNER,
    CoachingLLM,
    build_sandbox,
    drop,
)
from plaud_bridge.archive import Archive
from plaud_bridge.cli import main
from plaud_bridge.config import Config
from plaud_bridge.db import Database
from plaud_bridge.memory import MemoryStore
from plaud_bridge.pipeline import Pipeline


def _archive_of_three(root, monkeypatch, **paths):
    """One client call, one family dinner, and one unencrypted coaching session."""
    root.mkdir()
    cfg, _ = build_sandbox(root, monkeypatch, stub=CoachingLLM())
    cfg = _with_paths(cfg, **paths)
    drop(cfg, "client-marcus.txt", CLIENT_CALL)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    drop(cfg, "roleplay.txt", COACHING_SESSION)
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().processed == 3
        assert {r["encrypted"] for r in pipe.db.query()} == {0, 1}, "both kinds are needed here"
    finally:
        pipe.close()
    return cfg


def _with_paths(cfg, **paths) -> Config:
    file = cfg.root / "config" / "pipeline.yaml"
    data = yaml.safe_load(file.read_text())
    data["paths"].update({k: str(v) for k, v in paths.items()})
    file.write_text(yaml.safe_dump(data))
    return Config.load(file.parent, root=cfg.root)


def _cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def _assert_whole(cfg) -> None:
    db = Database(cfg.path("database"))
    try:
        archive = Archive(cfg, db)
        report = archive.verify()
        assert report.healthy and not report.orphans, report.render()
        assert str(cfg.root) in report.checked[0].path
        for phrase in ("elimination period", "pizza after the game", "stop after you ask it"):
            assert archive.search_content(phrase).matches, f"lost: {phrase}"
    finally:
        db.close()


def _as_an_older_version_wrote_it(cfg, written_at: str) -> None:
    """Put absolute paths under some other folder back into the index."""
    path = cfg.path("database")
    with closing(sqlite3.connect(path)) as conn, conn:
        for rid, kind, stored in conn.execute(
                "SELECT recording_id, kind, path FROM artifacts").fetchall():
            conn.execute("UPDATE artifacts SET path=? WHERE recording_id=? AND kind=?",
                         (written_at + stored, rid, kind))
        for rid, body in conn.execute("SELECT id, payload_json FROM recordings").fetchall():
            payload = json.loads(body)
            payload["artifact_paths"] = {
                k: written_at + v for k, v in payload["artifact_paths"].items()}
            conn.execute("UPDATE recordings SET payload_json=? WHERE id=?",
                         (json.dumps(payload), rid))
        conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")


def _stored_paths(cfg) -> list[str]:
    with closing(sqlite3.connect(cfg.path("database"))) as conn, conn:
        found = [r[0] for r in conn.execute("SELECT path FROM artifacts")]
        for (body,) in conn.execute("SELECT payload_json FROM recordings"):
            found += json.loads(body)["artifact_paths"].values()
    return found


def test_a_backup_restored_into_another_folder_opens_everything(tmp_path, monkeypatch):
    old = _archive_of_three(tmp_path / "old", monkeypatch)
    out = tmp_path / "backup.pbb"
    assert _cli(old, "backup", "--out", str(out)) == 0
    learned = MemoryStore(old).ledger("father").recordings
    assert learned
    shutil.rmtree(old.root / "data")

    (tmp_path / "new").mkdir()
    new, _ = build_sandbox(tmp_path / "new", monkeypatch)
    assert _cli(new, "restore", str(out)) == 0

    _assert_whole(new)
    assert MemoryStore(new).ledger("father").recordings == learned, "memory was not carried over"


def test_a_restore_into_a_different_layout_follows_the_new_configuration(tmp_path, monkeypatch):
    """The vault on an external drive before, and somewhere else entirely after."""
    old = _archive_of_three(tmp_path / "old", monkeypatch, vault=tmp_path / "drive" / "vault")
    out = tmp_path / "backup.pbb"
    assert _cli(old, "backup", "--out", str(out)) == 0

    (tmp_path / "new").mkdir()
    new, _ = build_sandbox(tmp_path / "new", monkeypatch)
    new = _with_paths(new, vault=new.root / "elsewhere" / "safe")
    assert _cli(new, "restore", str(out)) == 0
    # The first archive is still there. The restored index must not be reading it.
    _assert_whole(new)


def test_a_backup_from_before_restores_into_another_folder_too(tmp_path, monkeypatch, capsys):
    old = _archive_of_three(tmp_path / "old", monkeypatch)
    _as_an_older_version_wrote_it(old, "C:\\Users\\sasson\\PlaudBridge\\data\\")
    shutil.rmtree(old.root / "data" / "memory", ignore_errors=True)
    # Backed up without the index being opened by this version first.
    monkeypatch.setattr("plaud_bridge.backup.Database", _Untouched)
    out = tmp_path / "backup.pbb"
    assert _cli(old, "backup", "--out", str(out)) == 0
    monkeypatch.undo()

    (tmp_path / "new").mkdir()
    new, _ = build_sandbox(tmp_path / "new", monkeypatch)
    shutil.rmtree(old.root / "memory", ignore_errors=True)
    assert _cli(new, "restore", str(out)) == 0
    _assert_whole(new)


class _Untouched:
    def __init__(self, path):
        pass

    def audit(self, *a, **k):
        pass

    def close(self):
        pass


def test_paths_are_stored_relative_to_the_index_and_read_back_absolute(tmp_path, monkeypatch):
    cfg = _archive_of_three(tmp_path / "a", monkeypatch)
    assert all(not p.startswith("/") and p.startswith(("vault/", "outbox/", "inbox/"))
               for p in _stored_paths(cfg)), _stored_paths(cfg)

    # So the data folder can simply be moved.
    moved = tmp_path / "b"
    shutil.move(str(tmp_path / "a"), str(moved))
    cfg = _with_paths(Config.load(moved / "config", root=moved), **{
        name: moved / "data" / name for name in ("inbox", "outbox", "vault", "quarantine", "work",
                                                 "logs")
    }, database=moved / "data" / "bridge.db")
    _assert_whole(cfg)


def test_an_index_from_an_older_version_is_brought_along_when_it_opens(tmp_path, monkeypatch):
    """Including one that was already restored into another folder, and has been broken since."""
    cfg = _archive_of_three(tmp_path / "a", monkeypatch)
    _as_an_older_version_wrote_it(cfg, "/mnt/dead-disk/PlaudBridge/data/")
    Database(cfg.path("database")).close()
    assert all(p.startswith(("vault/", "outbox/", "inbox/")) for p in _stored_paths(cfg))
    _assert_whole(cfg)


def test_a_path_that_matches_nothing_here_is_left_alone(tmp_path, monkeypatch):
    cfg = _archive_of_three(tmp_path / "a", monkeypatch)
    db = Database(cfg.path("database"))
    try:
        rid = db.query()[0]["id"]
        for stored in ("/somewhere/else.txt", f"/x/../{rid}.transcript.md", f"/x/{rid}.gone"):
            db.record_artifact(rid, "extra", stored, False, None)
            assert db.relocate([cfg.path("vault"), cfg.path("outbox")]) == 0
            assert stored in [a["path"] for a in db.artifacts_for(rid)]
        with db.tx() as cur:
            cur.execute("UPDATE recordings SET payload_json='not json' WHERE id=?", (rid,))
        assert db.relocate([cfg.path("vault")]) == 0, "one unreadable row must not stop a restore"
        assert len(db.query()) == 3, "nor a listing"
    finally:
        db.close()


def test_a_restore_without_ledgers_says_how_to_rebuild_them(tmp_path, monkeypatch, capsys):
    old = _archive_of_three(tmp_path / "old", monkeypatch)
    shutil.rmtree(MemoryStore(old).dir)
    out = tmp_path / "backup.pbb"
    assert _cli(old, "backup", "--out", str(out)) == 0
    (tmp_path / "new").mkdir()
    new, _ = build_sandbox(tmp_path / "new", monkeypatch)
    capsys.readouterr()
    assert _cli(new, "restore", str(out)) == 0
    assert "memory --rebuild" in capsys.readouterr().out
