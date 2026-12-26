"""
When a recording expires, what was said in it expires, not only the files.

A sweep used to delete the transcript and leave the same words in the SQLite
index, where search still found them, and in the memory ledger, which went on
putting a swept marriage into prompts for as long as the tool was used. These
sweep a real recording of each kind and then look for the words everywhere.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from _fixtures import (
    CLIENT_CALL,
    COACHING_SESSION,
    FAMILY_DINNER,
    CoachingLLM,
    build_sandbox,
    drop,
)
from plaud_bridge import followups
from plaud_bridge.archive import Archive
from plaud_bridge.ask import Answer, Citation, save_answer
from plaud_bridge.cli import main
from plaud_bridge.compliance.retention import RetentionSweeper
from plaud_bridge.db import Database
from plaud_bridge.digest import DigestBuilder, DigestOptions
from plaud_bridge.memory import MemoryStore, carry_forward_brief
from plaud_bridge.models import Stage
from plaud_bridge.pipeline import Pipeline

SPOKEN = b"stop after you ask it"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, stub=CoachingLLM())
    pipe = Pipeline(cfg)
    yield cfg, pipe
    pipe.close()


def _process(cfg, pipe, name: str, body: str) -> str:
    drop(cfg, name, body)
    pipe.run()
    return next(r["id"] for r in pipe.db.query() if r["source_name"] == name)


def _expire(db, recording_id: str, *kinds: str) -> None:
    past = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    with db.tx() as cur:
        for kind in kinds or ("transcript", "analysis", "source", "audio"):
            cur.execute("UPDATE artifacts SET expires_at=? WHERE recording_id=? AND kind=?",
                        (past, recording_id, kind))


def _sweep(cfg, db) -> tuple[int, list[str]]:
    sweeper = RetentionSweeper(cfg, db)
    removed = sweeper.execute(sweeper.plan(dry_run=False))
    return removed, sweeper.problems


def _raw_index(cfg) -> bytes:
    """The index as a disk image would show it, write-ahead log included."""
    path = cfg.path("database")
    return b"".join(p.read_bytes() for p in path.parent.glob(path.name + "*"))


def _cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def _row(db, rid):
    return next(r for r in db.query(limit=100) if r["id"] == rid)


# =========================================================================
# The index
# =========================================================================
def test_a_swept_unencrypted_recording_leaves_no_words_in_the_index(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    archive = Archive(cfg, pipe.db)
    assert archive.search_content(SPOKEN.decode()).matches and SPOKEN in _raw_index(cfg)

    _expire(pipe.db, rid)
    assert _sweep(cfg, pipe.db) == (3, [])

    result = archive.search_content(SPOKEN.decode())
    assert not result.matches and result.complete
    raw = _raw_index(cfg)
    for words in (SPOKEN, b"pausing after the budget question", b"talk track", b"Priya"):
        assert words not in raw, f"still in the index file: {words!r}"
    # The entry itself stays: when, how long, which profile.
    row = _row(pipe.db, rid)
    assert row["source_name"] == "roleplay.txt" and row["governing_profile"] == "sales_trainer"
    assert pipe.db.load(rid)["artifact_paths"] == {} and not pipe.db.artifacts_for(rid)


def test_only_the_original_expiring_leaves_the_words_alone(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    _expire(pipe.db, rid, "source")
    assert _sweep(cfg, pipe.db) == (1, [])
    assert Archive(cfg, pipe.db).search_content(SPOKEN.decode()).matches
    assert MemoryStore(cfg).ledger("sales_trainer").seen
    assert "source" not in pipe.db.load(rid)["artifact_paths"]


def test_a_swept_encrypted_recording_reads_as_gone_and_not_as_unopenable(bench):
    """It used to be reported as a missing file, with advice about the passphrase, for ever."""
    cfg, pipe = bench
    rid = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    _expire(pipe.db, rid)
    _sweep(cfg, pipe.db)
    archive = Archive(cfg, pipe.db)
    result = archive.search_content("pizza")
    assert result.complete and not result.matches
    assert archive.full_record(_row(pipe.db, rid)) is not None
    assert archive.verify().healthy

    page = DigestBuilder(cfg, pipe.db).render_markdown(DigestOptions(profile_id="father", days=3650))
    assert "Past its retention window" in page and "missing from disk" not in page


def test_a_held_recording_that_expires_loses_what_the_gate_read_too(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    # A custom arrangement: a profile that requires consent and does not encrypt.
    profile = cfg.root / "config" / "profiles" / "insurance_agent.yaml"
    profile.write_text(profile.read_text().replace("encrypt_at_rest: true", "encrypt_at_rest: false"))
    from plaud_bridge.config import Config

    cfg = Config.load(cfg.root / "config", root=cfg.root)
    body = CLIENT_CALL.split("\n", 3)[3]
    pipe = Pipeline(cfg)
    try:
        rid = _process(cfg, pipe, "unannounced.txt", body)
        assert _row(pipe.db, rid)["stage"] == Stage.QUARANTINED.value
        assert b"four hundred thousand" not in _raw_index(cfg)
        # An earlier version kept them there. The original goes, what was said at the
        # start goes, and so does that.
        payload = pipe.db.load(rid)
        payload["transcript"]["segments"] = [{"start": 0, "end": 1, "speaker": "Marcus",
                                              "text": "about four hundred thousand"}]
        pipe.db._store_payload(rid, payload)
        assert b"four hundred thousand" in _raw_index(cfg)
        _expire(pipe.db, rid, "source", "exchange")
        assert _sweep(cfg, pipe.db) == (2, [])
        assert b"four hundred thousand" not in _raw_index(cfg)
        assert _row(pipe.db, rid)["stage"] == Stage.QUARANTINED.value
    finally:
        pipe.close()


def test_a_recording_that_failed_after_the_gate_keeps_no_words(bench, monkeypatch):
    """There is no artifact for a sweep to find, so nothing would ever have expired them."""
    cfg, pipe = bench
    pipe.halt_at = -1.0     # every run is over budget: the gate passes, the analysis stops
    waiting = drop(cfg, "roleplay.txt", COACHING_SESSION)
    assert pipe.run().failed == 1
    [row] = pipe.db.query()
    assert row["stage"] == Stage.FAILED.value and waiting.exists()
    assert SPOKEN not in _raw_index(cfg) and b"talk track I practised" not in _raw_index(cfg)
    result = Archive(cfg, pipe.db).search_content(SPOKEN.decode())
    assert result.complete and not result.matches


def test_a_flag_or_an_error_on_an_expired_recording_stops_asking_for_attention(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    payload = pipe.db.load(rid)
    payload["analyses"][0].update(requires_human_attention=True, error="the model was unreachable")
    pipe.db._store_payload(rid, payload)
    with pipe.db.tx() as cur:
        cur.execute("UPDATE analyses SET error='the model was unreachable'")
    assert pipe.db.failed_analyses() == [rid]
    _expire(pipe.db, rid)
    _sweep(cfg, pipe.db)
    assert pipe.db.failed_analyses() == []
    page = DigestBuilder(cfg, pipe.db).render_markdown(DigestOptions(profile_id="sales_trainer"))
    assert "Needs You" not in page


# =========================================================================
# What was made out of the words
# =========================================================================
def test_memory_statuses_drafts_and_answers_go_with_the_words(bench):
    cfg, pipe = bench
    gone = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    kept = _process(cfg, pipe, "client-marcus.txt", CLIENT_CALL)
    archive = Archive(cfg, pipe.db)
    assert "permission slip" in carry_forward_brief(cfg, "father", MemoryStore(cfg))

    items = followups.collect(cfg, pipe.db, archive, include_personal=True)
    only_here = next(i for i in items if i.recording_ids == [gone])
    followups.set_status(cfg, archive.vault, only_here.id, "done", items=items)
    drafts = cfg.path("outbox") / "drafts"
    drafts.mkdir()
    (drafts / "DRAFT-note.md").write_text(f"About the slip.\n\ntraced to {gone}\n")
    (drafts / "DRAFT-other.md").write_text(f"traced to {kept}\n")
    quoting = save_answer(Answer(question="q", text="pizza", citations=[
        Citation(recording_id=rid, stamp="00:01", quote="pizza") for rid in (gone, kept)]), cfg)
    about_the_call = archive.vault.write("ask/another", json.dumps({"recordings_used": [kept]}))
    unreadable = cfg.path("vault") / "ask" / "damaged.enc"      # nobody can say what it quotes
    unreadable.write_bytes(b"PBV1")

    _expire(pipe.db, gone)
    dry = RetentionSweeper(cfg, pipe.db).plan()
    assert dry.derived == sorted([str(drafts / "DRAFT-note.md"), str(quoting)])
    shown = dry.render()
    assert str(quoting) in shown and "in memory" in shown

    removed, problems = _sweep(cfg, pipe.db)
    assert (removed, problems) == (3, [])
    assert not quoting.exists() and about_the_call.exists() and unreadable.exists()
    assert sorted(p.name for p in drafts.iterdir()) == ["DRAFT-other.md"]
    assert MemoryStore(cfg).ledger("father").recordings == []
    assert MemoryStore(cfg).ledger("insurance_agent").recordings == [kept]
    assert only_here.id not in followups._load_state(cfg, archive.vault)


def test_a_locked_vault_leaves_those_recordings_whole_and_sweeps_the_rest(bench, monkeypatch, capsys):
    cfg, pipe = bench
    husband = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    other = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    _expire(pipe.db, husband)
    _expire(pipe.db, other, "source")
    files = [Path(a["path"]) for a in pipe.db.artifacts_for(husband)]

    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    capsys.readouterr()
    assert _cli(cfg, "retention") == 0
    assert "1 recording(s) were left as they are" in capsys.readouterr().out
    assert _cli(cfg, "retention", "--execute", "--yes") == 1
    out = capsys.readouterr()
    assert "deleted 1 artifact(s)" in out.out
    assert "Set the passphrase and run this again" in out.err
    assert all(p.exists() for p in files) and len(pipe.db.artifacts_for(husband)) == 3
    assert {a["kind"] for a in pipe.db.artifacts_for(other)} == {"transcript", "analysis"}

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    assert _cli(cfg, "retention", "--execute", "--yes") == 0
    assert not any(p.exists() for p in files)
    assert MemoryStore(cfg).ledger("father").entries == []


def test_a_ledger_that_will_not_let_go_keeps_the_recording_listed(bench, monkeypatch):
    """Dropping the row anyway would leave the words in memory with nothing to say so."""
    cfg, pipe = bench
    rid = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    _expire(pipe.db, rid)
    with monkeypatch.context() as m:
        m.setattr(MemoryStore, "save", lambda self, profile_id=None: [])
        removed, problems = _sweep(cfg, pipe.db)
    assert removed == 0 and "still remembers" in problems[0]
    assert len(pipe.db.artifacts_for(rid)) == 3
    assert _sweep(cfg, pipe.db) == (3, [])
    assert MemoryStore(cfg).ledger("father").entries == []


def test_a_draft_that_will_not_delete_keeps_the_recording_for_next_time(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    _expire(pipe.db, rid)
    sweeper = RetentionSweeper(cfg, pipe.db)
    outside = cfg.root / "outside.md"
    outside.write_text("a draft somewhere it should not be")
    sweeper._archive().derived_files = lambda _rid: [outside]
    assert sweeper.execute(sweeper.plan(dry_run=False)) == 0
    assert outside.exists() and "outside the data directories" in sweeper.problems[0]
    assert len(pipe.db.artifacts_for(rid)) == 3


# =========================================================================
# Sweeps an earlier version only half did
# =========================================================================
def _swept_the_old_way(db, rid: str, *kinds: str) -> None:
    """Files and rows gone, everything else left, as execute() used to do."""
    for art in db.artifacts_for(rid):
        if not kinds or art["kind"] in kinds:
            Path(art["path"]).unlink()
            db.drop_artifact(rid, art["kind"])


def test_an_earlier_half_done_sweep_is_finished_by_the_next_run(bench):
    cfg, pipe = bench
    plain = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    locked = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    _swept_the_old_way(pipe.db, plain)
    _swept_the_old_way(pipe.db, locked)
    assert SPOKEN in _raw_index(cfg) and MemoryStore(cfg).ledger("father").entries

    dry = RetentionSweeper(cfg, pipe.db).plan()
    assert not dry.empty and "2 recording(s) were swept before" in dry.render()

    again = Pipeline(cfg)
    try:
        again.run()
    finally:
        again.close()
    assert SPOKEN not in _raw_index(cfg)
    for profile in ("father", "sales_trainer"):
        assert MemoryStore(cfg).ledger(profile).entries == []
    assert pipe.db.audit_log(recording_id=plain, action="retention_delete")
    assert RetentionSweeper(cfg, pipe.db).plan().empty


def test_it_waits_quietly_for_the_passphrase(bench, monkeypatch):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "dinner.txt", FAMILY_DINNER)
    _swept_the_old_way(pipe.db, rid)
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    sweeper = RetentionSweeper(cfg, pipe.db)
    sweeper.finish_earlier_sweeps()
    assert sweeper.problems == [] and pipe.db.swept_but_kept()
    assert "2 recording(s)" not in sweeper.plan().render()
    assert sweeper.execute(sweeper.plan(dry_run=False)) == 0
    assert "1 recording(s) were left as they are" in sweeper.problems[0]


def test_an_original_swept_earlier_is_not_mistaken_for_expired_words(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    _swept_the_old_way(pipe.db, rid, "source")
    pipe.run()
    assert Archive(cfg, pipe.db).search_content(SPOKEN.decode()).matches
    assert RetentionSweeper(cfg, pipe.db).plan().empty


def test_a_file_the_index_lost_track_of_is_not_treated_as_swept(bench):
    """An interrupted run can leave a stored file with no row. It is still there, so it stays."""
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    pipe.db.drop_artifact(rid, "transcript")
    pipe.run()
    assert Archive(cfg, pipe.db).search_content(SPOKEN.decode()).matches


# =========================================================================
# Deleted means overwritten
# =========================================================================
def test_text_deleted_before_this_version_is_cleared_out_of_the_file(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    pipe.close()
    path = cfg.path("database")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA secure_delete = OFF")
        conn.execute("DELETE FROM analyses")
        conn.execute("DELETE FROM recordings WHERE id=?", (rid,))
        conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
    assert SPOKEN in _raw_index(cfg), "the old way left nothing behind, so this proves nothing"
    pipe.db = Database(path)
    assert SPOKEN not in _raw_index(cfg)
    with closing(sqlite3.connect(path)) as conn, conn:
        assert dict(conn.execute("SELECT key, value FROM meta")) == {"schema_version": "2"}


def test_forget_overwrites_what_it_deletes(bench):
    cfg, pipe = bench
    rid = _process(cfg, pipe, "roleplay.txt", COACHING_SESSION)
    Archive(cfg, pipe.db).forget(rid)
    assert SPOKEN not in _raw_index(cfg)


def test_a_file_that_cannot_be_compacted_now_is_tried_again(tmp_path):
    path = tmp_path / "bridge.db"
    Database(path).close()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO meta VALUES('compact_due','1')")

    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN IMMEDIATE")
    try:
        held = Database.__new__(Database)
        held.path = path
        held._conn = sqlite3.connect(path, timeout=0.05)
        held._compact()
        held.close()
    finally:
        reader.execute("ROLLBACK")
        reader.close()
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT 1 FROM meta WHERE key='compact_due'").fetchone()
    Database(path).close()
    with closing(sqlite3.connect(path)) as conn, conn:
        assert not conn.execute("SELECT 1 FROM meta WHERE key='compact_due'").fetchone()


def test_expiring_something_the_index_does_not_hold_changes_nothing(bench):
    _cfg, pipe = bench
    pipe.db.expire("rec_nope", "transcript")
    assert pipe.db.load("rec_nope") is None
