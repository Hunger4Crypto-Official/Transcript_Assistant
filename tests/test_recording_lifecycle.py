"""
What happens to a recording that did not go straight through.

Held, released, failed, forced, or stored without an analysis: each of these
used to be a place a recording could get stuck, or lose something. Every test
here follows one past the point where the older tests stopped looking.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from _fixtures import (
    CLIENT_CALL,
    COACHING_SESSION,
    FAMILY_DINNER,
    CoachingLLM,
    StubLLM,
    build_sandbox,
    drop,
)
from plaud_bridge.archive import Archive
from plaud_bridge.cli import _release_media, main
from plaud_bridge.compliance import RetentionSweeper
from plaud_bridge.config import Config
from plaud_bridge.db import Database
from plaud_bridge.episodes import Episode, restore_episodes
from plaud_bridge.llm.base import LLMError
from plaud_bridge.memory import MemoryStore
from plaud_bridge.models import Recording, RouteMatch, RunStats, Segment, Stage, Transcript
from plaud_bridge.pipeline import Pipeline
from plaud_bridge.storage import Vault, VaultError

UNANNOUNCED = CLIENT_CALL.split("\n", 2)[2]
REFUSED = """\
Sasson: Hey Marcus, before we get started I record these calls for my notes. Is that okay?
Marcus: Hold on, I really don't want this being recorded.
Sasson: Understood, no problem.
Marcus: So about that term policy through work, the elimination period question.
Sasson: Your income is the asset here, not the house. Disability matters.
"""
PASSPHRASE = "a-long-enough-test-passphrase"


class FlakyLLM(StubLLM):
    """The shared stub, whose extraction can be switched off per profile."""

    def __init__(self, cost_usd: float = 0.0):
        super().__init__(cost_usd)
        self.down = False
        self.down_for: tuple[str, ...] = ()
        self.also_trainer = False

    def __call__(self, cfg, system, user, local_only=False, max_tokens=None):
        if '"scores"' in user:
            payload, response = super().__call__(cfg, system, user, local_only, max_tokens)
            if self.also_trainer:
                payload["scores"][1]["score"] = 0.9
            return payload, response
        self.calls.append({"extraction": system})
        if self.down or any(marker in user for marker in self.down_for):
            raise LLMError("all LLM providers failed: local: disabled in config")
        return super().__call__(cfg, system, user, local_only, max_tokens)

    @property
    def extractions(self) -> int:
        return len([c for c in self.calls if "extraction" in c])


@pytest.fixture
def box(tmp_path, monkeypatch):
    return build_sandbox(tmp_path, monkeypatch, stub=FlakyLLM())


def cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def db_do(cfg, work):
    db = Database(cfg.path("database"))
    try:
        return work(db)
    finally:
        db.close()


def rows(cfg) -> list[dict]:
    return db_do(cfg, lambda db: db.query(limit=50))


def files(cfg, recording_id: str) -> dict[str, Path]:
    return {a["kind"]: Path(a["path"])
            for a in db_do(cfg, lambda db: db.artifacts_for(recording_id))}


def record(cfg, recording_id: str) -> dict:
    def read(db):
        row = next(r for r in db.query(limit=50) if r["id"] == recording_id)
        return Archive(cfg, db).full_record(row)
    return db_do(cfg, read)


def readable_copies(cfg, phrase: str) -> list[Path]:
    """Every file under the data directory a person could read `phrase` in."""
    return [p for p in (cfg.root / "data").rglob("*")
            if p.is_file() and phrase.encode() in p.read_bytes()]


def held(cfg, body: str = UNANNOUNCED, name: str = "held.txt") -> str:
    drop(cfg, name, body)
    assert cli(cfg, "run") == 0
    row = next(r for r in rows(cfg) if r["source_name"] == name)
    assert row["stage"] == "quarantined"
    return row["id"]


# =========================================================================
# Held originals
# =========================================================================
def test_a_held_original_is_encrypted_indexed_and_gone_from_the_inbox(box):
    cfg, _ = box
    path = drop(cfg, "held.txt", UNANNOUNCED)
    twelve_years = datetime.now(UTC) - timedelta(days=12 * 365)
    os.utime(path, (twelve_years.timestamp(),) * 2)
    assert cli(cfg, "run") == 0

    row = rows(cfg)[0]
    assert row["stage"] == "quarantined"
    assert readable_copies(cfg, "four hundred thousand") == []
    source = files(cfg, row["id"])["source"]
    assert source.suffix == ".enc"
    assert b"".join(Vault(cfg.path("vault")).iter_plaintext(source, row["id"])).decode() \
        == UNANNOUNCED

    # Old enough that the ordinary clock ran out years ago. It still gets its
    # days in front of a person, and then it goes.
    def due(days):
        when = datetime.now(UTC) + timedelta(days=days)
        return db_do(cfg, lambda db: [i.path for i in RetentionSweeper(cfg, db).plan(when).items])
    assert due(0) == [] and due(29) == []
    # What was said at the start goes on the same day as the original it came from.
    assert set(due(31)) == {str(source), str(files(cfg, row["id"])["exchange"])}


@pytest.mark.parametrize(("held_days", "audio_days", "expected"),
                         [(30, 14, 14), (30, 365, 30), (30, 0, 30), (0, 14, None)])
def test_the_shorter_of_the_two_clocks_applies_to_a_held_original(box, held_days, audio_days,
                                                                  expected):
    cfg, _ = box
    cfg._d["retention"]["held_days"] = held_days
    profile = cfg.profile("husband")
    profile.raw_audio_days = audio_days
    now = datetime(2026, 1, 1, tzinfo=UTC)
    until = RetentionSweeper(cfg, None).held_until(profile, now)
    assert until == (now + timedelta(days=expected) if expected else None)


def test_the_note_beside_a_held_recording_says_when_it_goes(box):
    cfg, _ = box
    rid = held(cfg)
    why = (cfg.path("quarantine") / rid / "WHY.md").read_text(encoding="utf-8")
    assert "due for deletion on" in why and f"run.py forget {rid}" in why

    cfg._d["retention"]["held_days"] = 0
    path = drop(cfg, "other.txt", UNANNOUNCED + "Marcus: One more thing.\n")
    pipe = Pipeline(cfg)
    try:
        rec = pipe.process_file(path, RunStats())
        why = (cfg.path("quarantine") / rec.id / "WHY.md").read_text(encoding="utf-8")
        assert "due for deletion" not in why
    finally:
        pipe.close()


def test_a_held_recording_on_a_plaintext_profile_is_moved_and_private(box):
    cfg, _ = box
    cfg.profile("insurance_agent").encrypt_at_rest = False
    drop(cfg, "held.txt", UNANNOUNCED)
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().quarantined == 1
        row = pipe.db.query()[0]
        kept = cfg.path("quarantine") / row["id"] / "held.txt"
        assert kept.read_text() == UNANNOUNCED
        assert kept.stat().st_mode & 0o077 == 0, "anyone on the machine can read it"
        assert not (cfg.path("inbox") / "held.txt").exists()
        paths = {a["kind"]: Path(a["path"]) for a in pipe.db.artifacts_for(row["id"])}
        assert paths["source"] == kept
        said = paths["exchange"]
        assert said.parent == kept.parent and said.stat().st_mode & 0o077 == 0
        assert "elimination period" in said.read_text() and list(cfg.path("vault").rglob("*")) == []
        assert "elimination period" not in json.dumps(pipe.db.load(row["id"]))
        assert "elimination period" not in (kept.parent / "WHY.md").read_text()
        # And it releases from there too, rather than from the vault.
        assert _release_media(cfg, pipe.db, row["id"]) == [cfg.path("inbox") / "held.txt"]
        assert not kept.parent.exists()
    finally:
        pipe.close()


def test_a_held_recording_that_cannot_be_encrypted_yet_is_stored_on_the_next_run(
    box, monkeypatch, capsys
):
    cfg, _ = box
    path = drop(cfg, "held.txt", UNANNOUNCED)
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    assert cli(cfg, "run") == 0
    assert "A readable copy is still at" in capsys.readouterr().out
    rid = rows(cfg)[0]["id"]
    assert path.exists() and files(cfg, rid) == {}
    assert db_do(cfg, lambda db: db.audit_log(action="held_original_not_stored"))

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert cli(cfg, "run") == 0
    assert not path.exists() and files(cfg, rid)["source"].exists()


def test_dropping_a_held_recording_in_again_does_not_leave_it_readable(box):
    cfg, _ = box
    rid = held(cfg)
    again = drop(cfg, "same-call-other-name.txt", UNANNOUNCED)
    pipe = Pipeline(cfg)
    try:
        stats = pipe.run()
        assert stats.skipped == 1 and stats.quarantined == 0
    finally:
        pipe.close()
    assert not again.exists()
    assert [r["id"] for r in rows(cfg)] == [rid]
    assert files(cfg, rid)["source"].exists()


def test_recordings_an_earlier_version_held_in_the_clear_are_put_away(box, monkeypatch):
    """The layout this replaces: a readable copy in the folder, one in the inbox, no artifact."""
    cfg, _ = box
    rid = held(cfg)
    for kind, path in files(cfg, rid).items():
        path.unlink()
        db_do(cfg, lambda db, kind=kind: db.drop_artifact(rid, kind))
    old = cfg.path("quarantine") / rid / "held.txt"
    old.write_text(UNANNOUNCED)

    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    assert cli(cfg, "run") == 0
    assert old.exists(), "it cannot be encrypted without the passphrase, and must not vanish"

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert cli(cfg, "run") == 0
    assert readable_copies(cfg, "four hundred thousand") == []
    assert set(files(cfg, rid)) == {"source", "exchange"}

    # And again when there is nothing left to put away.
    files(cfg, rid)["source"].unlink()
    db_do(cfg, lambda db: db.drop_artifact(rid, "source"))
    assert cli(cfg, "run") == 0
    assert "source" not in files(cfg, rid)


# =========================================================================
# Release
# =========================================================================
def test_a_released_recording_is_processed_by_the_next_ordinary_run(box):
    cfg, _ = box
    path = drop(cfg, "held.txt", UNANNOUNCED)
    last_week = datetime.now(UTC) - timedelta(days=7)
    os.utime(path, (last_week.timestamp(),) * 2)
    assert cli(cfg, "run") == 0
    rid = rows(cfg)[0]["id"]

    assert cli(cfg, "release", rid, "--yes") == 0
    assert cli(cfg, "release", rid, "--yes") == 1, "it was already waiting in the inbox"
    assert cli(cfg, "run") == 0

    row = rows(cfg)[0]
    assert (row["id"], row["stage"], row["consent_status"]) == (rid, "complete", "attested")
    full = record(cfg, rid)
    assert full["recorded_at"][:10] == f"{last_week:%Y-%m-%d}", "releasing it changed its date"
    assert full["analyses"][0]["fields"]["next_action"]
    assert not (cfg.path("quarantine") / rid).exists()
    assert not list(cfg.path("inbox").glob("*.txt"))
    assert readable_copies(cfg, "four hundred thousand") == []

    # The word given holds for this content, so redoing it does not hold it again.
    drop(cfg, "held.txt", UNANNOUNCED)
    assert cli(cfg, "run", "--force") == 0
    assert rows(cfg)[0]["stage"] == "complete"


def test_a_refusal_is_released_only_by_the_command_line(box, monkeypatch, capsys):
    cfg, _ = box
    rid = held(cfg, REFUSED)

    # A release that affirms consent, which is all a click or a bulk release can
    # record, does not outrank somebody heard saying no.
    db_do(cfg, lambda db: _release_media(cfg, db, rid))
    assert cli(cfg, "run") == 0
    row = rows(cfg)[0]
    assert (row["stage"], row["consent_status"]) == ("quarantined", "refused")
    assert not db_do(cfg, lambda db: db.is_released(rid)), "the spent release still stands"

    capsys.readouterr()
    monkeypatch.setattr("builtins.input", lambda *_: "RELEASE")
    assert cli(cfg, "release", rid) == 0
    out = capsys.readouterr().out
    assert "A PARTY OBJECTED TO BEING RECORDED" in out and "## Reasons" in out
    assert cli(cfg, "run") == 0
    row = rows(cfg)[0]
    assert (row["stage"], row["consent_status"], row["encrypted"]) == ("complete", "attested", 1)
    assert readable_copies(cfg, "want this being recorded") == []
    transcript = Vault(cfg.path("vault")).read_text(files(cfg, rid)["transcript"], rid)
    assert "Consent captured" not in transcript, "the objection was presented as consent"


def test_releasing_does_not_overwrite_another_recording_with_the_same_name(box):
    cfg, _ = box
    rid = held(cfg)
    waiting = drop(cfg, "held.txt", FAMILY_DINNER)
    assert cli(cfg, "release", rid, "--yes") == 0
    assert waiting.read_text() == FAMILY_DINNER
    assert (cfg.path("inbox") / rid / "held.txt").read_text() == UNANNOUNCED
    assert cli(cfg, "run") == 0
    assert {r["stage"] for r in rows(cfg)} == {"complete"} and len(rows(cfg)) == 2


def test_a_release_that_cannot_open_the_original_changes_nothing(box, monkeypatch, capsys):
    cfg, _ = box
    rid = held(cfg)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "not-the-passphrase-it-was-held-with")
    assert cli(cfg, "release", rid, "--yes") == 1
    assert "not released: decryption failed" in capsys.readouterr().out
    assert cli(cfg, "quarantine", "--release-all", "--yes") == 1
    assert "released 0 recording(s)" in capsys.readouterr().out
    assert not list(cfg.path("inbox").iterdir())
    assert files(cfg, rid)["source"].exists()
    assert not db_do(cfg, lambda db: db.is_released(rid))


def test_a_held_folder_with_no_index_row_still_releases_and_still_forgets(box):
    cfg, _ = box
    for name in ("rec_stray", "rec_gone"):
        folder = cfg.path("quarantine") / name
        folder.mkdir(parents=True)
        (folder / f"{name}.txt").write_text(UNANNOUNCED + f"Marcus: {name}.\n")
        (folder / "by-hand").mkdir()
    twin = drop(cfg, "twin.txt", UNANNOUNCED + "Marcus: rec_gone.\n")
    unrelated = drop(cfg, "unrelated.txt", CLIENT_CALL)

    assert db_do(cfg, lambda db: Archive(cfg, db).forget("rec_gone"))[1] == []
    assert not twin.exists() and unrelated.exists()

    assert cli(cfg, "release", "rec_stray", "--yes") == 0
    assert cli(cfg, "run") == 0
    assert {r["stage"] for r in rows(cfg)} == {"complete"}


def test_a_file_left_by_hand_in_a_held_folder_goes_back_under_its_own_name(box):
    cfg, _ = box
    rid = held(cfg)
    (cfg.path("quarantine") / rid / "my-notes.txt").write_text("Sasson: call him back.\n")
    assert cli(cfg, "release", rid, "--yes") == 0
    assert (cfg.path("inbox") / "held.txt").read_text() == UNANNOUNCED
    assert (cfg.path("inbox") / "my-notes.txt").read_text() == "Sasson: call him back.\n"


# =========================================================================
# Forget
# =========================================================================
def test_forgetting_a_held_recording_leaves_nothing_for_the_next_run(box):
    cfg, _ = box
    rid = held(cfg, REFUSED)
    drop(cfg, "copy-under-another-name.txt", REFUSED)
    nested = cfg.path("inbox") / "sub"
    nested.mkdir()
    (nested / "third.txt").write_text(REFUSED)
    # The same length as the refusal and nothing to do with it.
    bystander = drop(cfg, "bystander.txt", "x" * len(REFUSED.encode()))

    assert cli(cfg, "forget", rid, "--yes") == 0
    assert readable_copies(cfg, "want this being recorded") == []
    assert bystander.exists()
    bystander.unlink()
    assert cli(cfg, "run") == 0
    assert rows(cfg) == []


def test_forgetting_takes_the_release_with_it(box):
    cfg, _ = box
    rid = held(cfg)
    assert cli(cfg, "release", rid, "--yes") == 0
    assert cli(cfg, "forget", rid, "--yes") == 0
    assert rows(cfg) == [] and not list(cfg.path("inbox").glob("*.txt"))
    assert held(cfg) != rid, "a forgotten recording came back already cleared"


def test_an_inbox_file_that_cannot_be_read_does_not_stop_forget(box, monkeypatch):
    cfg, _ = box
    rid = held(cfg)
    drop(cfg, "copy.txt", UNANNOUNCED)

    def refuse(_path, chunk=0):
        raise OSError("permission denied")

    monkeypatch.setattr(Vault, "fingerprint", staticmethod(refuse))
    removed, failures = db_do(cfg, lambda db: Archive(cfg, db).forget(rid))
    assert removed == 3 and failures == []


# =========================================================================
# Failed recordings
# =========================================================================
def test_a_recording_that_failed_is_tried_again_under_the_same_id(box, monkeypatch, capsys):
    cfg, _ = box
    path = drop(cfg, "client.txt", CLIENT_CALL)
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    assert cli(cfg, "run") == 2
    assert "client.txt failed" in capsys.readouterr().out
    failed = rows(cfg)[0]
    assert failed["stage"] == "failed" and path.exists()

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)    # a person, now
    assert cli(cfg, "run") == 0
    assert [(r["id"], r["stage"]) for r in rows(cfg)] == [(failed["id"], "complete")]


def test_watch_leaves_a_failure_alone_for_a_while(box, monkeypatch):
    cfg, _ = box
    drop(cfg, "client.txt", CLIENT_CALL)
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    assert cli(cfg, "watch", "--once") == 2
    assert cli(cfg, "watch", "--once") == 0, "a hopeless file was paid for on every pass"

    def age(db):
        with db.tx() as cur:
            cur.execute("UPDATE audit SET at=? WHERE action='failure'",
                        ((datetime.now(UTC) - timedelta(hours=2)).isoformat(),))
    db_do(cfg, age)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert cli(cfg, "watch", "--once") == 0
    assert rows(cfg)[0]["stage"] == "complete"


def test_a_run_that_was_cut_off_is_picked_up_again_even_by_watch(box):
    cfg, _ = box
    path = drop(cfg, "client.txt", CLIENT_CALL)
    cut_off = Recording(id="rec_cut", source_name="client.txt",
                        content_hash=Vault.fingerprint(path), stage=Stage.ANALYZED)
    db_do(cfg, lambda db: db.upsert(cut_off))
    assert cli(cfg, "watch", "--once") == 0
    assert [(r["id"], r["stage"]) for r in rows(cfg)] == [("rec_cut", "complete")]


# =========================================================================
# Reprocessing
# =========================================================================
@pytest.mark.parametrize("breakage", ["analysis stage", "second file"])
def test_a_forced_run_that_fails_keeps_what_was_there(box, monkeypatch, breakage, capsys):
    cfg, stub = box
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 0
    before = rows(cfg)[0]
    kept = {p: p.read_bytes() for p in cfg.path("vault").rglob("*") if p.is_file()}
    assert len(files(cfg, before["id"])) == 3

    stub.cost_usd = 0.25
    if breakage == "analysis stage":
        def explode(*_a, **_k):
            raise RuntimeError("the model server went away")
        monkeypatch.setattr(Pipeline, "_analyse", explode)
    else:
        real = Vault.write

        def full_disk(self, relative, data, recording_id=""):
            if "analysis.json" in relative:
                raise VaultError("no space left on device")
            return real(self, relative, data, recording_id)
        monkeypatch.setattr(Vault, "write", full_disk)

    drop(cfg, "client.txt", CLIENT_CALL)
    capsys.readouterr()
    assert cli(cfg, "run", "--force") == 2
    assert "could not be reprocessed" in capsys.readouterr().out

    assert {p: p.read_bytes() for p in kept} == kept, "the failed run damaged the good version"
    assert {p for p in cfg.path("vault").rglob("*") if p.is_file()} == set(kept)
    assert rows(cfg)[0]["payload_json"] == before["payload_json"]
    assert (cfg.path("inbox") / "client.txt").exists()
    # The index row did not change, so what the attempt cost is counted elsewhere.
    assert db_do(cfg, lambda db: db.stats())["by_source"]["reprocess"]["cost_usd"] > 0


def test_a_forced_run_that_works_replaces_every_file(box):
    cfg, _ = box
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 0
    rid = rows(cfg)[0]["id"]
    for _ in range(2):
        old = files(cfg, rid)
        drop(cfg, "client.txt", CLIENT_CALL)
        assert cli(cfg, "run", "--force") == 0
        new = files(cfg, rid)
        assert new["transcript"] != old["transcript"]
        assert not old["transcript"].exists() and not old["analysis"].exists()
        on_disk = set(cfg.path("vault").rglob(f"{rid}*"))
        assert on_disk == set(new.values())
        assert record(cfg, rid)["analyses"], "the new version does not open"


def test_a_held_recording_forced_without_a_release_stays_held_when_it_fails(box, monkeypatch):
    cfg, _ = box
    rid = held(cfg)
    drop(cfg, "held.txt", UNANNOUNCED)

    def explode(*_a, **_k):
        raise RuntimeError("router down")
    monkeypatch.setattr(Pipeline, "_route", explode)
    assert cli(cfg, "run", "--force") == 2
    assert rows(cfg)[0]["stage"] == "quarantined"
    assert files(cfg, rid)["source"].exists()

    # Once released, the same failure is an ordinary one.
    (cfg.path("inbox") / "held.txt").unlink()
    assert cli(cfg, "release", rid, "--yes") == 0
    assert cli(cfg, "run") == 2
    assert rows(cfg)[0]["stage"] == "failed"
    monkeypatch.undo()


def test_a_finished_recording_the_gate_now_holds_loses_its_transcript(box):
    cfg, _ = box
    cfg._d["compliance"]["on_missing_consent"] = "flag"
    drop(cfg, "call.txt", UNANNOUNCED)
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().processed == 1
        rid = pipe.db.query()[0]["id"]
        old = files(cfg, rid)
        assert rid in pipe.memory.ledger("insurance_agent").seen
    finally:
        pipe.close()
    drop(cfg, "call.txt", UNANNOUNCED)
    assert cli(cfg, "run", "--force") == 0           # the config on disk says quarantine
    assert rows(cfg)[0]["stage"] == "quarantined"
    assert set(files(cfg, rid)) == {"source", "exchange"}
    assert not old["transcript"].exists() and not old["analysis"].exists()
    assert rid not in MemoryStore(cfg).ledger("insurance_agent").seen, "memory still teaches it"


def test_trouble_after_everything_is_stored_is_not_called_a_failed_recording(box, monkeypatch):
    cfg, _ = box
    drop(cfg, "client.txt", CLIENT_CALL)

    def explode(*_a, **_k):
        raise RuntimeError("index is busy")
    monkeypatch.setattr(Pipeline, "_archive", explode)
    pipe = Pipeline(cfg)
    try:
        stats = pipe.run()
        assert (stats.processed, stats.failed) == (1, 0)
        assert "was stored, but tidying up after it failed" in pipe.problems[0]
        row = pipe.db.query()[0]
        assert row["stage"] == "complete"
        assert set(files(cfg, row["id"])) == {"transcript", "analysis"}
    finally:
        pipe.close()


# =========================================================================
# Stored without an analysis
# =========================================================================
def test_a_failed_analysis_is_counted_reported_and_redone_from_the_transcript(box, capsys):
    cfg, stub = box
    stub.down = True
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 2
    out = capsys.readouterr().out
    rid = rows(cfg)[0]["id"]
    assert "processed=1" in out and "analysis_failed=1" in out
    assert "Insurance Agent analysis failed" in out and f"run.py reanalyse {rid}" in out
    assert cli(cfg, "status") == 0
    assert "1 of the complete recording(s) have a failed analysis" in capsys.readouterr().out
    source = files(cfg, rid)["source"]

    # Still down: said so, and nothing is touched.
    before = files(cfg, rid)
    assert cli(cfg, "reanalyse") == 2
    assert "the analysis failed again" in capsys.readouterr().out
    assert files(cfg, rid) == before

    stub.down = False
    assert cli(cfg, "reanalyse") == 0
    assert "re-analysed 1 of 1" in capsys.readouterr().out
    after = files(cfg, rid)
    assert after["source"] == source and source.exists()
    assert after["analysis"] != before["analysis"] and not before["analysis"].exists()
    full = record(cfg, rid)
    assert full["stage"] == "complete" and full["analyses"][0]["error"] == ""
    assert full["analyses"][0]["fields"]["next_action"] == "Send two quote options by Thursday"
    assert len(full["transcript"]["segments"]) == len(CLIENT_CALL.splitlines())
    assert cli(cfg, "followups") == 0
    assert "I'll have them to you by Thursday" in capsys.readouterr().out

    assert cli(cfg, "reanalyse") == 0
    assert "nothing to re-analyse" in capsys.readouterr().out


def test_only_the_profiles_that_failed_are_asked_again(box):
    cfg, stub = box
    stub.also_trainer = True
    stub.down_for = ("meeting_type",)
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 2
    rid = rows(cfg)[0]["id"]
    first = {a["profile_id"]: a for a in record(cfg, rid)["analyses"]}
    assert first["insurance_agent"]["error"] and not first["sales_trainer"]["error"]

    stub.down_for = ()
    asked = stub.extractions
    assert cli(cfg, "reanalyse", rid) == 0
    assert stub.extractions == asked + 1
    second = {a["profile_id"]: a for a in record(cfg, rid)["analyses"]}
    assert not second["insurance_agent"]["error"]
    assert second["sales_trainer"] == first["sales_trainer"]

    # Asked for by name with nothing wrong, everything is redone. The one that
    # fails this time keeps the answer it had.
    stub.down_for = ("meeting_type",)
    asked = stub.extractions
    assert cli(cfg, "reanalyse", rid) == 0
    assert stub.extractions == asked + 2
    third = {a["profile_id"]: a for a in record(cfg, rid)["analyses"]}
    assert third["insurance_agent"] == second["insurance_agent"]


def test_a_partial_repair_still_says_what_is_missing(box, capsys):
    cfg, stub = box
    stub.also_trainer = True
    stub.down = True
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 2
    stub.down, stub.down_for = False, ("meeting_type",)
    capsys.readouterr()
    assert cli(cfg, "reanalyse") == 2
    out = capsys.readouterr().out
    assert "re-analysed 1 of 1" in out and "Insurance Agent analysis failed" in out


def test_what_cannot_be_re_analysed_says_why_and_is_left_alone(box, monkeypatch, capsys):
    cfg, stub = box
    stub.down = True
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    assert cli(cfg, "run") == 2
    rid = rows(cfg)[0]["id"]
    stub.down = False
    before = files(cfg, rid)

    assert cli(cfg, "reanalyse", "rec_nope") == 1

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "not-the-passphrase-it-was-stored-with")
    assert cli(cfg, "reanalyse") == 2
    assert "Is the passphrase set?" in capsys.readouterr().out
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)

    # The household withdrew its standing consent since. That is asked again.
    profile = cfg.root / "config" / "profiles" / "father.yaml"
    on = profile.read_text()
    profile.write_text(on.replace("everyone_knows_device_records: true",
                                  "everyone_knows_device_records: false"))
    asked = stub.extractions
    assert cli(cfg, "reanalyse") == 2
    assert "the consent gate would hold it today" in capsys.readouterr().out
    assert stub.extractions == asked, "it reached a model anyway"
    profile.write_text(on)

    monkeypatch.setattr(Pipeline, "_persist",
                        lambda *_a: (_ for _ in ()).throw(VaultError("disk full")))
    assert cli(cfg, "reanalyse") == 2
    assert "was not re-analysed: disk full" in capsys.readouterr().out
    assert files(cfg, rid) == before and all(p.exists() for p in before.values())


def test_a_held_or_empty_recording_is_not_re_analysed(box):
    cfg, stub = box
    rid = held(cfg)
    drop(cfg, "client.txt", CLIENT_CALL)
    stub.down = True
    assert cli(cfg, "run") == 2
    stub.down = False
    done = next(r["id"] for r in rows(cfg) if r["stage"] == "complete")
    path = files(cfg, done)["analysis"]
    vault = Vault(cfg.path("vault"))
    emptied = vault.read_json(path, done)
    emptied["transcript"]["segments"] = []
    path.write_bytes(vault.encrypt_bytes(json.dumps(emptied).encode(),
                                         vault._artifact_aad(done, path.name)))
    pipe = Pipeline(cfg)
    try:
        stats = pipe.reanalyse([rid, done])
        assert (stats.processed, stats.failed) == (0, 2)
        assert "not a finished recording" in pipe.problems[0]
        assert "no transcript is stored" in pipe.problems[1]
    finally:
        pipe.close()


def test_re_analysis_stops_at_the_cost_ceiling_and_counts_what_it_spent(box):
    cfg, stub = box
    stub.down = True
    drop(cfg, "one.txt", CLIENT_CALL)
    drop(cfg, "two.txt", CLIENT_CALL + "Marcus: Talk soon.\n")
    assert cli(cfg, "run") == 2
    stub.down, stub.cost_usd = False, 5.0
    pipe = Pipeline(cfg)
    try:
        pipe.halt_at = 1.0
        stats = pipe.reanalyse()
        assert stats.processed == 0 and stats.cost_usd == 5.0
        assert "exceeded cost.halt_usd_per_run" in pipe.problems[0]
        assert "Stopped" in pipe.problems[1]
        assert pipe.db.stats()["by_source"]["reanalyse"] == {"cost_usd": 5.0, "calls": 1}
        # What a recording cost in the past does not count against this run.
        pipe.halt_at = 6.0
        assert pipe.reanalyse(pipe.db.failed_analyses()[:1]).processed == 1
        assert pipe.reanalyse([pipe.db.query(stage="complete")[0]["id"]]).failed == 0
    finally:
        pipe.close()


def test_a_failed_analysis_of_a_profile_that_is_gone_is_still_named(box):
    cfg, stub = box
    stub.down = True
    drop(cfg, "client.txt", CLIENT_CALL)
    assert cli(cfg, "run") == 2
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.failed_analyses()[0]
        payload = pipe.db.load(rid)
        rec = Recording.from_dict({**payload, "analyses": [
            {"profile_id": "retired", "error": "no model"}]})
        pipe._note_failed_analyses(rec, RunStats())
        assert "the retired analysis failed" in pipe.problems[0]
    finally:
        pipe.close()


def test_episodes_come_back_with_the_segments_they_had():
    segments = [Segment(float(i), i + 1.0, text) for i, text in
                enumerate(["one", " ", "two", "three"])]
    transcript = Transcript(segments=segments)
    episodes = [
        Episode(0, [segments[0]], routes=[RouteMatch("father", 0.9)]),
        Episode(1, segments[2:], reason="60s silence", routes=[RouteMatch("husband", 0.8)]),
    ]
    back = restore_episodes([e.to_dict() for e in episodes], transcript)
    assert [(e.segments, e.reason, e.routes) for e in back] \
        == [(e.segments, e.reason, e.routes) for e in episodes]
    # A record whose counts do not add up is not guessed at.
    assert restore_episodes([{"segment_count": 1}], transcript) == []


def test_an_index_only_change_of_paths_ignores_an_unknown_recording(box):
    cfg, _ = box
    db_do(cfg, lambda db: db.set_artifact_paths("rec_nope", {"audio": "x"}))
    assert rows(cfg) == []


def test_the_shipped_config_names_the_held_window(box):
    cfg, _ = box
    assert Config.load(cfg.root / "config", root=cfg.root).get("retention.held_days") == 30


# =========================================================================
# Cut off between the new version and the old one
# =========================================================================
SAID = "stop after you ask it"


@pytest.fixture
def coached(tmp_path, monkeypatch):
    """A finished recording on the profile that keeps its files readable."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch, stub=CoachingLLM())
    drop(cfg, "coach.txt", COACHING_SESSION)
    pipe = Pipeline(cfg)
    pipe.run()
    rid = pipe.db.query()[0]["id"]
    assert files(cfg, rid)["transcript"].suffix == ".md"
    yield cfg, pipe, rid
    pipe.close()


def named(cfg, rid: str) -> set[Path]:
    return {p for p in (cfg.root / "data").rglob(f"*{rid}*") if p.is_file()}


def cut_off(pipe, monkeypatch, work) -> None:
    """Run `work`, and end the process where the old files were about to go."""
    def killed(*_a, **_k):
        raise KeyboardInterrupt
    with monkeypatch.context() as during:
        during.setattr(Pipeline, "_retire", killed)
        with pytest.raises(KeyboardInterrupt):
            work()


@pytest.fixture(params=["reanalyse", "force", "open elsewhere"])
def left_behind(coached, monkeypatch, request):
    """The same recording, with its first version still on disk and in no index."""
    cfg, pipe, rid = coached
    first = files(cfg, rid)
    if request.param == "reanalyse":
        cut_off(pipe, monkeypatch, lambda: pipe.reanalyse([rid]))
    elif request.param == "force":
        # Under another name, so the original it replaces is another file too.
        drop(cfg, "coach again.txt", COACHING_SESSION)
        cut_off(pipe, monkeypatch, lambda: pipe.run(force=True))
        assert first["source"].exists()
    else:
        real = Path.unlink

        def in_use(self, *a, **k):
            if self in first.values():
                raise PermissionError(13, "in use by another program", str(self))
            return real(self, *a, **k)
        with monkeypatch.context() as during:
            during.setattr(Path, "unlink", in_use)
            pipe.reanalyse([rid])
        said = [p for p in pipe.problems if "earlier version of it is still on disk" in p]
        assert len(said) == 2 and "in use by another program" in said[0]
    assert first["transcript"].exists() and files(cfg, rid)["transcript"] != first["transcript"]
    return cfg, pipe, rid


def test_forget_reaches_a_version_the_index_lost_track_of(left_behind):
    cfg, pipe, rid = left_behind
    archive = Archive(cfg, pipe.db)
    assert named(cfg, rid) <= set(archive.plan_forget(rid)), "it has to be listed first"
    assert archive.forget(rid)[1] == []
    assert named(cfg, rid) == set() and readable_copies(cfg, SAID) == []


def test_the_next_run_finishes_what_was_cut_off(left_behind):
    cfg, _pipe, rid = left_behind
    again = Pipeline(cfg)
    try:
        again.run()
        assert named(cfg, rid) == set(files(cfg, rid).values())
        assert record(cfg, rid)["analyses"]
        assert Archive(cfg, again.db).verify().orphans == []
    finally:
        again.close()


def test_a_sweep_of_the_words_takes_the_older_version_with_it(left_behind):
    cfg, pipe, rid = left_behind
    for kind, path in files(cfg, rid).items():
        pipe.db.record_artifact(rid, kind, str(path), False, datetime(2020, 1, 1, tzinfo=UTC))
    sweeper = RetentionSweeper(cfg, pipe.db)
    plan = sweeper.plan(dry_run=False)
    assert {str(p) for p in named(cfg, rid)} == {i.path for i in plan.items} | set(plan.derived)
    sweeper.execute(plan)
    assert sweeper.problems == [] and named(cfg, rid) == set()


def test_reprocessing_after_an_interruption_clears_every_older_version(coached, monkeypatch):
    cfg, pipe, rid = coached
    for _ in range(2):
        cut_off(pipe, monkeypatch, lambda: pipe.reanalyse([rid]))
    assert len(named(cfg, rid)) == 7
    pipe.reanalyse([rid])
    assert named(cfg, rid) == set(files(cfg, rid).values())


def test_a_file_still_open_on_the_next_run_does_not_stop_it(coached, monkeypatch):
    cfg, pipe, rid = coached
    old = files(cfg, rid)["transcript"]
    cut_off(pipe, monkeypatch, lambda: pipe.reanalyse([rid]))
    real = Path.unlink

    def in_use(self, *a, **k):
        if self == old:
            raise PermissionError(13, "in use")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", in_use)
    drop(cfg, "second.txt", COACHING_SESSION + "Priya: One more thing.\n")
    assert pipe.run().processed == 1 and old.exists()


def test_what_nothing_replaced_is_left_for_a_person(coached):
    """Tidying up unasked removes old versions, never the last copy or somebody's own file."""
    cfg, pipe, rid = coached
    original = files(cfg, rid)["source"]
    pipe.db.drop_artifact(rid, "source")                       # archived, then cut off
    mine = cfg.path("outbox") / f"{rid} my notes.md"
    mine.write_text(SAID)
    unknown = cfg.path("outbox") / "rec_0123456789abcdef.transcript.md"
    unknown.write_text("from an index that was rebuilt")
    pipe.run()
    assert original.exists() and mine.exists() and unknown.exists()
    # Asked to forget it, there is no such doubt.
    assert Archive(cfg, pipe.db).forget(rid)[1] == []
    assert not original.exists() and not mine.exists() and unknown.exists()


def test_forget_takes_the_working_copy_a_killed_run_left(coached):
    cfg, pipe, rid = coached
    scratch = cfg.path("work") / f"{rid}-4242-abcdef" / "normalised.wav"
    scratch.parent.mkdir()
    scratch.write_bytes(b"voices")
    assert Archive(cfg, pipe.db).forget(rid)[1] == []
    assert not scratch.exists()


def test_an_id_that_is_not_one_matches_no_files(coached):
    cfg, pipe, _rid = coached
    assert Archive(cfg, pipe.db).unindexed_files("") == []


def test_a_hold_that_was_cut_off_is_finished_by_the_next_run(box, monkeypatch):
    cfg, _ = box
    cfg._d["compliance"]["on_missing_consent"] = "flag"
    drop(cfg, "call.txt", UNANNOUNCED)
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        rid = pipe.db.query()[0]["id"]
        cfg._d["compliance"]["on_missing_consent"] = "quarantine"
        drop(cfg, "call.txt", UNANNOUNCED)
        again = Pipeline(cfg)
        cut_off(again, monkeypatch, lambda: again.run(force=True))
        assert rows(cfg)[0]["stage"] == "quarantined"
        assert {"transcript", "analysis"} <= set(files(cfg, rid))

        with monkeypatch.context() as locked:
            locked.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
            again.run()
            assert "transcript" in files(cfg, rid), "half of it would be worse than none"
        again.run()
        again.close()
    finally:
        pipe.close()
    assert set(files(cfg, rid)) == {"source", "exchange"} and files(cfg, rid)["source"].exists()
    assert (cfg.path("quarantine") / rid / "WHY.md").exists()
    assert not list(cfg.path("vault").rglob("*.transcript.md.enc"))
    assert rid not in MemoryStore(cfg).ledger("insurance_agent").seen
