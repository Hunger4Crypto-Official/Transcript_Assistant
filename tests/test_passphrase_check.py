"""
One vault, one passphrase.

A typo used to be accepted without a word: the recording was encrypted under it,
the readable original removed, and nothing on earth could open it again. The
first thing a vault holds now is a check file, and nothing is written unless the
passphrase opens it. A vault from before the check file has to be recognised,
not refused, and a file already locked under a typo has to stay readable to
somebody who sets that typo again.
"""

from __future__ import annotations

import json
import shutil

import pytest

from _fixtures import CLIENT_CALL, COACHING_SESSION, FAMILY_DINNER, CoachingLLM, build_sandbox, drop
from plaud_bridge import followups
from plaud_bridge.archive import Archive
from plaud_bridge.backup import BackupError, create_backup
from plaud_bridge.db import Database
from plaud_bridge.desktop import AppController, Brain
from plaud_bridge.memory import MemoryStore
from plaud_bridge.pipeline import Pipeline
from plaud_bridge.storage import Vault, VaultError
from plaud_bridge.storage import vault as vault_module

ENV = "PLAUD_BRIDGE_PASSPHRASE"
RIGHT = "correct horse battery staple"
TYPO = "correct horse battery stable"


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, RIGHT)
    return Vault(tmp_path / "vault")


def _without_a_check_file(vault: Vault) -> None:
    """The vault as an earlier version left it."""
    vault._check_path.unlink()


def _run(cfg):
    pipe = Pipeline(cfg)
    try:
        return pipe.run(), list(pipe.problems)
    finally:
        pipe.close()


# =========================================================================
# The check itself
# =========================================================================
def test_nothing_is_written_under_a_passphrase_that_is_not_the_vaults(vault, tmp_path, monkeypatch):
    source = tmp_path / "a.mp3"
    source.write_bytes(b"audio")
    first = vault.write("day/rec_1.transcript.md", "first", "rec_1")
    before = sorted(p.name for p in vault.root.rglob("*"))

    monkeypatch.setenv(ENV, TYPO)
    assert vault.ready()[0] is False and "typo" in vault.ready()[1]
    for attempt in (lambda: vault.write("day/rec_2.transcript.md", "second", "rec_2"),
                    lambda: vault.write_stream("day/rec_2.source.mp3", source, "rec_2"),
                    lambda: vault.encrypt_bytes(b"a ledger")):
        with pytest.raises(VaultError, match="is not the one this vault was made with"):
            attempt()
    assert sorted(p.name for p in vault.root.rglob("*")) == before

    monkeypatch.setenv(ENV, RIGHT)
    assert vault.ready() == (True, "ready")
    assert vault.read_text(first, "rec_1") == "first"


def test_a_new_vault_says_so_and_takes_the_first_passphrase_used(vault):
    assert vault.is_new() and vault.ready()[0]
    assert not list(vault.root.iterdir()), "asking must not write anything"
    vault.write("day/rec_1.transcript.md", "first", "rec_1")
    assert not vault.is_new()
    assert vault._check_path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("fill", [
    lambda v, t: v.write("2026/01/02/rec_1.transcript.md", "words", "rec_1"),
    lambda v, t: v.write_stream("2026/01/02/rec_1.source.mp3", t, "rec_1"),
    lambda v, t: v.write("ask/20260101T000000Z", "an answer"),
    lambda v, t: v.write("voiceprints", "voices", "voiceprints"),
], ids=["transcript", "audio", "answer", "voiceprints"])
def test_an_existing_vault_proves_its_passphrase_on_what_it_holds(vault, tmp_path, monkeypatch, fill):
    source = tmp_path / "a.mp3"
    source.write_bytes(b"audio")
    fill(vault, source)
    _without_a_check_file(vault)
    assert not vault.is_new()

    monkeypatch.setenv(ENV, TYPO)
    assert not vault.ready()[0]
    with pytest.raises(VaultError):
        vault.write("2026/01/03/rec_2.transcript.md", "more", "rec_2")
    assert not vault._check_path.exists(), "a typo claimed somebody's existing vault"

    monkeypatch.setenv(ENV, RIGHT)
    vault.write("2026/01/03/rec_2.transcript.md", "more", "rec_2")
    assert vault._check_path.exists()


def test_a_few_files_already_lost_to_a_typo_do_not_decide_the_passphrase(vault, monkeypatch):
    for n in range(20):
        # As the old version wrote them: under whatever was set, unchecked.
        monkeypatch.setenv(ENV, TYPO if n in (0, 7, 19) else RIGHT)
        blob = vault._seal(b"words", vault._artifact_aad(f"rec_{n:02}", f"rec_{n:02}.transcript.md.enc"))
        (vault.root / f"rec_{n:02}.transcript.md.enc").write_bytes(blob)

    monkeypatch.setenv(ENV, TYPO)
    assert not vault.ready()[0]
    # Refused for writing, and still able to rescue what the typo locked.
    assert vault.read_text(vault.root / "rec_07.transcript.md.enc", "rec_07") == "words"

    monkeypatch.setenv(ENV, RIGHT)
    assert vault.ready()[0]


def test_files_that_are_not_ours_are_not_evidence(vault):
    (vault.root / "notes.enc").write_bytes(b"PBV1 but much too short")
    (vault.root / "folder.enc").mkdir()
    assert vault.is_new() and vault.ready()[0]


def test_a_torn_check_file_is_replaced_rather_than_believed(vault, monkeypatch):
    vault.write("day/rec_1.transcript.md", "first", "rec_1")
    vault._check_path.write_bytes(b"PBV1")
    monkeypatch.setenv(ENV, TYPO)
    assert not vault.ready()[0]
    monkeypatch.setenv(ENV, RIGHT)
    vault.write("day/rec_2.transcript.md", "second", "rec_2")
    assert len(vault._check_path.read_bytes()) > 40


def test_a_vault_that_cannot_be_written_to_says_that_and_leaves_no_temp_file(vault, monkeypatch):
    def full(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(vault_module.os, "replace", full)
    with pytest.raises(VaultError, match="could not write to the vault .* disk full"):
        vault.write("day/rec_1.transcript.md", "first", "rec_1")
    assert not list(vault.root.glob("*.tmp"))


def test_a_filesystem_without_permissions_does_not_stop_the_first_write(vault, monkeypatch):
    def refuse(*_a):
        raise OSError("not supported here")

    monkeypatch.setattr(vault_module.os, "chmod", refuse)
    vault.write("day/rec_1.transcript.md", "first", "rec_1")
    assert vault._check_path.exists()


def test_each_passphrase_is_proven_once_and_not_on_every_question(vault, monkeypatch):
    vault.write("day/rec_1.transcript.md", "first", "rec_1")
    assert vault.ready()[0]
    monkeypatch.setattr(Vault, "_derive", lambda *_a: pytest.fail("derived a key again"))
    assert vault.ready()[0]


# =========================================================================
# The pipeline, memory, follow-ups, and backups
# =========================================================================
def test_a_recording_processed_under_a_typo_stays_in_the_inbox(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV, RIGHT)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    assert _run(cfg)[0].processed == 1

    monkeypatch.setenv(ENV, TYPO)
    waiting = drop(cfg, "client-marcus.txt", CLIENT_CALL)
    stats, problems = _run(cfg)
    assert (stats.processed, stats.failed) == (0, 1)
    assert waiting.read_text() == CLIENT_CALL, "the readable original was taken away"
    assert any("not the one this vault was made with" in p for p in problems)

    # The next run, with the typo fixed, simply does it.
    monkeypatch.setenv(ENV, RIGHT)
    assert _run(cfg)[0].processed == 1
    db = Database(cfg.path("database"))
    try:
        assert Archive(cfg, db).verify().healthy
    finally:
        db.close()


def test_memory_outside_the_vault_is_evidence_and_is_never_written_over(tmp_path, monkeypatch):
    """Only unencrypted recordings, so the ledger is the one file under the passphrase."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch, stub=CoachingLLM())
    monkeypatch.setenv(ENV, RIGHT)
    drop(cfg, "roleplay.txt", COACHING_SESSION)
    assert _run(cfg)[0].processed == 1
    ledger = MemoryStore(cfg).path_for("sales_trainer")
    before = ledger.read_bytes()
    Vault.for_config(cfg)._check_path.unlink()

    monkeypatch.setenv(ENV, TYPO)
    assert not Vault.for_config(cfg).ready()[0]
    drop(cfg, "roleplay-2.txt", COACHING_SESSION + "Priya: Thank you.\n")
    _run(cfg)
    assert ledger.read_bytes() == before


def test_a_ledger_that_would_not_open_is_not_replaced_by_an_empty_one(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, stub=CoachingLLM())
    drop(cfg, "roleplay.txt", COACHING_SESSION)
    assert _run(cfg)[0].processed == 1
    ledger = MemoryStore(cfg).path_for("sales_trainer")
    ledger.write_bytes(b"\x00" * 200)

    drop(cfg, "roleplay-2.txt", COACHING_SESSION + "Priya: Thank you.\n")
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().processed == 1
        assert ledger.read_bytes() == b"\x00" * 200
        assert any("was not updated" in p for p in pipe.memory.problems)
        # A rebuild is the way back, and is allowed to replace it.
        store = MemoryStore(cfg)
        store.ledger("sales_trainer")
        assert store.rebuild(pipe.db, Archive(cfg, pipe.db)).saved
        assert len(MemoryStore(cfg).ledger("sales_trainer").seen) == 2
    finally:
        pipe.close()


def test_a_follow_up_status_is_not_saved_in_the_clear_because_of_a_typo(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    drop(cfg, "client-marcus.txt", CLIENT_CALL)
    _run(cfg)
    db = Database(cfg.path("database"))
    try:
        archive = Archive(cfg, db)
        items = followups.collect(cfg, db, archive)
        monkeypatch.setenv(ENV, TYPO)
        with pytest.raises(followups.FollowUpError, match="were not saved"):
            followups.set_status(cfg, archive.vault, items[0].id, "done", items=items)
        assert not followups.state_path(cfg).exists()
    finally:
        db.close()


def test_forget_under_a_typo_deletes_nothing(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    _run(cfg)
    db = Database(cfg.path("database"))
    try:
        rid = db.query()[0]["id"]
        monkeypatch.setenv(ENV, TYPO)
        removed, failures = Archive(cfg, db).forget(rid)
        assert removed == 0 and "Refusing" in failures[0]
        assert db.load(rid) is not None
    finally:
        db.close()


def test_a_backup_is_not_made_under_a_typo(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    _run(cfg)
    monkeypatch.setenv(ENV, TYPO)
    out = tmp_path / "b.pbb"
    with pytest.raises(BackupError, match="not the one this vault was made with"):
        create_backup(cfg, cfg.root / "config", out)
    assert not out.exists()


# =========================================================================
# What the app shows
# =========================================================================
@pytest.fixture
def app(tmp_path, monkeypatch):
    from pathlib import Path

    stub = CoachingLLM()
    for module in ("plaud_bridge.profiles.router", "plaud_bridge.profiles.extractor"):
        monkeypatch.setattr(f"{module}.complete_json", stub)
    monkeypatch.setenv(ENV, RIGHT)
    return AppController(base_dir=tmp_path / "home",
                         template_dir=Path(__file__).resolve().parents[1] / "config")


def _passphrase_row(app):
    return next(i for i in app.preflight(Brain.CLOUD) if i.name == "passphrase")


def test_the_readiness_row_tells_new_short_wrong_and_right_apart(app, tmp_path):
    row = _passphrase_row(app)
    assert row.ok and "new vault" in row.detail and app.vault_is_new()

    app.set_passphrase("short")
    row = _passphrase_row(app)
    assert not row.ok and row.fatal and "at least 16 characters" in row.detail
    assert ENV not in row.detail, "a person in a window has no environment variables"

    app.set_passphrase(RIGHT)
    picked = tmp_path / "dinner.txt"
    picked.write_text(FAMILY_DINNER)
    app.add_files([picked])
    assert app.process(Brain.CLOUD)["processed"] == 1
    assert _passphrase_row(app).detail == "set, and it opens your vault" and not app.vault_is_new()

    app.set_passphrase(TYPO)
    row = _passphrase_row(app)
    assert not row.ok and row.fatal and "not the passphrase your vault was made with" in row.detail


def test_two_passphrases_that_differ_are_refused_by_the_server(app, monkeypatch):
    import os
    import threading
    import urllib.error
    import urllib.request

    from plaud_bridge.desktop.server import AppServer

    server = AppServer(app)
    httpd = server.make_server()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        request = urllib.request.Request(
            base + path, data=json.dumps(body).encode() if body else None,
            headers={"X-Token": server.token})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert call("/api/state")[1]["vault_new"] is True
        status, body = call("/api/settings", {"passphrase": TYPO, "passphrase_again": RIGHT})
        assert status == 400 and "not the same" in body["error"]
        assert os.environ[ENV] == RIGHT, "the mistyped one was kept anyway"
        monkeypatch.setenv(ENV, "")
        status, _ = call("/api/settings", {"passphrase": RIGHT, "passphrase_again": RIGHT})
        assert status == 200 and os.environ[ENV] == RIGHT
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_moving_the_vault_and_memory_aside_is_a_fresh_start(tmp_path, monkeypatch):
    """What the refusal tells somebody to do who has truly lost the old one."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    _run(cfg)
    monkeypatch.setenv(ENV, TYPO)
    aside = tmp_path / "aside"
    aside.mkdir()
    for folder in (cfg.path("vault"), MemoryStore(cfg).dir):
        assert str(cfg.path("vault")) in Vault.for_config(cfg).ready()[1]
        shutil.move(str(folder), str(aside / folder.name))
    assert Vault.for_config(cfg).ready()[0]
