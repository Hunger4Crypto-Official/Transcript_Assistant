"""
When somebody may have objected, a person decides, and only after reading what was said.

No list of wordings is ever complete, so the last word is not the detector's. A
recording it is unsure about cannot be waved through by a click, or in bulk: whoever
releases it is shown the exchange and types a word under it. At home, where the
recording is processed, the same exchange is in the note about it. The words are
somebody's own, so they are kept in the vault and nowhere else.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from _fixtures import build_sandbox, drop
from plaud_bridge.archive import Archive
from plaud_bridge.cli import _print_problems, main
from plaud_bridge.compliance.retention import RetentionSweeper
from plaud_bridge.db import Database
from plaud_bridge.desktop.controller import AppController
from plaud_bridge.desktop.server import AppServer
from plaud_bridge.llm.base import LLMResponse
from plaud_bridge.pipeline import Pipeline

ASKED = "I'm recording this. Weird, right?"
SAID = "Honestly it gives me the ick."
REST = "Sasson: Okay, the policy premium then.\n"


def _sandbox(tmp_path, monkeypatch, profile="insurance_agent"):
    def stub(cfg, system, user, local_only=False, max_tokens=None):
        answer = {"scores": [{"profile_id": p, "score": 0.95 if p == profile else 0.0} for p in cfg.profiles]
                  } if '"scores"' in user else {"next_action": "Call back"}
        return answer, LLMResponse(provider="stub", model="stub")

    return build_sandbox(tmp_path, monkeypatch, stub)[0]


def _run(cfg):
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        return pipe.db.query()[0], pipe.problems
    finally:
        pipe.close()


def _files_with(cfg, words: str) -> list[Path]:
    """Every file under the data folders that has the words in it, in the clear."""
    return [p for p in cfg.root.rglob("*") if p.is_file() and words.encode() in p.read_bytes()]


@pytest.fixture
def held(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", f"Sasson: {ASKED}\nMarcus: {SAID}\n{REST}")
    row, _ = _run(cfg)
    assert row["stage"] == "quarantined"
    return cfg, row["id"], AppController(base_dir=tmp_path, template_dir=tmp_path / "config")


def _exchange(cfg, rid) -> list[Path]:
    db = Database(cfg.path("database"))
    try:
        return [Path(a["path"]) for a in db.artifacts_for(rid) if a["kind"] == "exchange"]
    finally:
        db.close()


def _audit(cfg, rid) -> list[str]:
    db = Database(cfg.path("database"))
    try:
        return [r["detail"] for r in db.audit_log(recording_id=rid, action="quarantine_release", limit=10)]
    finally:
        db.close()


# =========================================================================
# In the app
# =========================================================================
def test_the_app_shows_what_was_said_and_takes_a_typed_word(held):
    cfg, rid, app = held
    [entry] = app.quarantine()
    assert entry["klass"] == "possible-objection"

    shown = app.quarantine_words(rid)
    assert shown["ok"] and shown["error"] == ""
    first, second = shown["words"].splitlines()
    assert first.endswith(f"Sasson: {ASKED}") and second.endswith(f"Marcus: {SAID}")

    for typed in ("", "yes", "agreed", "RELEASE"):
        answer = app.quarantine_release(rid, typed)
        assert answer["ok"] is False and "AGREED" in answer["error"]
    assert _run(cfg)[0]["stage"] == "quarantined" and _audit(cfg, rid) == []

    assert app.quarantine_release(rid, "AGREED")["ok"] is True
    assert "shown and confirmed" in _audit(cfg, rid)[0] and "scope: words" in _audit(cfg, rid)[0]
    assert _run(cfg)[0]["stage"] == "complete"


def test_the_server_checks_the_word_and_not_only_the_page(held, tmp_path):
    cfg, rid, app = held
    server = AppServer(app)
    httpd = server.make_server("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def act(**body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}/api/quarantine/act", method="POST",
            data=json.dumps({"id": rid, **body}).encode(),
            headers={"X-Token": server.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert act(action="release")[0] == 400
        status, shown = act(action="words")
        assert status == 200 and SAID in shown["words"]
        assert act(action="release", confirm="AGREED")[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_words_that_cannot_be_opened_are_not_released_there(held, monkeypatch):
    cfg, rid, app = held
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
    for answer in (app.quarantine_words(rid), app.quarantine_release(rid, "AGREED")):
        assert answer["ok"] is False
        assert "cannot be shown" in answer["error"] and f"run.py release {rid}" in answer["error"]
    assert _audit(cfg, rid) == []


def test_a_hold_whose_words_were_never_kept_is_not_released_there(held):
    cfg, rid, app = held
    _exchange(cfg, rid)[0].unlink()
    answer = app.quarantine_release(rid, "AGREED")
    assert answer["ok"] is False and "were not kept" in answer["error"]


def test_a_hold_with_no_objection_in_it_still_takes_one_click(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", f"Sasson: Hi Marcus.\nMarcus: Hi, my premium went up.\n{REST}")
    row, _ = _run(cfg)
    app = AppController(base_dir=tmp_path, template_dir=tmp_path / "config")
    [entry] = app.quarantine()
    assert entry["klass"] == "no-announcement" and _exchange(cfg, row["id"]) == []
    assert app.quarantine_release(row["id"])["ok"] is True


# =========================================================================
# Where the words are kept, and that they go
# =========================================================================
def test_the_words_are_only_in_the_vault(held):
    cfg, rid, _app = held
    [kept] = _exchange(cfg, rid)
    assert kept.suffix == ".enc" and kept.is_relative_to(cfg.path("vault"))
    assert _files_with(cfg, SAID) == []


def test_releasing_removes_them(held):
    cfg, rid, app = held
    [kept] = _exchange(cfg, rid)
    assert app.quarantine_release(rid, "AGREED")["ok"] is True
    assert not kept.exists() and _exchange(cfg, rid) == []


def test_forget_removes_them(held):
    cfg, rid, _app = held
    [kept] = _exchange(cfg, rid)
    db = Database(cfg.path("database"))
    try:
        assert kept in Archive(cfg, db).plan_forget(rid)
        assert Archive(cfg, db).forget(rid)[1] == []
    finally:
        db.close()
    assert not kept.exists()


def test_they_expire_with_the_held_original(held):
    cfg, rid, _app = held
    db = Database(cfg.path("database"))
    try:
        due = {a["kind"]: a["expires_at"] for a in db.artifacts_for(rid)}
        assert due["exchange"] == due["source"] is not None
        later = datetime.fromisoformat(due["exchange"]) + timedelta(days=1)
        sweeper = RetentionSweeper(cfg, db)
        sweeper.execute(sweeper.plan(now=later, dry_run=False))
        assert sweeper.problems == [] and db.artifacts_for(rid) == []
    finally:
        db.close()


def test_a_plain_index_drops_them_when_the_transcript_expires(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch, "sales_trainer")
    drop(cfg, "session.txt", f"Sasson: {ASKED}\nPriya: {SAID}\nSasson: So, the closing framework.\n")
    row, _ = _run(cfg)
    db = Database(cfg.path("database"))
    try:
        assert SAID in db.load(row["id"])["compliance"]["exchange"]
        db.expire(row["id"], "transcript")
        assert SAID not in json.dumps(db.load(row["id"]))
    finally:
        db.close()


def test_a_copy_an_interrupted_run_left_is_cleared_up(held):
    cfg, rid, _app = held
    [kept] = _exchange(cfg, rid)
    db = Database(cfg.path("database"))
    try:
        db.drop_artifact(rid, "exchange")
        assert Archive(cfg, db).superseded(rid) == [kept]
    finally:
        db.close()


def test_a_failure_to_keep_them_is_said(tmp_path, monkeypatch):
    from plaud_bridge.storage.vault import Vault, VaultError

    def full(*_args, **_kw):
        raise VaultError("the disk is full.")

    cfg = _sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(Vault, "write", full)
    drop(cfg, "call.txt", f"Sasson: {ASKED}\nMarcus: {SAID}\n{REST}")
    row, problems = _run(cfg)
    assert row["stage"] == "quarantined"
    assert any("could not be stored: the disk is full." in p for p in problems)


# =========================================================================
# On the command line
# =========================================================================
def _cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def test_a_bulk_release_leaves_them_where_they_are_and_says_so(held, capsys):
    cfg, rid, _app = held
    assert _cli(cfg, "quarantine", "--release-all", "--yes") == 0
    out = capsys.readouterr().out
    assert "may hold an objection and are EXCLUDED" in out and rid in out
    assert _audit(cfg, rid) == []
    assert _cli(cfg, "quarantine") == 0
    assert "Somebody may have objected" in capsys.readouterr().out


def test_a_single_release_shows_them_and_asks_for_the_word(held, capsys, monkeypatch):
    cfg, rid, _app = held
    monkeypatch.setattr("builtins.input", lambda *_: "RELEASE")
    assert _cli(cfg, "release", rid) == 1
    out = capsys.readouterr().out
    assert "SOMEBODY MAY HAVE OBJECTED" in out and f"Marcus: {SAID}" in out
    monkeypatch.setattr("builtins.input", lambda *_: "AGREED")
    assert _cli(cfg, "release", rid) == 0
    assert "shown and confirmed" in _audit(cfg, rid)[0]


def test_a_release_told_not_to_ask_is_recorded_as_one_nobody_confirmed(held, capsys):
    cfg, rid, _app = held
    assert _cli(cfg, "release", rid, "--yes") == 0
    assert f"Marcus: {SAID}" in capsys.readouterr().out
    assert "--yes given" in _audit(cfg, rid)[0] and "confirmed" not in _audit(cfg, rid)[0]


def test_a_single_release_says_when_they_cannot_be_shown(held, capsys, monkeypatch):
    cfg, rid, _app = held
    _exchange(cfg, rid)[0].unlink()
    monkeypatch.setattr("builtins.input", lambda *_: "AGREED")
    assert _cli(cfg, "release", rid) == 0
    assert "cannot be shown" in capsys.readouterr().out
    assert "could not be shown" in _audit(cfg, rid)[0]


# =========================================================================
# At home, where the recording is processed
# =========================================================================
@pytest.mark.parametrize("profile", ["husband", "father", "sales_trainer", "unfiled"])
@pytest.mark.parametrize("asked,said", [
    ("I'm recording this. Is the recording a problem for you?", "Yes, it is."),
    ("I'm recording this. Do you want me not to? Be honest.", "Yes."),
    ("I'm recording this, unless you'd rather I didn't.", "Yes."),
    (ASKED, SAID),
])
def test_the_note_quotes_both_lines_and_nothing_else_keeps_them(
        tmp_path, monkeypatch, caplog, profile, asked, said):
    cfg = _sandbox(tmp_path, monkeypatch, profile)
    drop(cfg, "kitchen.txt", f"Sasson: {asked}\nDana: {said}\nSasson: So, dinner on Friday.\n")
    with caplog.at_level("DEBUG", logger="plaud_bridge"):
        row, problems = _run(cfg)
    assert row["stage"] == "complete"
    [note] = [p for p in problems if "may have objected to being recorded" in p]
    assert f"Sasson: {asked}\n" in note and f"Dana: {said}" in note
    assert said == "Yes." or said not in caplog.text
    db = Database(cfg.path("database"))
    try:
        assert asked not in json.dumps(db.audit_log(limit=100))
        assert (asked in json.dumps(db.load(row["id"]))) is (profile == "sales_trainer")
    finally:
        db.close()


def test_a_run_that_is_not_in_a_terminal_does_not_print_them(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch, "husband")
    drop(cfg, "kitchen.txt", f"Sasson: {ASKED}\nDana: {SAID}\nSasson: So, dinner on Friday.\n")
    _, problems = _run(cfg)
    _print_problems(problems)
    out = capsys.readouterr().out
    assert "may have objected" in out and SAID not in out and "in a terminal" in out

    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    _print_problems(problems)
    assert f"Dana: {SAID}" in capsys.readouterr().out
