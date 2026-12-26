"""
Nothing held is released before somebody has read how it starts.

The consent check knows some ways to object. One it does not know used to be held as
"no announcement found", and one click released it. So a release no longer depends on
what the check made of the words: whatever a recording was held for, everything said in
the opening window is kept with the original, and shown before the word is typed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from _fixtures import CLIENT_CALL, FAMILY_DINNER, build_sandbox, drop
from plaud_bridge.archive import Archive
from plaud_bridge.cli import _quarantine_entry, main
from plaud_bridge.compliance.consent import detect_consent, opening
from plaud_bridge.compliance.retention import RetentionSweeper
from plaud_bridge.db import Database
from plaud_bridge.desktop.controller import AppController
from plaud_bridge.llm.base import LLMResponse
from plaud_bridge.locking import run_lock
from plaud_bridge.memory import MemoryStore
from plaud_bridge.models import Segment, Transcript
from plaud_bridge.pipeline import Pipeline
from plaud_bridge.storage import Vault

PASSPHRASE = "a-long-enough-test-passphrase"
REST = "Sasson: Okay, the policy premium then.\n"
# Objections to anybody who reads them. The check makes nothing of any of these, and
# they are not to be taught to it: the next one will not be on the list either.
UNKNOWN = ["You people and your little gadgets. Put that away or I walk.",
           "My nephew got burned by one of those. Count me out.",
           "That red light has to go before I say another word."]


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
        return pipe.db.query(), pipe.problems
    finally:
        pipe.close()


def _db(cfg, work):
    db = Database(cfg.path("database"))
    try:
        return work(db)
    finally:
        db.close()


def _files(cfg, rid) -> dict[str, Path]:
    return {a["kind"]: Path(a["path"]) for a in _db(cfg, lambda db: db.artifacts_for(rid))}


def _audit(cfg, rid) -> list[str]:
    return [r["detail"] for r in _db(cfg, lambda db: db.audit_log(
        recording_id=rid, action="quarantine_release", limit=10))]


def _app(tmp_path) -> AppController:
    return AppController(base_dir=tmp_path, template_dir=tmp_path / "config")


def _cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def _hold(cfg, said: str, name: str = "call.txt") -> str:
    drop(cfg, name, f"Sasson: Hi Marcus, thanks for making time.\nMarcus: {said}\n{REST}")
    rows, _ = _run(cfg)
    [row] = [r for r in rows if r["source_name"] == name]
    assert row["stage"] == "quarantined"
    return row["id"]


# =========================================================================
# A phrase the check does not know
# =========================================================================
@pytest.mark.parametrize("said", UNKNOWN)
def test_an_objection_the_check_does_not_know_is_on_the_page_before_the_release(
        tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, said)
    app = _app(tmp_path)
    [entry] = app.quarantine()
    assert entry["klass"] == "no-announcement", "the check knows this one, so it proves nothing here"

    for typed in ("", "yes", "RELEASE"):
        answer = app.quarantine_release(rid, typed)
        assert answer["ok"] is False and "AGREED" in answer["error"]
    assert _run(cfg)[0][0]["stage"] == "quarantined" and _audit(cfg, rid) == []

    shown = app.quarantine_words(rid)
    assert shown["ok"] and f"00:02 Marcus: {said}" in shown["words"]
    assert app.quarantine_release(rid, "AGREED")["ok"] is True
    assert "what was said was shown and confirmed (app) (scope: words)" in _audit(cfg, rid)[0]
    assert _run(cfg)[0][0]["stage"] == "complete"


def test_the_command_line_prints_it_and_asks_for_the_same_word(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    asked = []

    def answer(word):
        def reply(prompt):
            asked.append((prompt, UNKNOWN[0] in capsys.readouterr().out))
            return word
        monkeypatch.setattr("builtins.input", reply)

    answer("RELEASE")
    assert _cli(cfg, "release", rid) == 1 and _audit(cfg, rid) == []
    answer("AGREED")
    assert _cli(cfg, "release", rid) == 0
    assert all("type AGREED" in prompt and printed_first for prompt, printed_first in asked)
    assert "what was said was shown and confirmed (scope: words)" in _audit(cfg, rid)[0]


@pytest.mark.parametrize("said", [
    "Sasson: I'm recording this call for my notes.\nMarcus: So my premium went up again.\n",
    "Sasson: My premium notes are here.\nMarcus: Yes, that's fine.\n",
    "SPEAKER: I record these calls, is that okay? Yes, that's fine. So, your premium.\n",
])
def test_every_kind_of_hold_is_read_first(tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", said + REST)
    rid = _run(cfg)[0][0]["id"]
    app = _app(tmp_path)
    assert app.quarantine_release(rid)["ok"] is False
    for line in said.splitlines():
        assert line in app.quarantine_words(rid)["words"]
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


def test_a_family_recording_held_by_its_switch_is_read_first_too(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch, "father")
    profile = tmp_path / "config" / "profiles" / "father.yaml"
    on = profile.read_text()
    profile.write_text(on.replace("everyone_knows_device_records: true",
                                  "everyone_knows_device_records: false"))
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    assert _cli(cfg, "run") == 0
    profile.write_text(on)
    app = _app(tmp_path)
    [entry] = app.quarantine()
    assert entry["klass"] == "static-gate" and entry["blocked"] == ""
    assert app.quarantine_release(entry["id"])["ok"] is False
    assert FAMILY_DINNER.splitlines()[0] in app.quarantine_words(entry["id"])["words"]
    assert app.quarantine_release(entry["id"], "AGREED")["ok"] is True


def test_a_refusal_is_shown_on_the_command_line_and_released_nowhere_else(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, "Please don't record this.")
    app = _app(tmp_path)
    answer = app.quarantine_release(rid, "AGREED")
    assert answer["ok"] is False and "objected" in answer["error"]
    monkeypatch.setattr("builtins.input", lambda *_: "AGREED")
    assert _cli(cfg, "release", rid) == 1, "the word for everything else released a refusal"
    assert "Marcus: Please don't record this." in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda *_: "RELEASE")
    assert _cli(cfg, "release", rid) == 0
    assert "scope: refusal" in _audit(cfg, rid)[0]


# =========================================================================
# What is shown
# =========================================================================
def _said(*segments, window=90.0, exchange=""):
    return opening(Transcript(segments=[Segment(at, at + 2, text, who) for at, who, text in segments]),
                   window, exchange)


def test_the_opening_ends_where_the_check_stops_reading():
    assert _said((0, "Sasson", "Hi."), (90, "Marcus", "Not\n this."), (91, "Marcus", "Later.")) == (
        "Everything said in the first 90 seconds:\n00:00 Sasson: Hi.\n01:30 Marcus: Not this.")


def test_a_silent_opening_says_so_and_where_the_talk_starts():
    late = _said((3, "SPEAKER", " ... "), (200, "Marcus", "Hello?"))
    assert late.startswith("No words were heard in the first 90 seconds. The first ones come at 03:20.")
    assert _said() == ("No words were heard in the first 90 seconds. "
                       "Listen to the start of the recording before you decide.")


def test_a_recording_that_starts_with_silence_can_still_be_released(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "[05:00] Sasson: So, the policy premium.\n[05:04] Marcus: It went up.\n")
    rid = _run(cfg)[0][0]["id"]
    app = _app(tmp_path)
    assert "The first ones come at 05:00" in app.quarantine_words(rid)["words"]
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


# =========================================================================
# Where it is kept
# =========================================================================
def test_it_is_in_the_vault_and_nowhere_else(tmp_path, monkeypatch, caplog):
    cfg = _sandbox(tmp_path, monkeypatch)
    with caplog.at_level("DEBUG", logger="plaud_bridge"):
        rid = _hold(cfg, UNKNOWN[0])
    kept = _files(cfg, rid)
    assert kept["exchange"].is_relative_to(cfg.path("vault")) and kept["exchange"].suffix == ".enc"
    assert [p for p in cfg.root.rglob("*") if p.is_file() and b"little gadgets" in p.read_bytes()] == []
    assert "little gadgets" not in caplog.text


def test_a_profile_that_does_not_encrypt_needs_no_passphrase_for_it(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    profile = tmp_path / "config" / "profiles" / "insurance_agent.yaml"
    profile.write_text(profile.read_text().replace("encrypt_at_rest: true", "encrypt_at_rest: false"))
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
    drop(cfg, "call.txt", f"Sasson: Hi.\nMarcus: {UNKNOWN[0]}\n{REST}")
    assert _cli(cfg, "run") == 0
    app = _app(tmp_path)
    rid = app.quarantine()[0]["id"]
    kept = _files(cfg, rid)
    assert kept["exchange"].parent == kept["source"].parent == cfg.path("quarantine") / rid
    assert kept["exchange"].stat().st_mode & 0o777 == kept["source"].stat().st_mode & 0o777 == 0o600

    # In those two files, and not in the index, the audit log, or WHY.md.
    readable = {p for p in cfg.root.rglob("*") if p.is_file() and b"little gadgets" in p.read_bytes()}
    assert readable == set(kept.values())

    assert UNKNOWN[0] in app.quarantine_words(rid)["words"]
    assert app.quarantine_release(rid, "AGREED")["released"] == ["call.txt"]
    assert not (cfg.path("quarantine") / rid).exists()


@pytest.mark.parametrize("how", ["forget", "expiry"])
def test_it_goes_with_the_recording(tmp_path, monkeypatch, how):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    kept = _files(cfg, rid)

    def go(db):
        if how == "forget":
            assert Archive(cfg, db).forget(rid)[1] == []
            return
        sweeper = RetentionSweeper(cfg, db)
        sweeper.execute(sweeper.plan(now=datetime.now(UTC) + timedelta(days=31), dry_run=False))
        assert sweeper.problems == []

    _db(cfg, go)
    assert [p for p in kept.values() if p.exists()] == [] and _files(cfg, rid) == {}


# =========================================================================
# When it is missing
# =========================================================================
def _lose_the_words(cfg, rid):
    """The state an earlier version left: the original stored, and nothing of what was said."""
    _files(cfg, rid)["exchange"].unlink()
    _db(cfg, lambda db: db.drop_artifact(rid, "exchange"))


def test_it_is_read_from_the_original_again_and_kept(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    due = _db(cfg, lambda db: db.artifacts_for(rid))[0]["expires_at"]
    _lose_the_words(cfg, rid)
    app = _app(tmp_path)
    assert UNKNOWN[0] in app.quarantine_words(rid)["words"]
    assert _files(cfg, rid)["exchange"].suffix == ".enc"
    assert {a["expires_at"] for a in _db(cfg, lambda db: db.artifacts_for(rid))} == {due}
    assert [p for p in cfg.root.rglob("*") if p.is_file() and b"little gadgets" in p.read_bytes()] == []

    monkeypatch.setattr(Pipeline, "read_opening", None)     # once is enough
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


def test_a_damaged_copy_of_it_is_replaced_from_the_original(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    _files(cfg, rid)["exchange"].write_bytes(b"damaged")
    assert UNKNOWN[0] in _app(tmp_path).quarantine_words(rid)["words"]
    assert UNKNOWN[0] in Vault.for_config(cfg).read_text(_files(cfg, rid)["exchange"], rid)


@pytest.mark.parametrize("kept", [True, False])
def test_a_locked_vault_is_named_and_the_command_line_pointed_to(tmp_path, monkeypatch, kept):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    if not kept:
        _lose_the_words(cfg, rid)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
    answer = _app(tmp_path).quarantine_release(rid, "AGREED")
    assert answer["ok"] is False and "PLAUD_BRIDGE_PASSPHRASE" in answer["error"]
    assert f"run.py release {rid}" in answer["error"]


def test_audio_in_the_vault_is_not_copied_out_to_read_it(tmp_path, monkeypatch, capsys):
    """And nobody is locked out by that: the command line still releases it."""
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    _lose_the_words(cfg, rid)
    source = _files(cfg, rid)["source"]
    recording = tmp_path / "call.mp3"
    recording.write_bytes(b"not really audio")
    sealed = Vault.for_config(cfg).write_stream(
        str(source.relative_to(cfg.path("vault"))).replace(".txt.enc", ".mp3"), recording, rid)
    _db(cfg, lambda db: db.record_artifact(rid, "source", str(sealed), True, None))

    answer = _app(tmp_path).quarantine_release(rid, "AGREED")
    assert answer["ok"] is False and "readable copy of the recording" in answer["error"]
    assert f"run.py release {rid}" in answer["error"]

    monkeypatch.setattr("builtins.input", lambda *_: "AGREED")
    assert _cli(cfg, "release", rid) == 0
    assert "What was said cannot be shown" in capsys.readouterr().out
    # Nobody read it, so this does not get past an objection the next run may find.
    assert "could not be shown (scope: consent)" in _audit(cfg, rid)[0]


def test_an_original_left_in_the_inbox_is_put_away_first(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
    rid = _hold(cfg, UNKNOWN[0])
    app = _app(tmp_path)
    for said in (app.quarantine_release(rid, "AGREED")["error"], app.quarantine()[0]["blocked"]):
        assert "is in the inbox" in said and "set the passphrase first" in said
    assert _cli(cfg, "quarantine") == 0
    out = capsys.readouterr().out
    assert "is in the inbox" in out and "no longer stored" not in out

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert _run(cfg)[1] == []
    assert UNKNOWN[0] in app.quarantine_words(rid)["words"]
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


def test_the_same_file_dropped_in_again_is_not_blamed_on_the_passphrase(tmp_path, monkeypatch):
    """The held original has gone, and the vault is open. Processing it puts it away."""
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    for path in _files(cfg, rid).values():
        path.unlink()
    drop(cfg, "call.txt", f"Sasson: Hi Marcus, thanks for making time.\nMarcus: {UNKNOWN[0]}\n{REST}")
    app = _app(tmp_path)
    [entry] = app.quarantine()
    assert "is in the inbox. Process the inbox once" in entry["blocked"] and "passphrase" not in entry["blocked"]
    _run(cfg)
    assert app.quarantine()[0]["blocked"] == ""
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


def test_a_hold_that_kept_only_the_possible_objection_shows_the_whole_opening(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    only_that = "0:04 Marcus: Put that away."

    def keep_only_that() -> None:
        vault, kept = Vault.for_config(cfg), _files(cfg, rid)["exchange"]
        vault.write(str(kept.relative_to(vault.root)).removesuffix(".enc"), only_that, rid)

    keep_only_that()
    words = _app(tmp_path).quarantine_words(rid)["words"]
    assert UNKNOWN[0] in words and "thanks for making time" in words

    keep_only_that()
    with monkeypatch.context() as damaged:
        damaged.setattr(Pipeline, "read_opening", lambda *_: ("", "it is damaged."))
        assert _app(tmp_path).quarantine_words(rid)["words"] == only_that
    _files(cfg, rid)["source"].unlink()
    assert _app(tmp_path).quarantine_words(rid)["words"] == only_that, "the little that was kept was lost"


def test_reading_it_again_while_the_vault_is_locked_does_not_strand_the_original(tmp_path, monkeypatch):
    """An earlier version left it readable in the folder. It is put away by the next run all the same."""
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    old = cfg.path("quarantine") / rid / "call.txt"
    text = f"Sasson: Hi.\nMarcus: {UNKNOWN[0]}\n"
    for path in _files(cfg, rid).values():
        path.unlink()
    _db(cfg, lambda db: [db.drop_artifact(rid, k) for k in ("source", "exchange")])
    old.write_text(text)

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "")
    assert UNKNOWN[0] in _app(tmp_path).quarantine_words(rid)["words"]
    assert _files(cfg, rid) == {}, "their words were written down in the clear"
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert UNKNOWN[0] in _app(tmp_path).quarantine_words(rid)["words"]
    _run(cfg)
    assert not old.exists() and set(_files(cfg, rid)) == {"source", "exchange"}


def test_a_held_folder_the_index_has_lost_is_read_too(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    folder = cfg.path("quarantine") / "rec_0123456789abcdef"
    folder.mkdir(parents=True)
    (folder / "old.txt").write_text(f"Marcus: {UNKNOWN[0]}\n")
    (folder / f"{folder.name}.exchange.txt").write_text("what was said")
    app = _app(tmp_path)
    assert UNKNOWN[0] in app.quarantine_words(folder.name)["words"]
    assert app.quarantine_release(folder.name, "AGREED")["released"] == ["old.txt"]
    assert not folder.exists(), "our own note about it was put in the inbox, or left behind"


def test_there_is_nothing_to_read_once_the_original_has_gone(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])
    for path in _files(cfg, rid).values():
        path.unlink()
    assert "no longer stored" in _app(tmp_path).quarantine_words(rid)["error"]


# =========================================================================
# In bulk
# =========================================================================
def test_a_bulk_release_prints_every_opening_before_it_asks(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    ids = [_hold(cfg, said, f"call-{n}.txt") for n, said in enumerate(UNKNOWN)]
    _lose_the_words(cfg, ids[2])
    monkeypatch.setattr(Pipeline, "read_opening", lambda *_: ("", "it is damaged."))
    before = []

    def no(_prompt):
        before.append(capsys.readouterr().out)
        return "no"

    monkeypatch.setattr("builtins.input", no)
    assert _cli(cfg, "quarantine", "--release-all") == 1
    assert UNKNOWN[0] in before[0] and UNKNOWN[1] in before[0]
    assert "LEFT WHERE IT IS: what was said cannot be shown. it is damaged." in before[0]
    assert [_audit(cfg, rid) for rid in ids] == [[], [], []]

    monkeypatch.setattr("builtins.input", lambda *_: "RELEASE ALL")
    assert _cli(cfg, "quarantine", "--release-all") == 0
    for rid in ids[:2]:
        assert "was shown, and confirmed for all at once" in _audit(cfg, rid)[0]
        assert "scope: consent" in _audit(cfg, rid)[0]
    assert _audit(cfg, ids[2]) == [], "one nobody could read went along with the others"
    assert _cli(cfg, "quarantine", "--release-all") == 0
    assert "nothing was released" in capsys.readouterr().out


@pytest.mark.parametrize("terminal", [False, True])
def test_a_script_releases_them_unread_and_the_audit_log_says_so(tmp_path, monkeypatch, capsys, terminal):
    cfg = _sandbox(tmp_path, monkeypatch)
    ids = [_hold(cfg, said, f"call-{n}.txt") for n, said in enumerate(UNKNOWN[:2])]
    _files(cfg, ids[1])["exchange"].unlink()
    monkeypatch.setattr(Pipeline, "read_opening", lambda *_: ("", "it is damaged."))
    monkeypatch.setattr("sys.stdout.isatty", lambda: terminal, raising=False)
    assert _cli(cfg, "quarantine", "--release-all", "--yes") == 0
    out = capsys.readouterr().out
    # A scheduled run's output is mailed or kept in a file, in the clear.
    assert (UNKNOWN[0] in out) is terminal
    assert ("What was said cannot be shown: it is damaged." in out) is terminal
    assert ("shown when this runs in a terminal" in out) is not terminal
    for rid in ids:
        assert "nobody confirmed what was said (quarantine --release-all)" in _audit(cfg, rid)[0]


# =========================================================================
# While a run is going on
# =========================================================================
def test_nothing_is_released_or_changed_in_memory_under_a_run(tmp_path, monkeypatch, capsys):
    cfg = build_sandbox(tmp_path, monkeypatch)[0]
    drop(cfg, "client.txt", CLIENT_CALL)
    done = _run(cfg)[0][0]["id"]
    ledger = Path(MemoryStore(cfg).dir)
    before = {p: p.read_bytes() for p in ledger.rglob("*") if p.is_file()}
    assert before, "nothing was remembered, so this would prove nothing"
    drop(cfg, "held.txt", CLIENT_CALL.split("\n", 2)[2])
    [rid] = [r["id"] for r in _run(cfg)[0] if r["stage"] == "quarantined"]
    app = _app(tmp_path)

    with run_lock(cfg.path("work")) as alone:
        assert alone
        answer = app.quarantine_release(rid, "AGREED")
        assert answer["ok"] is False and "being processed right now" in answer["error"]
        assert _cli(cfg, "release", rid, "--yes") == 1
        assert _cli(cfg, "quarantine", "--release-all", "--yes") == 1
        assert _cli(cfg, "memory", "--forget", done) == 1
        assert _cli(cfg, "memory", "--rebuild", "--force") == 1
        assert capsys.readouterr().out.count("being processed right now") == 4
        _lose_the_words(cfg, rid)
        assert "being processed right now" in app.quarantine_words(rid)["error"]
    assert before == {p: p.read_bytes() for p in ledger.rglob("*") if p.is_file()}
    assert _audit(cfg, rid) == [] and _files(cfg, rid)["source"].exists()

    assert _cli(cfg, "memory", "--forget", done) == 0
    assert "from 1 ledger(s)" in capsys.readouterr().out
    assert _cli(cfg, "memory", "--rebuild") == 0
    assert app.quarantine_release(rid, "AGREED")["ok"] is True


def test_a_hold_that_became_a_refusal_while_somebody_decided_stays(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    rid = _hold(cfg, UNKNOWN[0])

    def meanwhile(_prompt):
        def refuse(db):
            row = db.load(rid)
            row["compliance"]["consent"] = "refused"
            db._store_payload(rid, row)
            assert _quarantine_entry(cfg, db, rid)["klass"] == "refusal"
        _db(cfg, refuse)
        return "AGREED"

    monkeypatch.setattr("builtins.input", meanwhile)
    assert _cli(cfg, "release", rid) == 1
    assert "it changed while you were deciding" in capsys.readouterr().out
    assert _audit(cfg, rid) == [] and _files(cfg, rid)["source"].exists()


# =========================================================================
# What was taken as a yes
# =========================================================================
def test_the_transcript_shows_the_question_and_the_answer_that_were_the_yes(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Hi Marcus.\nMarcus: Hello.\nSasson: I record these calls. Is that okay?\n"
                          "Marcus: Yes, that's fine.\n" + REST)
    [row] = _run(cfg)[0]
    assert row["stage"] == "complete"
    page = Vault.for_config(cfg).read_text(_files(cfg, row["id"])["transcript"], row["id"])
    header = page.split("## Transcript")[0]
    assert "> - 00:02 Sasson: I record these calls. Is that okay?\n> - 00:04 Marcus: Yes, that's fine.\n" in header
    assert "Hello" not in header and f"run.py forget {row['id']}" in header
    # Encrypted with the transcript, and not in the index.
    assert "that's fine" not in json.dumps(_db(cfg, lambda db: db.load(row["id"])))


def test_everybody_who_said_yes_is_quoted_with_what_they_were_asked():
    said = [("Sasson", "I'm recording this. Is that okay with you both?"), ("Marcus", "Yes, that's fine."),
            ("Sasson", "And you, Lee?"), ("Lee", "Yes, of course.")]
    result = detect_consent(Transcript(segments=[
        Segment(n * 4.0, n * 4.0 + 3, text, who) for n, (who, text) in enumerate(said)]), 90, "Sasson")
    assert result.complete
    assert result.consented.splitlines() == [
        f"00:{n * 4:02d} {who}: {text}" for n, (who, text) in enumerate(said)]
