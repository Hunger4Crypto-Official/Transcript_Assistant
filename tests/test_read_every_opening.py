"""
compliance.read_every_opening: the setting for somebody who wants to be certain.

No list of ways to take a yes back is ever complete. With this on, none has to be: a
recording that waits for consent never goes on by itself, however clear the yes was. It
is held, a person reads how it starts, and types the word.
"""

from __future__ import annotations

import pytest
import yaml

from _fixtures import drop
from plaud_bridge.compliance import ComplianceGate
from plaud_bridge.config import Config, ConfigError
from plaud_bridge.desktop.controller import Brain
from plaud_bridge.models import Recording, RouteMatch, Segment, Transcript
from test_read_before_release import _app, _audit, _cli, _db, _run, _sandbox

CLEAR = ("Sasson: Is it okay if I record this call?\nMarcus: Yes, that's fine.\n"
         "Sasson: So, your premium.\nMarcus: The birds are singing again.\nSasson: Okay, the policy then.\n")


def _on(tmp_path, monkeypatch, profile="insurance_agent", **compliance):
    cfg = _sandbox(tmp_path, monkeypatch, profile)
    path = tmp_path / "config" / "pipeline.yaml"
    data = yaml.safe_load(path.read_text())
    data["compliance"].update({"read_every_opening": True, **compliance})
    path.write_text(yaml.safe_dump(data))
    return Config.load(cfg.root / "config", root=tmp_path)


def _held(cfg, body=CLEAR):
    drop(cfg, "call.txt", body)
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined"
    return row


def test_a_clear_yes_is_held_until_it_has_been_read_in_the_app(tmp_path, monkeypatch):
    cfg = _on(tmp_path, monkeypatch)
    row = _held(cfg)
    app = _app(tmp_path)
    [entry] = app.quarantine()
    assert (entry["klass"], entry["reason"]) == ("read-first", "consent was heard, and you asked to read every client call first")
    assert row["consent_status"] == "detected"

    words = app.quarantine_words(row["id"])["words"]
    assert words.startswith("This was taken as the yes:\n00:00 Sasson: Is it okay if I record this call?\n00:03 Marcus: Yes, that's fine.")
    for line in CLEAR.splitlines():
        assert line in words.split("Everything said in the first 90 seconds")[1]
    for typed in ("", "yes", "RELEASE"):
        assert app.quarantine_release(row["id"], typed)["ok"] is False
    assert _run(cfg)[0][0]["stage"] == "quarantined"

    assert app.quarantine_release(row["id"], "AGREED")["ok"] is True
    [row] = _run(cfg)[0]
    assert row["stage"] == "complete" and row["consent_status"] == "detected"


def test_the_words_are_only_where_the_original_is(tmp_path, monkeypatch):
    cfg = _on(tmp_path, monkeypatch)
    row = _held(cfg)
    assert "birds" not in (cfg.path("quarantine") / row["id"] / "WHY.md").read_text()
    assert "birds" not in _db(cfg, lambda db: str(db.load(row["id"])))
    for path in (tmp_path / "data").rglob("*"):
        assert not path.is_file() or b"birds" not in path.read_bytes(), path


def test_the_command_line_shows_it_and_asks_for_the_word(tmp_path, monkeypatch, capsys):
    cfg = _on(tmp_path, monkeypatch)
    rid = _held(cfg)["id"]
    monkeypatch.setattr("builtins.input", lambda *_: "RELEASE")
    assert _cli(cfg, "release", rid) == 1 and _audit(cfg, rid) == []
    capsys.readouterr()
    monkeypatch.setattr("builtins.input", lambda *_: "AGREED")
    assert _cli(cfg, "release", rid) == 0
    assert "Marcus: The birds are singing again" in capsys.readouterr().out
    assert _run(cfg)[0][0]["stage"] == "complete"


def test_releasing_everything_at_once_leaves_it_where_it_is(tmp_path, monkeypatch, capsys):
    cfg = _on(tmp_path, monkeypatch)
    rid = _held(cfg)["id"]
    assert _cli(cfg, "quarantine") == 0
    assert "you asked to read every client call first" in capsys.readouterr().out
    assert _cli(cfg, "quarantine", "--release-all", "--yes") == 0
    out = capsys.readouterr().out
    assert "EXCLUDED" in out and f"{rid}" in out and "nothing eligible" in out
    assert _audit(cfg, rid) == [] and _run(cfg)[0][0]["stage"] == "quarantined"


def test_yes_on_one_recording_is_its_owner_deciding(tmp_path, monkeypatch, capsys):
    cfg = _on(tmp_path, monkeypatch)
    rid = _held(cfg)["id"]
    assert _cli(cfg, "release", rid, "--yes") == 0
    assert "nobody confirmed what was said" in _audit(cfg, rid)[0]
    assert _run(cfg)[0][0]["stage"] == "complete"


@pytest.mark.parametrize("policy", ["quarantine", "flag"])
def test_a_call_with_no_yes_is_held_whatever_the_other_setting_says(tmp_path, monkeypatch, policy):
    cfg = _on(tmp_path, monkeypatch, on_missing_consent=policy)
    rid = _held(cfg, "Sasson: So, your policy premium.\nMarcus: It went up.\nSasson: Okay, the policy then.\n")["id"]
    why = (cfg.path("quarantine") / rid / "WHY.md").read_text()
    assert ("on_missing_consent is 'quarantine'" if policy == "quarantine" else "read_every_opening is true") in why
    app = _app(tmp_path)
    assert app.quarantine()[0]["klass"] == "no-announcement"
    assert "taken as the yes" not in app.quarantine_words(rid)["words"]
    assert app.quarantine_release(rid, "AGREED")["ok"] is True
    assert _run(cfg)[0][0]["stage"] == "complete"


def test_a_refusal_stays_one(tmp_path, monkeypatch):
    cfg = _on(tmp_path, monkeypatch)
    row = _held(cfg, CLEAR.replace("The birds are singing again.", "Actually, don't record this."))
    assert row["consent_status"] == "refused"
    assert _app(tmp_path).quarantine_release(row["id"], "AGREED")["ok"] is False


def test_a_profile_that_needs_no_consent_is_not_held(tmp_path, monkeypatch):
    cfg = _on(tmp_path, monkeypatch, "sales_trainer")
    drop(cfg, "coaching.txt", "Sasson: So, how did the close go?\nTrainee: Fine, I think.\n")
    assert _run(cfg)[0][0]["stage"] == "complete"


def test_with_no_transcript_there_is_nothing_to_read_so_it_waits_for_a_person(tmp_path, monkeypatch):
    gate = ComplianceGate(_on(tmp_path, monkeypatch))
    rec = Recording(source_name="x.mp3", kind="audio")
    rec.routes = [RouteMatch(profile_id="insurance_agent", confidence=0.9, llm_score=0.9)]
    assert gate.evaluate(rec).allow is False
    assert gate.evaluate(rec, released="consent").allow is True


def test_a_release_of_words_nobody_was_shown_is_not_enough(tmp_path, monkeypatch):
    """`--release-all` and `--yes` on an ordinary hold record "consent": nobody read this one."""
    gate = ComplianceGate(_on(tmp_path, monkeypatch))
    rec = Recording(source_name="x.txt", kind="text")
    rec.routes = [RouteMatch(profile_id="insurance_agent", confidence=0.9, llm_score=0.9)]
    rec.transcript = Transcript(segments=[Segment(0.0, 3.0, "Is it okay if I record this call?", "Sasson"),
                                          Segment(3.0, 6.0, "Yes, that's fine.", "Marcus")])
    assert [gate.evaluate(rec, released=r).allow for r in (None, "consent", "words", "refusal")] == [False, False, True, True]


def test_words_the_vault_could_not_keep_are_read_again_with_the_yes(tmp_path, monkeypatch):
    cfg = _on(tmp_path, monkeypatch)
    rid = _held(cfg)["id"]
    kept = _db(cfg, lambda db: [a["path"] for a in db.artifacts_for(rid) if a["kind"] == "exchange"])
    for path in kept:
        (tmp_path / path).unlink()
    assert _app(tmp_path).quarantine_words(rid)["words"].startswith("This was taken as the yes:")


def test_it_is_off_unless_somebody_turns_it_on(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    assert cfg.get("compliance.read_every_opening") is False
    path = tmp_path / "config" / "pipeline.yaml"
    data = yaml.safe_load(path.read_text())
    del data["compliance"]["read_every_opening"]       # a config from before it existed
    path.write_text(yaml.safe_dump(data))
    cfg = Config.load(cfg.root / "config", root=tmp_path)
    assert ComplianceGate(cfg).read_all is False
    drop(cfg, "call.txt", CLEAR)
    assert _run(cfg)[0][0]["stage"] == "complete"


@pytest.mark.parametrize("value", ["yes please", 1, None])
def test_anything_but_true_or_false_stops_the_program(tmp_path, monkeypatch, value):
    with pytest.raises(ConfigError, match="compliance.read_every_opening must be true or false"):
        _on(tmp_path, monkeypatch, read_every_opening=value)


def test_doctor_and_the_app_say_whether_it_is_on(tmp_path, monkeypatch, capsys):
    cfg = _on(tmp_path, monkeypatch)
    _cli(cfg, "doctor")
    assert "Consent heard   -> held until you have read the opening" in capsys.readouterr().out
    checks = {i.name: i.detail for i in _app(tmp_path).preflight(Brain.OFFLINE)}
    assert "until you have read how it starts" in checks["client calls"]
    path = tmp_path / "config" / "pipeline.yaml"
    path.write_text(path.read_text().replace("read_every_opening: true", "read_every_opening: false"))
    _cli(cfg, "doctor")
    assert "Consent heard   -> processed" in capsys.readouterr().out
    assert "client calls" not in {i.name for i in _app(tmp_path).preflight(Brain.OFFLINE)}


@pytest.mark.parametrize("policy", ["quarantine", "flag"])
def test_a_call_that_went_through_before_it_was_on_can_be_analysed_again(tmp_path, monkeypatch, capsys, policy):
    """It said to run `release`, and `release` said that nothing was held."""
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", CLEAR)
    [row], _ = _run(cfg)
    assert row["stage"] == "complete"
    path = tmp_path / "config" / "pipeline.yaml"
    data = yaml.safe_load(path.read_text())
    data["compliance"].update({"read_every_opening": True, "on_missing_consent": policy})
    path.write_text(yaml.safe_dump(data))
    cfg = Config.load(cfg.root / "config", root=tmp_path)
    capsys.readouterr()

    assert _cli(cfg, "reanalyse", row["id"]) == 0
    assert "was not re-analysed" not in capsys.readouterr().out
    [again] = _db(cfg, lambda db: db.query())
    assert (again["stage"], again["consent_status"]) == ("complete", "detected")
    assert _db(cfg, lambda db: db.load(row["id"]))["compliance"]["allow"] is True

    # The next call is read first, as it says.
    drop(cfg, "next.txt", CLEAR.replace("Marcus", "Dana"))
    held = [r for r in _run(cfg)[0] if r["id"] != row["id"]]
    assert [r["stage"] for r in held] == ["quarantined"]


def test_a_finished_call_the_gate_would_hold_today_is_not_told_to_be_released(tmp_path, monkeypatch, capsys):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", CLEAR)
    [row], _ = _run(cfg)
    capsys.readouterr()
    monkeypatch.setattr("plaud_bridge.compliance.consent.phrases.unsettles", lambda *_a: True)
    assert _cli(cfg, "reanalyse", row["id"]) == 2
    said = capsys.readouterr().out
    assert "the consent gate would hold it today" in said and "run with --force" in said
    assert "run.py release" not in said and f"run.py forget {row['id']}" in said

    # And what it says to do leads to somebody reading it.
    drop(cfg, "call.txt", CLEAR)
    _cli(cfg, "run", "--force")
    [row] = _db(cfg, lambda db: db.query())
    assert row["stage"] == "quarantined"
    assert _app(tmp_path).quarantine_release(row["id"], "AGREED")["ok"] is True
