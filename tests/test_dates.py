"""When a recording was made, worked out from a file that may have been copied since."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta

import pytest

from _fixtures import CLIENT_CALL, COACHING_SESSION, CoachingLLM, build_sandbox, drop
from plaud_bridge import dates
from plaud_bridge.archive import Archive
from plaud_bridge.audio.prepare import probe_created
from plaud_bridge.cli import main
from plaud_bridge.llm.base import LLMResponse
from plaud_bridge.pipeline import Pipeline

UTC = UTC
COPIED = datetime(2026, 12, 23, 18, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _a_time_zone(monkeypatch):
    """Five hours behind, so a name read as UTC would land on the wrong hour."""
    monkeypatch.setenv("TZ", "EST5")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("name,expected", [
    ("2026-07-14 09-30-15.mp3", datetime(2026, 7, 14, 14, 30, 15, tzinfo=UTC)),
    ("20260726-143022.mp3", datetime(2026, 7, 26, 19, 30, 22, tzinfo=UTC)),
    ("WhatsApp Audio 2023-03-01 at 14.02.10.ogg", datetime(2023, 3, 1, 19, 2, 10, tzinfo=UTC)),
    ("REC_20230301_0915.wav", datetime(2023, 3, 1, 14, 15, tzinfo=UTC)),
    ("client 2023-03-01.mp3", datetime(2023, 3, 1, 17, 0, tzinfo=UTC)),       # noon here
    ("2023-03-01 10 questions.mp3", datetime(2023, 3, 1, 17, 0, tzinfo=UTC)),
    ("2026-12-23 today.mp3", COPIED),                                          # the file knows the time
    ("2023-02-30.mp3", None), ("REC0042.wav", None), ("03-01-2023.mp3", None),
    ("policy 120230301.txt", None), ("2023-0301.txt", None), ("call 2125551234.mp3", None),
])
def test_a_date_in_the_name(name, expected):
    assert dates.from_name(name, COPIED) == expected


def test_a_recording_cannot_be_newer_than_its_file():
    recorder = datetime(2024, 5, 1, tzinfo=UTC)
    assert dates.recorded_when("a.mp3", COPIED) == (COPIED, dates.FROM_FILE)
    assert dates.recorded_when("a.mp3", COPIED, recorder) == (recorder, dates.FROM_CONTAINER)
    # A converter stamps the day it ran, and some recorders have never been told the date.
    assert dates.recorded_when("a.mp3", COPIED, COPIED + timedelta(days=9))[1] == dates.FROM_FILE
    assert dates.recorded_when("a.mp3", COPIED, datetime(1970, 1, 1, tzinfo=UTC))[1] == dates.FROM_FILE
    assert dates.recorded_when("2024-04-30.mp3", COPIED, recorder)[1] == dates.FROM_NAME
    # About a day, not made on it.
    assert dates.recorded_when("renewal 2027-06-01.mp3", COPIED) == (COPIED, dates.FROM_FILE)
    assert dates.recorded_when("2025-01-01.mp3", COPIED, recorder) == (recorder, dates.FROM_CONTAINER)


@pytest.mark.parametrize("name", [
    "Marcus since 2001-05-06 quote.m4a", "policy 2019-03-01 renewal.mp3", "20180704 claim.wav",
])
def test_a_day_in_the_name_long_before_the_recorder_ran_is_about_something_else(name):
    recorder = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    assert dates.recorded_when(name, COPIED, recorder) == (recorder, dates.FROM_CONTAINER)
    # Straight off the recorder, where the two dates are the same.
    assert dates.recorded_when(name, COPIED, COPIED) == (COPIED, dates.FROM_FILE)


@pytest.mark.parametrize("name", [
    "Marcus DOB 2001-05-06 quote.txt", "Marcus d.o.b. 2001-05-06.txt", "marcus_dob_20010506.txt",
    "Marcus born 2001-05-06.txt", "Marcus date of birth: 2001-05-06.txt",
])
def test_a_date_of_birth_in_the_name_dates_nothing(name):
    assert dates.recorded_when(name, COPIED) == (COPIED, dates.FROM_FILE)
    both = name.replace(".txt", " call 2024-04-30.txt")
    assert dates.from_name(both, COPIED).date().isoformat() == "2024-04-30"
    # A birthday is a day people record.
    assert dates.recorded_when("Noa birthday 2024-04-30.txt", COPIED)[1] == dates.FROM_NAME


@pytest.mark.parametrize("name", [
    "2001-05-06 DOB Marcus.txt", "20010506_dob_marcus.txt", "Marcus 2001-05-06 date of birth.txt", "Marcus 2001-05-06 born.txt",
    "Marcus birthday 2001-05-06.txt", "2001-05-06 birthday Marcus.txt",
])
def test_a_birth_date_is_known_by_the_word_after_it_and_by_its_age(name):
    assert dates.recorded_when(name, COPIED) == (COPIED, dates.FROM_FILE)
    assert dates.recorded_when("2024-04-30 Born to Run.mp3", COPIED)[1] == dates.FROM_NAME


@pytest.mark.parametrize("name,day", [
    ("Marcus DOB_2001-05-06 2024-04-30.txt", "2024-04-30"), ("dob 20010506 20240430.txt", "2024-04-30"),
    ("2024-04-30 2024-05-01 call.txt", "2024-04-30"),
])
def test_a_second_date_is_not_the_time_of_day_of_the_first(name, day):
    when = dates.from_name(name, COPIED).astimezone()
    assert (when.date().isoformat(), when.hour) == (day, 12)


def test_a_name_with_a_time_in_it_beats_a_converter_that_stamped_its_own_day():
    converted = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    when, source = dates.recorded_when("Call 2023-03-01 14.02.10.mp3", COPIED, converted)
    assert (when, source) == (datetime(2023, 3, 1, 19, 2, 10, tzinfo=UTC), dates.FROM_NAME)
    # Saved a day or two after, under the day it was about.
    assert dates.recorded_when("2026-12-18.mp3", COPIED, converted)[1] == dates.FROM_NAME


def test_a_date_somebody_types():
    assert dates.parse_given("2023-03-01") == datetime(2023, 3, 1, 5, tzinfo=UTC)
    for bad, why in (("soon", "not a date"), ("2999-01-01", "future"), ("0001-06-01", "long ago")):
        with pytest.raises(ValueError, match=why):
            dates.parse_given(bad)


@pytest.mark.parametrize("trouble", [OSError(22, "Invalid argument"), OverflowError("too large"),
                                     ValueError("year 10000 is out of range")])
def test_a_date_the_computer_cannot_place_is_refused_in_a_sentence(monkeypatch, trouble):
    """Windows raises OSError for a local day before 1970, which reached the page as no answer."""
    class Unplaceable(datetime):
        def astimezone(self, tz=None):
            raise trouble

    monkeypatch.setattr(dates, "datetime", Unplaceable)
    with pytest.raises(ValueError, match="cannot have that date"):
        dates.parse_given("1965-01-01")


def _dated(cfg, rid=None):
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        rows = pipe.db.query()
        row = pipe.db.row(rid or rows[0]["id"])
        return row, json.loads(row["payload_json"]), pipe.db.artifacts_for(row["id"])
    finally:
        pipe.close()


def test_the_name_dates_a_recording_whose_file_was_copied_today(sandbox):
    cfg, _ = sandbox
    drop(cfg, "client 2023-03-01.txt", CLIENT_CALL)
    row, payload, artifacts = _dated(cfg)
    assert row["recorded_at"].startswith("2023-03-01T17:00")
    assert payload["date_source"] == dates.FROM_NAME
    due = {a["kind"]: a["expires_at"][:10] for a in artifacts}
    assert due["source"] == "2024-02-29", "the original's year runs from the call, not the copy"


@pytest.mark.parametrize("name,lost", [
    ("Marcus since 2001-05-06 quote.txt", "analysis, original, transcript"),
    ("client 2023-03-01.txt", "original"),
    ("client.txt", ""),
])
def test_a_new_recording_that_is_due_for_deletion_already_is_mentioned(sandbox, name, lost):
    """Nothing but the name dates it, so it cannot be ruled out. It can be said."""
    cfg, _ = sandbox
    drop(cfg, name, CLIENT_CALL)
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().processed == 1
        said = [p for p in pipe.problems if "retention --execute" in p]
        assert len(said) == bool(lost)
        if lost:
            assert f"dated {name.split()[-2] if 'since' in name else '2023-03-01'}" in said[0]
            assert "(from the file name)" in said[0] and f"its {lost} is already past" in said[0]
            assert "correct it in the app's Library" in said[0]
    finally:
        pipe.close()


@pytest.mark.parametrize("name,flagged", [
    ("Marcus since 2001-05-06 quote.txt", {"analysis", "source", "transcript"}),
    ("client 2023-03-01.txt", {"source"}),
])
def test_the_deletion_list_says_when_only_a_file_name_dates_a_recording(sandbox, name, flagged):
    """The list is what somebody agrees to, so the doubt has to be on it."""
    from plaud_bridge.compliance import RetentionSweeper

    cfg, _ = sandbox
    drop(cfg, name, CLIENT_CALL)
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        rid = pipe.db.query()[0]["id"]
        plan = RetentionSweeper(cfg, pipe.db).plan()
        assert {i.kind for i in plan.items if i.named_date} == flagged
        assert "by its file name alone" in plan.render()

        # What only runs out later was not a surprise when it was added.
        later = RetentionSweeper(cfg, pipe.db).plan(now=datetime.now(UTC) + timedelta(days=9999))
        assert {i.kind for i in later.items if i.named_date} == flagged
        assert {i.kind for i in later.items} == {"analysis", "source", "transcript"}
        pipe.db.set_recorded_at(rid, datetime(2001, 5, 6, tzinfo=UTC), dates.FROM_PERSON)
        plan = RetentionSweeper(cfg, pipe.db).plan()
        assert plan.items and "by its file name alone" not in plan.render()
    finally:
        pipe.close()


def test_a_date_somebody_gave_is_named_as_theirs(sandbox, monkeypatch):
    """Held, dated in the Library, then released: the warning is about the date they gave."""
    cfg, _ = sandbox
    monkeypatch.setattr(
        "plaud_bridge.profiles.router.complete_json",
        lambda cfg, *_a, **_k: ({"scores": [
            {"profile_id": p, "score": 0.95 if p == "insurance_agent" else 0.0}
            for p in cfg.profiles]}, LLMResponse(provider="stub", model="stub")))
    drop(cfg, "client.txt", "Sasson: Hello.\nMarcus: Hi, about the policy premium and coverage.\n")
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        rid = pipe.db.query()[0]["id"]
        pipe.db.set_recorded_at(rid, datetime(2015, 1, 1, 12, tzinfo=UTC), dates.FROM_PERSON)
    finally:
        pipe.close()
    assert main(["--config", str(cfg.root / "config"), "release", "--yes", rid]) == 0
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        said = [p for p in pipe.problems if "retention --execute" in p]
        assert len(said) == 1 and "is dated 2015-01-01 (the date you gave), so its " in said[0]
    finally:
        pipe.close()


def test_running_a_finished_one_again_does_not_repeat_it(sandbox):
    cfg, _ = sandbox
    said = []
    for _ in range(2):
        drop(cfg, "client 2023-03-01.txt", CLIENT_CALL)
        pipe = Pipeline(cfg)
        pipe.run(force=True)
        said.append([p for p in pipe.problems if "retention --execute" in p])
        pipe.close()
    assert len(said[0]) == 1 and said[1] == []


def test_a_corrected_date_survives_everything_that_runs_after_it(tmp_path, monkeypatch):
    from plaud_bridge.compliance import RetentionSweeper
    from plaud_bridge.desktop.controller import AppController

    cfg, _ = build_sandbox(tmp_path, monkeypatch, CoachingLLM())
    path = drop(cfg, "client.txt", CLIENT_CALL)
    row, payload, _ = _dated(cfg)
    rid = row["id"]
    assert payload["date_source"] == dates.FROM_FILE

    controller = AppController(base_dir=tmp_path, template_dir=tmp_path / "config")
    monkeypatch.setattr(controller, "load_config", lambda _brain: cfg)
    for bad in ("", "tomorrow", "2999-01-01"):
        assert controller.set_date(rid, bad)["ok"] is False
    assert controller.set_date("rec_nobody", "2023-03-01") == {
        "ok": False, "error": "no such recording"}

    answer = controller.set_date(rid, "2025-06-01")
    assert answer["ok"] and "Its original is now past how long this profile keeps it" in answer["note"]
    assert controller.set_date(rid, "2026-11-01")["note"] == ""
    assert controller.set_date(rid, "2025-06-01")["ok"]
    entry = controller.recording(rid)
    assert entry["day"] == "2025-06-01" and entry["date_source"] == dates.FROM_PERSON

    pipe = Pipeline(cfg)
    try:
        # The vault copy still has the old date. The index is the one that was corrected.
        assert Archive(cfg, pipe.db).full_record(pipe.db.row(rid))["recorded_at"][:10] == "2025-06-01"
        ledger = pipe.memory.ledger("insurance_agent")
        assert {s.when[:10] for e in ledger.entries for s in e.sightings} == {"2025-06-01"}
        assert [i.kind for i in RetentionSweeper(cfg, pipe.db).plan().items] == ["source"]
        assert pipe.db.audit_log(action="date_corrected")[0]["actor"] == "human"
        # Dropped in again, dated today, and run again on purpose.
        path.write_text(CLIENT_CALL, encoding="utf-8")
        pipe.run(force=True)
        assert pipe.db.row(rid)["recorded_at"][:10] == "2025-06-01"
        pipe.reanalyse([rid])
        assert pipe.db.row(rid)["recorded_at"][:10] == "2025-06-01"
    finally:
        pipe.close()


def test_a_better_date_found_on_a_rerun_is_used(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, CoachingLLM())
    drop(cfg, "session.txt", COACHING_SESSION)
    row, _, _ = _dated(cfg)
    path = drop(cfg, "session.txt", COACHING_SESSION)
    os.utime(path, (1_700_000_000, 1_700_000_000))
    pipe = Pipeline(cfg)
    try:
        pipe.run(force=True)
        assert pipe.db.row(row["id"])["recorded_at"][:10] == "2023-11-14"
    finally:
        pipe.close()


def test_a_held_recording_can_be_dated_too(sandbox, tmp_path, monkeypatch):
    from plaud_bridge.desktop.controller import AppController

    cfg, _ = sandbox
    drop(cfg, "held.txt", CLIENT_CALL.split("\n", 2)[2])
    row, _, before = _dated(cfg)
    controller = AppController(base_dir=tmp_path)
    monkeypatch.setattr(controller, "load_config", lambda _brain: cfg)
    assert controller.set_date(row["id"], "2023-03-01") == {"ok": True, "error": "", "note": ""}
    _row, _payload, after = _dated(cfg, row["id"])
    # Its clock is the day it was held, so somebody still has the time to listen.
    assert [a["expires_at"] for a in after] == [a["expires_at"] for a in before]
    # And it keeps the date through a release and a run.
    args = ["--config", str(cfg.root / "config")]
    assert main([*args, "release", "--yes", row["id"]]) == 0
    row, payload, _ = _dated(cfg, row["id"])
    assert row["stage"] == "complete" and row["recorded_at"][:10] == "2023-03-01"
    assert payload["date_source"] == dates.FROM_PERSON


def test_a_correction_waits_for_a_run_to_finish(sandbox, tmp_path, monkeypatch):
    from plaud_bridge.desktop.controller import AppController
    from plaud_bridge.locking import run_lock

    cfg, _ = sandbox
    controller = AppController(base_dir=tmp_path)
    monkeypatch.setattr(controller, "load_config", lambda _brain: cfg)
    with run_lock(cfg.path("work")):
        for answer in (controller.set_date("rec_a", "2023-03-01"), controller.forget("rec_a"),
                       controller.quarantine_forget("rec_a"), controller.sweep("x"), controller.restore(tmp_path / "a.pbb")):
            assert answer["ok"] is False and "being processed right now" in answer["error"]


# =========================================================================
# What the recorder wrote
# =========================================================================
def _ffprobe_says(monkeypatch, stdout):
    monkeypatch.setattr("plaud_bridge.audio.prepare._run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout, ""))


@pytest.mark.parametrize("stdout,expected", [
    ('{"format": {"tags": {"creation_time": "2023-03-01T19:02:10.000000Z"}}}',
     datetime(2023, 3, 1, 19, 2, 10, tzinfo=UTC)),
    ('{"format": {"tags": {"creation_time": "2023-03-01 19:02:10"}}}',
     datetime(2023, 3, 1, 19, 2, 10, tzinfo=UTC)),
    ('{"format": {"tags": {"creation_time": "yesterday"}}}', None),
    ('{"format": {}}', None), ('{"format": {"tags": null}}', None), ("", None),
])
def test_the_recorders_own_date(monkeypatch, tmp_path, stdout, expected):
    _ffprobe_says(monkeypatch, stdout)
    assert probe_created(tmp_path / "a.m4a") == expected


def test_without_ffprobe_there_is_simply_no_such_date(tmp_path):
    assert probe_created(tmp_path / "a.m4a", "no-such-ffprobe") is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_a_real_file_with_a_real_tag(tmp_path):
    path = tmp_path / "memo.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    "-metadata", "creation_time=2023-03-01T19:02:10Z", str(path)], check=True)
    assert probe_created(path) == datetime(2023, 3, 1, 19, 2, 10, tzinfo=UTC)
