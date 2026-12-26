"""
The app's own way in and out: uploads, the library, deleting, expiring, restoring.

Each of these was a command only, or lost something quietly. The page itself is
driven in test_page_in_browser.py; this is what the server does when asked.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from _fixtures import CLIENT_CALL, COACHING_SESSION, FAMILY_DINNER, ROOT, CoachingLLM
from plaud_bridge.desktop import server as server_module
from plaud_bridge.desktop.controller import AppController, Brain
from plaud_bridge.desktop.server import AppServer, _for_this_install, _safe_name
from plaud_bridge.models import Recording, RouteMatch, Stage
from plaud_bridge.pipeline import Pipeline

PASSPHRASE = "a-long-enough-test-passphrase"
HELD = CLIENT_CALL.split("\n", 2)[2]


@pytest.fixture
def live(tmp_path, monkeypatch):
    stub = CoachingLLM()
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", stub)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    controller = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    app = AppServer(controller)
    httpd = app.make_server()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None, **headers):
        raw = body if isinstance(body, bytes) else None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=raw, headers={
            "X-Token": app.token, **{k.replace("_", "-"): v for k, v in headers.items()}})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def upload(name, body, modified=None):
        extra = {"X_Modified": str(modified)} if modified is not None else {}
        return call("/api/upload", body.encode() if isinstance(body, str) else body,
                    X_Filename=quote(name), **extra)

    yield SimpleNamespace(app=app, controller=controller, call=call, upload=upload,
                          cfg=controller.load_config(Brain.CLOUD))
    httpd.shutdown()
    httpd.server_close()


def _waiting(live) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in live.cfg.path("inbox").iterdir()
            if p.is_file()}


def _process(live, **files) -> None:
    for name, body in files.items():
        (live.cfg.path("inbox") / f"{name}.txt").write_text(body, encoding="utf-8")
    live.controller.process(Brain.CLOUD)


# =========================================================================
# Uploads
# =========================================================================
def test_the_same_name_twice_is_two_recordings(live):
    assert live.upload("Recording.txt", "first")[1]["note"] == "added"
    status, second = live.upload("Recording.txt", "second")
    assert status == 200 and second["saved"] == "Recording (2).txt"
    assert "another file has that name" in second["note"]
    assert live.upload("Recording.txt", "third")[1]["saved"] == "Recording (3).txt"
    # The very same file again is not a fourth.
    again = live.upload("Recording.txt", "second")[1]
    assert (again["saved"], again["note"]) == ("Recording (2).txt", "already waiting")
    assert _waiting(live) == {"Recording.txt": "first", "Recording (2).txt": "second",
                              "Recording (3).txt": "third"}
    assert not list(live.cfg.path("work").glob("upload-*")), "a scratch copy was left behind"


def test_any_name_a_phone_can_make_arrives_whole(live):
    name = "Priya\u2019s call \U0001f399 100%.txt"
    assert live.upload(name, "words")[1]["saved"] == name
    assert _waiting(live) == {name: "words"}


@pytest.mark.parametrize("given,kept", [
    ("..\\..\\evil.txt", "evil.txt"), ("a/b/c.txt", "c.txt"), (".hidden.txt", "hidden.txt"),
    ('what: "this"?.txt', "what_ _this__.txt"), ("tab\there.txt", "tab_here.txt"),
    (" .txt", "txt"), ("", "recording"), ("noextension", "noextension"), ("x. .mp3", "x..mp3"),
    ("AUX.wav", "_AUX.wav"), ("con", "_con"), ("Lpt1 .tar.mp3", "_Lpt1 .tar.mp3"),
    ("auxiliary.wav", "auxiliary.wav"), ("Com call.mp3", "Com call.mp3"),
])
def test_a_name_no_file_system_would_hold_is_made_safe(given, kept):
    assert _safe_name(given) == kept


def test_a_very_long_name_still_fits_with_its_extension():
    kept = _safe_name("\u00e9" * 400 + ".mp3")
    assert kept.endswith("\u00e9.mp3") and len(kept.encode()) < 200


def test_an_upload_keeps_the_date_the_file_had(live):
    made = 1_677_700_000            # 2023-03-01
    live.upload("client.txt", CLIENT_CALL, modified=made * 1000 + 250)
    assert os.stat(live.cfg.path("inbox") / "client.txt").st_mtime == pytest.approx(made + 0.25)
    live.controller.process(Brain.CLOUD)
    row = live.controller.recent_recordings()[0]
    assert row["when"].startswith("2023-03-01") and row["date_source"] == "file date"
    pipe = Pipeline(live.cfg)
    try:
        due = {a["kind"]: a["expires_at"][:10] for a in pipe.db.artifacts_for(row["id"])}
    finally:
        pipe.close()
    assert due["source"].startswith("2024-02"), "retention started again from the upload"


@pytest.mark.parametrize("modified", ["", "soon", 0, -5, 9_999_999_999_999])
def test_a_date_that_makes_no_sense_is_not_used(live, modified):
    live.upload("a.txt", "words", modified=modified)
    assert time.time() - os.stat(live.cfg.path("inbox") / "a.txt").st_mtime < 60


def test_what_is_already_here_is_said_to_be(live):
    _process(live, client=CLIENT_CALL, held=HELD)
    for body, note in ((CLIENT_CALL, "already in the Library"), (HELD, "already here, held for review")):
        status, answer = live.upload("copy.txt", body)
        assert status == 200 and answer["saved"] == "" and answer["note"] == note
        assert answer["known"].startswith("rec_")
    assert _waiting(live) == {}, "a readable copy of a private recording was left in the inbox"


def test_a_failed_recording_can_be_uploaded_again(live):
    _process(live, silence="  \n")
    (live.cfg.path("inbox") / "silence.txt").unlink()
    assert live.upload("silence.txt", "  \n")[1]["saved"] == "silence.txt"


def test_a_refused_file_gets_a_reason_after_the_whole_of_it_was_sent(live):
    """Answering early closes the connection on a browser that is still sending."""
    status, answer = live.upload("scan.pdf", b"x" * 3_000_000)
    assert status == 400 and answer["error"] == (
        "scan.pdf: not a recording or transcript the app accepts")
    assert _waiting(live) == {}


def test_an_upload_that_stops_partway_leaves_nothing(live, monkeypatch):
    import socket

    port = int(live.app._httpd.server_address[1])
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall((f"POST /api/upload HTTP/1.0\r\nHost: 127.0.0.1\r\nX-Token: {live.app.token}\r\n"
                      "X-Filename: a.txt\r\nContent-Length: 5000\r\n\r\nonly this").encode())
        sock.shutdown(socket.SHUT_WR)
        assert b"the upload stopped before the end" in sock.makefile("rb").read()
    assert _waiting(live) == {} and not list(live.cfg.path("work").glob("upload-*"))


def test_picking_a_file_that_is_already_in_the_inbox_does_not_copy_it(live):
    path = live.cfg.path("inbox") / "a.txt"
    path.write_text("words", encoding="utf-8")
    assert live.controller.add_files([path]) == [path]
    assert list(_waiting(live)) == ["a.txt"]


def test_add_files_reports_only_what_landed(live, tmp_path):
    _process(live, client=CLIENT_CALL)
    known = tmp_path / "copy.txt"
    known.write_text(CLIENT_CALL, encoding="utf-8")
    assert live.controller.add_files([known]) == []


# =========================================================================
# The two secrets
# =========================================================================
def test_the_page_is_told_which_are_set_and_never_what_they_are(live):
    state = live.call("/api/state")[1]
    assert state["secrets"] == {"passphrase": True, "groq_key": False}
    assert PASSPHRASE not in json.dumps(state)


def test_locking_is_a_button_and_waits_for_a_run(live):
    live.app.job.start()
    status, answer = live.call("/api/lock", {})
    assert status == 409 and "being processed" in answer["error"]
    assert live.controller.secrets_set()["passphrase"]
    live.app.job.finish({}, None)
    assert live.call("/api/lock", {}) == (200, {"ok": True, "error": ""})
    assert live.controller.secrets_set() == {"passphrase": False, "groq_key": False}


# =========================================================================
# The library
# =========================================================================
def _index(live, count, **extra):
    pipe = Pipeline(live.cfg)
    for n in range(count):
        pipe.db.upsert(Recording(id=f"rec_{n:04d}", content_hash=str(n), source_name=f"call_{n}.mp3",
                                 stage=Stage.COMPLETE, **extra))
    pipe.close()


def test_the_library_pages_through_everything_and_says_how_much(live):
    _index(live, 120)
    seen = []
    for offset in (0, 50, 100):
        page = live.call(f"/api/recordings?offset={offset}")[1]
        assert page["total"] == 120 and page["offset"] == offset
        seen += [r["id"] for r in page["recordings"]]
    assert len(seen) == len(set(seen)) == 120, "a page boundary repeated or skipped one"
    assert len(live.call("/api/recordings?offset=x")[1]["recordings"]) == 50
    assert live.call("/api/recordings?offset=500")[1]["recordings"] == []


def test_the_library_filters_by_name_profile_and_state(live):
    _process(live, client=CLIENT_CALL, dinner=FAMILY_DINNER, held=HELD, silence=" ")

    def names(query):
        page = live.call("/api/recordings?" + query)[1]
        assert page["total"] == len(page["recordings"])
        return {r["name"] for r in page["recordings"]}

    assert names("name=CLIE") == {"client.txt"}
    assert names("name=%25") == set(), "a percent sign matched everything"
    assert names("profile=father") == {"dinner.txt"}
    assert names("stage=quarantined") == {"held.txt"} and names("stage=failed") == {"silence.txt"}
    assert names("stage=complete&name=din&profile=father") == {"dinner.txt"}
    assert {p["id"] for p in live.call("/api/recordings")[1]["profiles"]} >= {"father", "unfiled"}


def test_a_recording_that_is_personal_in_part_is_marked(live):
    pipe = Pipeline(live.cfg)
    pipe.db.upsert(Recording(id="rec_a", content_hash="a", source_name="a.mp3", routes=[
        RouteMatch("sales_trainer", 0.9), RouteMatch("husband", 0.7)]))
    pipe.close()
    assert live.controller.recording("rec_a")["personal"] is True


def test_one_recording_can_be_opened_from_a_hit(live):
    _process(live, client=CLIENT_CALL)
    hit = live.call("/api/search?q=elimination")[1]["matches"][0]
    status, answer = live.call(f"/api/recording?id={hit['recording_id']}")
    assert status == 200 and answer["recording"]["name"] == "client.txt"
    lines = live.call(f"/api/transcript?id={hit['recording_id']}")[1]["lines"]
    minutes, seconds = map(int, hit["stamp"].split(":"))
    at = minutes * 60 + seconds
    assert any(int(line["start"]) == at and "elimination" in line["text"] for line in lines)
    assert live.call("/api/recording?id=rec_nobody")[0] == 404


def test_follow_ups_say_where_they_were_said_and_can_include_personal_ones(live):
    _process(live, client=CLIENT_CALL, dinner=FAMILY_DINNER)
    rid = {r["name"]: r["id"] for r in live.controller.recent_recordings()}
    items = live.call("/api/followups")[1]["items"]
    assert {i["recording_id"] for i in items} == {rid["client.txt"]}
    assert "00:48" in {i["stamp"] for i in items}
    mine = live.call("/api/followups?personal=1")[1]["items"]
    assert {i["recording_id"] for i in mine} == set(rid.values())
    pizza = next(i for i in mine if "pizza" in i["text"])
    assert live.call("/api/followups/mark", {"id": pizza["id"], "status": "done"})[0] == 200


# =========================================================================
# Deleting one
# =========================================================================
def test_deleting_takes_the_typed_word_and_then_everything(live):
    _process(live, client=CLIENT_CALL)
    rid = live.controller.recent_recordings()[0]["id"]
    plan = live.call(f"/api/forget/plan?id={rid}")[1]
    assert plan["name"] == "client.txt" and plan["files"] == 3 and plan["quoted_in"] == []
    for word in ("", "forget", "DELETE"):
        status, answer = live.call("/api/forget", {"id": rid, "confirm": word})
        assert status == 400 and "Type FORGET" in answer["error"]
    assert live.controller.recordings()["total"] == 1
    status, answer = live.call("/api/forget", {"id": rid, "confirm": "FORGET"})
    assert status == 200 and answer["removed"] == 3
    assert live.controller.recordings()["total"] == 0
    assert not [p for p in live.cfg.path("vault").rglob("*") if rid in p.name]
    assert live.call("/api/forget", {"id": rid, "confirm": "FORGET"})[0] == 400
    assert live.call(f"/api/forget/plan?id={rid}")[0] == 404


@pytest.mark.parametrize("route", ["/api/forget", "/api/lock", "/api/models", "/api/restore",
                                   "/api/retention/run", "/api/recordings/date"])
def test_what_changes_the_archive_needs_the_token_and_a_sane_body(live, route):
    assert live.call(route, {}, X_Token="wrong")[0] == 403
    if route != "/api/lock":
        assert live.call(route, b"{not json")[0] == 400


def test_a_request_too_big_to_be_one_is_refused(live):
    """Far more than a socket buffers, so an answer given before it is read is lost."""
    status, body = live.call("/api/settings", b"x" * (32 * 1024 * 1024))
    assert (status, body["error"]) == (413, "file is too large")


# =========================================================================
# What has expired
# =========================================================================
def test_nothing_goes_that_was_not_on_the_list(live):
    _process(live, client=CLIENT_CALL, session=COACHING_SESSION)
    rows = {r["name"]: r["id"] for r in live.controller.recent_recordings()}
    assert live.call("/api/retention")[1]["empty"] is True
    live.call("/api/recordings/date", {"id": rows["client.txt"], "day": "2001-01-01"})

    due = live.call("/api/retention")[1]
    assert {(i["name"], i["kind"]) for i in due["items"]} == {
        ("client.txt", "original"), ("client.txt", "transcript"), ("client.txt", "analysis")}
    assert due["words"] == 1 and due["locked"] == ""
    assert live.call("/api/retention/run", {"seen": due["seen"], "confirm": "yes"})[0] == 400

    # Something else falls due between looking and agreeing.
    live.call("/api/recordings/date", {"id": rows["session.txt"], "day": "2001-01-01"})
    status, answer = live.call("/api/retention/run", {"seen": due["seen"], "confirm": "DELETE"})
    assert status == 400 and "has changed since you looked" in answer["error"]
    assert live.controller.transcript(rows["client.txt"])["ok"]

    due = live.call("/api/retention")[1]
    status, answer = live.call("/api/retention/run", {"seen": due["seen"], "confirm": "DELETE"})
    assert status == 200 and answer["removed"] == 6
    assert live.call("/api/retention")[1]["empty"] is True
    assert live.controller.search("elimination")["matches"] == []


def test_a_locked_sweep_says_what_it_left(live, monkeypatch):
    _process(live, client=CLIENT_CALL)
    rid = live.controller.recent_recordings()[0]["id"]
    live.controller.set_date(rid, "2001-01-01")
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    due = live.controller.retention()
    assert due["locked"]
    answer = live.controller.sweep(due["seen"])
    assert answer["ok"] is False and "left as they are" in answer["error"]


# =========================================================================
# Restoring
# =========================================================================
def _elsewhere(live, tmp_path):
    """The same app on another computer, with nothing in it yet."""
    other = AppController(base_dir=tmp_path / "other", template_dir=ROOT / "config")
    assert other.recordings()["total"] == 0, "looking at the library makes an empty index"
    return other


def test_a_backup_restores_into_a_new_install_without_forcing(live, tmp_path):
    _process(live, client=CLIENT_CALL)
    made = live.controller.backup()
    assert [b["name"] for b in live.controller.backups()] == [made["path"].rsplit("/", 1)[-1]]
    other = _elsewhere(live, tmp_path)
    assert other.backups() == []
    from pathlib import Path

    answer = other.restore(Path(made["path"]))
    assert answer["ok"], answer
    assert answer["note"] == "Your settings on this computer were kept."
    row = other.recent_recordings()[0]
    assert row["name"] == "client.txt" and other.transcript(row["id"])["ok"]


def test_restoring_over_something_has_to_be_asked_for(live):
    _process(live, client=CLIENT_CALL)
    name = live.call("/api/backup", {})[1]["path"].rsplit("/", 1)[-1]
    assert live.call("/api/backups")[1]["backups"][0]["name"] == name
    live.controller.forget(live.controller.recent_recordings()[0]["id"])
    _process(live, dinner=FAMILY_DINNER)

    status, answer = live.call("/api/restore", {"name": name})
    assert status == 400 and answer["occupied"] is True
    assert "Nothing was changed" in answer["error"] and "Tick the box" in answer["error"]
    assert [r["name"] for r in live.controller.recent_recordings()] == ["dinner.txt"]
    assert live.call("/api/restore", {"name": "../other.pbb"})[1]["error"] == "no such backup"

    assert live.call("/api/restore", {"name": name, "confirm": "REPLACE"})[0] == 200
    assert [r["name"] for r in live.controller.recent_recordings()] == ["client.txt"]


def test_a_backup_can_come_from_anywhere_and_a_wrong_passphrase_changes_nothing(live, monkeypatch):
    from pathlib import Path

    _process(live, client=CLIENT_CALL)
    blob = Path(live.controller.backup()["path"]).read_bytes()
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "some-other-long-passphrase")
    status, answer = live.call("/api/restore/file", blob, X_Replace="REPLACE")
    assert status == 400 and "passphrase" in answer["error"]
    assert live.controller.recordings()["total"] == 1
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert live.call("/api/restore/file", blob, X_Replace="REPLACE")[0] == 200
    assert live.controller.transcript(live.controller.recent_recordings()[0]["id"])["ok"]
    assert live.call("/api/restore/file", b"not a backup", X_Replace="REPLACE")[0] == 400
    assert not list(live.cfg.path("work").glob("upload-*")), "the uploaded backup was left behind"


def test_a_backup_from_before_memory_was_kept_says_so(live, monkeypatch, tmp_path):
    from plaud_bridge.backup import RestoreReport

    monkeypatch.setattr("plaud_bridge.backup.restore_backup",
                        lambda *a, **k: RestoreReport(restored={"vault": 1}))
    assert "left out what was learned" in live.controller.restore(tmp_path / "a.pbb")["note"]


# =========================================================================
# Local models, over the wire
# =========================================================================
def test_models_are_offered_and_chosen_over_the_wire(live):
    offer = live.call("/api/models")[1]
    assert [t["id"] for t in offer["tiers"]] == ["8b", "14b", "70b"]
    assert live.call("/api/models", {"model": "llama3.1:8b", "whisper": "small"})[0] == 200
    assert live.call("/api/models")[1]["model"] == "llama3.1:8b"
    assert live.call("/api/models", {"model": "a b", "whisper": "small"})[0] == 400


# =========================================================================
# The packaged app names the command it actually has
# =========================================================================
def test_advice_names_the_packaged_command_and_nobodys_words_change():
    said = {"error": "use python run.py release rec_a", "lines": ["see run.py status"],
            "text": "I always run run.py first", "items": [{"note": "run.py verify", "ok": True}]}
    assert _for_this_install(said) == {
        "error": "use plaud-bridge.exe release rec_a", "lines": ["see plaud-bridge.exe status"],
        "text": "I always run run.py first", "items": [{"note": "plaud-bridge.exe verify", "ok": True}]}


def test_only_the_packaged_app_does_that(live, monkeypatch):
    _process(live, client=CLIENT_CALL)
    refused = {"id": "rec_x", "action": "release"}
    monkeypatch.setattr(live.controller, "quarantine_release",
                        lambda _rid, _word: {"ok": False, "error": "use run.py release"})
    assert live.call("/api/quarantine/act", refused)[1]["error"] == "use run.py release"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert live.call("/api/quarantine/act", refused)[1]["error"] == "use plaud-bridge.exe release"
    with urllib.request.urlopen(f"http://127.0.0.1:{live.app._httpd.server_address[1]}"
                                f"/api/digest?token={live.app.token}", timeout=30) as resp:
        page = resp.read().decode()
    assert "plaud-bridge.exe open" in page and "run.py open" not in page
    labels = {i.name: i.detail for i in live.controller.preflight(Brain.CLOUD)}["speaker labels"]
    assert "This app does not include them" in labels and "pip install" not in labels


def test_every_extension_the_pipeline_reads_can_be_uploaded(live):
    wanted = set(live.cfg.get("ingest.audio_extensions")) | set(live.cfg.get("ingest.text_extensions"))
    assert wanted == server_module._ACCEPTED


def test_the_page_never_pastes_archive_text_into_a_script():
    """Ids aside, what goes in an onclick has to be ours. A timestamp is a model's."""
    handlers = re.findall(r'onclick="[^"]*\$\{([^}]*)\}', server_module._PAGE)
    assert set(handlers) <= {"i", "k", "esc(r.id)", "esc(e.id)", "esc(f.id)"}
