"""
The page in a real browser: does it work with a mouse, a keyboard, and a screen reader.

Everything the server answers is tested without one. This is for what only shows
when the page runs: which box is visible on load, what a file name with a curly
quote in it does to an upload, whether a row can be opened from the keyboard, and
whether the text on a button can be read.

Needs node and Playwright, and is skipped where they are not installed. The parts
that can be read off the page's source are in test_page_accessibility.py, which
always runs. To run these: npm install -g playwright && npx playwright install chromium
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from _fixtures import CLIENT_CALL, COACHING_SESSION, FAMILY_DINNER, ROOT, CoachingLLM
from plaud_bridge.desktop.controller import AppController, Brain
from plaud_bridge.desktop.server import AppServer
from plaud_bridge.models import Recording, Stage
from plaud_bridge.pipeline import Pipeline

PASSPHRASE = "a-long-enough-test-passphrase"


def _playwright() -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    places = [os.environ.get("PLAYWRIGHT_MODULE", "")]
    places.append(str(Path(node).resolve().parents[1] / "lib" / "node_modules" / "playwright"))
    return next((p for p in places if p and Path(p).is_dir()), None)


pytestmark = pytest.mark.skipif(_playwright() is None, reason="node and Playwright are not installed")


@pytest.fixture
def app(tmp_path, monkeypatch):
    stub = CoachingLLM()
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", stub)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_set_already")
    monkeypatch.setenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr("plaud_bridge.audio.AudioPreparer.check_tools", lambda self: None)
    monkeypatch.setattr("plaud_bridge.llm.openai_compat_provider.OpenAICompatLLM.confirm_model",
                        lambda self, timeout=3: (True, "ready"))
    server = AppServer(AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config"))
    httpd = server.make_server()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def drive(*steps, dark=False, **job) -> dict:
        job.update(url=f"http://127.0.0.1:{httpd.server_address[1]}/?token={server.token}",
                   steps=steps, dark=dark, shots=os.environ.get("PAGE_SHOTS", ""))
        done = subprocess.run(
            ["node", str(Path(__file__).parent / "page_check.mjs"), _playwright(), json.dumps(job)],
            capture_output=True, text=True, timeout=240)
        assert done.returncode == 0, done.stderr[-2000:]
        out = json.loads(done.stdout.splitlines()[-1])
        assert "failed" not in out, (out["at"], out["failed"], out)
        assert out["errors"] == []
        return out

    server.drive = drive
    yield server
    httpd.shutdown()
    httpd.server_close()


def _fill(server, **files):
    cfg = server.controller.load_config(Brain.CLOUD)
    for name, body in files.items():
        (cfg.path("inbox") / f"{name}.txt").write_text(body, encoding="utf-8")
    server.controller.process(Brain.CLOUD)
    return cfg


def test_setup_shows_the_key_box_and_a_blank_save_keeps_both_secrets(app):
    seen = app.drive("setup")
    assert seen["keyBoxShown"], "cloud is chosen on load, and there is nowhere to put the key"
    assert "already set" in seen["passHint"]
    assert "nothing changed" in seen["afterBlankSave"] and seen["lockShown"]
    assert os.environ["PLAUD_BRIDGE_PASSPHRASE"] == PASSPHRASE
    assert os.environ["GROQ_API_KEY"] == "gsk_set_already"
    app.drive("lock")
    assert app.controller.secrets_set() == {"passphrase": False, "groq_key": False}


def test_every_picked_file_is_accounted_for(app):
    """The same name twice, a curly quote and an emoji, one it cannot read, and one twice over."""
    seen = app.drive("upload", files=[
        {"name": "Recording.txt", "body": CLIENT_CALL},
        {"name": "Recording.txt", "body": FAMILY_DINNER},
        {"name": "Priya\u2019s call \U0001f399.txt", "body": COACHING_SESSION},
        {"name": "scan.pdf", "body": "%PDF"},
        {"name": "again.txt", "body": CLIENT_CALL},
    ])
    listed = " ".join(seen["uploads"])
    assert seen["uploads"][0] == "taken Recording.txt added"
    assert "saved as Recording (2).txt, because another file has that name" in listed
    assert "taken Priya\u2019s call \U0001f399.txt added" in listed
    assert "not taken scan.pdf scan.pdf: not a recording or transcript the app accepts" in listed
    names = {r["name"] for r in app.controller.recent_recordings()}
    assert names == {"Recording.txt", "Recording (2).txt", "Priya\u2019s call \U0001f399.txt"}
    assert "3 processed" in seen["log"]

    again = app.drive("upload", files=[{"name": "Recording.txt", "body": CLIENT_CALL}])
    assert again["uploads"] == ["skipped Recording.txt already in the Library"]
    assert again["log"].startswith("Nothing new to process")


def test_the_library_says_how_much_there_is_and_opens_from_the_keyboard(app):
    cfg = _fill(app, client=CLIENT_CALL)
    pipe = Pipeline(cfg)
    for n in range(60):
        pipe.db.upsert(Recording(id=f"rec_{n:016x}", content_hash=str(n), stage=Stage.FAILED,
                                 source_name=f"old-{n}.mp3"))
    pipe.close()
    seen = app.drive("library", "openByKeyboard", "correctDate", "search", "followups", "forget",
                     filter="client", day="2023-03-01", phrase="elimination")
    assert seen["tab"] == ["tabbtn-library", "true"]
    assert seen["count"] == "Showing 50 of 61 recording(s)" and seen["rows"] == 50
    assert seen["countAfter"] == "Showing 61 of 61 recording(s)"
    assert seen["opened"] == "client.txt" and seen["focus"] == "momenttitle"
    assert "from the file date" in seen["dated"]
    assert "2023-03-01" in seen["redated"] and "date you gave" in seen["redated"]
    assert "elimination" in seen["landedOn"].lower() and seen["libraryShown"]
    assert seen["fromFollowup"] == "client.txt"
    assert any("permanently deletes" in d and "FORGET" in d for d in seen["dialogs"])
    assert seen["forgotten"] is True
    assert app.controller.recordings()["total"] == 60


def test_what_has_expired_is_shown_then_deleted(app):
    cfg = _fill(app, client=CLIENT_CALL)
    rid = app.controller.recent_recordings()[0]["id"]
    assert "past how long" in app.controller.set_date(rid, "2001-01-01")["note"]
    seen = app.drive("retention", "backup")
    assert "client.txt" in seen["due"] and "transcript" in seen["due"]
    assert seen["swept"] is True
    assert seen["backup"].startswith("saved ")
    pipe = Pipeline(cfg)
    try:
        assert pipe.db.artifacts_for(rid) == []
    finally:
        pipe.close()


def test_the_list_of_what_expired_says_when_only_a_file_name_dates_it(app):
    _fill(app, **{"Marcus since 2001-05-06 quote": CLIENT_CALL})
    seen = app.drive("retention")
    assert "dated 2001-05-06 by its file name alone" in seen["due"]


def test_choosing_a_model_for_this_computer(app):
    seen = app.drive("models", "palette", model="qwen2.5:14b")
    assert "recommended here" in seen["models"] and "This computer has" in seen["models"]
    assert seen["whisper"] == "large-v3-turbo", "the matching Whisper size was not picked with it"
    assert "ollama pull qwen2.5:14b" in seen["modelsMsg"]
    assert app.controller.load_config(Brain.OFFLINE).get("llm.local.model") == "qwen2.5:14b"
    assert seen["option"] == ["palettein", "true"] and seen["returned"] == "tabbtn-home"


LONG = "".join(
    f"[00:{n * 3:02d}] {'Sasson' if n % 2 else 'Marcus'}: So the premium, line {n}, went up again last spring, "
    "and nobody at the policy desk could tell me why that was.\n" for n in range(3, 13))


@pytest.mark.parametrize("width", [375, 1280])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("asked,said", [
    ("I'm recording this. Weird, right?", "Yes. <b>A bit</b>, honestly."),
    ("Hi Marcus, thanks for the time.", "Put <b>that gadget</b> away or I walk."),
])
def test_what_was_said_is_read_before_it_is_released(app, dark, width, asked, said):
    """Whether the check made anything of it or not, and with a long opening on a phone."""
    _fill(app, held=f"[00:01] Sasson: {asked}\n[00:04] Marcus: {said}\n{LONG}"
                    + CLIENT_CALL.split("\n", 2)[2])
    seen = app.drive("heldWords", dark=dark, width=width)
    assert ("This may be an objection:" in seen["said"]) is ("recording" in asked)
    assert f"00:01 Sasson: {asked}\n00:04 Marcus: {said}" in seen["said"] and "line 12" in seen["said"]
    assert seen["focused"] == "said" and seen["unnamed"] == [] and seen["faint"] == []
    assert seen["cut"] == {"right": False, "first": False, "squeezed": False}
    assert (seen["yes"], seen["AGREED"]) == (False, True)
    assert any("Read what was said" in d for d in seen["dialogs"])
    assert app.controller.quarantine()[0]["released"] is True


@pytest.mark.parametrize("dark", [False, True])
def test_a_clear_yes_waits_to_be_read_when_every_opening_is(app, dark):
    app.controller.ensure_installed()
    config = app.controller.config_dir / "pipeline.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("read_every_opening: false", "read_every_opening: true"),
                      encoding="utf-8")
    _fill(app, held=CLIENT_CALL)
    assert app.controller.quarantine()[0]["klass"] == "read-first"
    seen = app.drive("heldWords", dark=dark)
    assert seen["said"].startswith("This was taken as the yes:") and "Everything said in the first 90 seconds" in seen["said"]
    assert (seen["yes"], seen["AGREED"]) == (False, True) and seen["faint"] == []
    assert app.controller.quarantine()[0]["released"] is True


@pytest.mark.parametrize("dark", [False, True])
def test_every_control_has_a_name_and_can_be_read(app, dark):
    _fill(app, client=CLIENT_CALL, dinner=FAMILY_DINNER, session=COACHING_SESSION,
          held=CLIENT_CALL.split("\n", 2)[2], silence="  ")
    seen = app.drive("everyTab", dark=dark)
    assert "client.txt" in seen["shown"]["tabbtn-library"], "the lists were not there to measure"
    assert "no-announcement" in seen["shown"]["tabbtn-held"]
    assert "Marcus" in seen["shown"]["tabbtn-people"]
    assert seen["unnamed"] == []
    assert seen["faint"] == [], "WCAG AA asks for 4.5:1"
