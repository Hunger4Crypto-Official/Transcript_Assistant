"""
Getting a recording unstuck from the app: release, retry, re-analyse.

The person using the app has no command line and no --force, so anything it
shows as held, failed, or stored without an analysis has to have a way forward
from the window itself.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from _fixtures import CLIENT_CALL, StubLLM
from plaud_bridge.desktop import AppController, Brain
from plaud_bridge.desktop import controller as controller_module
from plaud_bridge.desktop.controller import LocalLLMStatus
from plaud_bridge.desktop.server import AppServer
from plaud_bridge.llm.base import LLMError

ROOT = Path(__file__).resolve().parents[1]
PASSPHRASE = "a-long-enough-desktop-passphrase"
UNANNOUNCED = CLIENT_CALL.split("\n", 2)[2]


class LocalOnlyIsDown(StubLLM):
    """The app's default setup: a cloud key, and no local model."""

    down = True

    def __call__(self, cfg, system, user, local_only=False, max_tokens=None):
        if self.down and local_only and '"scores"' not in user:
            raise LLMError("all LLM providers failed: local: disabled in config")
        return super().__call__(cfg, system, user, local_only, max_tokens)


@pytest.fixture
def app(tmp_path, monkeypatch):
    stub = LocalOnlyIsDown()
    for module in ("plaud_bridge.profiles.router", "plaud_bridge.profiles.extractor"):
        monkeypatch.setattr(f"{module}.complete_json", stub)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    controller = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    return controller, stub


@pytest.fixture
def http(app):
    server = AppServer(app[0])
    httpd = server.make_server("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def call(path, body=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}{path}",
            data=None if body is None else body if isinstance(body, bytes)
            else json.dumps(body).encode(),
            headers={"X-Token": server.token}, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def finished():
        for _ in range(600):
            _status, snap = call("/api/status")
            if not snap["running"]:
                return snap
            time.sleep(0.1)
        raise AssertionError("the job never finished")

    yield call, finished, server
    httpd.shutdown()
    httpd.server_close()


def put(controller, name, body) -> Path:
    inbox = controller.load_config(Brain.CLOUD).path("inbox")
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / name).write_text(body, encoding="utf-8")
    return inbox / name


def test_release_then_process_with_nothing_picked_finishes_the_recording(app, http):
    controller, stub = app
    call, finished, _server = http
    stub.down = False
    put(controller, "held.txt", UNANNOUNCED)
    assert controller.process(Brain.CLOUD)["quarantined"] == 1

    rid = call("/api/quarantine")[1]["entries"][0]["id"]
    agreed = {"id": rid, "action": "release", "confirm": "AGREED"}
    assert call("/api/quarantine/act", agreed)[0] == 200
    status, again = call("/api/quarantine/act", agreed)
    assert status == 400 and "already released" in again["error"]

    assert call("/api/process", {"brain": "cloud"})[1]["started"]
    assert finished()["summary"]["processed"] == 1
    assert controller.recent_recordings()[0]["stage"] == "complete"
    assert controller.quarantine() == []

    # Nothing left: said in words rather than as a row of zeros.
    assert call("/api/process", b"not json")[1]["started"]
    assert any("Nothing is waiting in the inbox" in line for line in finished()["lines"])


def test_a_release_the_app_cannot_carry_out_says_why(app, monkeypatch):
    controller, _stub = app
    put(controller, "held.txt", UNANNOUNCED)
    controller.process(Brain.CLOUD)
    rid = controller.quarantine()[0]["id"]
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "not-the-passphrase-it-was-held-with")
    result = controller.quarantine_release(rid)
    assert not result["ok"] and "decryption failed" in result["error"]
    assert controller.quarantine()[0]["released"] is False

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    real = controller.load_config

    def flag_off(brain):
        cfg = real(brain)
        profile = cfg.profile("insurance_agent")
        profile.consent_gate_key, profile.consent_gate_value = "family_consent", False
        return cfg

    monkeypatch.setattr(controller, "load_config", flag_off)
    assert "family_consent flag" in controller.quarantine()[0]["blocked"]
    result = controller.quarantine_release(rid)
    assert not result["ok"] and "does not override it" in result["error"]


def test_a_failed_recording_is_shown_and_retried_from_the_library(app, http, monkeypatch):
    controller, stub = app
    call, finished, _server = http
    stub.down = False
    path = put(controller, "client.txt", CLIENT_CALL)
    put(controller, "other.txt", CLIENT_CALL + "Marcus: Bye.\n")
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    assert controller.process(Brain.CLOUD)["failed"] == 2

    row = next(r for r in call("/api/recordings")[1]["recordings"] if r["name"] == "client.txt")
    assert row["stage"] == "failed" and "PLAUD_BRIDGE_PASSPHRASE is not set" in row["error"]

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", PASSPHRASE)
    assert call("/api/retry", {"id": row["id"], "brain": "cloud"})[1]["started"]
    snap = finished()
    assert snap["summary"]["processed"] == 1 and snap["summary"]["failed"] == 0
    stages = {r["name"]: r["stage"] for r in controller.recent_recordings()}
    assert stages == {"client.txt": "complete", "other.txt": "failed"}, "it retried more than asked"
    assert not path.exists()

    assert call("/api/retry", {"id": row["id"]})[1]["started"]
    assert "no longer in the inbox" in finished()["error"]


def test_a_cloud_run_warns_first_and_its_empty_analyses_can_be_redone(app, http):
    controller, stub = app
    call, finished, _server = http
    put(controller, "client.txt", CLIENT_CALL)
    assert call("/api/process", {"brain": "cloud"})[1]["started"]
    snap = finished()
    warned = next(i for i, line in enumerate(snap["lines"]) if "only ever used for" in line)
    assert "Sales Trainer" in snap["lines"][warned] and warned < len(snap["lines"]) - 1
    assert "1 stored without an analysis" in snap["lines"][-1]
    assert (snap["summary"]["processed"], snap["summary"]["analysis_failed"]) == (1, 1)

    row = call("/api/recordings")[1]["recordings"][0]
    assert row["analysis_failed"] is True and row["stage"] == "complete"

    assert call("/api/reanalyse", {"brain": "offline"})[1]["started"]
    assert "still without a full analysis" in finished()["lines"][-1]
    stub.down = False
    assert call("/api/reanalyse", {"id": row["id"], "brain": "offline"})[1]["started"]
    assert finished()["summary"]["processed"] == 1
    assert call("/api/recordings")[1]["recordings"][0]["analysis_failed"] is False


def test_only_one_job_runs_at_a_time_whichever_kind(app, http):
    call, _finished, server = http
    assert server.job.start()
    for route in ("/api/process", "/api/retry", "/api/reanalyse"):
        status, body = call(route, {"id": "rec_x"})
        assert status == 409 and body == {"started": False, "error": "already running"}
    server.job.finish(None, None)


def test_the_readiness_line_about_private_recordings_follows_the_policy(app, monkeypatch):
    controller, _stub = app

    def line(brain=Brain.CLOUD):
        return next((i for i in controller.preflight(brain) if i.name == "private recordings"),
                    None)

    item = line()
    assert not item.ok and not item.fatal
    assert "only ever used for: Sales Trainer, and only when the file is named after" in item.detail
    for name in ("Insurance Agent", "Father", "Husband"):
        assert name in item.detail
    assert line(Brain.OFFLINE) is None

    real = controller.load_config

    def with_local(brain):
        cfg = real(brain)
        cfg._d["llm"]["local"]["enabled"] = True
        return cfg

    monkeypatch.setattr(controller, "load_config", with_local)
    answers = {"status": LocalLLMStatus.READY}
    monkeypatch.setattr(controller_module, "probe_local_llm",
                        lambda *_a, **_k: (answers["status"], "the probe's own words"))
    assert line().ok and "analysed on this machine" in line().detail
    answers["status"] = LocalLLMStatus.NOT_RUNNING
    assert not line().ok and "the probe's own words" in line().detail

    def all_cloud(brain):
        cfg = real(brain)
        for profile in cfg.profiles.values():
            profile.hard_local_only, profile.allow_cloud_llm = False, True
        return cfg

    monkeypatch.setattr(controller, "load_config", all_cloud)
    assert line().ok and "every profile" in line().detail


def test_the_page_offers_each_way_forward():
    from plaud_bridge.desktop.server import _PAGE

    assert "Pick at least one recording first" not in _PAGE, "Process refuses an empty picker"
    for fragment in ("retryRec(event,", "reanalyse(event,", "Re-analyse all of them",
                     "Not releasable yet", "released; press Process"):
        assert fragment in _PAGE
    assert '"refusal") act=\'<span class="detail">not releasable here</span>\'' in _PAGE
