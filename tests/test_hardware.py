"""Which local models this computer can run, and putting the choice in the config."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

from _fixtures import ROOT
from plaud_bridge import hardware
from plaud_bridge.desktop.controller import AppController, Brain
from plaud_bridge.hardware import Hardware

REAL_DETECT = hardware.detect      # before conftest puts the same machine everywhere
SHIPPED = (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("ram,vram,expected", [
    (0, 0, "8b"), (4, 0, "8b"), (7.6, 0, "8b"), (15.6, 0, "8b"), (23.4, 0, "14b"), (31, 0, "14b"),
    (62.7, 0, "70b"), (16, 12, "14b"), (16, 24, "14b"), (16, 48, "70b"),
])
def test_the_largest_model_that_fits_is_suggested(ram, vram, expected):
    assert Hardware(ram, vram).recommended().id == expected


def test_the_machine_in_words():
    assert Hardware().describe() == "memory size unknown"
    assert Hardware(15.7).describe() == "16 GB of memory"
    assert Hardware(32, 12, "RTX 3060").describe() == "32 GB of memory, RTX 3060 with 12 GB"
    assert Hardware(32, 12).describe() == "32 GB of memory, a graphics card with 12 GB"


def test_a_model_too_big_for_the_machine_is_named_as_such():
    assert hardware.too_big("llama3.3:70b", Hardware(16)).id == "70b"
    assert hardware.too_big("llama3.3:70b", Hardware(64)) is None
    assert hardware.too_big("llama3.3:70b", Hardware()) is None, "unknown is not too small"
    assert hardware.too_big("my-own:latest", Hardware(4)) is None


def test_reading_this_machine(monkeypatch):
    assert REAL_DETECT().ram_gb > 0
    monkeypatch.setattr(hardware.os, "sysconf", lambda _name: (_ for _ in ()).throw(ValueError()))
    assert hardware._ram_bytes() == 0


def test_reading_a_windows_machine(monkeypatch):
    class Kernel:
        @staticmethod
        def GlobalMemoryStatusEx(ref):  # noqa: N802 - the name Windows gives it
            ref._obj.total = 16 * 1024 ** 3

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", type("W", (), {"kernel32": Kernel}), raising=False)
    assert hardware._ram_bytes() == 16 * 1024 ** 3


def test_reading_a_graphics_card(monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: None)
    assert hardware._nvidia() == (0.0, "")
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: "nvidia-smi")
    said = "12288, NVIDIA GeForce RTX 3060\n24576, NVIDIA RTX A5000\nno devices were found\n"
    monkeypatch.setattr(hardware.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, said, ""))
    assert hardware._nvidia() == (24.0, "NVIDIA RTX A5000")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 9, "", ""))
    assert hardware._nvidia() == (0.0, "")

    def hangs(*_a, **_k):
        raise subprocess.TimeoutExpired("nvidia-smi", 5)

    monkeypatch.setattr(hardware.subprocess, "run", hangs)
    assert hardware._nvidia() == (0.0, "")


# =========================================================================
# The config file
# =========================================================================
def test_choosing_models_changes_two_values_and_nothing_else():
    updated = hardware.with_models(SHIPPED, "qwen2.5:14b", "large-v3-turbo")
    changed = [(a, b) for a, b in zip(SHIPPED.splitlines(), updated.splitlines(), strict=True) if a != b]
    assert changed == [('    model: "large-v3"', '    model: "large-v3-turbo"'),
                       ('    model: "llama3.3:70b"', '    model: "qwen2.5:14b"')]
    data = yaml.safe_load(updated)
    assert data["llm"]["groq"]["model"] == yaml.safe_load(SHIPPED)["llm"]["groq"]["model"]


def test_a_comment_beside_the_value_is_kept():
    text = "asr:\n  local:\n    model: base   # quick\nllm:\n  local:\n    model: old\n"
    assert 'model: "small"   # quick' in hardware.with_models(text, "m", "small")


@pytest.mark.parametrize("name", ["", 'x"\nenabled: false', "a b", "-rf", "x" * 200])
def test_what_is_not_a_model_name_is_refused(name):
    with pytest.raises(ValueError, match="not a model name"):
        hardware.with_models(SHIPPED, name, "small")


def test_a_file_it_cannot_edit_safely_is_left_alone():
    with pytest.raises(ValueError, match="by hand"):
        hardware.with_models("asr: {local: {model: a}}\nllm: {local: {model: b}}\n", "m", "small")
    with pytest.raises(ValueError, match="no local model settings"):
        hardware.with_models("asr:\n  local:\n    model: a\n", "m", "small")


# =========================================================================
# In the app
# =========================================================================
@pytest.fixture
def ollama():
    """A model list on loopback. `serve` says what it answers with."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            code, body = self.server.answer
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.answer = (200, json.dumps({"data": [{"id": "llama3.1:8b"}, {"id": "mistral:latest"}]}).encode())
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def app(tmp_path, monkeypatch, ollama):
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    monkeypatch.setattr(hardware, "detect", lambda: Hardware(15.7))
    controller = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    controller.ensure_installed()
    path = controller.config_dir / "pipeline.yaml"
    path.write_text(path.read_text().replace(
        "http://localhost:11434/v1", f"http://127.0.0.1:{ollama.server_address[1]}/v1"))
    return controller


def test_the_app_offers_what_fits_and_what_is_already_there(app):
    offer = app.models()
    assert offer["machine"] == "16 GB of memory" and offer["ollama"] and not offer["small"]
    assert offer["installed"] == ["llama3.1:8b", "mistral:latest"]
    assert [(t["id"], t["fits"], t["recommended"], t["installed"]) for t in offer["tiers"]] == [
        ("8b", True, True, True), ("14b", False, False, False), ("70b", False, False, False)]
    assert offer["model"] == "llama3.3:70b"


def test_a_choice_is_saved_and_the_old_file_kept(app):
    assert app.choose_models("llama3.1:8b", "small") == {"ok": True, "error": ""}
    cfg = app.load_config(Brain.OFFLINE)
    assert cfg.get("llm.local.model") == "llama3.1:8b" and cfg.get("asr.local.model") == "small"
    assert "llama3.3:70b" in (app.config_dir / "pipeline.yaml.before-models").read_text()
    assert app.choose_models("not a model", "small")["ok"] is False


@pytest.mark.parametrize("answer,installed", [
    ((500, b"{}"), []), ((200, b"not json"), []), ((200, b"[]"), []), ((200, b'{"data": [1, {}]}'), [])])
def test_a_server_that_keeps_no_list_still_counts_as_running(app, ollama, answer, installed):
    ollama.answer = answer
    offer = app.models()
    assert offer["ollama"] is True and offer["installed"] == installed


def test_with_nothing_running_the_offer_is_still_made(app, ollama):
    ollama.shutdown()
    ollama.server_close()
    offer = app.models()
    assert offer["ollama"] is False and len(offer["tiers"]) == 3


def test_readiness_does_not_send_a_small_computer_to_a_forty_gigabyte_download(app, monkeypatch):
    def brain(which):
        return {i.name: i.detail for i in app.preflight(which)}

    said = brain(Brain.OFFLINE)["analysis brain (offline)"]
    assert "Ollama is running" in said and "ollama pull" not in said
    assert "needs about 64 GB of memory, and this computer has 16 GB of memory" in said
    assert "Choose a smaller one under Local models" in said
    monkeypatch.setattr(hardware, "detect", lambda: Hardware(128))
    assert "ollama pull llama3.3:70b" in brain(Brain.OFFLINE)["analysis brain (offline)"]


def test_a_machine_below_the_smallest_tier_is_told_so(app, monkeypatch):
    monkeypatch.setattr(hardware, "detect", lambda: Hardware(4))
    offer = app.models()
    assert offer["small"] is True and offer["tiers"][0]["recommended"] and not offer["tiers"][0]["fits"]
