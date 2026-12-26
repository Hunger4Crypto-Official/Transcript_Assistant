"""
The benchmark script fails the way a person can act on.

`scripts/bench.py` exists to be run on a machine that may be missing half its
tooling -- that is the whole point of measuring before committing a backlog to
local compute. So its failure modes ARE its interface: a missing file or a
missing ffmpeg must come back as one plain sentence and a nonzero exit, never
a traceback. These drive the script the way a shell does, in a subprocess, and
assert exactly that. No audio is processed here; the happy path's stages are
covered by the audio and ASR unit suites.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "bench.py"


def _run_bench(args: list[str], env: dict[str, str] | None = None):
    return subprocess.run(
        [sys.executable, str(BENCH), *args],
        capture_output=True, text=True, timeout=120, env=env,
    )


def test_a_missing_file_is_one_sentence_not_a_traceback(tmp_path):
    proc = _run_bench([str(tmp_path / "nope.wav")])
    assert proc.returncode != 0
    assert "Traceback" not in proc.stdout + proc.stderr
    assert "nope.wav" in proc.stderr, "the message should name the file it did not find"


def test_a_machine_without_ffmpeg_is_told_to_install_it(tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF0000WAVE")  # never decoded; ffmpeg is checked first
    env = dict(os.environ)
    env["PATH"] = str(tmp_path / "no-tools-here")  # nothing findable on PATH
    proc = _run_bench([str(clip)], env=env)
    assert proc.returncode != 0
    assert "Traceback" not in proc.stdout + proc.stderr
    assert "ffmpeg" in proc.stderr.lower()
    assert "install" in proc.stderr.lower()


def test_help_says_what_the_numbers_are_for(tmp_path):
    proc = _run_bench(["--help"])
    assert proc.returncode == 0
    assert "backlog" in proc.stdout.lower()


# =========================================================================
# Scoring local models on the samples
# =========================================================================
def _bench():
    spec = importlib.util.spec_from_file_location("bench", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_with_nothing_to_measure_it_says_what_to_pass():
    proc = _run_bench([])
    assert proc.returncode == 2 and "--extraction" in proc.stderr


@pytest.mark.parametrize("have,said", [
    (None, "Start Ollama"), (["mistral:latest"], "mistral:latest"), ([], "none yet"),
])
def test_scoring_without_a_model_says_which_to_fetch(monkeypatch, capsys, have, said):
    monkeypatch.setattr("plaud_bridge.desktop.controller._listed_models", lambda _url: have)
    assert _bench().main(["--extraction"]) == 6
    err = capsys.readouterr().err
    assert said in err and "ollama pull llama3.3:70b" in err


def test_a_good_model_scores_better_than_a_bad_one(monkeypatch, capsys):
    """The scale has to tell them apart, or it is decoration."""
    from plaud_bridge.llm.base import LLMError, LLMResponse
    from plaud_bridge.profiles.extractor import _type_default

    markers = {"insurance_agent": "disability coverage", "sales_trainer": "role play",
               "father": "permission slip"}

    def model(cfg, system, user, local_only=False, max_tokens=None):
        assert local_only, "a benchmark of local models asked for the cloud"
        good = cfg.get("llm.local.model") == "llama3.1:8b"
        right = next(p for p, word in markers.items() if word in user.lower())
        if '"scores"' in user:
            return {"scores": [{"profile_id": p, "score": float(good and p == right)}
                               for p in markers]}, LLMResponse()
        if not good:
            if right == "father":
                raise LLMError("no answer")
            return {"principles": [{"speaker": "x", "text": "never said"}]}, LLMResponse()
        spoken = user.split("<<<BEGIN TRANSCRIPT>>>")[1]
        fields = {s.key: _type_default(s.type) for s in cfg.profile(right).fields}
        return {**fields, "next_action": spoken}, LLMResponse()

    for module in ("router", "extractor"):
        monkeypatch.setattr(f"plaud_bridge.profiles.{module}.complete_json", model)
    monkeypatch.setattr("plaud_bridge.desktop.controller._listed_models", lambda _url: ["llama3.1:8b"])
    assert _bench().main(["--extraction"]) == 0
    good = capsys.readouterr().out
    assert "3/3       3/3        16/16        0" in good
    assert _bench().main(["--extraction", "--models", "tiny:1b"]) == 0
    bad = capsys.readouterr().out
    assert "tiny:1b                       0/3       2/3         0/16        1" in bad
