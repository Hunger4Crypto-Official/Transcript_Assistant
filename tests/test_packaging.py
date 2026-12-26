"""
What gets installed, on which Python, and what the Windows build carries.

These are promises made in several files at once: a range in pyproject.toml, the
same range in requirements.txt, a pinned version in a lock, a version in a
workflow. Each has drifted from the others before, and none of it shows until
somebody installs.
"""

from __future__ import annotations

import re
import sys
import tomllib
import types

import pytest
import yaml
from packaging.requirements import Requirement

from _fixtures import ROOT
from plaud_bridge.asr import local_provider
from plaud_bridge.desktop import bundle, console, launch

PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
CI = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
WINDOWS_TEXT = (ROOT / ".github/workflows/build-windows.yml").read_text()
WINDOWS = yaml.safe_load(WINDOWS_TEXT)
LOCKS = ("runtime", "dev", "windows")


def _asked(name: str) -> set[str]:
    """The requirements a file lists, following `-r`."""
    path = ROOT / "requirements" / name
    found: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("-r "):
            found |= _asked(line[3:].strip())
        elif line:
            found.add(str(Requirement(line)))
    return found


def _locked(name: str) -> list[tuple[Requirement, list[str]]]:
    text = (ROOT / "requirements" / f"{name}.txt").read_text()
    text = "\n".join(li for li in text.replace("\\\n", " ").splitlines()
                     if li.strip() and not li.lstrip().startswith("#"))
    out = []
    for line in text.splitlines():
        spec, *hashes = line.split("--hash=")
        out.append((Requirement(spec.strip()), [h.strip() for h in hashes]))
    return out


def _specs(*groups: str) -> set[str]:
    extras = PROJECT["project"]["optional-dependencies"]
    wanted = list(PROJECT["project"]["dependencies"])
    for group in groups:
        wanted += extras[group]
    return {str(Requirement(spec)) for spec in wanted}


# =========================================================================
# Ranges and locks
# =========================================================================
def test_every_dependency_stops_before_the_next_major_version():
    extras = PROJECT["project"]["optional-dependencies"]
    specs = [*PROJECT["build-system"]["requires"], *PROJECT["project"]["dependencies"],
             *(spec for group in extras.values() for spec in group)]
    for name in LOCKS:
        specs += _asked(f"{name}.in")
    open_ended = [s for s in specs
                  if not any(c.operator == "<" for c in Requirement(s).specifier)]
    assert open_ended == []


def test_the_lists_of_requirements_say_the_same_thing():
    assert _asked("runtime.in") == _specs("local-asr")
    build = {str(Requirement(s)) for s in PROJECT["build-system"]["requires"]}
    assert _asked("dev.in") == _specs("dev") | build
    assert _asked("windows.in") > _asked("runtime.in")


@pytest.mark.parametrize("name", LOCKS)
def test_a_lock_pins_everything_it_was_made_from_with_checksums(name):
    locked = _locked(name)
    for spec, hashes in locked:
        assert [c.operator for c in spec.specifier] == ["=="], f"{spec} is not pinned"
        assert hashes and all(h.startswith("sha256:") for h in hashes), f"{spec} has no checksum"
    for wanted in map(Requirement, _asked(f"{name}.in")):
        versions = [next(iter(spec.specifier)).version for spec, _ in locked
                    if spec.name.lower() == wanted.name.lower()]
        assert versions, f"{wanted} is not in {name}.txt. Run: make lock"
        assert all(wanted.specifier.contains(v) for v in versions), (
            f"{name}.txt has {versions}, outside {wanted}. Run: make lock")


def test_the_suite_is_not_given_the_library_it_must_pass_without():
    assert "faster-whisper" not in {spec.name for spec, _ in _locked("dev")}


def _runs(workflow: dict) -> list[str]:
    return [step["run"] for job in workflow["jobs"].values()
            for step in job["steps"] if "run" in step]


def test_the_workflows_install_from_the_locks():
    """Only two installs may move by themselves, and both exist to look ahead."""
    installs = [line.strip() for run in _runs(CI) + _runs(WINDOWS)
                for line in run.splitlines() if "pip install" in line]
    loose = [line for line in installs
             if "--require-hashes" not in line and "--no-build-isolation" not in line]
    assert loose == [
        "pip install --upgrade --upgrade-strategy eager -r requirements.txt",
        'pip install --no-deps "pyannote.audio>=4,<5"',
    ]
    assert any("requirements/windows.txt" in line for line in installs)


def test_dependabot_watches_the_locks_the_ranges_and_the_actions():
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
    watched = {(u["package-ecosystem"], u["directory"]) for u in config["updates"]}
    assert watched == {("uv", "/requirements"), ("pip", "/"), ("github-actions", "/")}


# =========================================================================
# Which Python, and the licence
# =========================================================================
def test_every_place_that_names_a_python_agrees():
    """The whole suite runs once on each: two in the matrix, two in jobs of their own."""
    jobs = CI["jobs"]
    tested = list(jobs["test"]["strategy"]["matrix"]["python-version"])
    for name in ("coverage", "real-audio"):
        setup = next(s for s in jobs[name]["steps"] if "setup-python" in s.get("uses", ""))
        tested.append(setup["with"]["python-version"])
    tested.sort()
    assert tested == ["3.11", "3.12", "3.13", "3.14"]
    assert PROJECT["project"]["requires-python"] == f">={tested[0]}"
    assert PROJECT["tool"]["ruff"]["target-version"] == "py" + tested[0].replace(".", "")
    declared = [c.rsplit(" ", 1)[1] for c in PROJECT["project"]["classifiers"]
                if re.search(r"Python :: 3\.\d+$", c)]
    assert declared == tested
    for name in LOCKS:
        header = (ROOT / "requirements" / f"{name}.txt").read_text()[:300]
        assert f"--python-version {tested[0]}" in header and "--universal" in header


def test_the_licence_is_written_the_way_setuptools_goes_on_reading():
    """The older form stops building on 2027-02-18, and took the classifier with it."""
    project = PROJECT["project"]
    assert project["license"] == "LicenseRef-Proprietary"
    assert project["license-files"] == ["LICENSE"] and (ROOT / "LICENSE").is_file()
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]
    build = Requirement(PROJECT["build-system"]["requires"][0])
    assert build.name == "setuptools" and not build.specifier.contains("76.0")


# =========================================================================
# What the packaged app carries
# =========================================================================
def test_the_build_takes_the_voice_detection_model_with_it():
    spec = (ROOT / "packaging/PlaudBridge.spec").read_text()
    assert 'collect_data_files("faster_whisper")' in spec


def test_the_workflow_runs_what_it_built_before_offering_it():
    steps = [s.get("name", s.get("uses", "")) for s in WINDOWS["jobs"]["build"]["steps"]]
    ran = next(s for s in WINDOWS["jobs"]["build"]["steps"] if s.get("name") == "Run what was built")
    assert "PlaudBridge.exe --probe" in ran["run"]
    assert ran["run"].index("$env:PATH = ") < ran["run"].index("--probe"), (
        "the runner's own ffmpeg would stand in for a missing one")
    assert steps.index("Run what was built") < steps.index("Zip it") < steps.index(
        "Let the app replace itself") < steps.index("Upload the download")


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    """Running as the packaged app, with its parts in a folder of their own."""
    inside = tmp_path / "_internal"
    inside.mkdir()
    monkeypatch.setattr(sys, "_MEIPASS", str(inside), raising=False)
    monkeypatch.setenv("PATH", "/somewhere/else")
    return inside


def test_the_packaged_app_finds_the_ffmpeg_it_came_with(packaged):
    import shutil

    tool = packaged / "ffmpeg"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    assert shutil.which("ffmpeg") is None
    bundle.use_bundled_tools()
    bundle.use_bundled_tools()
    assert shutil.which("ffmpeg") == str(tool)
    import os

    assert os.environ["PATH"].count(str(packaged)) == 1


def test_running_from_source_leaves_path_alone(monkeypatch):
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setenv("PATH", "/as/it/was")
    bundle.use_bundled_tools()
    import os

    assert os.environ["PATH"] == "/as/it/was"


@pytest.mark.parametrize("main", [
    lambda: launch.main(["--probe"]), lambda: console.main(["profiles"])])
def test_both_programs_look_in_the_apps_own_folder(tmp_path, monkeypatch, packaged, main):
    import os

    monkeypatch.setenv("PLAUD_BRIDGE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(bundle, "missing_parts", lambda: [])
    monkeypatch.setattr("plaud_bridge.desktop.controller._bundled_config_template",
                        lambda: ROOT / "config")
    assert main() == 0
    assert os.environ["PATH"].split(os.pathsep)[0] == str(packaged)


def _speech_library(monkeypatch, *, vad=lambda audio: [], decode=lambda _file: None):
    numpy = types.ModuleType("numpy")
    numpy.float32 = "float32"
    numpy.zeros = lambda count, dtype: [0.0] * count
    package, module = types.ModuleType("faster_whisper"), types.ModuleType("faster_whisper.vad")
    package.__path__, package.decode_audio = [], decode
    package.vad, module.get_speech_timestamps = module, vad
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    monkeypatch.setitem(sys.modules, "faster_whisper", package)
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", module)
    local_provider._decode_problem.cache_clear()


def _tools(folder, *names, code=0):
    for name in names:
        (folder / name).write_text(f"#!/bin/sh\nexit {code}\n")
        (folder / name).chmod(0o755)


def test_a_complete_build_is_missing_nothing(packaged, monkeypatch):
    _speech_library(monkeypatch)
    _tools(packaged, "ffmpeg", "ffprobe")
    bundle.use_bundled_tools()
    assert bundle.missing_parts() == []


def test_each_missing_part_is_named(packaged, monkeypatch):
    """The model file that was left out is exactly what this is for."""
    def no_model(_audio):
        raise RuntimeError("NO_SUCHFILE silero_vad_v6.onnx\nand a long trace")

    _speech_library(monkeypatch, vad=no_model)
    _tools(packaged, "ffmpeg", code=3)
    bundle.use_bundled_tools()
    speech, ffmpeg, ffprobe = bundle.missing_parts()
    assert speech == "speech recognition: NO_SUCHFILE silero_vad_v6.onnx"
    assert ffmpeg == "ffmpeg: ffmpeg stopped with code 3"
    assert ffprobe.startswith("ffprobe: ")


def test_a_decoder_that_cannot_read_audio_counts_as_missing(packaged, monkeypatch):
    def broken(_file):
        raise AssertionError

    _speech_library(monkeypatch, decode=broken)
    assert "speech recognition: AssertionError" in bundle.missing_parts()


def test_the_packaged_probe_fails_when_a_part_does_not_work(
        tmp_path, monkeypatch, capsys, packaged):
    monkeypatch.setenv("PLAUD_BRIDGE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("plaud_bridge.desktop.controller._bundled_config_template",
                        lambda: ROOT / "config")
    monkeypatch.setattr(bundle, "missing_parts", lambda: ["ffmpeg: gone"])
    assert launch.main(["--probe"]) == 1
    out = capsys.readouterr().out
    assert "app probe: FAILED" in out and "does not work in this build: ffmpeg: gone" in out


def test_the_probe_from_source_does_not_ask_for_the_packaged_parts(tmp_path, monkeypatch, capsys):
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setenv("PLAUD_BRIDGE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(bundle, "missing_parts", lambda: pytest.fail("asked from source"))
    assert launch.main(["--probe"]) == 0
    assert "app probe: ok" in capsys.readouterr().out
