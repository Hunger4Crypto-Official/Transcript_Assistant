"""
What this project knows about pyannote.audio, checked without installing it.

The real library is several gigabytes, so nothing here loads it. What can be
pinned is what it is asked: its usage reporting is off before it is imported,
an old version is refused by name, audio is handed over already decoded, and the
script that compares all this with the published library notices a change.
"""

from __future__ import annotations

import os
import sys
import types
import wave

import pytest

import _fixtures
from _fixtures import build_sandbox, pyannote_accepts
from plaud_bridge.diarize import engine, library

pyannote_accepts("Inference", "crop", "file", "chunk")   # puts scripts/ on the path
import check_diarize  # noqa: E402


# =========================================================================
# Usage reporting
# =========================================================================
class Pipe:
    """Notes whether reporting was off at the moment it was used."""

    def __init__(self):
        self.heard = []
        self.reporting = []

    def __call__(self, file, **_bounds):
        self.heard.append(file)
        self.reporting.append(os.environ.get("PYANNOTE_METRICS_ENABLED"))
        empty = types.SimpleNamespace(itertracks=lambda yield_label: iter(()))
        return types.SimpleNamespace(speaker_diarization=empty)


@pytest.mark.parametrize("before", [None, "true"])
def test_the_library_never_reports_what_was_processed(tmp_path, monkeypatch, before):
    """It sends each recording's length to its makers unless this is off."""
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "x")     # restored afterwards
    if before is None:
        monkeypatch.delenv("PYANNOTE_METRICS_ENABLED")
    else:
        monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", before)
    pipe = Pipe()
    assert library.turns(pipe, tmp_path / "missing.wav") == []
    assert pipe.reporting == ["false"]


def test_reporting_is_off_before_the_library_is_imported(monkeypatch):
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "true")
    seen = []

    class Finder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name.startswith("pyannote"):
                seen.append(os.environ["PYANNOTE_METRICS_ENABLED"])
            return None

    for name in [n for n in sys.modules if n.split(".")[0] == "pyannote"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Finder, *sys.meta_path])
    library.problem()
    assert seen and set(seen) == {"false"}


# =========================================================================
# Which version
# =========================================================================
def _installed(monkeypatch, found: str):
    package, audio = types.ModuleType("pyannote"), types.ModuleType("pyannote.audio")
    package.__path__, package.audio = [], audio
    monkeypatch.setitem(sys.modules, "pyannote", package)
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    monkeypatch.setattr(library, "version", lambda _name: found)


def test_an_older_library_is_named_instead_of_failing_on_every_recording(tmp_path, monkeypatch):
    _installed(monkeypatch, "3.4.0")
    cfg, _ = build_sandbox(tmp_path, monkeypatch, overrides={"diarization": {"enabled": True}})
    ok, why = engine._available(cfg)
    assert not ok
    assert "pyannote.audio 3.4.0 is installed and this needs version 4" in why


def test_the_supported_library_is_accepted(monkeypatch):
    _installed(monkeypatch, "4.2.0")
    assert library.problem() == ""


# =========================================================================
# Audio, already decoded
# =========================================================================
class Samples(list):
    """Enough of a tensor to follow the numbers through."""

    def reshape(self, _rows, channels):
        assert _rows == -1
        return Samples([self[i:i + channels] for i in range(0, len(self), channels)])

    @property
    def T(self):  # noqa: N802 - the tensor's own name for it
        return Samples([list(row) for row in zip(*self, strict=True)])

    def float(self):
        return self

    def __truediv__(self, by):
        return [[value / by for value in row] for row in self]


@pytest.fixture
def torch(monkeypatch):
    import array

    fake = types.ModuleType("torch")
    fake.int16 = "h"
    fake.frombuffer = lambda raw, dtype: Samples(array.array(dtype, bytes(raw)))
    monkeypatch.setitem(sys.modules, "torch", fake)


def _wav(path, values, *, channels=1, width=2, rate=4):
    import array

    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(array.array("h" if width == 2 else "b", values).tobytes())
    return path


def test_a_wav_is_handed_over_as_samples_not_as_a_path(tmp_path, torch):
    """Decoding a path needs ffmpeg's shared libraries, which Windows rarely has."""
    clip = _wav(tmp_path / "clip.wav", [0, 16384, -32768, 8192])
    pipe = Pipe()
    library.turns(pipe, clip)
    assert pipe.heard == [{"waveform": [[0.0, 0.5, -1.0, 0.25]], "sample_rate": 4}]


def test_channels_are_kept_apart(tmp_path, torch):
    clip = _wav(tmp_path / "clip.wav", [0, 16384, 8192, -16384], channels=2)
    assert library.audio(clip)["waveform"] == [[0.0, 0.25], [0.5, -0.5]]


def test_a_span_reads_only_that_span(tmp_path, torch):
    clip = _wav(tmp_path / "clip.wav", [0, 0, 0, 0, 16384, 16384, 8192, 8192])
    assert library.audio(clip, 1.0, 1.5)["waveform"] == [[0.5, 0.5]]
    assert library.audio(clip, 1.5, 99.0)["waveform"] == [[0.25, 0.25]], "past the end stops there"
    assert library.audio(clip, 50.0, 60.0) is None, "nothing there is not a silent recording"


def test_anything_that_is_not_16_bit_wav_goes_on_as_a_path(tmp_path, torch):
    eight = _wav(tmp_path / "eight.wav", [1, 2, 3], width=1)
    mp3 = tmp_path / "clip.mp3"
    mp3.write_bytes(b"ID3 not a wav")
    pipe = Pipe()
    for clip in (eight, mp3, tmp_path / "missing.wav"):
        library.turns(pipe, clip)
    assert pipe.heard == [str(eight), str(mp3), str(tmp_path / "missing.wav")]


# =========================================================================
# The script that compares this with the published library
# =========================================================================
def _published(root, *, token="token", switch=check_diarize.REPORTING_SWITCH,
               output="DiarizeOutput"):
    """A package whose source declares what the real one declares."""
    package = root / "pyannote" / "audio"
    sources: dict[str, list[str]] = {}
    for (file, cls, func), names in check_diarize.SIGNATURES.items():
        listed = ", ".join(["self", *names]).replace("token", token)
        sources.setdefault(file, []).append(f"class {cls}:\n    def {func}({listed}): ...\n")
    sources["core/inference.py"] = ["class Inference:\n" + "".join(
        part.split("\n", 1)[1] for part in sources["core/inference.py"])]
    sources["pipelines/speaker_diarization.py"].append(
        f"class {output}:\n" + "".join(f"    {n}: object = None\n"
                                       for n in check_diarize.OUTPUT_FIELDS))
    sources["telemetry/metrics.py"] = [f"SWITCH = '{switch}'\n"]
    for file, parts in sources.items():
        (package / file).parent.mkdir(parents=True, exist_ok=True)
        (package / file).write_text("".join(parts))
    (package / "__init__.py").write_text("raise RuntimeError('must not be imported')\n")
    return package


def test_the_check_is_quiet_when_nothing_changed(tmp_path):
    assert check_diarize.differences(_published(tmp_path)) == []


def test_the_check_notices_each_kind_of_change(tmp_path):
    renamed = check_diarize.differences(_published(tmp_path / "a", token="auth"))
    assert len(renamed) == 2 and all("auth" in line for line in renamed)
    unwrapped = check_diarize.differences(_published(tmp_path / "b", output="Other"))
    assert len(unwrapped) == 1 and "DiarizeOutput" in unwrapped[0]
    reporting = check_diarize.differences(_published(tmp_path / "c", switch="OTHER"))
    assert len(reporting) == 1 and "usage reporting" in reporting[0]
    (tmp_path / "empty").mkdir()
    assert len(check_diarize.differences(tmp_path / "empty")) == len(check_diarize.SIGNATURES) + 2


@pytest.mark.parametrize("found,code,says", [
    ("4.2.0", 0, "ok"), ("5.0.0", 1, "written for version 4")])
def test_the_check_reads_the_source_without_running_it(
        tmp_path, monkeypatch, capsys, found, code, says):
    package = _published(tmp_path)
    spec = types.SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(check_diarize, "find_spec", lambda _name: spec)
    monkeypatch.setattr(check_diarize, "version", lambda _name: found)
    assert check_diarize.main() == code
    assert says in capsys.readouterr().out


def test_the_check_says_how_to_install_what_it_checks(monkeypatch, capsys):
    def missing(_name):
        raise ModuleNotFoundError("No module named 'pyannote'")

    monkeypatch.setattr(check_diarize, "find_spec", missing)
    assert check_diarize.main() == 1
    assert 'pip install --no-deps "pyannote.audio>=4,<5"' in capsys.readouterr().out


def test_the_stand_ins_refuse_what_the_library_refuses():
    with pytest.raises(TypeError, match="use_auth_token"):
        _fixtures.pyannote_accepts("Pipeline", "from_pretrained", "name", use_auth_token="x")
    with pytest.raises(TypeError, match="takes 3 arguments"):
        _fixtures.pyannote_accepts("Inference", "crop", 1, 2, 3, 4)
    _fixtures.pyannote_accepts("Model", "from_pretrained", "name", anything="goes")


def test_the_extra_asks_for_the_version_the_code_is_written_for():
    import tomllib

    project = tomllib.loads((_fixtures.ROOT / "pyproject.toml").read_text())["project"]
    assert library.NEEDS in project["optional-dependencies"]["diarize"]
