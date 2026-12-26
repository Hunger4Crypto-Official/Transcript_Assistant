"""
The one place that knows what pyannote.audio looks like.

The engine and the voiceprints use the same library in the same ways, and it has
changed under them before: version 4 renamed the token argument and wrapped the
result, both calls raised, and every transcript quietly came back in one voice.
`scripts/check_diarize.py` compares what is written here with the library that
is actually published.
"""

from __future__ import annotations

import os
import wave
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

NEEDS = "pyannote.audio>=4,<5"
MAJOR = 4


def problem() -> str:
    """Why pyannote.audio cannot be used here, or "" when it can."""
    no_reporting()
    try:
        import pyannote.audio  # noqa: F401
    except ImportError:
        return f'pyannote.audio is not installed (pip install "{NEEDS}")'
    try:
        found = version("pyannote.audio")
    except PackageNotFoundError:
        return ""
    if found.split(".")[0] != str(MAJOR):
        return (f'pyannote.audio {found} is installed and this needs version {MAJOR} '
                f'(pip install -U "{NEEDS}")')
    return ""


def no_reporting() -> None:
    """
    Stop pyannote.audio from reporting use to its makers.

    Since version 4 it sends the length of every recording it processes and how
    many speakers were expected, unless told not to. Nothing about a recording
    leaves this machine, so this is not a setting: it is switched off every time,
    before the library is imported and before each use.
    """
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"


def token(cfg) -> dict:
    """The Hugging Face token, as the argument `from_pretrained` takes."""
    env = cfg.get("diarization.pyannote.hf_token_env", "HUGGINGFACE_TOKEN")
    return {"token": os.environ.get(env, "").strip() or None}


def audio(path: Path, start: float | None = None, end: float | None = None):
    """
    A recording, or one span of it, in the form pyannote reads without help.

    Given a path, version 4 decodes it through torchcodec, which needs ffmpeg's
    shared libraries. A machine with only the ffmpeg program has none, and that is
    the usual case on Windows. The pipeline's own working copy is plain 16-bit
    WAV, so it is read here instead. None means it is something else, and the
    caller passes the path on.
    """
    try:
        import torch

        with wave.open(str(path), "rb") as src:
            if src.getsampwidth() != 2:
                return None
            rate, channels, total = src.getframerate(), src.getnchannels(), src.getnframes()
            first = min(int((start or 0.0) * rate), total)
            last = total if end is None else min(int(end * rate), total)
            src.setpos(first)
            raw = bytearray(src.readframes(max(last - first, 0)))
    except (ImportError, OSError, EOFError, wave.Error):
        return None
    if not raw:
        return None
    samples = torch.frombuffer(raw, dtype=torch.int16).reshape(-1, channels).T
    return {"waveform": samples.float() / 32768.0, "sample_rate": rate}


def turns(pipe, path: Path, **bounds) -> list[tuple[float, float, str]]:
    """Run a diarization pipeline: (start, end, speaker) for every turn."""
    no_reporting()
    heard = audio(path)
    output = pipe(str(path) if heard is None else heard, **bounds)
    return [
        (turn.start, turn.end, str(label))
        for turn, _, label in output.speaker_diarization.itertracks(yield_label=True)
    ]
