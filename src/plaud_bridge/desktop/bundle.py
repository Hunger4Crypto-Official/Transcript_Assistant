"""
What travels inside the packaged app, and whether it arrived.

A build can finish, start, and still be missing a piece that no import mentions:
a small model file, or a program looked for in the wrong folder. Nothing says so
until the first recording fails. `--probe` asks for every one of those pieces by
using it, so a build that cannot work is stopped before anybody downloads it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TOOLS = ("ffmpeg", "ffprobe")


def folder() -> Path | None:
    """Where the packaged app keeps its parts. None when running from source."""
    inside = getattr(sys, "_MEIPASS", None)
    return Path(inside) if inside else None


def use_bundled_tools() -> None:
    """
    Let the packaged app find the ffmpeg it came with.

    The programs are looked up on PATH, and the folder the build puts them in is
    not on it. It goes first, so the version that was tested is the one that runs.
    """
    inside = folder()
    if inside is None:
        return
    path = os.environ.get("PATH", "")
    if str(inside) not in path.split(os.pathsep):
        os.environ["PATH"] = os.pathsep.join(p for p in (str(inside), path) if p)


def _speech() -> None:
    """Decode a moment of audio and look for a voice in it, as every recording does."""
    import numpy as np
    from faster_whisper.vad import get_speech_timestamps

    from ..asr.local_provider import decoder_problem

    if problem := decoder_problem():
        raise RuntimeError(problem)
    get_speech_timestamps(np.zeros(16000, dtype=np.float32))


def _tool(name: str) -> None:
    done = subprocess.run([name, "-version"], capture_output=True, timeout=60, check=False)
    if done.returncode:
        raise RuntimeError(f"{name} stopped with code {done.returncode}")


def missing_parts() -> list[str]:
    """Every part of the packaged app that does not work, one sentence each."""
    checks = [("speech recognition", _speech)]
    checks += [(tool, lambda tool=tool: _tool(tool)) for tool in TOOLS]
    wrong = []
    for name, check in checks:
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - whatever it is, the part does not work
            wrong.append(f"{name}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
    return wrong
