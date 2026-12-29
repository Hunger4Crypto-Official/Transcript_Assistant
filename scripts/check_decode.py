#!/usr/bin/env python3
"""
Prove the installed local transcription stack can read audio.

    python scripts/check_decode.py

The test suite drives local transcription through a fake faster-whisper, on
purpose, so it cannot notice that the real one stopped working. That happened:
an audio library released a new version, both packages still imported, and every
local transcription failed on opening the file.

This makes a short mp3 and runs the two real steps that come before the model:
decoding, and voice detection, whose small network ships inside the package. No
model weights, no ffmpeg, no network. Exit 0 means a fresh install of
requirements.txt can get audio as far as the recogniser.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SECONDS = 3
RATE = 16000


def write_mp3(path: Path) -> None:
    """A few seconds of a wavering tone, encoded with PyAV's own mp3 encoder."""
    import av
    import numpy as np

    t = np.arange(SECONDS * RATE) / RATE
    tone = np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    samples = (tone * 12000).astype(np.int16).reshape(1, -1)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mp3", rate=RATE)
        stream.layout = "mono"
        resampler = av.AudioResampler(format=stream.format.name, layout="mono", rate=RATE)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = RATE
        for piece in resampler.resample(frame) + resampler.resample(None):
            out.mux(stream.encode(piece))
        out.mux(stream.encode(None))


def main() -> int:
    from importlib.metadata import version

    from faster_whisper import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    from plaud_bridge.asr.local_provider import LocalWhisperASR
    from plaud_bridge.config import Config

    print(f"faster-whisper {version('faster-whisper')}, av {version('av')}")

    # What the doctor and the app would say has to agree with what happens.
    ready, why = LocalWhisperASR(Config.load(ROOT / "config", root=ROOT)).available()
    print(f"readiness check: {why}")

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp3"
        write_mp3(clip)
        audio = decode_audio(str(clip), sampling_rate=RATE)
    seconds = len(audio) / RATE
    print(f"decoded {seconds:.1f}s of mp3")
    if not SECONDS - 0.5 <= seconds <= SECONDS + 0.5:
        print(f"FAILED: expected about {SECONDS}s")
        return 1

    spans = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
    print(f"voice detection ran ({len(spans)} span(s))")

    if not ready:
        print("FAILED: decoding works but the readiness check says it does not")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
