#!/usr/bin/env python3
"""
Measure what local processing actually costs on THIS machine.

The decision this informs: someone sitting on a large backlog -- hundreds of
hours of recordings -- has to choose between the fully-private local pipeline
and a cloud key before committing days of compute to the wrong answer. Specs
do not answer that; a laptop with the same CPU can transcribe at 8x realtime
or 0.8x depending on weights, compute type and thermals. So this runs one real
recording through the same stages the pipeline uses (ffmpeg normalise, then
local transcription via the real ASR chain, local-only) and reports the
measured realtime factor plus a projection for the backlog.

    python scripts/bench.py recording.mp3
    python scripts/bench.py recording.mp3 --backlog-hours 400

The other half of the question is whether a model small enough for this machine
is any good at the job. That one needs no recording of yours: it runs the
fictional samples through routing and extraction, on each local model Ollama has,
and counts what came back.

    python scripts/bench.py --extraction
    python scripts/bench.py --extraction --models llama3.1:8b qwen2.5:14b

Everything is written to a temp directory that is deleted afterwards; the
project's data/ directories are never touched, so benchmarking cannot pollute
the inbox, the vault, or the database. Model weights are the one deliberate
exception: they cache in the project's models/ directory, shared with normal
runs, because re-downloading gigabytes per benchmark would be the tool wasting
exactly the time it exists to estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _fail(message: str, code: int) -> int:
    """One friendly line on stderr and a nonzero exit. Never a traceback."""
    print(f"bench: {message}", file=sys.stderr)
    return code


# What each sample says that its profile should come back with. Each entry is one
# fact, found when all of its words are somewhere in the extracted fields. Chosen
# so that no particular field or phrasing is required, only the substance.
_FACTS = {
    "insurance_agent": [
        ("two hundred thousand", "200,000", "200k"), ("disability",), ("premium", "tight"),
        ("thursday",), ("date of birth",), ("weekend",),
    ],
    "sales_trainer": [
        ("ninety", "90"), ("close rate", "closing rate"), ("rapport",), ("discovery call",),
        ("slow down",),
    ],
    "father": [("saturday",), ("permission slip",), ("pizza",), ("nine", "9"), ("field trip",)],
}


def _score_model(cfg, model: str) -> dict:
    """One model over every sample: what it filed, found, invented, and how long it took."""
    from plaud_bridge import demo
    from plaud_bridge.models import Transcript
    from plaud_bridge.pipeline import _parse_text_transcript
    from plaud_bridge.profiles import extract, route

    cfg._d["llm"]["providers"] = ["local"]
    cfg._d["llm"]["local"].update(enabled=True, model=model)
    owner = str(cfg.get("diarization.owner_label", "Owner"))
    samples = {"insurance_agent": demo.CLIENT_CALL, "sales_trainer": demo.COACHING_SESSION,
               "father": demo.FAMILY_EVENING}

    score = {"routed": 0, "answered": 0, "found": 0, "facts": 0, "invented": 0, "samples": len(samples)}
    started = time.perf_counter()
    for profile_id, sample in samples.items():
        segments = _parse_text_transcript(sample.body.replace("{OWNER}", owner), ".txt")
        transcript = Transcript(segments=segments)
        matched = route(transcript, cfg, local_only=True)
        score["routed"] += any(
            m.profile_id == profile_id and m.llm_score > 0 for m in matched.matches)
        result = extract(transcript, cfg.profile(profile_id), cfg, transcript.labelled_text(),
                         local_only=True)
        score["answered"] += not result.error
        score["invented"] += result.unverified_quotes
        said = json.dumps(result.fields, ensure_ascii=False).lower()
        facts = _FACTS[profile_id]
        score["facts"] += len(facts)
        score["found"] += sum(any(way in said for way in fact) for fact in facts)
    score["seconds"] = time.perf_counter() - started
    return score


def _bench_extraction(models: list[str]) -> int:
    from plaud_bridge import hardware
    from plaud_bridge.config import Config
    from plaud_bridge.desktop.controller import _listed_models

    machine = hardware.detect()
    best = machine.recommended()
    print(f"\nThis computer has {machine.describe()}. "
          f"Suggested: {best.model}, with Whisper {best.whisper}.")
    with tempfile.TemporaryDirectory(prefix="plaud-bench-") as tmp:
        cfg = Config.load(ROOT / "config", root=Path(tmp))
        have = _listed_models(str(cfg.get("llm.local.base_url", "")))
        if have is None:
            return _fail("nothing is answering at llm.local.base_url. Start Ollama, then "
                         f"run: ollama pull {best.model}", 6)
        chosen = models or [t.model for t in hardware.TIERS if t.model in have]
        if not chosen:
            return _fail("none of the suggested models is downloaded. Run: ollama pull "
                         f"{best.model}  or name one you have with --models "
                         f"({', '.join(have) or 'none yet'}).", 6)

        print(f"\n  {'model':<22}{'filed right':>12}{'answered':>10}{'facts found':>13}"
              f"{'made up':>9}{'time':>10}")
        for model in chosen:
            s = _score_model(cfg, model)
            print(f"  {model:<22}{s['routed']:>9}/{s['samples']}{s['answered']:>8}/{s['samples']}"
                  f"{s['found']:>10}/{s['facts']}{s['invented']:>9}{s['seconds']:>8.0f} s")
    print("\nFiled right: put the sample under its own profile. Made up: quotes nobody said, which\n"
          "are dropped before they are stored. Three short fictional samples show whether a model\n"
          "can do the job at all. They do not show how it does on an hour of your own audio.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Time ffmpeg + local transcription on one recording, then project a "
                    "backlog. Or score the local analysis models on the sample set.")
    parser.add_argument("audio", type=Path, nargs="?", help="one real recording to measure")
    parser.add_argument("--backlog-hours", type=float, default=100.0,
                        help="backlog size to project (default: 100)")
    parser.add_argument("--extraction", action="store_true",
                        help="score local analysis models on the fictional samples instead")
    parser.add_argument("--models", nargs="+", default=[], metavar="MODEL",
                        help="with --extraction: which models (default: the suggested ones you have)")
    args = parser.parse_args(argv)
    if args.extraction:
        return _bench_extraction(args.models)
    if args.audio is None:
        return _fail("name one recording to time, or pass --extraction to score local models.", 2)

    src = args.audio.expanduser()
    if not src.is_file():
        return _fail(f"{src} does not exist or is not a file. "
                     "Point this at one real recording.", 2)

    from plaud_bridge.asr.base import ASRError
    from plaud_bridge.asr.registry import build_asr_chain, transcribe
    from plaud_bridge.audio.prepare import AudioError, AudioPreparer
    from plaud_bridge.config import Config

    with tempfile.TemporaryDirectory(prefix="plaud-bench-") as tmp:
        work = Path(tmp)
        # root at the temp dir points every data path away from the user's
        # project; models_dir is then pinned back to the repo so weights cache
        # where normal runs already keep them (see the module docstring).
        cfg = Config.load(ROOT / "config", root=work)
        cfg._d.setdefault("runtime", {})["models_dir"] = str(ROOT / "models")

        prep = AudioPreparer(cfg)
        try:
            prep.check_tools()
        except AudioError as exc:
            return _fail(str(exc), 3)

        local_chain = build_asr_chain(cfg, cfg.glossary, local_only=True)
        problems = []
        for provider in local_chain:
            ok, why = provider.available()
            if ok:
                break
            problems.append(f"{provider.name}: {why}")
        else:
            return _fail("no local transcriber is usable -- "
                         + ("; ".join(problems) or "none configured in asr.providers")
                         + ". Run: pip install -r requirements.txt", 4)

        try:
            t0 = time.perf_counter()
            norm, audio_seconds = prep.normalise(src, work)
            t_norm = time.perf_counter() - t0

            t0 = time.perf_counter()
            chunks = prep.chunk(norm, work, audio_seconds)
            transcript = transcribe(chunks, cfg, cfg.glossary, local_only=True)
            t_asr = time.perf_counter() - t0
        except (AudioError, ASRError) as exc:
            return _fail(str(exc), 5)

    total = t_norm + t_asr
    rtf = audio_seconds / total if total else 0.0

    def line(stage: str, wall: float) -> str:
        factor = audio_seconds / wall if wall else float("inf")
        return f"  {stage:<22}{wall:>9.1f} s   {factor:>7.1f}x realtime"

    print(f"\nBenchmark: {src.name} "
          f"({audio_seconds / 60:.1f} min of audio, {len(chunks)} chunk(s), "
          f"transcribed by '{transcript.asr_provider}')\n")
    print(line("ffmpeg normalise", t_norm))
    print(line("local transcription", t_asr))
    print(line("total", total))
    if rtf > 0:
        compute_hours = args.backlog_hours / rtf
        print(f"\nAt this rate, {args.backlog_hours:g} hours of audio "
              f"≈ {compute_hours:.1f} hours of compute.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
