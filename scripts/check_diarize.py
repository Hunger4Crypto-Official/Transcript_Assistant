#!/usr/bin/env python3
"""
Check that the published pyannote.audio still looks the way this project calls it.

    pip install --no-deps "pyannote.audio>=4,<5"
    python scripts/check_diarize.py

The test suite drives speaker labels through stand-ins, because the real library
brings gigabytes of PyTorch with it. A stand-in that accepts anything hides a
renamed argument, and that happened: version 4 dropped `use_auth_token`, every
call raised, and transcripts came back in one voice with nothing red anywhere.

SIGNATURES is what the stand-ins in the tests are held to. This reads the same
signatures out of the installed library's source, without importing it, so
`--no-deps` is enough, and fails when the two differ.
"""

from __future__ import annotations

import ast
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# (file, class, function) -> its parameters, in order, without self or cls.
SIGNATURES = {
    ("core/pipeline.py", "Pipeline", "from_pretrained"): (
        "checkpoint", "revision", "hparams_file", "subfolder", "token", "cache_dir"),
    ("core/model.py", "Model", "from_pretrained"): (
        "checkpoint", "map_location", "strict", "subfolder", "revision", "token",
        "cache_dir", "**kwargs"),
    ("core/inference.py", "Inference", "__init__"): (
        "model", "window", "duration", "step", "pre_aggregation_hook",
        "skip_aggregation", "skip_conversion", "device", "batch_size"),
    ("core/inference.py", "Inference", "__call__"): ("file", "hook"),
    ("core/inference.py", "Inference", "crop"): ("file", "chunk", "hook"),
    ("pipelines/speaker_diarization.py", "SpeakerDiarization", "apply"): (
        "file", "num_speakers", "min_speakers", "max_speakers", "hook", "**kwargs"),
}
OUTPUT_FIELDS = ("speaker_diarization", "exclusive_speaker_diarization", "speaker_embeddings")
REPORTING_SWITCH = "PYANNOTE_METRICS_ENABLED"


def _class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    return next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None)


def parameters(source: str, cls: str, func: str) -> tuple[str, ...] | None:
    """The parameter names of one method, read from source. None when it is gone."""
    found = _class(ast.parse(source), cls)
    for node in found.body if found else []:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            args = node.args
            names = [a.arg for a in (*args.posonlyargs, *args.args)][1:]
            names += [a.arg for a in args.kwonlyargs]
            if args.kwarg:
                names.append(f"**{args.kwarg.arg}")
            return tuple(names)
    return None


def fields(source: str, cls: str) -> tuple[str, ...]:
    """The annotated fields of one dataclass, read from source."""
    found = _class(ast.parse(source), cls)
    return tuple(n.target.id for n in (found.body if found else [])
                 if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name))


def differences(package: Path) -> list[str]:
    """Every way the library in `package` is not what this project expects."""
    def read(name: str) -> str:
        path = package / name
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    wrong = []
    for (file, cls, func), expected in SIGNATURES.items():
        actual = parameters(read(file), cls, func)
        if actual != expected:
            wrong.append(f"{cls}.{func} takes {actual}, expected {expected}")
    actual = fields(read("pipelines/speaker_diarization.py"), "DiarizeOutput")
    if actual != OUTPUT_FIELDS:
        wrong.append(f"DiarizeOutput has {actual}, expected {OUTPUT_FIELDS}")
    if REPORTING_SWITCH not in read("telemetry/metrics.py"):
        wrong.append(f"{REPORTING_SWITCH} no longer switches usage reporting off. "
                     "Read telemetry/ before anybody processes a recording with this version.")
    return wrong


def main() -> int:
    from plaud_bridge.diarize.library import MAJOR, NEEDS

    try:
        spec = find_spec("pyannote.audio")
    except ModuleNotFoundError:
        spec = None
    if spec is None or not spec.origin:
        print(f'pyannote.audio is not installed. Run: pip install --no-deps "{NEEDS}"')
        return 1

    found = version("pyannote.audio")
    print(f"pyannote.audio {found}")
    wrong = differences(Path(spec.origin).parent)
    if found.split(".")[0] != str(MAJOR):
        wrong.insert(0, f"this project is written for version {MAJOR}")
    for line in wrong:
        print(f"FAILED: {line}")
    if not wrong:
        print("ok")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
