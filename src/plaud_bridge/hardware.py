"""
Which local models this computer can run.

Four of the five shipped profiles may only ever be analysed on this machine, and
the model the config names needs a workstation. So the size of the machine
decides whether the private half of this tool works at all, and that is worth
finding out before somebody downloads forty gigabytes to learn it.

The three sizes are a starting point, not a verdict. `scripts/bench.py
--extraction` scores the ones you have on the sample recordings, on this machine.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

import yaml


@dataclass(frozen=True)
class Tier:
    """One size of local setup. Sizes in GB, as ollama.com lists the download."""

    id: str
    label: str
    model: str
    whisper: str
    download_gb: float
    # Enough to hold the model, a long transcript, and everything else running.
    ram_gb: int
    vram_gb: int


TIERS = (
    Tier("8b", "Small", "llama3.1:8b", "small", 4.9, 8, 6),
    Tier("14b", "Medium", "qwen2.5:14b", "large-v3-turbo", 9.0, 24, 12),
    Tier("70b", "Large", "llama3.3:70b", "large-v3", 43.0, 64, 48),
)


@dataclass(frozen=True)
class Hardware:
    ram_gb: float = 0.0
    vram_gb: float = 0.0
    gpu: str = ""

    def runs(self, tier: Tier) -> bool:
        # A few percent under is the same machine: firmware keeps some memory
        # back, so 64 GB reads as 62.
        return self.ram_gb >= tier.ram_gb * 0.93 or self.vram_gb >= tier.vram_gb * 0.93

    def recommended(self) -> Tier:
        """The largest that fits, or the smallest there is."""
        return next((t for t in reversed(TIERS) if self.runs(t)), TIERS[0])

    def describe(self) -> str:
        parts = [f"{self.ram_gb:.0f} GB of memory" if self.ram_gb else "memory size unknown"]
        if self.vram_gb:
            parts.append(f"{self.gpu or 'a graphics card'} with {self.vram_gb:.0f} GB")
        return ", ".join(parts)


def _windows_ram() -> int:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "total", "available", "page_total", "page_available",
                "virtual_total", "virtual_available", "extended")]

    status = Status()
    status.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.total)


def _ram_bytes() -> int:
    try:
        if sys.platform.startswith("win"):
            return _windows_ram()
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 0


def _nvidia() -> tuple[float, str]:
    """(GB, name) of the largest NVIDIA card, or (0, "")."""
    tool = shutil.which("nvidia-smi")
    if not tool:
        return 0.0, ""
    try:
        out = subprocess.run(
            [tool, "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return 0.0, ""
    cards = []
    for line in out.splitlines():
        size, _, name = line.partition(",")
        if size.strip().isdigit():
            cards.append((int(size) / 1024, name.strip()))
    return max(cards, default=(0.0, ""))


def detect() -> Hardware:
    """
    What this machine has. Anything that cannot be read is reported as zero.

    An Apple chip shares one pool of memory with its graphics, so the memory
    figure already is the answer there. Other graphics cards are not asked about.
    """
    vram, gpu = _nvidia()
    return Hardware(ram_gb=_ram_bytes() / 1024 ** 3, vram_gb=vram, gpu=gpu)


def too_big(model: str, hardware: Hardware) -> Tier | None:
    """The tier this model belongs to, when this machine cannot run that tier."""
    tier = next((t for t in TIERS if t.model == model), None)
    return tier if tier and hardware.ram_gb and not hardware.runs(tier) else None


# =========================================================================
# Putting the choice in an installed config
# =========================================================================
# What Ollama and Whisper names are made of. The value is written into YAML, and
# anything else is not a model name.
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")


def with_models(text: str, llm: str, whisper: str) -> str:
    """
    A pipeline.yaml naming these local models, with nothing else changed.

    Edited a line at a time because the comments and the ordering belong to
    whoever wrote them, then checked against the parser: if anything but these
    two values came out different, it is refused rather than saved.
    """
    wanted = {("llm", "local"): llm, ("asr", "local"): whisper}
    for name in wanted.values():
        if not _MODEL_NAME.fullmatch(name):
            raise ValueError(f"'{name}' is not a model name")

    before = yaml.safe_load(text)
    section = block = ""
    out: list[str] = []
    for line in text.splitlines():
        if top := re.match(r"([A-Za-z_]+):", line):
            section, block = top.group(1), ""
        elif nested := re.match(r"  ([A-Za-z_]+):\s*(?:#.*)?$", line):
            block = nested.group(1)
        setting = re.match(r"(    model:\s*)[^#]*?(\s*#.*)?$", line)
        if setting and (section, block) in wanted:
            line = f'{setting.group(1)}"{wanted[section, block]}"{setting.group(2) or ""}'
        out.append(line)
    updated = "\n".join(out) + "\n"

    try:
        for (top_key, key), name in wanted.items():
            before[top_key][key]["model"] = name
    except (KeyError, TypeError) as exc:
        raise ValueError("pipeline.yaml has no local model settings to change") from exc
    if yaml.safe_load(updated) != before:
        raise ValueError("pipeline.yaml is laid out in a way this cannot edit safely. "
                         "Set llm.local.model and asr.local.model in it by hand.")
    return updated
