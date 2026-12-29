# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build recipe for the Windows desktop app.

Run on Windows (the CI does this for you):

    pyinstaller packaging/PlaudBridge.spec

It produces `dist/PlaudBridge/PlaudBridge.exe`, the window, and
`dist/PlaudBridge/plaud-bridge.exe`, the same command line `run.py` has, plus the
support files they share. Three
things have to travel with the code or the app is dead on arrival on a machine
that has never seen this project:

  1. The `config/` template -- profiles, glossary, voice packs. The app copies it
     into a per-user folder on first run.
  2. ffmpeg.exe and ffprobe.exe -- the app shells them for every audio file. The
     CI downloads a static build and drops them in `packaging/bin/` before this
     runs; if they are absent the build still succeeds and the app tells the
     person to install ffmpeg.
  3. faster-whisper's own voice detection model and the ctranslate2 native pieces,
     which PyInstaller finds via the collect helpers below.

`PlaudBridge.exe --probe` uses all three and exits 1 when one does not work. The
CI runs it on every build.

One-folder, not one-file: ctranslate2 ships native DLLs that a one-file build has
to unpack to a temp dir on every launch, which antivirus loves to quarantine. A
folder the person unzips once is slower to ship and far more reliable to run.

Speaker labels (pyannote) are left out on purpose. ADR-035 in GOVERNANCE.md has
the reasons and packaging/README.md says how to get them.
"""

import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src"))       # where collect_submodules looks

datas = [(os.path.join(ROOT, "config"), "config")]

# Bundle ffmpeg/ffprobe if the build step placed them here.
_bin = os.path.join(ROOT, "packaging", "bin")
binaries = []
if os.path.isdir(_bin):
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        p = os.path.join(_bin, exe)
        if os.path.isfile(p):
            binaries.append((p, "."))

# The voice detection model that runs before every local transcription. It is a file,
# not a module, so nothing else brings it in.
try:
    datas += collect_data_files("faster_whisper")
except Exception:
    pass

# Native libs for the local transcription model. Missing on a build without
# faster-whisper installed -- that only disables offline ASR, not the app.
for pkg in ("ctranslate2", "faster_whisper", "onnxruntime"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

hiddenimports = []
for pkg in ("faster_whisper", "ctranslate2", "plaud_bridge"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

_icon = os.path.join(ROOT, "packaging", "icon.ico")
icon = _icon if os.path.isfile(_icon) else None


def program(script, name):
    """One executable, and what it needs. Both land in the same folder."""
    a = Analysis(
        [os.path.join(ROOT, script)],
        pathex=[os.path.join(ROOT, "src")],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        hookspath=[],
        runtime_hooks=[],
        excludes=["tkinter", "pytest"],
        noarchive=False,
    )
    exe = EXE(
        PYZ(a.pure),
        a.scripts,
        [],
        exclude_binaries=True,
        name=name,
        console=True,      # the window's prints the URL and how to stop
        icon=icon,
    )
    return exe, a


window, window_needs = program("desktop_app.py", "PlaudBridge")
commands, commands_need = program("desktop_cli.py", "plaud-bridge")

coll = COLLECT(
    window,
    commands,
    window_needs.binaries,
    window_needs.datas,
    commands_need.binaries,
    commands_need.datas,
    name="PlaudBridge",
)
