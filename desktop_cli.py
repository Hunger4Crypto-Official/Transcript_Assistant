#!/usr/bin/env python3
"""
The second program in the packaged app: plaud-bridge.exe, the command line.

`desktop_app.py` freezes into the window and this into the commands, side by side
in one folder. All behaviour lives in `plaud_bridge.desktop.console`.
"""

from __future__ import annotations

import sys
from pathlib import Path

# In a normal checkout the package lives under src/. In a PyInstaller build the
# package is importable directly, and this line is a harmless no-op.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from plaud_bridge.desktop.console import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
