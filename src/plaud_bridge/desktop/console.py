"""
The command line, for somebody who only has the packaged app.

The window covers daily use. Enrolling a voice, exporting a redacted copy,
releasing a recording after an objection was misread, and about twenty other
things are commands, and the app's own messages name them. This is the same
`cli.main`, pointed at the app's own folder instead of a source checkout's.
"""

from __future__ import annotations

import getpass
import os
import sys

from ..cli import main as cli_main
from .bundle import use_bundled_tools
from .controller import PASSPHRASE_ENV, AppController


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows console that is not set to UTF-8 raises on the first dash.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    somebody = bool(sys.stdin and sys.stdin.isatty())
    if not argv:
        _ask_help()
        if somebody:            # double-clicked: do not vanish before it is read
            input("\nThis is the command line for Plaud Bridge. Open a terminal in this folder "
                  "and type\nplaud-bridge followed by one of the commands above. "
                  "Press Enter to close.")
        return 0

    use_bundled_tools()
    controller = AppController()
    controller.ensure_installed()
    if not any(a == "--config" or a.startswith("--config=") for a in argv):
        argv = ["--config", str(controller.config_dir), *argv]
    if somebody and not {"-h", "--help"} & set(argv) and not os.environ.get(PASSPHRASE_ENV, "").strip():
        # The app holds it for its own session only, so this one has to ask.
        controller.set_passphrase(getpass.getpass(
            "Passphrase (not shown; Enter to go on without it): "))
    return cli_main(argv)


def _ask_help() -> None:
    try:
        cli_main(["--help"])
    except SystemExit:          # argparse's way of finishing
        pass
