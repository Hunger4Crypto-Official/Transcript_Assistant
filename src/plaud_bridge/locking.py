"""
One run at a time, across processes.

`run` on a schedule, `watch` in a terminal, and the app are three processes over
one archive. Two of them retrying the same failed recording shared its scratch
folder and its index row, so the first to finish could be overwritten by the one
that failed. The operating system drops the lock when the process holding it
ends, however it ends, so a crash never leaves one behind to clean up.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:         # pragma: no cover - Windows; the tests take this path by hand
    fcntl = None            # type: ignore[assignment]


def _take(handle) -> bool:
    try:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


@contextmanager
def run_lock(folder: Path) -> Iterator[bool]:
    """Yield whether this process now has the archive to itself. Never waits."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".run.lock", "a+b") as handle:
        yield _take(handle)
        # Closing the file is what releases it, on every platform.


def scratch_name(recording_id: str) -> str:
    """A work folder no other attempt at the same recording is using."""
    return f"{recording_id}-{os.getpid()}-{os.urandom(3).hex()}"
