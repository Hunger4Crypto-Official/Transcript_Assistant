"""
When a recording was made.

Everything that ages a recording counts from this: how long it is kept, how old
a promise is, which week a digest puts it in. The file's own date is the weakest
evidence there is. Copying, syncing, and uploading a file all rewrite it, and a
recording from 2023 dated today starts its retention again from nothing.

One rule sorts the evidence out: a recording cannot have been made after the file
that holds it. So a name or a container that claims a later date is wrong, and of
two dates that are possible the earlier is the better one.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Where a date came from, as stored in the record and shown beside it.
FROM_NAME = "file name"
FROM_CONTAINER = "recorder"
FROM_FILE = "file date"
FROM_PERSON = "you"

# 2026-07-14, 20260714-093000, "2023-03-01 at 14.02.10". Year first only: a name
# that says 03-01-2023 could mean either of two days.
_IN_NAME = re.compile(
    r"(?<!\d)(20\d\d)([-_. ]?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])(?!\d)"
    r"(?:[ _T-]+(?:at[ _]+)?([01]\d|2[0-3])[-:._h]?([0-5]\d)(?:[-:._]?([0-5]\d))?(?!\d))?"
)
_SLACK = timedelta(days=1)      # clocks, time zones, and a recorder that rounds
_EARLIEST = datetime(2000, 1, 1, tzinfo=timezone.utc)


def from_name(name: str, file_date: datetime) -> datetime | None:
    """The date in a file name, in this computer's time zone, or None."""
    found = _IN_NAME.search(Path(name).stem)
    if not found:
        return None
    year, _sep, month, day, hour, minute, second = found.groups()
    try:
        date = datetime(int(year), int(month), int(day))
    except ValueError:
        return None             # the thirtieth of February
    if hour is not None:
        return date.replace(hour=int(hour), minute=int(minute),
                            second=int(second or 0)).astimezone(timezone.utc)
    if file_date.astimezone().date() == date.date():
        return file_date        # the same day, and the file knows the time
    return date.replace(hour=12).astimezone(timezone.utc)


def recorded_when(name: str, file_date: datetime,
                  container: datetime | None = None) -> tuple[datetime, str]:
    """The best date for a recording, and which piece of evidence it is."""
    latest, source = file_date, FROM_FILE
    if container and _EARLIEST <= container < file_date - timedelta(minutes=1):
        latest, source = container, FROM_CONTAINER
    named = from_name(name, latest)
    if named and named <= latest + _SLACK:
        return named, FROM_NAME
    return latest, source


def parse_given(text: str, now: datetime | None = None) -> datetime:
    """A date somebody typed or picked, as UTC. Raises ValueError with a sentence."""
    try:
        when = datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError("that is not a date") from exc
    try:
        when = when.astimezone(timezone.utc)
    except (OSError, OverflowError, ValueError) as exc:
        # The last day there is, or on Windows any day before 1970, which its
        # own time zone cannot be worked out for.
        raise ValueError("a recording cannot have that date") from exc
    if when > (now or datetime.now(timezone.utc)) + _SLACK:
        raise ValueError("a recording cannot have been made in the future")
    if when.year < 1900:
        raise ValueError("that date is too long ago to be right")
    return when
