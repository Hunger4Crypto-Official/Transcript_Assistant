"""
When a recording was made.

Everything that ages a recording counts from this: how long it is kept, how old
a promise is, which week a digest puts it in. The file's own date is the weakest
evidence there is. Copying, syncing, and uploading a file all rewrite it, and a
recording from 2023 dated today starts its retention again from nothing.

One rule sorts the evidence out: a recording cannot have been made after the file
that holds it. So a name or a container that claims a later date is wrong, and of
two dates that are possible the earlier is usually the better one. The exception is
a plain day in a name, long before the recorder says it ran: that is a birth date or
a policy date, and taking it for the recording's would have it deleted years early.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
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
    # Not the start of a second date: "2001-05-06 2026-12-20" was not recorded at 20:26.
    r"(?:[ _T-]+(?!20\d\d([-_. ]?)(?:0[1-9]|1[0-2])\5(?:0[1-9]|[12]\d|3[01])(?!\d))(?:at[ _]+)?([01]\d|2[0-3])[-:._h]?([0-5]\d)(?:[-:._]?([0-5]\d))?(?!\d))?"
)
# "Marcus DOB 2001-05-06": a date that says it is somebody's, and not the recording's.
_BIRTH = r"(?:dob|d\.o\.b\.?|born(?: on)?|birth ?date|date of birth)"
_BORN = re.compile(rf"(?<![a-z]){_BIRTH}[\s:_.-]*$", re.IGNORECASE)
# "2026-12-20 Born to Run" is a song.
_BORN_AFTER = re.compile(r"^[\s:_.-]*(?:dob|d\.o\.b\.?|birth ?date|date of birth|born[\s_.-]*$)(?![a-z])", re.IGNORECASE)
# People do record a birthday, so that word means a birth date only years before the file.
_BIRTHDAY = re.compile(r"(?<![a-z])birthday[\s:_.-]*$", re.IGNORECASE)
_BIRTHDAY_AFTER = re.compile(r"^[\s:_.-]*birthday(?![a-z])", re.IGNORECASE)
_YEARS_AGO = 5
_SLACK = timedelta(days=1)      # clocks, time zones, and a recorder that rounds
_ABOUT = timedelta(days=3)     # a call saved under the day before, not another year
# How a sentence names where a date came from.
IN_WORDS = {FROM_PERSON: "the date you gave"}
_EARLIEST = datetime(2000, 1, 1, tzinfo=UTC)


def _is_a_birth_date(stem: str, m: re.Match, file_date: datetime) -> bool:
    before, after = stem[:m.start()], stem[m.end():]
    if _BORN.search(before) or _BORN_AFTER.search(after):
        return True
    return file_date.year - int(m.group(1)) >= _YEARS_AGO and bool(
        _BIRTHDAY.search(before) or _BIRTHDAY_AFTER.search(after))


def _in_name(name: str, file_date: datetime) -> re.Match | None:
    """The first date in a file name that is not called a date of birth."""
    stem = Path(name).stem
    return next((m for m in _IN_NAME.finditer(stem) if not _is_a_birth_date(stem, m, file_date)), None)


def from_name(name: str, file_date: datetime) -> datetime | None:
    """The date in a file name, in this computer's time zone, or None."""
    found = _in_name(name, file_date)
    if not found:
        return None
    year, _sep, month, day, _sep2, hour, minute, second = found.groups()
    try:
        date = datetime(int(year), int(month), int(day))
    except ValueError:
        return None             # the thirtieth of February
    if hour is not None:
        return date.replace(hour=int(hour), minute=int(minute),
                            second=int(second or 0)).astimezone(UTC)
    if file_date.astimezone().date() == date.date():
        return file_date        # the same day, and the file knows the time
    return date.replace(hour=12).astimezone(UTC)


def _has_time(name: str, file_date: datetime) -> bool:
    """Whether the date in a name has a time of day, which only a recording needs."""
    found = _in_name(name, file_date)
    return bool(found and found.group(6))


def recorded_when(name: str, file_date: datetime,
                  container: datetime | None = None) -> tuple[datetime, str]:
    """The best date for a recording, and which piece of evidence it is."""
    latest, source = file_date, FROM_FILE
    if container and _EARLIEST <= container < file_date - timedelta(minutes=1):
        latest, source = container, FROM_CONTAINER
    named = from_name(name, latest)
    # A recorder that agrees with the file's own date is still a second witness to it.
    vouched = container and _EARLIEST <= container <= file_date + _SLACK
    if named and vouched and latest - named > _ABOUT and not _has_time(name, latest):
        return latest, source
    if named and named <= latest + _SLACK:
        return named, FROM_NAME
    return latest, source


def in_words(source: str) -> str:
    """Where a date came from, for the middle of a sentence."""
    return IN_WORDS.get(source) or f"from the {source}"


def parse_given(text: str, now: datetime | None = None) -> datetime:
    """A date somebody typed or picked, as UTC. Raises ValueError with a sentence."""
    try:
        when = datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError("that is not a date") from exc
    try:
        when = when.astimezone(UTC)
    except (OSError, OverflowError, ValueError) as exc:
        # The last day there is, or on Windows any day before 1970, which its
        # own time zone cannot be worked out for.
        raise ValueError("a recording cannot have that date") from exc
    if when > (now or datetime.now(UTC)) + _SLACK:
        raise ValueError("a recording cannot have been made in the future")
    if when.year < 1900:
        raise ValueError("that date is too long ago to be right")
    return when
