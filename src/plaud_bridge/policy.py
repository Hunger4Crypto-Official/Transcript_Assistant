"""
What a stored recording's profiles say about where its words may go.

The compliance gate decides this once, for the recording itself. Everything
built later out of stored recordings -- a memory briefing, a follow-up draft, a
brief, a digest, an answer -- has to reach the same decision again from the
record, and it has to look at the whole record to do it. A recording that is
Sales Trainer and Husband at once carries two analyses of the same conversation.
Reading only the one in hand, the Sales Trainer analysis of a marital talk looks
like ordinary coaching material and goes wherever coaching material may go.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def profile_ids(record: dict[str, Any], row: dict[str, Any] | None = None) -> list[str]:
    """
    Every profile with a claim on this recording, not just the governing one.

    Locality has to be decided from all of them. A recording that is Sales
    Trainer and Husband at once is governed by Husband, but reading only the
    governing field would still be the wrong way to find that out: the gate can
    be disabled, and a row written by an older version may not carry one.
    """
    ids: list[str] = []
    for pid in (
        [str((record.get("compliance") or {}).get("governing_profile") or "")]
        + [str((row or {}).get("governing_profile") or "")]
        + [str(r.get("profile_id") or "") for r in record.get("routes") or []]
        + [str(a.get("profile_id") or "") for a in record.get("analyses") or []]
    ):
        if pid and pid not in ids:
            ids.append(pid)
    return ids


def is_personal(cfg, ids: Iterable[str]) -> bool:
    """Whether any of these profiles is kept out of combined documents."""
    return any(
        pid in cfg.profiles and cfg.profile(pid).exclude_from_combined_export for pid in ids
    )


def forbids_cloud(profile) -> bool:
    return profile.hard_local_only or not profile.allow_cloud_llm


def stays_local(cfg, record: dict[str, Any], row: dict[str, Any] | None = None) -> bool:
    """
    Whether nothing made from this recording may reach a cloud model.

    One profile saying no is enough, and so is the gate having said no when it
    looked: it also keeps a recording local when no model could classify it.
    """
    if (record.get("compliance") or {}).get("force_local_processing"):
        return True
    return any(
        forbids_cloud(cfg.profile(pid)) for pid in profile_ids(record, row) if pid in cfg.profiles
    )


def _spaced(text: str) -> str:
    """Lower case, with every run of punctuation as one space, and one at each end."""
    return f" {re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()} "


def named_for_cloud(cfg, source_name: str, asr: bool = False) -> tuple[bool, str]:
    """
    Whether the person named this file after a profile that may use the cloud.

    The one thing known about a recording that no model has read is what its
    owner called it. The profile's own name is asked for, `sales_trainer-july.mp3`,
    because its keywords are ordinary words: "close", "activity", and "next time"
    are as likely in the name of a family recording. For the profiles that may
    not use the cloud it is the other way round, and any keyword is enough.
    """
    name = _spaced(Path(source_name).stem)

    def says(*labels: str) -> bool:
        return any(_spaced(label).strip() and _spaced(label) in name for label in labels)

    permitted = None
    for profile in cfg.routable_profiles():
        allowed = not profile.hard_local_only and (
            profile.allow_cloud_asr if asr else profile.allow_cloud_llm)
        if allowed:
            if says(profile.id, profile.name):
                permitted = permitted or profile
        elif says(profile.id, profile.name, profile.short_name, *profile.keywords):
            return False, f"filename implicates '{profile.id}', which cannot use the cloud"
    if permitted is None:
        return False, "filename does not name a profile that permits the cloud"
    return True, f"filename names '{permitted.id}', which permits the cloud, and no locked profile"
