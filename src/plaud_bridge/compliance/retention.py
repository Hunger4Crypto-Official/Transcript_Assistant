"""
Retention sweeping.

Two design choices worth stating plainly:

1. Dry run is the default. A tool that deletes your recordings by surprise gets
   uninstalled, and rightly so. You see the plan, then you approve it.

2. Raw audio expires far sooner than transcripts. Audio is the liability;
   transcripts are the asset. Keeping ten years of transcripts costs you
   megabytes. Keeping ten years of audio costs you a discovery request.

When a transcript or an analysis goes, so does every copy of what it said: see
`RetentionSweeper.execute`. That needs the passphrase, because memory and saved
answers are encrypted, and without it those recordings are left whole.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..dates import FROM_NAME
from ..db import holds_words
from ..logging_setup import get

log = get("retention")


@dataclass
class RetentionItem:
    recording_id: str
    kind: str
    path: str
    expires_at: str
    exists: bool
    size_bytes: int = 0
    # Whether what was said goes with it: a transcript, an analysis, or the
    # original of a held recording, which is all a held recording ever was.
    words: bool = False
    # The day it is dated, when only its file name says so and it was already past
    # this window when it was added. A birth date in a name looks exactly like that.
    named_date: str = ""


@dataclass
class RetentionPlan:
    items: list[RetentionItem] = field(default_factory=list)
    dry_run: bool = True
    audit_rows: int = 0
    audit_cutoff: datetime | None = None
    # Swept by an earlier version, which deleted the files and kept the words.
    leftovers: list[RetentionItem] = field(default_factory=list)
    # Drafts and saved answers that quote a recording whose words are going.
    derived: list[str] = field(default_factory=list)
    # Why the words cannot be reached, when the vault will not open.
    locked: str = ""

    @property
    def total_bytes(self) -> int:
        return sum(i.size_bytes for i in self.items)

    @property
    def empty(self) -> bool:
        return not self.items and not self.audit_rows and not self.leftovers

    @property
    def losing_words(self) -> set[str]:
        return _losing_words(self.leftovers + self.items)

    def render(self) -> str:
        if self.empty:
            return "Retention sweep: nothing has expired."
        lines = [
            f"Retention sweep {'(DRY RUN, nothing deleted)' if self.dry_run else '(LIVE)'}",
            f"{len(self.items)} artifact(s), {self.total_bytes / 1_048_576:.1f} MB",
            "",
        ]
        if self.audit_rows:
            lines.append(
                f"  audit trail  {self.audit_rows} row(s) older than "
                f"{self.audit_cutoff:%Y-%m-%d}" if self.audit_cutoff else
                f"  audit trail  {self.audit_rows} row(s)"
            )
            lines.append("")
        for item in self.items:
            state = "" if item.exists else "  [already gone]"
            lines.append(f"  {item.kind:12s} {item.recording_id}  expired {item.expires_at[:10]}{state}")
            lines.append(f"               {item.path}")
            if item.named_date:
                lines.append(
                    f"               was past this when it was added: dated {item.named_date} by its "
                    "file name alone. If that is wrong, correct it in the app's Library first."
                )
        if self.leftovers:
            lines.append(
                f"  {len(_losing_words(self.leftovers))} recording(s) were swept before, by a "
                "version that kept a copy of what was said. That goes now."
            )
        if self.losing_words:
            lines += ["", f"  For {len(self.losing_words)} of these recordings, the words in the "
                          "index, in memory, and in the follow-up statuses go too."]
            lines += [f"  {'quoted in':12s} {path}" for path in self.derived]
        if self.locked:
            lines += ["", "  " + _left_locked(len(self.losing_words), self.locked)]
        if self.dry_run:
            lines.append("")
            lines.append("Re-run with --execute to delete these.")
        return "\n".join(lines)


def _losing_words(items: list[RetentionItem]) -> set[str]:
    return {i.recording_id for i in items if i.words}


def _left_locked(count: int, why: str) -> str:
    return (
        f"{count} recording(s) were left as they are, because what they said is also in "
        "memory or in saved answers, and those cannot be opened. Set the passphrase and "
        f"run this again. ({why})"
    )


class RetentionSweeper:
    def __init__(self, cfg, db):
        self.cfg = cfg
        self.db = db
        self.problems: list[str] = []
        self._cached = None
        self.enabled = bool(cfg.get("retention.enabled", True))

    def expires_at(self, kind: str, profile, created: datetime | None = None) -> datetime | None:
        """Per-profile retention wins over the pipeline default."""
        created = created or datetime.now(UTC)
        if kind in ("audio", "source"):
            # "source" is an imported transcript file. It is the same thing to
            # the person who dropped it in: the original they handed over.
            days = profile.raw_audio_days
        elif kind in ("transcript", "analysis", "markdown"):
            days = profile.transcript_days
        elif kind == "audit":
            days = profile.audit_log_days
        else:
            days = int(self.cfg.get("retention.default_transcript_days", 365))
        return created + timedelta(days=days) if days > 0 else None

    def held_until(self, profile, now: datetime | None = None) -> datetime | None:
        """
        When a held original expires, unless somebody decides about it first.

        Counted from the day it was held, not from when the conversation
        happened. This is the only copy, and a person has to have had a chance
        to listen to it: on the ordinary clock an old backlog would be due for
        deletion the moment the gate held it. Never longer than the profile
        keeps raw audio.
        """
        days = int(self.cfg.get("retention.held_days", 30))
        if days <= 0:
            return None
        if profile.raw_audio_days > 0:
            days = min(days, profile.raw_audio_days)
        return (now or datetime.now(UTC)) + timedelta(days=days)

    def plan(self, now: datetime | None = None, dry_run: bool = True) -> RetentionPlan:
        if not self.enabled:
            log.info("retention sweeping is disabled in config")
            return RetentionPlan(dry_run=dry_run)

        now = now or datetime.now(UTC)
        plan = RetentionPlan(dry_run=dry_run)
        dated: dict[str, tuple[str, str]] = {}
        for row in self.db.expired_artifacts(now):
            rid = row["recording_id"]
            if rid not in dated:
                dated[rid] = self._dated_by_name(rid)
            added, named = dated[rid]
            path = Path(row["path"])
            exists = path.exists()
            plan.items.append(
                RetentionItem(
                    recording_id=row["recording_id"],
                    kind=row["kind"],
                    path=str(path),
                    expires_at=row["expires_at"],
                    exists=exists,
                    size_bytes=path.stat().st_size if exists else 0,
                    words=holds_words(row["kind"], row["stage"]),
                    named_date=named if row["expires_at"] <= added else "",
                )
            )
        plan.leftovers = self._leftovers()
        if plan.losing_words:
            plan.locked = self._archive().locked_out()
            plan.derived = sorted({
                str(path) for rid in plan.losing_words
                for path in self._gone_with(rid)
            })

        cutoff = self.audit_cutoff(now)
        plan.audit_cutoff = cutoff
        plan.audit_rows = self.db.count_audit_before(cutoff)
        return plan

    def _dated_by_name(self, recording_id: str) -> tuple[str, str]:
        """When a recording was added, and the day its file name gives it if nothing else does."""
        payload = self.db.load(recording_id) or {}
        if payload.get("date_source") != FROM_NAME or not payload.get("recorded_at"):
            return "", ""
        day = datetime.fromisoformat(payload["recorded_at"]).astimezone()
        return str(payload.get("ingested_at") or ""), f"{day:%Y-%m-%d}"

    def execute(self, plan: RetentionPlan) -> int:
        """
        Delete what the plan lists. Returns how many files went.

        A recording is swept whole or left for next time. When its words expire,
        so does everything made out of them: the copy in the index, its entries
        in memory, its follow-up statuses, and the drafts and saved answers that
        quote it. Those go first, so a sweep that is interrupted finds the
        recording still listed and does it again. `problems` says what was left.
        """
        # The flag on the plan is the plan's own answer to "may this delete
        # things", and it has to be honoured here rather than trusted to every
        # caller. One caller forgetting the check is a caller that silently
        # deletes a decade of transcripts while showing a preview.
        if plan.dry_run:
            raise ValueError(
                "refusing to execute a dry-run plan. Build the plan with "
                "dry_run=False if you actually mean to delete these artifacts."
            )

        self.problems = []
        removed = self._sweep(plan.leftovers + plan.items)

        if plan.audit_rows:
            deleted = self.db.delete_audit_before(plan.audit_cutoff)
            log.info("retention sweep removed %d audit row(s)", deleted)

        log.info("retention sweep removed %d artifact(s)", removed)
        return removed

    def _sweep(self, items: list[RetentionItem]) -> int:
        wordy = _losing_words(items)
        locked = self._archive().locked_out() if wordy else ""
        if locked:
            self.problems.append(_left_locked(len(wordy), locked))

        removed = 0
        cleared: dict[str, bool] = {}
        for item in items:
            if item.recording_id in wordy:
                if item.recording_id not in cleared:
                    cleared[item.recording_id] = (
                        not locked and self._clear_derived(item.recording_id))
                if not cleared[item.recording_id]:
                    continue
            path = Path(item.path)
            if path.exists():
                if not self._unlink(path, item.kind, item.recording_id):
                    continue
                removed += 1
            self.db.expire(item.recording_id, item.kind)
            self.db.audit(
                "retention_delete",
                f"kind={item.kind} " + (f"expired={item.expires_at}" if item.expires_at
                                        else "finished an earlier sweep"),
                item.recording_id,
            )
        return removed

    def _archive(self):
        """One archive per sweeper, so each saved answer is opened once."""
        if self._cached is None:
            from ..archive import Archive

            self._cached = Archive(self.cfg, self.db)
        return self._cached

    def _gone_with(self, recording_id: str) -> list[Path]:
        """What quotes a recording, and any older version of it the index lost track of."""
        archive = self._archive()
        return list(dict.fromkeys(
            archive.derived_files(recording_id) + archive.unindexed_files(recording_id)))

    def _unlink(self, path: Path, kind: str, recording_id: str) -> bool:
        from ..archive import is_owned

        # The index is a file, and a file can be restored from a backup,
        # hand-edited, or written when the paths meant something else. An expiry
        # sweep that unlinks whatever it is told to is how a tool deletes
        # something that was never its business.
        if not is_owned(path, self._archive().roots):
            log.error(
                "refusing to delete %s: outside every configured data "
                "directory. Left alone; fix the index.", path,
            )
            self.db.audit("retention_refused",
                          f"kind={kind} path outside the data directory: {path}", recording_id)
            self.problems.append(f"{path} was not deleted: it is outside the data directories.")
            return False
        try:
            path.unlink()
        except OSError as exc:
            log.error("could not delete %s: %s", path, exc)
            self.problems.append(f"could not delete {path}: {exc}")
            return False
        return True

    def _clear_derived(self, recording_id: str) -> bool:
        """Remove what was made out of a recording's words. False leaves it for next time."""
        from ..archive import remove_app_digest

        archive = self._archive()
        remove_app_digest(self.cfg)
        for path in self._gone_with(recording_id):
            if not self._unlink(path, "derived", recording_id):
                return False
        failures = archive.forget_derived(recording_id)
        self.problems += failures
        return not failures

    def finish_earlier_sweeps(self) -> None:
        """
        Complete the sweeps an earlier version left half done.

        They deleted the files and kept the words in the index and in memory.
        Somebody approved those deletions when they ran them, so this asks
        nobody again. Quiet when the vault is locked: `retention` says it, and
        this runs on every pass of `watch`.
        """
        items = self._leftovers()
        if items and not self._archive().locked_out():
            self._sweep(items)

    def _leftovers(self) -> list[RetentionItem]:
        return [
            RetentionItem(recording_id=row["id"], kind=row["kind"], path=row["path"],
                          expires_at="", exists=False, words=True)
            for row in self.db.swept_but_kept() if holds_words(row["kind"], row["stage"])
        ]

    # ---- audit trail ----------------------------------------------------
    def audit_cutoff(self, now: datetime | None = None) -> datetime:
        """
        How far back the audit trail is kept.

        COMPLIANCE section 5 gives an `audit_log_days` per profile, but an audit
        row is not owned by a profile -- it records ingests, run summaries, and
        deletions of recordings that may have been removed already. Keeping the
        LONGEST window any profile asks for is the only reading that never
        deletes a record something still needs.
        """
        now = now or datetime.now(UTC)
        days = max(
            [p.audit_log_days for p in self.cfg.profiles.values() if p.audit_log_days > 0]
            or [int(self.cfg.get("retention.default_audit_days", 730))]
        )
        return now - timedelta(days=days)
