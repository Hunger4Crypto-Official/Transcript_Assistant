"""
Retention sweeping.

Two design choices worth stating plainly:

1. Dry run is the default. A tool that deletes your recordings by surprise gets
   uninstalled, and rightly so. You see the plan, then you approve it.

2. Raw audio expires far sooner than transcripts. Audio is the liability;
   transcripts are the asset. Keeping ten years of transcripts costs you
   megabytes. Keeping ten years of audio costs you a discovery request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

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


@dataclass
class RetentionPlan:
    items: list[RetentionItem] = field(default_factory=list)
    dry_run: bool = True
    audit_rows: int = 0
    audit_cutoff: datetime | None = None

    @property
    def total_bytes(self) -> int:
        return sum(i.size_bytes for i in self.items)

    @property
    def empty(self) -> bool:
        return not self.items and not self.audit_rows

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
        if self.dry_run:
            lines.append("")
            lines.append("Re-run with --execute to delete these.")
        return "\n".join(lines)


class RetentionSweeper:
    def __init__(self, cfg, db):
        self.cfg = cfg
        self.db = db
        self.enabled = bool(cfg.get("retention.enabled", True))

    def expires_at(self, kind: str, profile, created: datetime | None = None) -> datetime | None:
        """Per-profile retention wins over the pipeline default."""
        created = created or datetime.now(timezone.utc)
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
        return (now or datetime.now(timezone.utc)) + timedelta(days=days)

    def plan(self, now: datetime | None = None, dry_run: bool = True) -> RetentionPlan:
        if not self.enabled:
            log.info("retention sweeping is disabled in config")
            return RetentionPlan(dry_run=dry_run)

        now = now or datetime.now(timezone.utc)
        plan = RetentionPlan(dry_run=dry_run)
        for row in self.db.expired_artifacts(now):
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
                )
            )

        cutoff = self.audit_cutoff(now)
        plan.audit_cutoff = cutoff
        plan.audit_rows = self.db.count_audit_before(cutoff)
        return plan

    def execute(self, plan: RetentionPlan) -> int:
        # The flag on the plan is the plan's own answer to "may this delete
        # things", and it has to be honoured here rather than trusted to every
        # caller. One caller forgetting the check is a caller that silently
        # deletes a decade of transcripts while showing a preview.
        if plan.dry_run:
            raise ValueError(
                "refusing to execute a dry-run plan. Build the plan with "
                "dry_run=False if you actually mean to delete these artifacts."
            )

        from ..archive import is_owned, owned_roots

        roots = owned_roots(self.cfg)
        removed = 0
        for item in plan.items:
            path = Path(item.path)
            if path.exists():
                # The index is a file, and a file can be restored from a backup,
                # hand-edited, or written when the paths meant something else.
                # An expiry sweep that unlinks whatever it is told to is how a
                # tool deletes something that was never its business.
                if not is_owned(path, roots):
                    log.error(
                        "refusing to delete %s: outside every configured data "
                        "directory. Left alone; fix the index.", path,
                    )
                    self.db.audit(
                        "retention_refused",
                        f"kind={item.kind} path outside the data directory: {path}",
                        item.recording_id,
                    )
                    continue
                try:
                    path.unlink()
                    removed += 1
                except OSError as exc:
                    log.error("could not delete %s: %s", path, exc)
                    continue
            self.db.drop_artifact(item.recording_id, item.kind)
            self.db.audit(
                "retention_delete",
                f"kind={item.kind} expired={item.expires_at}",
                item.recording_id,
            )

        if plan.audit_rows:
            deleted = self.db.delete_audit_before(plan.audit_cutoff)
            log.info("retention sweep removed %d audit row(s)", deleted)

        log.info("retention sweep removed %d artifact(s)", removed)
        return removed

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
        now = now or datetime.now(timezone.utc)
        days = max(
            [p.audit_log_days for p in self.cfg.profiles.values() if p.audit_log_days > 0]
            or [int(self.cfg.get("retention.default_audit_days", 730))]
        )
        return now - timedelta(days=days)
