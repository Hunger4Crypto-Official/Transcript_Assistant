"""
Pipeline orchestrator.

Order matters and is not arbitrary:

    ingest -> prepare -> transcribe -> diarize -> correct
           -> route -> COMPLIANCE GATE -> analyse -> persist

Routing runs BEFORE the compliance gate because the gate needs to know which
profiles matched in order to decide how strictly to treat the file. That
creates a bootstrapping problem: routing itself uses an LLM. It is solved by
routing conservatively, local-only, whenever the keyword prescore shows any
signal at all for a maximum-sensitivity profile. Better to route a business
call locally than to ship a family conversation to a third party because the
router had not classified it yet.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .asr import transcribe
from .asr.base import ASRError
from .asr.confidence import Assessment, assess, prompt_warning
from .audio import AudioError, AudioPreparer
from .audio.prepare import probe_created
from .compliance import ComplianceGate, RetentionSweeper
from .compliance.consent import detect_consent, opening
from .config import Config
from .correct import apply_corrections
from .dates import FROM_PERSON, in_words, recorded_when
from .db import Database
from .diarize import diarize
from .episodes import restore_episodes, segment_episodes, transcript_for
from .locking import run_lock, scratch_name
from .logging_setup import get
from .memory import MemoryStore, carry_forward_brief
from .models import (
    ConsentStatus,
    ProfileAnalysis,
    Recording,
    RouteMatch,
    RunStats,
    Segment,
    Stage,
    Transcript,
)
from .policy import named_for_cloud
from .profiles import extract, route
from .storage import Vault, VaultError

log = get("pipeline")

# Between a sentence in `Pipeline.problems` and the words it is about.
WHAT_WAS_SAID = "\nWhat was said:\n"
WORDS_LATER = (
    "What was said at the start of {name} could not be kept to show you. Until it is, the app "
    "does not release this recording. The next run that can store the original reads it again."
)


class PipelineError(RuntimeError):
    pass


_DUE = "The original is due for deletion on "


def _due_note(until: datetime | None) -> str:
    """The line in WHY.md that says when a held original goes."""
    return (f"\n{_DUE}{until:%Y-%m-%d} if nobody decides "
            "before then. `python run.py retention` lists what is due.\n") if until else ""


@dataclass
class _Prior:
    """What an earlier run stored for the recording now being run again."""

    stage: str
    paths: set[str] = field(default_factory=set)
    kinds: set[str] = field(default_factory=set)


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.unsettled: list[Path] = []
        self.unsupported: list[Path] = []
        self.oversize: list[tuple[Path, float]] = []
        # Failed recently, and not due another try yet. See retry_wait in _run.
        self.waiting: list[Path] = []
        # One sentence per recording that did not come out the way it should
        # have, for whoever started the run. The log has the details.
        self.problems: list[str] = []
        cfg.ensure_dirs()
        self.db = Database(cfg.path("database"))
        self.vault = Vault.for_config(cfg)
        self.memory = MemoryStore(cfg)
        self._vetted_memory: set[str] = set()
        self.audio = AudioPreparer(cfg)
        self.gate = ComplianceGate(cfg)
        self.retention = RetentionSweeper(cfg, self.db)
        self.warn_at = float(cfg.get("cost.warn_usd_per_run", 2.0))
        self.halt_at = float(cfg.get("cost.halt_usd_per_run", 10.0))

    # =====================================================================
    # Discovery
    # =====================================================================
    def discover(self) -> list[Path]:
        inbox = self.cfg.path("inbox")
        audio_ext = {e.lower() for e in self.cfg.get("ingest.audio_extensions", [])}
        text_ext = {e.lower() for e in self.cfg.get("ingest.text_extensions", [])}
        allowed = audio_ext | text_ext
        max_mb = float(self.cfg.get("ingest.max_file_mb", 512))
        settle = float(self.cfg.get("ingest.settle_seconds", 5))
        now = time.time()

        archive = inbox / "_processed"

        found: list[Path] = []
        # All three are surfaced so a run that processed nothing can explain
        # itself rather than looking broken. "inbox is empty" said over a
        # directory with files in it is worse than no message at all.
        self.unsettled: list[Path] = []
        self.unsupported: list[Path] = []
        self.oversize: list[tuple[Path, float]] = []
        for path in sorted(inbox.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            # Skip the archive folder. It lives under the inbox for convenience,
            # but rescanning and rehashing every previously processed file on
            # every run wastes real time once the archive gets large.
            if archive in path.parents:
                continue
            if path.suffix.lower() not in allowed:
                log.info("skipping %s: %s is not an ingestible extension",
                         path.name, path.suffix or "(no extension)")
                self.unsupported.append(path)
                continue
            # A file still being copied in is a partial file, and its content
            # hash is what dedupe remembers forever. Under `watch` this is not
            # hypothetical: the poll lands mid-copy sooner or later.
            if settle > 0 and (now - path.stat().st_mtime) < settle:
                log.info("skipping %s: modified %.0fs ago, still settling",
                         path.name, now - path.stat().st_mtime)
                self.unsettled.append(path)
                continue
            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb > max_mb:
                log.warning("skipping %s: %.0fMB exceeds ingest.max_file_mb (%.0f)",
                            path.name, size_mb, max_mb)
                self.oversize.append((path, size_mb))
                continue
            found.append(path)
        return found

    # =====================================================================
    # Single recording
    # =====================================================================
    def _worth_running(self, existing: dict, released: str | None, retry_wait: float) -> bool:
        """
        Whether content already in the index should be run again unasked.

        Finished is finished, and held stays held until a person releases it.
        Anything else is a recording that failed, or was cut off, and skipping
        it as "already processed" is how a forgotten passphrase lost one.
        """
        if existing["stage"] == Stage.COMPLETE.value:
            return False
        if existing["stage"] == Stage.QUARANTINED.value:
            return released is not None
        if retry_wait <= 0:
            return True
        last = self.db.audit_log(recording_id=existing["id"], action="failure", limit=1)
        return not last or (
            datetime.now(UTC) - datetime.fromisoformat(last[0]["at"])
            >= timedelta(seconds=retry_wait)
        )

    def process_file(self, path: Path, stats: RunStats, force: bool = False,
                     retry_wait: float = 0.0) -> Recording:
        audio_ext = {e.lower() for e in self.cfg.get("ingest.audio_extensions", [])}
        kind = "audio" if path.suffix.lower() in audio_ext else "text"

        content_hash = Vault.fingerprint(path)
        existing = self.db.by_hash(content_hash)
        released = self.db.release_scope(content_hash)
        if (existing and not force and self.cfg.get("ingest.dedupe", True)
                and not self._worth_running(existing, released, retry_wait)):
            log.info("skipping %s: already in the index as %s (%s)",
                     path.name, existing["id"], existing["stage"])
            stats.skipped += 1
            if existing["stage"] == Stage.QUARANTINED.value:
                # The same held recording, dropped in again. A readable copy does
                # not get to sit in the inbox because it arrived twice.
                self._hold_again(self._indexed(existing["id"]), path)
            elif existing["stage"] != Stage.COMPLETE.value:
                self.waiting.append(path)
            return Recording(id=existing["id"], source_name=path.name,
                             content_hash=content_hash, stage=Stage(existing["stage"]))

        stat = path.stat()
        rec = Recording(
            source_path=str(path),
            source_name=path.name,
            content_hash=content_hash,
            size_bytes=stat.st_size,
            kind=kind,
        )
        file_date = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
        rec.recorded_at, rec.date_source = recorded_when(
            path.name, file_date,
            probe_created(path, self.audio.ffprobe) if kind == "audio" else None)
        prior: _Prior | None = None
        if existing:
            # Running it again does not make it a different file. A fresh id here
            # wrote a second quarantine folder under a new id, then failed to
            # index it because content_hash is UNIQUE -- and the log blamed a
            # concurrent process for something a flag had done. The folder that
            # survived belonged to a recording no index knew about, which is the
            # one state nothing can clean up.
            rec.id = existing["id"]
            earlier = self.db.load(rec.id) or {}
            if earlier.get("date_source") == FROM_PERSON and earlier.get("recorded_at"):
                # Somebody corrected it. The file has not learned anything since.
                rec.recorded_at = datetime.fromisoformat(earlier["recorded_at"])
                rec.date_source = FROM_PERSON
            # What the earlier run stored is noted now and removed only once this
            # one has stored something to replace it. See _retire.
            prior = self._prior_files(rec.id, existing["stage"])
        self.db.audit("ingest", f"{path.name} ({stat.st_size} bytes)", rec.id)
        log.info("processing %s (%s, %.1fMB)", path.name, kind, stat.st_size / 1_048_576)

        work_dir = self.cfg.path("work") / scratch_name(rec.id)
        stored = False
        try:
            if kind == "audio":
                self._transcribe_audio(rec, path, work_dir)
            else:
                self._load_text(rec, path)

            # Segments existing is not the same as speech existing. A file of
            # whitespace, or a byte order mark, or a stretch of zero-width
            # characters parses into segments that hold nothing, and indexing
            # that as a recording spends an LLM call to analyse silence and
            # leaves a phantom entry in every digest thereafter.
            if rec.transcript is None or not _has_speech(rec.transcript.segments):
                raise PipelineError("no transcribable content found")

            # Ask the recogniser how much of that it was guessing at, before
            # anything downstream starts treating it as fact. This stops
            # nothing: a quiet conversation in a car scores badly and is still
            # the conversation you wanted. It records the answer so a bad
            # transcript is read as a bad transcript rather than as testimony.
            # Imported text has no scores and records "unknown", which is the
            # honest answer rather than a pass it never earned.
            verdict = assess(rec.transcript.segments, self.cfg)
            rec.transcript.confidence_report = verdict.to_dict()
            if not verdict.believable:
                self.db.audit("transcript_confidence", verdict.reason[:500], rec.id)

            rec.stage = Stage.CORRECTED
            self._route(rec)
            self._gate(rec)

            if not rec.compliance.allow:
                self._quarantine(rec, path)
                stored = True
                stats.quarantined += 1
                if prior:
                    self._retire(rec, prior, path)
                return rec

            self._analyse(rec)
            self._persist(rec)
            stored = True
            self._remember(rec)

            rec.stage = Stage.COMPLETE
            stats.processed += 1
            stats.audio_seconds += rec.duration_seconds
            self._note_failed_analyses(rec, stats)

            if self.cfg.get("ingest.archive_originals", True):
                self._archive(rec, path)
            if prior:
                self._retire(rec, prior, path)
            if not prior or prior.stage != Stage.COMPLETE.value:
                self._note_already_due(rec)

        except (AudioError, ASRError, PipelineError, VaultError) as exc:
            rec.stage = Stage.FAILED
            rec.errors.append(str(exc))
            stats.failed += 1
            log.error("failed on %s: %s", path.name, exc)
            self.db.audit("failure", str(exc)[:500], rec.id)
        except Exception as exc:  # noqa: BLE001 - never lose the queue to one bad file
            rec.errors.append(f"unexpected: {exc}")
            if stored:
                # Everything it produced is saved and indexed; what went wrong is
                # the tidying up. Calling that a failed recording would ask for a
                # retry of a file that may already have left the inbox.
                log.exception("stored %s, but could not finish tidying up", path.name)
                self.problems.append(
                    f"{path.name} was stored, but tidying up after it failed: {exc}")
                self.db.audit("failure", f"after storing: {exc}"[:500], rec.id)
                return rec
            rec.stage = Stage.FAILED
            stats.failed += 1
            log.exception("unexpected failure on %s", path.name)
            self.db.audit("failure", f"unexpected: {exc}"[:500], rec.id)
        finally:
            # Every exit path counts, not just the successful one. A recording
            # that quarantined or crashed still burned the ASR and routing calls
            # that got it that far, and a guardrail that only sees successes
            # cannot stop a loop that produces nothing but failures.
            stats.cost_usd += rec.total_cost_usd
            if rec.stage != Stage.FAILED:
                self.db.upsert(rec)
            else:
                self._discard_attempt(rec)
                # A released recording that fails is an ordinary failure, to be
                # tried again. One still held stays held.
                # Read again rather than remembered: something else may have
                # finished it since this attempt began.
                stages = {prior.stage if prior else "",
                          (self.db.by_hash(rec.content_hash) or {}).get("stage", "")}
                if Stage.COMPLETE.value in stages or (
                        Stage.QUARANTINED.value in stages and not released):
                    self._keep_prior(rec)
                else:
                    self.db.upsert(rec)
                    self.problems.append(
                        f"{path.name} failed: {rec.errors[-1]} It stays in the inbox and "
                        "the next run tries it again."
                    )
            AudioPreparer.cleanup(work_dir)

        return rec

    # ---- stages ---------------------------------------------------------
    def _transcribe_audio(self, rec: Recording, path: Path, work_dir: Path,
                          opening_only: float = 0.0) -> None:
        """
        Turn audio into a corrected transcript. `opening_only` is how many seconds of it
        to read, and then never in the cloud: nobody has agreed to this recording yet.
        """
        if opening_only:
            # Half a minute more, so that a sentence begun in time is heard to its end.
            normalised, duration = self.audio.normalise(path, work_dir, opening_only + 30)
        else:
            normalised, duration = self.audio.normalise(path, work_dir)
        rec.duration_seconds = duration
        rec.stage = Stage.PREPARED

        local_only, why = ((True, "only its opening, to show what was said")
                           if opening_only else self._asr_local_only(path))
        log.info("ASR locality for %s: %s (%s)",
                 path.name, "local-only" if local_only else "cloud permitted", why)
        self.db.audit("asr_locality", f"local_only={local_only}: {why}", rec.id)

        chunks = self.audio.chunk(normalised, work_dir, duration)
        if opening_only:
            chunks = [c for c in chunks if c.start <= opening_only]
        rec.transcript = transcribe(chunks, self.cfg, self.cfg.glossary, local_only=local_only)
        rec.total_cost_usd += rec.transcript.cost_usd
        rec.stage = Stage.TRANSCRIBED

        rec.transcript.segments = diarize(normalised, rec.transcript.segments, self.cfg)
        rec.stage = Stage.DIARIZED

        rec.transcript.segments, report = apply_corrections(
            rec.transcript.segments, self.cfg.glossary
        )
        if report.total:
            self.db.audit("glossary", report.summary(), rec.id)

    def _load_text(self, rec: Recording, path: Path) -> None:
        """Accept an exported transcript directly, skipping ASR entirely."""
        # A text transcript is read whole into memory before it is parsed, so a
        # size ceiling has to come first. Without it a stray multi-gigabyte file
        # -- a log, a DB dump, the wrong thing dragged into the inbox -- is read
        # in its entirety and then split into a list proportional to its size,
        # which is a plain out-of-memory. Refuse before reading rather than after.
        max_bytes = int(self.cfg.get("ingest.max_text_bytes", 10_000_000))
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise PipelineError(f"cannot read {path.name}: {exc}") from exc
        if size > max_bytes:
            raise PipelineError(
                f"{path.name} is {size / 1_000_000:.1f} MB of text, over the "
                f"ingest.max_text_bytes ceiling of {max_bytes / 1_000_000:.1f} MB. "
                "A transcript this large is almost certainly not a transcript. "
                "Raise the limit in config if it genuinely is one."
            )
        # utf-8-sig strips the byte order mark other tools leave at the front.
        # Without it the first speaker's name carries an invisible character,
        # which is enough to stop the speaker-label heuristics recognising it —
        # and a file containing nothing but a BOM reads as one segment of
        # content that is not there.
        self._read_text(rec, path.read_bytes(), path.suffix.lower())

    def _read_text(self, rec: Recording, content: bytes, suffix: str) -> None:
        """A transcript out of the bytes of a text file, wherever they were stored."""
        raw = content.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        segments = _parse_text_transcript(raw, suffix)
        rec.transcript = Transcript(
            segments=segments,
            asr_provider="imported",
            asr_model=suffix.lstrip("."),
            duration_seconds=max((s.end for s in segments), default=0.0),
        )
        rec.duration_seconds = rec.transcript.duration_seconds
        rec.transcript.segments, _ = apply_corrections(rec.transcript.segments, self.cfg.glossary)
        rec.stage = Stage.TRANSCRIBED

    def _asr_local_only(self, path: Path) -> tuple[bool, str]:
        """
        Decide whether this file may be transcribed by a cloud provider.

        ASR runs before there is a transcript to route on, so the only thing
        available is the filename, and a filename tells you almost nothing. A
        Plaud export is called REC0042.wav whether it holds a client fact-find
        or a conversation with a child.

        So cloud ASR is opt-in per file, not opt-out: it is permitted only when
        the filename positively names a profile that allows it AND no locked
        profile is implicated at the same time. Everything else stays local.

        This is the inverse of the obvious rule, deliberately. Sending a
        business call to a local model is slow and free. Sending a family
        conversation to a third party cannot be undone.
        """
        permitted, why = named_for_cloud(self.cfg, path.name, asr=True)
        return not permitted, why if permitted else f"{why}; transcribing locally"

    def _route(self, rec: Recording) -> None:
        assert rec.transcript is not None
        # The routing call sees the whole transcript before anything is known
        # about it, so it cannot be governed by the profile it is about to
        # discover. The only sound rule is the policy every profile shares:
        # unless every routable profile permits a cloud LLM, this call is local.
        #
        # Keying it off a keyword coincidence, as this once did, meant a client
        # fact-find full of health and financial disclosures went to a cloud
        # provider whenever it happened not to mention anyone's family.
        local_only = not self.cfg.cloud_llm_permitted_by_every_profile()

        # A day is not one conversation. Cut it into episodes and route each on
        # its own, or a ten-hour recording gets classified from whatever
        # happened to land in the router's character budget.
        rec.episodes = segment_episodes(rec.transcript, self.cfg)
        cap = int(self.cfg.get("episodes.max_per_recording", 40))
        if len(rec.episodes) > cap:
            log.warning(
                "%d episodes exceeds episodes.max_per_recording (%d); routing the "
                "first %d and folding the rest into the last one",
                len(rec.episodes), cap, cap,
            )
            tail = rec.episodes[cap - 1:]
            merged = tail[0]
            for extra in tail[1:]:
                merged.segments.extend(extra.segments)
            rec.episodes = rec.episodes[: cap - 1] + [merged]

        # Confidence for the recording as a whole is the best any episode
        # managed. A single genuinely-Father episode in a work day means the day
        # contains Father material, and ADR-002 then governs the whole file.
        best: dict[str, RouteMatch] = {}
        for episode in rec.episodes:
            result = route(episode.transcript(rec.transcript), self.cfg, local_only=local_only)
            episode.routes = result.matches
            rec.total_cost_usd += result.cost_usd
            for match in result.matches:
                current = best.get(match.profile_id)
                if current is None or match.confidence > current.confidence:
                    best[match.profile_id] = match
            rec.routing_doubts += [p for p in result.doubts if p not in rec.routing_doubts]
            rec.partly_unclassified = rec.partly_unclassified or not result.classified

        rec.routes = sorted(best.values(), key=lambda m: -m.confidence)
        rec.stage = Stage.ROUTED
        self.db.audit(
            "route",
            f"{len(rec.episodes)} episode(s); "
            + ", ".join(f"{r.profile_id}={r.confidence:.2f}" for r in rec.routes),
            rec.id,
        )

    def _gate(self, rec: Recording, finished: bool = False) -> None:
        rec.compliance = self.gate.evaluate(
            rec, released=self.db.release_scope(rec.content_hash), finished=finished
        )
        detail = "; ".join(rec.compliance.reasons)[:500]
        self.db.audit(
            "compliance",
            f"allow={rec.compliance.allow} consent={rec.compliance.consent.value} :: {detail}",
            rec.id,
        )
        for warning in rec.compliance.warnings:
            log.warning("%s: %s", rec.source_name, warning)
            # Shown and not logged: the log is a plain file, and these are their words.
            said = (WHAT_WAS_SAID + rec.compliance.exchange
                    if rec.compliance.exchange and "may have objected" in warning else "")
            self.problems.append(f"{rec.source_name}: {warning}{said}")

    def _analyse(self, rec: Recording, only: set[str] | None = None) -> None:
        assert rec.transcript is not None
        # What earlier runs of this recording cost is not this run's spend.
        already_spent = rec.total_cost_usd if only is not None else 0.0

        # ADR-002. Every analysis on this recording sees the SAME transcript, so
        # every analysis is bound by the SAME policy: the governing profile's.
        # Deciding locality per profile meant a recording that matched both
        # Husband and Sales Trainer kept the Husband analysis local and then
        # handed the identical marital transcript to a cloud provider for the
        # Sales Trainer one. The gate already worked this out; the job here is
        # to obey it.
        governing = self.cfg.profile(
            rec.compliance.governing_profile or self.cfg.get("routing.fallback_profile", "unfiled")
        )
        local_only = rec.compliance.force_local_processing or governing.hard_local_only \
            or not governing.allow_cloud_llm

        for match in rec.routes:
            if match.profile_id not in self.cfg.profiles:
                continue
            if only is not None and match.profile_id not in only:
                continue
            profile = self.cfg.profile(match.profile_id)

            # Each profile is analysed from ITS OWN episodes, not from the whole
            # recording. This is what makes a full day produce a rundown per
            # profile: the Insurance Agent analysis sees the client calls and
            # nothing else, and it also keeps each call comfortably inside the
            # extraction budget instead of truncating the day at two hours.
            portion = transcript_for(match.profile_id, rec.episodes, rec.transcript)
            if not portion.segments:
                portion = rec.transcript

            body = portion.labelled_text()
            # Redaction before a cloud model is a floor, like locality and
            # encryption: if ANY matched profile wants its content redacted, the
            # text is redacted, whichever profile governs. Keying it to the
            # governing profile alone meant that with strictest_profile_governs
            # off, a redact-requiring profile could be overridden by a lead one
            # that does not, and PII would reach the model unredacted.
            redact_profile = governing
            if not governing.redact_before_llm:
                for pid in rec.profile_ids:
                    other = self.cfg.profile(pid) if pid in self.cfg.profiles else None
                    if other and other.redact_before_llm:
                        redact_profile = other
                        break
            redacted, counts = self.gate.redact_for_llm(body, redact_profile)
            for name, count in counts.items():
                rec.compliance.redactions[name] = rec.compliance.redactions.get(name, 0) + count

            # What we already know about this profile, from recordings already
            # analysed. Built from stored artifacts, so it costs no model call,
            # and it is per profile: the Husband ledger never reaches an
            # Insurance Agent prompt.
            if not local_only and profile.id not in self._vetted_memory:
                self._vetted_memory.add(profile.id)
                self.memory.drop_private(profile.id, self.db)
            prior = carry_forward_brief(self.cfg, profile.id, self.memory)
            analysis: ProfileAnalysis = extract(
                portion, profile, self.cfg, redacted, local_only=local_only, prior=prior,
                warning=prompt_warning(Assessment.from_dict(rec.transcript.confidence_report)),
            )
            rec.analyses.append(analysis)
            rec.total_cost_usd += analysis.cost_usd

            spent = rec.total_cost_usd - already_spent
            if spent > self.halt_at:
                raise PipelineError(
                    f"run cost ${spent:.2f} exceeded "
                    f"cost.halt_usd_per_run (${self.halt_at:.2f})"
                )

        rec.stage = Stage.ANALYZED

    # ---- persistence ----------------------------------------------------
    def _remember(self, rec: Recording) -> None:
        """
        Fold this recording into the per-profile memory ledgers.

        After persistence, deliberately: memory is derived from what is stored,
        so a recording that failed to persist must not be remembered as though
        it had. Nothing here can fail the run. A ledger that could not be
        written is a lost convenience, and `run.py memory --rebuild` gets it
        back from the archive.
        """
        if not self.cfg.get("memory.enabled", True):
            return
        try:
            self.memory.update_from_record(rec)
        except Exception as exc:  # noqa: BLE001 - memory is a convenience, not the product
            log.warning("could not update memory for %s: %s", rec.id, exc)

    def _note_failed_analyses(self, rec: Recording, stats: RunStats) -> None:
        """Say out loud that a stored recording has no analysis behind it."""
        failed = [a for a in rec.analyses if a.error]
        if not failed:
            return
        stats.analysis_failed += 1
        names = ", ".join(
            self.cfg.profiles[a.profile_id].name if a.profile_id in self.cfg.profiles
            else a.profile_id for a in failed
        )
        reason = " ".join(failed[0].error.split())[:300]
        self.db.audit("analysis_failed", f"{names}: {reason}"[:500], rec.id)
        self.problems.append(
            f"{rec.source_name}: the transcript is stored, but the {names} analysis failed "
            f"({reason}). Once that is fixed: run.py reanalyse {rec.id}"
        )

    def _note_already_due(self, rec: Recording) -> None:
        """
        Say so when a new recording is old enough to be deleted already.

        True of a real backlog, and just as true of a wrong date, which is why
        the date and where it came from are in the sentence.
        """
        now = datetime.now(UTC).isoformat()
        due = {"original" if a["kind"] in ("audio", "source") else a["kind"]
               for a in self.db.artifacts_for(rec.id) if a["expires_at"] and a["expires_at"] <= now}
        if not due:
            return
        when = (rec.recorded_at or rec.ingested_at).astimezone()
        self.problems.append(
            f"{rec.source_name} is dated {when:%Y-%m-%d} ({in_words(rec.date_source)}), so its "
            f"{', '.join(sorted(due))} is already past what {self._governing(rec).name} keeps, "
            "and the next retention --execute deletes it. If the date is wrong, correct it in "
            "the app's Library first."
        )

    def _prior_files(self, recording_id: str, stage: str) -> _Prior:
        """Every file and artifact row an earlier run left for this recording."""
        payload = self.db.load(recording_id) or {}
        prior = _Prior(
            stage=stage,
            paths={str(v) for v in (payload.get("artifact_paths") or {}).values()},
        )
        for art in self.db.artifacts_for(recording_id):
            prior.paths.add(art["path"])
            prior.kinds.add(art["kind"])

        processed = self.cfg.path("inbox") / "_processed"
        if processed.is_dir():
            prior.paths.update(str(p) for p in processed.glob(f"{recording_id}_*"))
        return prior

    def _retire(self, rec: Recording, prior: _Prior, in_hand: Path | None = None) -> None:
        """
        Remove an earlier run's files, now that this one has replaced them.

        Reprocessing can change where a recording is stored -- a profile change
        moves it from the plaintext outbox into the vault, a consent change
        holds it and it is never persisted at all -- and the old files do not
        move themselves. Leaving them would keep the exact plaintext copy the
        encryption existed to prevent. Doing this first, as it once did, meant a
        model outage in the middle of a --force destroyed a good transcript.

        Only files inside our own data directories are touched, and neither
        anything this run stored nor the file being processed is removed.
        """
        from .archive import Archive, is_owned, owned_roots

        archive = Archive(self.cfg, self.db, self.vault)
        roots = owned_roots(self.cfg)
        keep = {Path(p).resolve() for p in rec.artifact_paths.values()}
        if in_hand:
            keep.add(in_hand.resolve())

        removed = 0
        # An attempt before the last one can have been cut off right here.
        for p in sorted({Path(v) for v in prior.paths} | set(archive.superseded(rec.id))):
            try:
                if p.resolve() in keep:
                    continue
                if p.exists() and is_owned(p, roots):
                    p.unlink()
                    removed += 1
            except OSError as exc:
                log.warning("could not remove prior artifact %s: %s", p, exc)
                self.problems.append(
                    f"{rec.source_name}: an earlier version of it is still on disk, because it "
                    f"could not be deleted: {exc}. The next run tries again."
                )

        for kind in prior.kinds - set(rec.artifact_paths):
            self.db.drop_artifact(rec.id, kind)

        qdir = self.cfg.path("quarantine") / rec.id
        if rec.stage == Stage.QUARANTINED:
            # Held now, so everything made out of it when it was not has to go:
            # drafts, saved answers, follow-up statuses, and what it taught. A
            # release and another run make them again.
            failures = [archive.locked_out()] if archive.locked_out() else []
            for path in archive.derived_files(rec.id) if not failures else []:
                try:
                    path.unlink()
                    removed += 1
                except OSError as exc:
                    failures.append(f"{path}: {exc}")
            failures += archive.forget_derived(rec.id)
            self.problems += [
                f"{rec.source_name} is held now, but something made from it earlier could not "
                f"be removed: {why}" for why in failures
            ]
            # An unencrypted recording kept its words in the index as well.
            self.db.flush()
        elif qdir.is_dir():
            shutil.rmtree(qdir, ignore_errors=True)

        if removed:
            log.info("reprocess: cleared %d prior artifact file(s) for %s", removed, rec.id)
            self.db.audit(
                "reprocess_purge", f"removed {removed} prior artifact file(s)", rec.id
            )

    def _discard_attempt(self, rec: Recording) -> None:
        """
        Remove what a failed run wrote before it failed. _persist names are never reused.

        Its words go from the record too. They have no artifact, so no expiry,
        and the original they came from is still in the inbox.
        """
        rec.transcript, rec.analyses, rec.episodes = None, [], []
        rec.compliance.consent_quote = rec.compliance.exchange = ""
        for match in rec.routes:
            match.evidence = []
        for kind in ("transcript", "analysis"):
            path = rec.artifact_paths.pop(kind, None)
            if path:
                Path(path).unlink(missing_ok=True)

    def _keep_prior(self, rec: Recording) -> None:
        """
        A second run failed, and the first one's result still stands.

        The index row is left exactly as it was, so the money this attempt spent
        goes in the spend table instead: a failure still has to be counted.
        """
        log.error("reprocessing %s failed; the previous version was kept", rec.source_name)
        self.db.audit("reprocess_failed", "the previous version was kept", rec.id)
        self.problems.append(
            f"{rec.source_name} could not be reprocessed: {rec.errors[-1]} "
            "The previous version was kept."
        )
        if rec.total_cost_usd:
            self.db.record_spend("reprocess", rec.total_cost_usd)

    def _free_stem(self, root: Path, stem: str, extension: str = "") -> str:
        """
        A file name no earlier version of this recording is using.

        Overwriting in place would lose the previous transcript the moment the
        new one was written, before the analysis beside it had been.
        """
        name, n = stem, 1
        while any((root / f"{name}.{part}{extension}").exists()
                  for part in ("transcript.md", "analysis.json")):
            n += 1
            name = f"{stem}.{n}"
        return name

    def _persist(self, rec: Recording) -> None:
        governing = self.cfg.profile(rec.compliance.governing_profile or "unfiled")
        # Read the gate's verdict rather than re-deriving it, so this and the
        # index always agree. See models.Recording.is_encrypted.
        encrypt = rec.is_encrypted
        day = (rec.recorded_at or rec.ingested_at).strftime("%Y/%m/%d")
        stem = f"{day}/{rec.id}"

        assert rec.transcript is not None
        transcript_md = self._render_transcript(rec)
        analysis_json = rec.to_json()

        if encrypt:
            ok, why = self.vault.ready()
            if not ok:
                raise VaultError(
                    f"profile '{governing.id}' requires encryption at rest but {why}"
                )
            stem = self._free_stem(self.vault.root, stem, ".enc")
            rec.artifact_paths["transcript"] = str(
                self.vault.write(f"{stem}.transcript.md", transcript_md, rec.id)
            )
            rec.artifact_paths["analysis"] = str(
                self.vault.write(f"{stem}.analysis.json", analysis_json, rec.id)
            )
        else:
            out = self.cfg.path("outbox") / self._free_stem(self.cfg.path("outbox"), stem)
            out.parent.mkdir(parents=True, exist_ok=True)
            # Atomic, the way the vault writes are: a crash or a full disk in the
            # middle of write_text leaves a half-written transcript that reads as
            # a complete one. Write to a temp name and rename it into place, so
            # the file at the final path is always whole or absent.
            for kind, ending, text in (("transcript", "transcript.md", transcript_md),
                                       ("analysis", "analysis.json", analysis_json)):
                dest = out.parent / f"{out.name}.{ending}"
                _atomic_write_text(dest, text)
                rec.artifact_paths[kind] = str(dest)

        # The artifacts table has a foreign key onto recordings, so the parent
        # row has to exist before we can index its files. The run loop upserts
        # again at the end; this one is cheap and keeps the constraint honest.
        self.db.upsert(rec)

        # Retention runs from when the conversation happened, not from when it
        # was processed. Importing a three-year-old backlog should not restart
        # the clock on every file in it -- the whole point of the 180-day window
        # on a personal profile is how old the conversation is.
        created = rec.recorded_at or rec.ingested_at
        for kind, key in (("transcript", "transcript"), ("analysis", "analysis")):
            self.db.record_artifact(
                rec.id, kind, rec.artifact_paths[key], encrypt,
                self.retention.expires_at(kind, governing, created),
            )

    def _render_transcript(self, rec: Recording) -> str:
        assert rec.transcript is not None
        t = rec.transcript
        header = [
            f"# {rec.source_name}",
            "",
            f"- Recording ID: `{rec.id}`",
            f"- Recorded: {(rec.recorded_at or rec.ingested_at):%Y-%m-%d %H:%M} UTC",
            f"- Duration: {t.duration_seconds / 60:.1f} min",
            f"- ASR: {t.asr_provider} / {t.asr_model}",
            f"- Speakers: {', '.join(t.speakers)}",
            f"- Profiles: {', '.join(f'{r.profile_id} ({r.confidence:.2f})' for r in rec.routes)}",
            f"- Consent: {rec.compliance.consent.value}",
            f"- Governing profile: {rec.compliance.governing_profile} "
            f"({rec.compliance.governing_sensitivity.value})",
            "",
        ]
        if rec.compliance.consent_quote:
            header += ["> This was taken as consent. If it was not, delete the recording: "
                       f"`python run.py forget {rec.id}`", ">"]
            header += [f"> - {line}" for line in rec.compliance.consent_quote.splitlines()] + [""]
        header += ["---", "", "## Transcript", ""]
        return "\n".join(header) + t.labelled_text()

    def _quarantine(self, rec: Recording, path: Path) -> bool:
        """Hold a recording. False when its original could not be moved, and is still at `path`."""
        rec.stage = Stage.QUARANTINED
        kind = "audio" if rec.kind == "audio" else "source"
        until = self.retention.held_until(self._governing(rec))
        qdir = self.cfg.path("quarantine") / rec.id
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "WHY.md").write_text(
            "# Quarantined\n\n"
            f"- File: `{rec.source_name}`\n"
            f"- Recording ID: `{rec.id}`\n"
            f"- Profiles matched: {', '.join(rec.profile_ids)}\n\n"
            "## Reasons\n\n"
            + "\n".join(f"- {r}" for r in rec.compliance.reasons)
            + "\n\n## What to do\n\n"
            "1. Listen to the opening of the recording and confirm whether consent "
            "was actually obtained. It plays in the app's Library, or: `python run.py "
            f"open {rec.id} --kind {kind} --out <file>`\n"
            "2. If it was, release it: `python run.py release " + rec.id + "`. That shows "
            "what was said at the start and asks you to confirm it.\n"
            "3. If it was not, delete it: `python run.py forget " + rec.id + "`. That is "
            "the correct outcome, not an inconvenience.\n"
            + _due_note(until),
            encoding="utf-8",
        )
        log.warning("quarantined %s -> %s", rec.source_name, qdir)
        self.db.audit("quarantine", "; ".join(rec.compliance.reasons)[:500], rec.id)
        # A release that did not carry this recording past the gate is spent.
        # Left standing it would list as "already released" for ever.
        self.db.clear_release(rec.content_hash)
        # Indexed before the file moves, so an interruption leaves a held row
        # and the original still in the inbox, which the next run puts right.
        self.db.upsert(rec)
        if self._hold_original(rec, path, until):
            self._hold_words(rec, Path(rec.artifact_paths[kind]), until)
            return True
        self.problems.append(WORDS_LATER.format(name=rec.source_name))
        self.db.audit(
            "held_original_not_stored",
            f"{path.name} is held, but its original could not be stored and is still "
            "in the inbox.",
            rec.id,
        )
        return False

    def _governing(self, rec: Recording):
        return self.cfg.profile(
            rec.compliance.governing_profile or self.cfg.get("routing.fallback_profile", "unfiled")
        )

    def _indexed(self, recording_id: str) -> Recording:
        """What the index knows about a recording. Enough to file its original by."""
        return Recording.from_dict(self.db.load(recording_id) or {"id": recording_id})

    def _hold_again(self, held: Recording, path: Path) -> None:
        """
        Store an original for a recording that is already held.

        It keeps the date it has: the clock runs from the day it was held, and
        a second copy of the file is not a second hold. Without one, because an
        earlier version held it or its first copy has expired, it gets one, and
        its own page says so, which is where COMPLIANCE.md says to look.
        """
        kept = self.db.artifacts_for(held.id)
        dated = any(a["kind"] in ("audio", "source") and a["expires_at"] for a in kept)
        until = self._due(held)
        why = self.cfg.path("quarantine") / held.id / "WHY.md"
        missing = not any(a["kind"] == "exchange" and Path(a["path"]).is_file() for a in kept)
        storable = not held.is_encrypted or self.vault.ready()[0]
        failed = ""
        if missing and storable:
            held.compliance.exchange, failed = self._words_again(held, path)
        stored = self._hold_original(held, path, until)
        if failed:
            self.problems.append(
                f"What was said at the start of {held.source_name} was not kept, and could not be "
                f"read again: {failed} The app does not release it. Listen to it, then use: "
                f"run.py release {held.id}")
        elif missing and stored:
            self._hold_words(held, Path(held.artifact_paths["audio" if held.kind == "audio" else "source"]),
                             until)
        elif missing:
            self.problems.append(WORDS_LATER.format(name=held.source_name))
        if stored and until and not dated and why.is_file():
            lines = [line for line in why.read_text(encoding="utf-8").splitlines()
                     if not line.startswith(_DUE)]
            why.write_text("\n".join(lines).rstrip() + "\n" + _due_note(until), encoding="utf-8")

    def _due(self, held: Recording) -> datetime | None:
        """The day a held original goes, which is the day what was said goes too."""
        dated = [a["expires_at"] for a in self.db.artifacts_for(held.id)
                 if a["kind"] in ("audio", "source") and a["expires_at"]]
        return (datetime.fromisoformat(min(dated)) if dated
                else self.retention.held_until(self._governing(held)))

    def read_opening(self, recording_id: str, original: Path) -> tuple[str, str]:
        """
        What was said at the start of a held recording, for one that was held without it.

        (the words, why there are none): one is empty. They are stored for next time.
        """
        held = self._indexed(recording_id)
        words, why = self._words_again(held, original)
        if words and self.db.row(recording_id):
            held.compliance.exchange = words
            self._hold_words(held, original, self._due(held))
        return words, why

    def _words_again(self, held: Recording, path: Path) -> tuple[str, str]:
        """
        What was said at the start, read from the original once more, or why it cannot be.

        Nothing else of a held recording's transcript is kept, so when it could not be
        stored at the time, because the vault was locked, or an earlier version did not
        keep it, this is the only way back to it. Audio is read on this computer whatever
        its name permits, and not out of the vault: ffmpeg needs a file it can open, and a
        readable copy of a recording nobody agreed to is not made for this.
        """
        sealed = path.suffix == ".enc"
        suffix = Path(path.name.removesuffix(".enc")).suffix.lower()
        audio = suffix in {e.lower() for e in self.cfg.get("ingest.audio_extensions", [])}
        again = Recording(id=held.id, source_name=held.source_name, kind="audio" if audio else "text")
        work_dir = self.cfg.path("work") / scratch_name(held.id)
        try:
            if audio and sealed:
                return "", ("it was not kept when this was held, and reading it again would put a "
                            "readable copy of the recording on the disk.")
            if audio:
                self._transcribe_audio(again, path, work_dir, opening_only=self.gate.window)
            elif sealed:
                self._read_text(again, b"".join(self.vault.iter_plaintext(path, held.id)), suffix)
            else:
                self._load_text(again, path)
            found = detect_consent(again.transcript, self.gate.window,
                                   self.cfg.get("diarization.owner_label"), consent_needed=True)
            return opening(again.transcript, self.gate.window, found.exchange,
                           found.consented if found.complete else ""), ""
        except (AudioError, ASRError, PipelineError, VaultError, OSError) as exc:
            return "", str(exc)
        finally:
            AudioPreparer.cleanup(work_dir)

    def _hold_original(self, rec: Recording, path: Path, until: datetime | None) -> bool:
        """
        Move a held original out of the inbox, and record when it expires.

        Into the vault when any matched profile encrypts, or when somebody
        objected; otherwise beside its WHY.md. A copy used to go into the
        quarantine folder with the original left in the inbox: two readable
        copies of exactly the recordings nobody agreed to, neither of them
        indexed, so neither ever expired and `forget` missed one.
        """
        kind = "audio" if rec.kind == "audio" else "source"
        name = Path(rec.source_name or path.name).name
        qdir = self.cfg.path("quarantine") / rec.id
        try:
            if path.suffix == ".enc" and path.is_relative_to(self.vault.root):
                dest = path         # already in the vault, under this same id
            elif rec.is_encrypted:
                day = (rec.recorded_at or rec.ingested_at).strftime("%Y/%m/%d")
                dest = self.vault.write_stream(
                    f"{day}/{rec.id}.source{Path(name).suffix.lower()}", path, rec.id
                )
            else:
                qdir.mkdir(parents=True, exist_ok=True)
                dest = qdir / name
                if path != dest:
                    shutil.copy2(path, dest)
                dest.chmod(0o600)
            rec.artifact_paths[kind] = str(dest)
            self.db.set_artifact_paths(rec.id, rec.artifact_paths)
            self.db.record_artifact(rec.id, kind, str(dest), rec.is_encrypted, until)
            if path != dest:
                path.unlink()
        except (VaultError, OSError, MemoryError) as exc:
            log.error(
                "could not store the held original of %s (%s). A readable copy is still "
                "at %s.", name, exc, path,
            )
            self.problems.append(
                f"{name} is held, but its original could not be moved out of the way: {exc} "
                f"A readable copy is still at {path}."
            )
            return False
        return True

    def _hold_words(self, rec: Recording, original: Path, until: datetime | None) -> None:
        """
        Keep what was said at the start of a held recording, for whoever decides about it.

        Where the original is, and for as long: in the vault, or beside it in a file only
        this account can read. Nothing else of a held recording's transcript is kept, and
        without this the person asked to judge the words would be asked without seeing them.
        """
        day = (rec.recorded_at or rec.ingested_at).strftime("%Y/%m/%d")
        name, words = f"{rec.id}.exchange.txt", rec.compliance.exchange
        sealed = rec.is_encrypted or original.suffix == ".enc"
        try:
            if sealed:
                dest = self.vault.write(f"{day}/{name}", words, rec.id)
            else:
                dest = self.cfg.path("quarantine") / rec.id / name
                dest.touch(mode=0o600)
                dest.chmod(0o600)
                dest.write_text(words, encoding="utf-8")
        except (VaultError, OSError) as exc:
            self.problems.append(
                f"{rec.source_name} is held, but what was said at the start could not "
                f"be stored: {exc} Listen to the recording itself before you decide.")
            return
        rec.artifact_paths["exchange"] = str(dest)
        self.db.set_artifact_paths(rec.id, rec.artifact_paths)
        self.db.record_artifact(rec.id, "exchange", str(dest), sealed, until)

    def _secure_held(self) -> None:
        """
        Store held originals that an earlier version left readable and unindexed.

        Quiet when the vault is locked: that is reported once, when a recording
        is held, and not again on every pass of `watch`.
        """
        indexed = {a["recording_id"] for a in self.db.all_artifacts() if a["kind"] != "exchange"}
        for row in self.db.query(stage=Stage.QUARANTINED.value, limit=10_000):
            old = self.cfg.path("quarantine") / row["id"] / Path(row["source_name"]).name
            if row["id"] in indexed or not old.is_file():
                continue
            if row["encrypted"] and not self.vault.ready()[0]:
                continue
            self._hold_again(self._indexed(row["id"]), old)

    def _finish_replacing(self) -> None:
        """
        Remove the old versions an interrupted run did not get round to.

        A held recording whose transcript is still indexed was cut off a step
        earlier, before anything made from it was removed, so that is finished
        too. Its original is left alone here: it may be the only copy.
        """
        from .archive import Archive, is_owned, owned_roots

        roots = owned_roots(self.cfg)
        archive = Archive(self.cfg, self.db, self.vault)
        for path in archive.all_superseded():
            try:
                if is_owned(path, roots):
                    path.unlink()
                    log.info("removed %s, which a newer version had replaced", path)
            except OSError as exc:
                log.warning("could not remove %s, which a newer version replaced: %s", path, exc)

        if archive.locked_out():
            return
        words: dict[str, _Prior] = {}
        for art in self.db.all_artifacts():
            if art["kind"] in ("transcript", "analysis"):
                prior = words.setdefault(art["recording_id"], _Prior(Stage.QUARANTINED.value))
                prior.paths.add(art["path"])
                prior.kinds.add(art["kind"])
        for row in self.db.query(stage=Stage.QUARANTINED.value, limit=10_000):
            if row["id"] in words:
                self._retire(self._indexed(row["id"]), words[row["id"]])

    def _archive(self, rec: Recording, path: Path) -> None:
        """
        Move the original out of the inbox and put it under retention.

        Two things this has to do beyond moving a file. The archive is flat
        while the inbox is scanned recursively, so two `recording.wav` files in
        different subfolders would land on the same name and `shutil.move`
        would overwrite the first without an error; the recording id prefix
        makes that impossible. And the audio has to be indexed as an artifact,
        or `raw_audio_days` describes a sweep that never happens -- audio would
        be the one thing that never expires, which is exactly backwards.
        """
        governing = self._governing(rec)
        encrypt = rec.is_encrypted and bool(
            self.cfg.get("ingest.encrypt_archived_audio", True)
        )

        if encrypt:
            # The original recording is the most sensitive artifact there is --
            # it is the actual voices. Leaving it in a predictable folder in the
            # clear while the transcript derived from it sits encrypted beside
            # it made the vault theatre.
            #
            # Streamed, a chunk at a time. A day of audio is several hundred
            # megabytes and the one-shot path needs the plaintext and the
            # ciphertext resident at once, which is how encrypting your longest
            # recording became the thing that ran the machine out of memory.
            day = (rec.recorded_at or rec.ingested_at).strftime("%Y/%m/%d")
            try:
                stored = self.vault.write_stream(
                    f"{day}/{rec.id}.source{path.suffix.lower()}", path, rec.id
                )
                path.unlink()
            except (VaultError, OSError, MemoryError) as exc:
                # Do not silently fall back to leaving it in the clear. Say so.
                log.error(
                    "could not encrypt the original of %s (%s). It has been left in "
                    "the inbox unencrypted; move or delete it yourself.", path.name, exc,
                )
                self.db.audit(
                    "archive_unencrypted",
                    f"{path.name}: {exc}. Original left in the inbox in plaintext.",
                    rec.id,
                )
                return
            dest = stored
        else:
            archive = self.cfg.path("inbox") / "_processed"
            archive.mkdir(parents=True, exist_ok=True)
            # The archive is flat while the inbox is scanned recursively, so two
            # files named recording.wav in different subfolders would collide and
            # shutil.move would overwrite one without an error.
            dest = archive / f"{rec.id}_{path.name}"
            try:
                shutil.move(str(path), str(dest))
            except (OSError, shutil.Error) as exc:
                log.warning("could not archive %s: %s", path.name, exc)
                return

        # Index it whatever it was. Skipping text imports here left an encrypted
        # copy of the source in the vault that nothing pointed at and no sweep
        # would ever expire -- an orphan holding the same words as the
        # transcript. Both kinds are "the file you gave me" and both expire on
        # the raw-audio clock, which is the shorter one.
        kind = "audio" if rec.kind == "audio" else "source"
        rec.artifact_paths[kind] = str(dest)
        self.db.upsert(rec)
        self.db.record_artifact(
            rec.id, kind, str(dest), encrypt,
            self.retention.expires_at(kind, governing, rec.recorded_at or rec.ingested_at),
        )

    # =====================================================================
    # Batch
    # =====================================================================
    def run(self, force: bool = False, limit: int | None = None,
            only: Path | None = None, retry_wait: float = 0.0) -> RunStats:
        """Process the inbox, unless another process already is. See _run."""
        with run_lock(self.cfg.path("work")) as alone:
            if not alone:
                return self._busy()
            return self._run(force, limit, only, retry_wait)

    def _busy(self) -> RunStats:
        log.info("another run is in progress; leaving this one to it")
        self.problems.append(
            "Another run is already in progress, so this one did nothing. Try again when "
            "it has finished.")
        return RunStats(busy=True)

    def _run(self, force: bool, limit: int | None, only: Path | None,
             retry_wait: float) -> RunStats:
        """
        Process the inbox.

        `only` narrows it to one file. `retry_wait` is how many seconds to leave
        a recording that failed before trying it again unasked: nothing when a
        person started this, a while under `watch`, where a file that can never
        succeed would otherwise be paid for on every pass.
        """
        stats = RunStats()
        self._secure_held()
        self._finish_replacing()
        self.retention.finish_earlier_sweeps()
        files = [only] if only else self.discover()
        if limit:
            files = files[:limit]

        if not files:
            skipped = len(self.unsettled) + len(self.unsupported) + len(self.oversize)
            if skipped:
                log.info("nothing to process in %s: %d file(s) present but skipped",
                         self.cfg.path("inbox"), skipped)
            else:
                log.info("inbox is empty: %s", self.cfg.path("inbox"))
            return stats

        log.info("found %d file(s) to process", len(files))
        warned = False
        for path in files:
            self.process_file(path, stats, force=force, retry_wait=retry_wait)
            if not warned and stats.cost_usd > self.warn_at:
                log.warning("run cost has passed $%.2f (warn threshold)", self.warn_at)
                warned = True
            if stats.cost_usd > self.halt_at:
                log.error("halting: run cost $%.2f exceeded $%.2f",
                          stats.cost_usd, self.halt_at)
                break

        self.db.audit("run_complete", stats.summary())
        log.info("run complete: %s", stats.summary())
        return stats

    def reanalyse(self, recording_ids: list[str] | None = None) -> RunStats:
        """Redo analyses, unless another process is working. See _reanalyse."""
        with run_lock(self.cfg.path("work")) as alone:
            return self._reanalyse(recording_ids) if alone else self._busy()

    def _reanalyse(self, recording_ids: list[str] | None) -> RunStats:
        """
        Run the analysis again from the stored transcript.

        With no ids, everything whose analysis failed. The original is not
        needed and nothing is transcribed again. Where some profiles succeeded
        and others did not, only the failures are asked again, and an answer
        already held is never replaced by an error.
        """
        stats = RunStats()
        ids = self.db.failed_analyses() if recording_ids is None else recording_ids
        for recording_id in ids:
            self._reanalyse_one(recording_id, stats)
            if stats.cost_usd > self.halt_at:
                log.error("halting: re-analysis cost $%.2f exceeded $%.2f",
                          stats.cost_usd, self.halt_at)
                self.problems.append("Stopped: cost.halt_usd_per_run was reached.")
                break
        return stats

    def _reanalyse_one(self, recording_id: str, stats: RunStats) -> None:
        from .archive import Archive

        payload = self.db.load(recording_id) or {}
        name = str(payload.get("source_name") or recording_id)

        def give_up(why: str) -> None:
            stats.failed += 1
            log.error("could not re-analyse %s: %s", name, why)
            self.problems.append(f"{name} was not re-analysed: {why}")

        if payload.get("stage") != Stage.COMPLETE.value:
            give_up("it is not a finished recording.")
            return
        record = Archive(self.cfg, self.db, self.vault).full_record(
            {"id": recording_id, "payload_json": json.dumps(payload), "stage": payload["stage"]}
        )
        if record is None:
            give_up("its transcript could not be opened. Is the passphrase set?")
            return

        rec = Recording.from_dict(record)
        if rec.transcript is None or not _has_speech(rec.transcript.segments):
            give_up("no transcript is stored for it.")
            return
        rec.episodes = restore_episodes(record.get("episodes") or [], rec.transcript)
        # The stored record was written before the original was archived, so the
        # index is the one that knows where everything is.
        rec.artifact_paths = dict(payload.get("artifact_paths") or {})
        prior = self._prior_files(rec.id, payload["stage"])

        before, redactions = rec.analyses, rec.compliance.redactions
        cost_before = rec.total_cost_usd
        # Asked again rather than remembered. A standing consent flag may have
        # been switched off since, and an objection may be recognised now that
        # was missed then. It has gone through already, though, so reading every
        # opening first is not asked of it: there is nothing held to release.
        self._gate(rec, finished=True)
        if not rec.compliance.allow:
            original = next((Path(p) for p in (rec.artifact_paths.get("audio"),
                                               rec.artifact_paths.get("source"))
                             if p and Path(p).is_file()), None)
            if rec.compliance.consent is ConsentStatus.REFUSED and original:
                ready, why = self.vault.ready()
                if not ready:
                    # Holding it means encrypting the original and clearing what
                    # was made from it, and neither can be done. Half of that is
                    # worse than none.
                    give_up("a party objected to being recorded, but it cannot be held while "
                            f"the vault is locked: {why} It is still stored, searchable, and "
                            "in memory. Set the passphrase and run it again, or delete it: "
                            f"run.py forget {rec.id}")
                    return
                self._hold_finished(rec, original, prior)
                stats.quarantined += 1
                return
            # Without the original there would be nothing left to listen to, and
            # a missing yes or a switched-off flag is not somebody objecting. So
            # it stays, and the person is told that it does.
            # `release` is for what is held, and nothing here is.
            give_up("the consent gate would hold it today. "
                    + rec.compliance.reasons[-1].split(" Review the recording")[0]
                    + " It is still stored, searchable, and in memory. To read how it starts and "
                    "decide again, put the original in the inbox and run with --force. To delete "
                    f"it: run.py forget {rec.id}")
            return

        wanted = {a.profile_id for a in before if a.error} or set(rec.profile_ids)
        stored = False
        try:
            rec.analyses = []
            self._analyse(rec, only=wanted)
            fresh = {a.profile_id: a for a in rec.analyses}
            if all(a.error for a in fresh.values()):
                stats.analysis_failed += 1
                reason = next((a.error for a in fresh.values()), "no matching profile exists")
                self.problems.append(f"{name}: the analysis failed again. {reason}")
                self.db.audit("analysis_failed", f"re-analysis: {reason}"[:500], rec.id)
            else:
                kept = [a for a in before
                        if a.profile_id not in fresh or fresh[a.profile_id].error]
                rec.analyses = kept + [a for a in rec.analyses if not a.error]
                # The same text was redacted the first time, and counted then.
                rec.compliance.redactions = redactions or rec.compliance.redactions
                rec.stage = Stage.COMPLETE
                self._persist(rec)
                stored = True
                self._remember(rec)
                self._retire(rec, prior)
                stats.processed += 1
                self.db.audit("reanalyse", ", ".join(
                    pid for pid, a in fresh.items() if not a.error), rec.id)
                self._note_failed_analyses(rec, stats)
        except Exception as exc:  # noqa: BLE001 - one bad recording must not end the batch
            if not stored:
                rec.artifact_paths = {k: v for k, v in rec.artifact_paths.items()
                                      if v not in prior.paths}
                self._discard_attempt(rec)
            give_up(str(exc))
        finally:
            spent = rec.total_cost_usd - cost_before
            stats.cost_usd += spent
            if spent and not stored:
                self.db.record_spend("reanalyse", spent)

    def _hold_finished(self, rec: Recording, original: Path, prior: _Prior) -> None:
        """
        Hold a finished recording that turns out to contain an objection.

        It ends up exactly as if it had been held the first time: the original
        kept, encrypted, with a date on it, and nothing made from it. If the
        objection was misread, `release` and the next run make the rest again.
        """
        rec.analyses, rec.artifact_paths = [], {}
        if not self._quarantine(rec, original):
            # Still where it was, and the only copy there is. It stays in the
            # index with a date, or nothing would play it or ever delete it.
            kind = "audio" if rec.kind == "audio" else "source"
            rec.artifact_paths[kind] = str(original)
            self.db.set_artifact_paths(rec.id, rec.artifact_paths)
            self.db.record_artifact(rec.id, kind, str(original), original.suffix == ".enc",
                                    self.retention.held_until(self._governing(rec)))
        self._retire(rec, prior)
        self.problems.append(
            f"{rec.source_name} is now held: a party objected to being recorded, which an "
            "earlier version of this check had missed. Its transcript, analysis, and everything "
            f"made from them are deleted; the original is kept until you decide. Listen to it, "
            f"then run.py forget {rec.id}, or run.py release {rec.id} if it was misread."
        )

    def close(self) -> None:
        self.db.close()


# =========================================================================
# Text transcript import
# =========================================================================
_STAMP_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
# The second alternative admits a label with nothing after it ("Marcus:" on a
# line of its own -- a speaker change an exporter emitted without words). It
# used to fall through as literal text credited to SPEAKER, so the archive
# held an utterance whose words were somebody's name. Deliberately narrow:
# "Re:invoice" and other no-space forms still do not read as speech.
_SPEAKER_RE = re.compile(
    r"^(?P<speaker>[A-Za-z][\w .'\-]{0,30}?):(?:\s+(?P<text>\S.*)|\s*)$"
)
_TS_PREFIX_RE = re.compile(r"^\[(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]\s*(?P<rest>.*)$")

# Words that start sentences and are followed by a colon often enough to be
# mistaken for speaker labels. Without this list, "Well: I told him no." loses
# the word "Well" and invents a speaker called Well, who then appears in the
# transcript header and the digest as if they had been in the room.
_NOT_A_SPEAKER = frozenset({
    "a", "actually", "also", "and", "answer", "as", "aside", "but", "caution",
    "conclusion", "context", "correction", "edit", "error", "example", "finally",
    "first", "however", "http", "https", "idea", "in", "issue", "look", "meaning",
    "n b", "nb", "no", "note", "notes", "now", "ok", "okay", "p s", "problem",
    "ps", "question", "re", "reason", "recap", "remember", "reminder", "result",
    "right", "second", "see", "so", "solution", "source", "summary", "then",
    "third", "tip", "to", "topic", "update", "warning", "well", "yes",
})

WORDS_PER_SECOND = 2.6

# Characters that occupy a string without being speech: byte order marks,
# zero-width joiners and spaces, and the various invisible formatting marks
# that survive a copy-paste out of a word processor.
INVISIBLE = "﻿​‌‍⁠­￼�"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text so the file at `path` is always whole or absent, never partial."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _has_speech(segments) -> bool:
    """
    Whether a parsed transcript holds anything anyone actually said.

    Segments can exist and still be empty: a file of whitespace or invisible
    characters parses into shapes that carry no text. Treating those as a
    recording spends an LLM call on silence and puts a phantom entry in every
    digest from then on.
    """
    return any((s.text or "").strip().strip(INVISIBLE).strip() for s in segments)


def _speaker_split(line: str) -> tuple[str, str] | None:
    """Return (speaker, text) if this line plausibly carries a speaker label."""
    match = _SPEAKER_RE.match(line.strip())
    if not match:
        return None
    speaker = match.group("speaker").strip()
    text = match.group("text") or ""      # None when the label stands alone
    # "See https://example.com/x" is a URL, not See speaking.
    if "//" in text[:2] or "://" in line:
        return None
    if speaker.lower() in _NOT_A_SPEAKER or len(speaker.split()) > 4:
        return None
    return speaker, text.strip()


def _confirmed_speakers(lines: list[str]) -> set[str]:
    """
    Decide which candidate labels are really speakers.

    Two signals, either of which is enough: the label appears on more than one
    line, which a stray "Note:" almost never does, or it reads like a name.
    Guessing per-line was what let single occurrences through.
    """
    counts: dict[str, int] = {}
    for line in lines:
        split = _speaker_split(line)
        if split:
            counts[split[0]] = counts.get(split[0], 0) + 1

    confirmed = set()
    for speaker, count in counts.items():
        looks_like_a_name = all(w[:1].isupper() for w in speaker.split() if w)
        if count > 1 or looks_like_a_name:
            confirmed.add(speaker)
    return confirmed


# WebVTT allows hourless timestamps and either separator for milliseconds,
# because Zoom writes 00:04.000 where Teams writes 00:00:04.000 and at least
# one exporter in the wild uses the SRT comma.
_VTT_STAMP_RE = re.compile(
    r"(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[.,](\d{3})\s*-->\s*"
    r"(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[.,](\d{3})"
)
# <v Marcus Reed>, <v.loud Marcus>, case-insensitive because exporters vary.
_VTT_VOICE_RE = re.compile(r"<v(?:\.[^ >]*)?\s+(?P<name>[^>]+)>", re.IGNORECASE)
# Everything else in angle brackets: </v>, <c>, <i>, inline <00:00:01.000> cues.
_VTT_TAG_RE = re.compile(r"</?[^>]*>")


def _vtt_seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0


def _parse_vtt(raw: str) -> list[Segment]:
    """
    Parse WebVTT, the format every meeting tool actually exports.

    Zoom, Teams, Fireflies, tl;dv, and YouTube all hand you .vtt, so accepting
    it is the difference between "works with your recorder" and "works with
    everything that records". Two things distinguish it from SRT beyond the
    header: cue text may carry markup, and Teams wraps each utterance in a
    <v Speaker Name> voice tag.

    The voice tag is treated as authoritative. It is the meeting platform
    stating who spoke -- from its own per-participant audio channels -- not a
    heuristic guessing from a "Name:" prefix. That attribution flows through
    unchanged, which means a Teams export arrives with named speakers without
    diarization, enrollment, or any model at all.
    """
    bodies: list[tuple[float, float, str | None, str]] = []

    for block in re.split(r"\n\s*\n", raw.lstrip("\ufeff").strip()):
        lines = block.strip().splitlines()
        if not lines:
            continue
        # Header and non-cue blocks. NOTE and STYLE bodies can contain almost
        # anything, including things that look like cues, so the whole block
        # goes rather than its individual lines.
        if lines[0].split(" ")[0] in ("WEBVTT", "NOTE", "STYLE", "REGION"):
            continue

        stamp_at, match = None, None
        for index, line in enumerate(lines):
            match = _VTT_STAMP_RE.search(line)
            if match:
                stamp_at = index
                break
        if stamp_at is None or match is None:
            continue
        g = match.groups()
        start = _vtt_seconds(g[0], g[1], g[2], g[3])
        end = _vtt_seconds(g[4], g[5], g[6], g[7])

        # Text is whatever follows the timestamp line. Taking "lines after the
        # stamp" rather than "lines that are not stamps" is what drops the
        # optional cue identifier, which may be a bare number or any string.
        text = " ".join(ln.strip() for ln in lines[stamp_at + 1:]).strip()
        if not text:
            continue

        voices = list(_VTT_VOICE_RE.finditer(text))
        if voices:
            # A cue can carry several voices; each becomes its own segment so
            # a two-person exchange inside one cue does not merge into one
            # speaker's mouth.
            for index, voice in enumerate(voices):
                until = voices[index + 1].start() if index + 1 < len(voices) else len(text)
                spoken = _VTT_TAG_RE.sub("", text[voice.end():until]).strip()
                if spoken:
                    bodies.append((start, end, voice.group("name").strip(), spoken))
        else:
            spoken = _VTT_TAG_RE.sub("", text).strip()
            if spoken:
                bodies.append((start, end, None, spoken))

    # Cues without a voice tag still get the "Name: text" heuristic, under the
    # same confirmation rules as SRT, so an Otter export is not worse off for
    # having been converted to VTT somewhere along the way.
    confirmed = _confirmed_speakers([b[3] for b in bodies if b[2] is None])
    segments: list[Segment] = []
    for start, end, stated, text in bodies:
        if stated is not None:
            segments.append(Segment(start, end, text, stated))
            continue
        speaker = "SPEAKER"
        split = _speaker_split(text)
        if split and split[0] in confirmed:
            speaker, text = split
        segments.append(Segment(start, end, text, speaker))
    return segments


def _parse_text_transcript(raw: str, suffix: str) -> list[Segment]:
    """
    Parse a transcript exported by whatever tool made it.

    SRT and VTT give real timestamps. Plain text does not, so we synthesise a
    rough timeline at an average speaking rate. Those timestamps are
    approximations and are labelled as such; do not quote them as evidence of
    when something was said.
    """
    segments: list[Segment] = []

    if suffix == ".vtt":
        return _parse_vtt(raw)

    if suffix == ".srt":
        blocks = re.split(r"\n\s*\n", raw.strip())

        bodies: list[tuple[float, float, str]] = []
        for block in blocks:
            match = _STAMP_RE.search(block)
            if not match:
                continue
            g = [int(x) for x in match.groups()]
            start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
            end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0

            lines = block.splitlines()
            # The cue index is the first line and only the first line. Dropping
            # every numeric line instead deletes real content: a caption reading
            # "1035" or a dollar figure on a line of its own vanishes entirely.
            if lines and lines[0].strip().isdigit():
                lines = lines[1:]
            lines = [ln for ln in lines if not _STAMP_RE.search(ln)]

            text = " ".join(ln.strip() for ln in lines).strip()
            if text:
                bodies.append((start, end, text))

        confirmed = _confirmed_speakers([b[2] for b in bodies])
        for start, end, text in bodies:
            speaker = "SPEAKER"
            split = _speaker_split(text)
            if split and split[0] in confirmed:
                speaker, text = split
            segments.append(Segment(start, end, text, speaker))
        return segments

    # Plain text / markdown. Honour "Speaker: text" and "[00:12] Speaker:" forms.
    raw_lines = [ln.strip() for ln in raw.splitlines()]
    bodies_txt: list[tuple[float | None, str]] = []
    for line in raw_lines:
        if not line or line.startswith("#"):
            continue
        stamped: float | None = None
        prefix = _TS_PREFIX_RE.match(line)
        if prefix:
            parts = [int(p) for p in prefix.group("ts").split(":")]
            stamped = (
                parts[0] * 60 + parts[1] if len(parts) == 2
                else parts[0] * 3600 + parts[1] * 60 + parts[2]
            )
            line = prefix.group("rest").strip()
        if line:
            bodies_txt.append((stamped, line))

    confirmed = _confirmed_speakers([b[1] for b in bodies_txt])
    cursor = 0.0
    for stamped, line in bodies_txt:
        speaker = "SPEAKER"
        text = line
        split = _speaker_split(line)
        if split and split[0] in confirmed:
            speaker, text = split
        if not text:
            continue
        # An explicit timestamp moves the clock forward, never backward. The
        # synthesised durations routinely overshoot the next real stamp, and
        # letting that rewind the cursor produced segments starting before the
        # previous one ended -- which renders out of order and hands the consent
        # detector an incoherent opening window.
        if stamped is not None:
            cursor = max(cursor, float(stamped))
        duration = max(1.0, len(text.split()) / WORDS_PER_SECOND)
        segments.append(Segment(cursor, cursor + duration, text, speaker))
        cursor += duration

    segments.sort(key=lambda s: (s.start, s.end))
    return segments
