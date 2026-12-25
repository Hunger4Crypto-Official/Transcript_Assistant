"""
The compliance gate.

Runs after routing and before analysis, and it can stop the pipeline. Its job
is to answer three questions before any content reaches a model:

  1. Which profile governs this recording? When several match, the strictest
     one wins and its policy applies to the WHOLE file. One private sentence in
     a business meeting locks the entire recording down. That is deliberate.
     The alternative is deciding, mid-file, that half a conversation is safe to
     ship to a third party, which is not a decision software should make.

  2. Did anybody object to being recorded? That is asked of every recording,
     whichever profile it belongs to, and a yes quarantines it. A maybe is
     never consent, and where consent is not required it is reported. Then, if the
     profile requires consent on tape, was it obtained? If not, the recording
     is quarantined rather than analysed.

  3. Does processing have to stay local? If so, cloud providers are removed
     from the chain entirely rather than deprioritised.
"""

from __future__ import annotations

from ..logging_setup import get
from ..models import ComplianceVerdict, ConsentStatus, Recording
from ..policy import forbids_cloud, named_for_cloud
from .consent import READ_FIRST, detect_consent, opening
from .redact import redact_text

log = get("compliance")


class ComplianceGate:
    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(cfg.get("compliance.enabled", True))
        self.window = float(cfg.get("compliance.consent_window_seconds", 90))
        self.on_missing = cfg.get("compliance.on_missing_consent", "quarantine")
        # No wording is ever proven complete, so whoever wants to be certain reads them all.
        self.read_all = bool(cfg.get("compliance.read_every_opening", False))
        self.patterns = cfg.get("compliance.redact_patterns") or {}
        self.strictest_governs = bool(cfg.get("compliance.strictest_profile_governs", True))

    def closed_standing_gates(self, profile_ids: list[str]) -> list[str]:
        """
        The matched profiles whose standing consent flag is switched off.

        A release does not reach these. It is one person's word about one
        recording, and the flag is a statement about everybody the profile
        covers, so the two disagreeing is settled in the config, on purpose.
        """
        return [
            pid for pid in profile_ids
            if pid in self.cfg.profiles
            and self.cfg.profile(pid).consent_gate_key
            and not self.cfg.profile(pid).consent_gate_value
        ]

    def evaluate(self, rec: Recording, released: str | None = None, finished: bool = False) -> ComplianceVerdict:
        """
        The verdict on a recording. A held one always carries what was said at the start.

        Why it is held makes no difference to that. The detector knows some ways to
        object and not others, so "no announcement was found" can be an objection too,
        and only a person who has read the opening can tell.

        `finished` is a recording that went through before and is only analysed again.
        read_every_opening decides what may go through, so it does not reach that one.
        """
        verdict = self._decide(rec, released, self.read_all and not finished)
        if not verdict.allow and rec.transcript is not None:
            heard = verdict.consent_quote if verdict.consent == ConsentStatus.DETECTED else ""
            verdict.exchange = opening(rec.transcript, self.window, verdict.exchange, heard)
        return verdict

    def _decide(self, rec: Recording, released: str | None, read_all: bool) -> ComplianceVerdict:
        """
        `released` is the scope of a human release recorded against this exact
        content, or None. "consent" stands in for consent the tape does not
        hold. "words" is the same from somebody who was shown what was said and
        confirmed it, and nothing less gets past a possible objection. Only "refusal", which
        nothing but the command line can record, stands against somebody heard
        objecting.
        """
        verdict = ComplianceVerdict()

        if not self.enabled:
            verdict.warnings.append(
                "compliance gate is DISABLED in pipeline.yaml. Nothing was checked."
            )
            log.warning("compliance gate disabled by config")
            return verdict

        profile_ids = rec.profile_ids or [self.cfg.get("routing.fallback_profile", "unfiled")]

        governing = (
            self.cfg.strictest(profile_ids)
            if self.strictest_governs
            else self.cfg.profile(profile_ids[0])
        )
        verdict.governing_profile = governing.id
        verdict.governing_sensitivity = governing.sensitivity
        # The single place this is decided. Persistence and the index both read
        # it from here, so they cannot disagree about whether this recording's
        # content is safe to keep in the clear.
        #
        # Encryption at rest is a FLOOR, not a routing preference: if any matched
        # profile wants its content encrypted, the recording is encrypted --
        # exactly like force_local_processing below, and for the same reason.
        # Tying it to `governing` alone meant that with strictest_profile_governs
        # turned off, a recording co-routed to Husband but led by a work profile
        # was stored in plaintext, because the work profile happened to sort
        # first. The locality floor already ignores that flag; this one must too.
        #
        # A profile nobody ruled out counts too. It does not govern -- a coaching
        # session that says "budget" should not get a marriage's retention -- but
        # what it would protect is protected until a model has looked.
        doubts = [
            self.cfg.profile(pid) for pid in rec.routing_doubts
            if pid in self.cfg.profiles and pid not in profile_ids
        ]
        verdict.encrypt_at_rest = governing.encrypt_at_rest or any(
            self.cfg.profile(pid).encrypt_at_rest
            for pid in profile_ids
            if pid in self.cfg.profiles
        ) or any(p.encrypt_at_rest for p in doubts)

        if len(profile_ids) > 1 and self.strictest_governs:
            verdict.reasons.append(
                f"{len(profile_ids)} profiles matched; '{governing.id}' "
                f"({governing.sensitivity.value}) governs the whole recording"
            )

        # --- processing locality -----------------------------------------
        any_local_required = any(
            self.cfg.profile(pid).hard_local_only or not self.cfg.profile(pid).allow_cloud_llm
            for pid in profile_ids
            if pid in self.cfg.profiles
        )
        verdict.force_local_processing = any_local_required
        if any_local_required:
            locked = [
                pid for pid in profile_ids
                if pid in self.cfg.profiles and self.cfg.profile(pid).hard_local_only
            ]
            if locked:
                verdict.reasons.append(
                    f"local-only processing enforced by profile(s): {', '.join(locked)}"
                )
            else:
                verdict.reasons.append("local-only processing required by profile policy")
        else:
            unproven, why = self._unclassified(rec, doubts)
            verdict.force_local_processing = unproven
            # The same doubt decides both. A guess that is not good enough to send
            # the words out is not good enough to leave them readable in a file.
            verdict.encrypt_at_rest = verdict.encrypt_at_rest or unproven
            if why:
                verdict.reasons.append(why)

        # --- static consent gates (family / spousal) ----------------------
        closed = self.closed_standing_gates(profile_ids)
        if closed:
            pid = closed[0]
            verdict.allow = False
            verdict.consent = ConsentStatus.NOT_DETECTED
            verdict.reasons.append(
                f"profile '{pid}' has {self.cfg.profile(pid).consent_gate_key} set to false. "
                "Processing refused. If the people on this recording have not "
                "agreed to be recorded, the answer is not a config change."
            )
            log.error("blocked by static consent gate on profile %s", pid)
            return verdict

        # --- objections, on every profile -----------------------------------
        # Whether consent has to be RECORDED is a policy each profile sets.
        # Whether somebody who said "don't record this" is listened to is not:
        # a spouse, a trainee, or a stranger is as much a party as a client.
        needs_consent = any(
            self.cfg.profile(pid).require_consent
            for pid in profile_ids
            if pid in self.cfg.profiles
        )
        result = None
        if rec.transcript is not None:
            result = detect_consent(
                rec.transcript,
                self.window,
                owner_label=self.cfg.get("diarization.owner_label"),
                consent_needed=needs_consent,
            )
            if result.refused:
                # A refusal is categorically different from missing consent, and
                # it quarantines unconditionally -- the on_missing_consent setting
                # governs silence, not an objection. Letting a config flag wave a
                # refusal through is exactly what the consent module warns against.
                # The verbatim words go in consent_quote, which the index withholds
                # for an encrypted recording; the reason carries none of them. So
                # the recording is marked encrypted whatever its profile says: a
                # person who objected should not find their own words copied into
                # a plain file by a profile that keeps coaching notes in the clear.
                verdict.encrypt_at_rest = True
                if released == "refusal":
                    verdict.consent = ConsentStatus.ATTESTED
                    verdict.reasons.append(
                        "an objection was heard in the opening window; a person reviewed "
                        "it and released this recording from the command line"
                    )
                    return verdict
                verdict.consent = ConsentStatus.REFUSED
                verdict.consent_quote = result.refusal_quote
                verdict.allow = False
                verdict.reasons.append(
                    "QUARANTINED. A party objected to being recorded in the opening "
                    "window. A refusal is not overridden by compliance."
                    "on_missing_consent; if consent was not obtained, the answer is "
                    "not a config change."
                )
                log.warning("quarantined for an explicit recording refusal: %s",
                            rec.source_name)
                return verdict

        # --- spoken consent, where the profile requires it -----------------
        left_open = result is not None and result.left_open and released not in ("words", "refusal")
        if not needs_consent:
            verdict.consent = ConsentStatus.NOT_REQUIRED
            if left_open:
                # Not held, because it is not clear anybody objected. Not kept
                # quiet either, because nothing later would ever bring it up.
                verdict.exchange = result.exchange
                verdict.warnings.append(self._may_have_objected(rec, result))
            return verdict

        guessed = [
            r.profile_id for r in rec.routes
            if r.unconfirmed and r.profile_id in self.cfg.profiles
            and self.cfg.profile(r.profile_id).require_consent
        ]
        if guessed:
            verdict.reasons.append(
                "could not classify this with confidence: the routing model gave no "
                f"answer, and it uses the vocabulary of '{', '.join(guessed)}', so it "
                "is held to the consent rule of that profile"
            )

        if result is None:
            verdict.consent = ConsentStatus.NOT_DETECTED
            verdict.reasons.append("no transcript available to check for consent")
            verdict.allow = bool(released) or not read_all
        elif result.complete:
            verdict.consent = ConsentStatus.DETECTED
            verdict.consent_quote = result.consented
            verdict.consent_timestamp = result.timestamp
            verdict.reasons.append("consent announcement and agreement detected")
            if read_all and released not in ("words", "refusal"):
                verdict.allow = False
                verdict.reasons = [
                    *verdict.reasons[:-1], READ_FIRST,
                    "QUARANTINED. compliance.read_every_opening is true. Read what was said "
                    "at the start, then release it with: run.py release <recording_id>",
                ]
                log.warning("held to be read first: %s", rec.source_name)
        elif released and not left_open:
            verdict.consent = ConsentStatus.ATTESTED
            verdict.reasons.append(
                "no consent was detected on tape; a person reviewed this recording "
                "and affirmed that it was obtained"
            )
        else:
            verdict.consent = ConsentStatus.NOT_DETECTED
            verdict.exchange = result.exchange if left_open else ""
            verdict.reasons.extend(result.notes)
            if result.announced and not result.agreed:
                verdict.reasons.append(
                    "you announced the recording but no agreement was captured "
                    "from the other party"
                )
            if self.on_missing == "quarantine" or read_all:
                verdict.allow = False
                # The words that left it open are kept for the person who decides, in
                # the vault, for the reason a refusal's are.
                verdict.encrypt_at_rest = verdict.encrypt_at_rest or left_open
                setting = ("on_missing_consent is 'quarantine'" if self.on_missing == "quarantine"
                           else "read_every_opening is true")
                verdict.reasons.append(
                    f"QUARANTINED. compliance.{setting}. "
                    "Review the recording, confirm consent was actually obtained, "
                    "then release it with: run.py release <recording_id>"
                )
                log.warning("quarantined for missing consent: %s", rec.source_name)
            else:
                verdict.warnings.append(
                    "consent not detected; output is flagged rather than blocked "
                    "because compliance.on_missing_consent is 'flag'"
                )
                if left_open:
                    verdict.warnings.append(self._may_have_objected(rec, result))

        return verdict

    @staticmethod
    def _may_have_objected(rec: Recording, result) -> str:
        """The time and not the words: this is logged. The words are in `verdict.exchange`."""
        return (
            "somebody may have objected to being recorded, around "
            f"{result.doubtful_time}. It was not clear enough to hold, so this "
            "recording was processed. Listen to that part, and if it was an "
            f"objection, delete everything with: run.py forget {rec.id}"
        )

    def _unclassified(self, rec: Recording, doubts: list) -> tuple[bool, str]:
        """
        Whether to keep a recording local, and encrypted, because nothing could
        classify it.

        Every matched profile permits the cloud, and with no model to route it
        that match is a handful of everyday words: a marital argument that says
        "close", "activity", "training", and "next time" reads as sales coaching.
        Sending it cannot be undone and processing it here can wait, so a match
        on words alone never permits the cloud. The person naming the file after
        a profile that does is how they say so themselves.
        """
        private = [p.name for p in doubts if forbids_cloud(p)]
        if private:
            return True, (
                "local-only and encrypted: it uses words from " + ", ".join(private)
                + ", and no model ruled that out"
            )
        scored = any(r.llm_score > 0 for r in rec.routes)
        if scored and not rec.partly_unclassified:
            return False, ""
        named, _why = named_for_cloud(self.cfg, rec.source_name)
        return not named, "" if named else (
            "local-only and encrypted: matched on keywords alone, because no model could classify "
            + ("part of it" if scored else "it")
        )

    def redact_for_llm(self, text: str, profile) -> tuple[str, dict[str, int]]:
        """Return the copy of the transcript that is safe to hand to a model."""
        redacted, report = redact_text(text, self.patterns, enabled=profile.redact_before_llm)
        return redacted, report.counts

    def all_party_state_note(self) -> str:
        states = self.cfg.get("compliance.all_party_consent_states", []) or []
        return (
            "All-party consent states configured: " + ", ".join(states) + ". "
            "Verify current statutes with counsel; this list is an operational "
            "default, not legal advice."
        )
