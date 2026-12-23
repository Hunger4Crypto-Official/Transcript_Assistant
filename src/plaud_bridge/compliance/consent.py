"""
Consent detection.

Scans the opening window of a transcript for an announcement that the
conversation is being recorded and that the other party agreed.

Read this carefully, because the tool cannot do this part for you:

This is a detector, not a lawyer. It tells you whether you SAID the words. It
cannot tell you whether the consent was legally sufficient in the jurisdiction
where the other party was sitting. Nevada and Florida are both in your licence
footprint and both generally require all parties to consent for telephone
communications. Texas and Arizona are generally one-party. Statutes change and
get reinterpreted.

The operational rule that makes all of this moot: announce every time, get a
verbal yes on tape, every call, every state. It costs eight seconds and removes
the entire category of risk. This detector exists to catch the times you forgot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..logging_setup import get
from ..models import Segment, Transcript

log = get("consent")

# Phrases where the producer announces recording.
_ANNOUNCE = [
    r"\brecord(?:ing|ings|ed|s)?\s+(?:this|these|those|our|the|all|every)\b",
    r"\bi'?(?:m|\s+am)?\s+record(?:ing)?\b",
    r"\bi\s+record\b",
    r"\bthis\s+(?:call|meeting|conversation)\s+is\s+being\s+recorded\b",
    r"\bbeing\s+recorded\b",
    r"\bon\s+the\s+record\b",
    r"\b(?:do\s+you\s+mind|is\s+it\s+ok(?:ay)?|any\s+objection)\b[^.?!]{0,40}\brecord",
    r"\bmind\s+if\s+i\s+record\b",
    r"\bpermission\s+to\s+record\b",
    r"\btaking\s+(?:a\s+)?record(?:ing)?\b",
    r"\bwith\s+your\s+permission\b[^.?!]{0,40}\brecord",
]

# Words that mean yes when they stand on their own. Deliberately narrow: "okay"
# alone is an acknowledgement as often as an agreement. The lookahead is what
# keeps "absolutely not" and "of course not" out of the yes column.
_YES_WORD = (
    r"(?:yes|yeah|yep|(?<!i'm )(?<!i am )(?<!you're )(?<!you )(?<!make )(?<!making )sure"
    r"|of\s+course|absolutely)(?!\s*,?\s*not\b)"
)
# Phrases that give permission whichever way round the question was asked.
_PERMISSION = (
    r"(?:that(?:'s|\s+is)\s+(?:fine|ok(?:ay)?|all\s+right|alright)|go\s+ahead|fine\s+by\s+me"
    r"|i\s+consent|i\s+agree|permission_given)"
)

# Idioms that contain a negative and mean yes. They are rewritten to a marker
# before any negative is looked for, or "no problem" would read as "no" and
# "I don't mind if you record" as "don't record".
_GRANT_IDIOMS = re.compile(
    r"\b(?:no\s+problem(?:s)?(?:\s+at\s+all)?|not\s+a\s+problem(?:\s+at\s+all)?|no\s+objections?"
    r"|(?:i|we)\s+(?:really\s+)?(?:don't|do\s+not|wouldn't|would\s+not)\s+mind(?:\s+at\s+all)?"
    r"|don't\s+mind\s+at\s+all)\b"
)

# Negatives that say nothing about whether anybody may record. Dropped before
# the objection patterns run, because those look for a negative near "record"
# and every recording goes through them now, family dinners included. The
# conditional ones are an offer to stop ("if you'd rather not, just say so"),
# which is the opposite of an objection.
_NEUTRAL = re.compile(
    r"\b(?:don't|do\s+not)\s+(?:mind|worry|forget|remember|recall|touch|break|drop|lose|delete|stop)\b"
    r"|\b(?:don't|do\s+not)\s+(?:have|need)\s+to\s+(?:consent|agree)\b"
    r"|\b(?:don't|do\s+not)\s+(?:know|think|believe)\s+(?:if\s+|whether\s+|that\s+)?"
    r"(?:it|this|that|the\s+\w+)(?:'s|\s+is)\s+(?:\w+\s+)?record(?:ing|ed)\b"
    r"|\bdon't\s+have\s+(?:a|any|the)\s+record(?:ing|ings|s)?\b"
    r"|\bif\s+you(?:'d|\s+would)?\s+(?:don't|do\s+not|rather\s+not|prefer\s+not)\b"
    r"(?:\s+(?:want|like|mind)(?:\s+me)?\b)?"
    r"|\bno\s+worries\b"
)

_NEGATIVE = r"(?:don't|do\s+not|didn't|did\s+not|won't|will\s+not|never|cannot|can't|can\s+not|not)"

# "record" as the act, not the noun: "don't break the record" and "it is not on
# my record" are not about this conversation.
_RECORD_ACT = (
    r"(?:recording|recorded|recorder"
    r"|(?<!the )(?<!a )(?<!my )(?<!your )(?<!his )(?<!her )(?<!our )(?<!their )(?<!any )"
    r"(?<!no )(?<!world )(?<!track )(?<!for )record)\b"
)

# Phrases where somebody objects. These veto everything else in the window, on
# every profile. Without them the announcement patterns match the objection
# itself -- "I really don't want this being recorded" contains "being recorded"
# -- and a sympathetic "yeah, of course" from the next speaker completes a
# consent that was in fact a refusal. That is the worst failure this module can
# have, so it is checked first and it wins.
_REFUSE = [
    rf"\b(?:don't|do\s+not|didn't\s+want|would\s+rather\s+not)\b[^.?!]{{0,40}}\b{_RECORD_ACT}",
    r"\brecord[^.?!]{0,40}\b(?:without\s+my\s+(?:consent|permission)|is\s+not\s+ok(?:ay)?|isn't\s+ok(?:ay)?)\b",
    rf"\b(?:not|isn't|ain't)\s+(?:\w+\s+)?(?:ok(?:ay)?|comfortable|happy|fine)\b[^.?!]{{0,40}}\b{_RECORD_ACT}",
    rf"\buncomfortable\b[^.?!]{{0,40}}\b{_RECORD_ACT}",
    rf"\b{_NEGATIVE}\s+(?:\w+\s+){{0,2}}(?:consent|agree)(?:ed)?\b[^.?!]{{0,40}}\brecord",
    r"\b(?:stop|quit)\s+(?:the\s+)?recording\b",
    r"\b(?:turn|switch|shut)\s+(?:the|that|your|this)\s+record(?:er|ing)\s+off\b",
    r"\b(?:turn|switch|shut)\s+off\s+(?:the|that|your|this)\s+record(?:er|ing)\b",
    r"(?:^|[.?!,;]\s*)(?:please\s+)?no\s+recording\b",
    r"\byou\s+(?:can't|cannot|can\s+not|may\s+not|shouldn't|should\s+not|mustn't|are\s+not\s+allowed\s+to)\s+record\b",
    r"\bi(?:'d|\s+would)\s+prefer\s+(?:you\s+)?(?:did\s*n't|not)\b[^.?!]{0,40}\brecord",
    r"\brather\s+you\s+did\s*n't\s+record",
    r"\b(?:don't|do\s+not)\b[^.?!]{0,40}\b(?:be(?:ing)?\s+taped|tap(?:e|ing)\s+(?:this|me|us))\b",
]

# Objections that only mean "do not record me" once recording has come up. On
# their own they are ordinary speech -- "turn it off" is what a parent says
# about a television -- and a refusal cannot be undone with a click, so they
# count only in a window where somebody has mentioned being recorded.
_REFUSE_ONCE_RAISED = [
    rf"\b{_NEGATIVE}\s+(?:\w+\s+){{0,2}}consent\b",
    r"\b(?:turn|switch|shut)\s+(?:that|it|this)\s+(?:thing\s+)?off\b",
    r"\bi\s+(?:object|refuse)\b",
    r"\bi\s+(?:really\s+)?(?:do|would)\s+mind\b",
]
_RECORDING_RAISED = re.compile(
    r"\brecord(?:ing|ed|er|s)?\b|\btap(?:ed|ing)\b|\bon\s+tape\b|\btape\s+(?:this|these|our|me|us)\b"
)

# ---- reading the reply to "I record these calls, is that okay?" -----------
#
# Whether "no" is a refusal depends on what was asked. "Is that okay?" / "No"
# is one. "Do you mind?" / "No" is not, and "Do you mind?" / "Yes" is anything
# but permission. So the question is read first and the reply second.
_ASKS_IF_OK = re.compile(
    r"\b(?:ok(?:ay)?|all\s+right|alright|fine|permission|consent|agree|comfortable|good\s+with"
    r"|(?:can|may|could)\s+(?:i|we))\b"
)
_ASKS_IF_MIND = re.compile(r"\b(?:mind|object|objections?|problem\s+with|bother)\b")

# Whether the announcer's words, or the last question in them, are still about
# recording. "Is that okay?" is; "is your wife on the policy?" is not, and a yes
# to that one is not consent to anything.
_ON_TOPIC = re.compile(
    r"\brecord(?:ing|ed|er|s)?\b|\btap(?:ed|ing)\b|\bon\s+tape\b|\bmind\s+if\b|\bnotes?\b"
    r"|\b(?:that|this|it)\s+(?:be\s+)?(?:\w+\s+)?(?:ok(?:ay)?|all\s+right|alright|fine|cool|good)\b"
    r"|\b(?:ok(?:ay)?|all\s+right|alright|fine|good|cool|comfortable)\s+with\s+(?:you|that|this|it|me)\b"
    r"|^(?:(?:so|and|is|sounds?)\s+)*(?:ok(?:ay)?|all\s+right|alright|fine|good|cool)\s*\?"
    r"|\bdo\s+(?:you|i\s+have\s+your)\s+(?:mind|consent|agree|permission)\b"
)

# A reply that opens by saying no.
_REPLY_NO = re.compile(
    r"^(?:(?:um+|uh+|oh|well|actually|hmm+|sorry|wait|but|and|honestly|look)[\s,]+)*"
    r"(?:no|nope|nah|not\s+(?:really|at\s+all|today))\b"
)
# One that says no firmly enough to be a refusal even when nobody asked.
_REPLY_FIRM_NO = re.compile(
    r"\b(?:absolutely|of\s+course|certainly|definitely)\s*,?\s*not\b"
    r"|\bno\s+(?:thanks|thank\s+you)\b"
    r"|\b(?:it|that)(?:'s|\s+is)\s+not\s+(?:\w+\s+)?(?:ok(?:ay)?|fine|all\s+right|alright)\b"
    r"|\b(?:i|we)(?:'m|'re|\s+am|\s+are)\s+not\s+(?:\w+\s+)?(?:ok(?:ay)?|comfortable|happy)\b"
)
# The unmistakable ones, which outrank any politeness around them.
_REPLY_OBJECTS = re.compile(
    rf"\b(?:i|we)\s+(?:really\s+)?{_NEGATIVE}\s+(?:\w+\s+)?(?:agree|consent|want\s+(?:that|this|it|you\s+to)"
    r"|like\s+(?:that|this))\b"
    r"|\b(?:i|we)\s+(?:disagree|decline)\b"
    r"|\brather\s+(?:not|you\s+did\s*n't)\b|\bprefer\s+(?:not|you\s+did\s*n't)\b"
    r"|(?<!\bi )(?<!\bwe )\bdon't\s*(?:$|[.,!])|\bplease\s+don't\b"
)
# Anything that leaves the answer open. Unsure is not consent.
_REPLY_UNSURE = re.compile(
    r"\bnot\s+(?:\w+\s+)?(?:sure|certain)\b|\bunsure\b|\bi\s+guess\b|\bmaybe\b|\bperhaps\b"
    r"|\bdepends\b|\b(?:don't|do\s+not)\s+(?:know|think)\b|\blet\s+me\s+think\b|\bhold\s+on\b"
    r"|\bas\s+long\s+as\b|\bonly\s+if\b|\bunless\b|\bprovided\b|\bon\s+(?:one\s+)?condition\b"
    r"|\bwhat\s+for\b|\bi\s+suppose\b|\?\s*$"
    r"|\b(?:but|except|just)\b.*(?:\b(?:not|no|never)\b|n't\b)"
)
_HAS_NEGATIVE = re.compile(
    r"\b(?:no|not|never|nope|nah|nothing|cannot|without)\b|n't\b"
)
# Once a clear yes has been said, a later sentence reopens the question only if
# it reads as a second thought or is about the recording. "Yes, that's fine. I
# am not sure what my premium is" is consent followed by the conversation.
_SECOND_THOUGHT = re.compile(
    r"^(?:actually|but|wait|no|nope|nah|not|hold\s+on|although|unless)\b"
    r"|\brecord|\bconsent\b|\bagree\b|\bcomfortable\b"
)

_ANNOUNCE_RE = [re.compile(p, re.IGNORECASE) for p in _ANNOUNCE]
_YES_WORD_RE = re.compile(rf"\b{_YES_WORD}\b")
_PERMISSION_RE = re.compile(rf"\b{_PERMISSION}\b")
_REFUSE_RE = [re.compile(p) for p in _REFUSE]
_REFUSE_ONCE_RAISED_RE = [re.compile(p) for p in _REFUSE_ONCE_RAISED]
_SENTENCE_RE = re.compile(r"[^.?!]+[.?!]*")


@dataclass
class ConsentResult:
    announced: bool = False
    agreed: bool = False
    refused: bool = False
    announce_quote: str = ""
    agree_quote: str = ""
    refusal_quote: str = ""
    timestamp: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Your announcement, an affirmative response, and nobody objecting."""
        return self.announced and self.agreed and not self.refused


def _is_owner(speaker: str, owner_label: str) -> bool:
    """
    Whether a speaker label is the owner's, by exact match.

    Exact, not substring. Speaker labels are not trustworthy identity: an
    imported VTT or SRT names its own speakers, and even diarization's labels
    are only as good as the clustering. The old test was `owner_label in
    speaker`, which let "Not Sasson", "Sasson's assistant", or a spoofed
    "Sassonx" pass as the owner -- and the one thing this decides is whose "I'm
    recording this" counts as YOU announcing it. Diarization labels the owner's
    own segments with exactly `owner_label`, so nothing legitimate is lost by
    refusing the lookalikes.
    """
    a, b = speaker.strip().lower(), owner_label.strip().lower()
    return bool(a) and bool(b) and a == b


@dataclass
class _Turn:
    """Consecutive segments from one speaker, read as one utterance."""

    speaker: str
    text: str
    segments: list[Segment]

    @property
    def verbatim(self) -> str:
        return " ".join(s.text.strip() for s in self.segments)


def _plain(text: str) -> str:
    """
    Lower case, straight apostrophes, single spaces.

    Word processors and several exporters write a typographic apostrophe, and
    every pattern here that says "don't" would silently miss one.
    """
    return " ".join(text.replace("\u2019", "'").replace("\u2018", "'").lower().split())


def _turns(window: list[Segment]) -> list[_Turn]:
    """
    Join a speaker's consecutive segments.

    The recogniser cuts segments on pauses, not on meaning, so "absolutely" and
    "not" can arrive as two of them. Read one at a time, the first is a yes.
    """
    turns: list[_Turn] = []
    for seg in window:
        text = _plain(seg.text)
        if turns and turns[-1].speaker == seg.speaker:
            turns[-1].text = f"{turns[-1].text} {text}".strip()
            turns[-1].segments.append(seg)
        else:
            turns.append(_Turn(seg.speaker, text, [seg]))
    return turns


def _clean(text: str) -> str:
    """The text with misleading negatives rewritten. See the tables above."""
    return _NEUTRAL.sub(" ", _GRANT_IDIOMS.sub("permission_given", text))


def _objects_to_recording(text: str, raised: bool) -> bool:
    """Whether this (plain) text is somebody saying do not record this."""
    cleaned = _clean(text)
    if any(rx.search(cleaned) for rx in _REFUSE_RE):
        return True
    return raised and any(rx.search(cleaned) for rx in _REFUSE_ONCE_RAISED_RE)


_AGREES, _DECLINES, _UNCLEAR = "agrees", "declines", "unclear"


def _read_reply(reply: str, question: str) -> str:
    """
    What a reply to the recording announcement amounts to.

    Three answers, not two. Anything that is neither a plain yes nor a plain no
    is `unclear`, which the caller treats as consent not given: a person who
    meant yes costs a review, and a person who meant no costs far more than that.
    """
    asks_if_mind = bool(_ASKS_IF_MIND.search(question))
    asks_if_ok = bool(_ASKS_IF_OK.search(question))

    agreed = declined = firm = unsure = False
    for match in _SENTENCE_RE.finditer(_GRANT_IDIOMS.sub("permission_given", reply)):
        sentence = match.group(0).strip(" ,;-")
        if agreed and not _SECOND_THOUGHT.search(sentence):
            continue
        if _REPLY_OBJECTS.search(sentence):
            return _DECLINES
        permission = bool(_PERMISSION_RE.search(sentence))
        yes = permission or bool(_YES_WORD_RE.search(sentence))
        if asks_if_mind:
            # "Do you mind?" turns the short answers round, and people answer it
            # both ways. "Not at all" and an outright permission are safe to
            # read; a bare yes or no is not.
            if permission or re.match(r"(?:no,?\s+)?not\s+at\s+all\b", sentence):
                yes = True
            elif yes or _HAS_NEGATIVE.search(sentence):
                yes = False
                unsure = True
        elif _REPLY_FIRM_NO.search(sentence):
            declined = firm = True
        elif _REPLY_NO.search(sentence):
            declined = True
        elif _HAS_NEGATIVE.search(sentence):
            unsure = True
        if _REPLY_UNSURE.search(sentence):
            unsure = True
        agreed = agreed or yes

    if declined and not agreed:
        # A bare "no" is a refusal only when permission was actually asked for.
        # After a flat statement it may be answering something else, so there it
        # takes a firm one -- and a question that did not ask permission ("did
        # you record the game?") cannot be refused at all.
        told = firm and not question.endswith("?")
        return _DECLINES if asks_if_ok or told else _UNCLEAR
    if agreed and not declined and not unsure:
        return _AGREES
    return _UNCLEAR


def _asked(turn: str) -> str:
    """
    The part of the announcer's turn a reply would be answering: their last
    question, or the whole turn when they did not ask one.
    """
    questions = [m.group(0).strip() for m in _SENTENCE_RE.finditer(turn)
                 if m.group(0).rstrip().endswith("?")]
    return _NEUTRAL.sub(" ", questions[-1] if questions else turn).strip()


def _refused(result: ConsentResult, seg_text: str) -> ConsentResult:
    result.refused = True
    result.agreed = False
    result.refusal_quote = seg_text.strip()[:300]
    # The note is written to the plaintext audit trail and the quarantine
    # WHY.md, so it must NOT carry the verbatim words -- for an encrypted
    # recording that would put transcript speech in the clear. The quote itself
    # lives in refusal_quote, which the caller keeps in a withheld field.
    result.notes.append(
        "someone objected to being recorded in the opening window. Consent "
        "cannot be inferred from a refusal, and the answer to a refusal is "
        "not a config change."
    )
    log.warning("refusal detected in the consent window")
    return result


def detect_consent(transcript: Transcript, window_seconds: float = 90.0,
                   owner_label: str | None = None) -> ConsentResult:
    result = ConsentResult()
    window = [s for s in transcript.segments if s.start <= window_seconds]
    if not window:
        result.notes.append("transcript has no content in the consent window")
        return result

    turns = _turns(window)

    # An objection anywhere in the window ends the question. Nothing said
    # afterwards converts a refusal into consent.
    raised = any(_RECORDING_RAISED.search(t.text) for t in turns)
    for turn in turns:
        if _objects_to_recording(turn.text, raised):
            # Quote the segment that said it when one did, rather than opening
            # with whatever else the speaker happened to say first.
            return _refused(result, next(
                (s.text for s in turn.segments
                 if _objects_to_recording(_plain(s.text), raised)),
                turn.verbatim,
            ))

    # The same question put in words the announcement patterns do not know, or by
    # somebody other than the owner, still gets its "no" heard.
    for i in range(1, len(turns)):
        asked = _asked(turns[i - 1].text)
        lately = " ".join(t.text for t in turns[max(0, i - 2):i])
        if (_ON_TOPIC.search(asked) and _ASKS_IF_OK.search(asked)
                and _RECORDING_RAISED.search(lately)
                and _read_reply(turns[i].text, asked) == _DECLINES):
            return _refused(result, turns[i].verbatim)

    # Whose announcement counts. COMPLIANCE section 2 requires that YOU announce
    # the recording; the other party stating that they are recording on their end
    # is not you obtaining their consent. Enforced only when the owner can
    # actually be identified among the speakers, because with diarization off
    # every segment carries the same placeholder label and no speaker-based rule
    # can mean anything.
    speakers = {s.speaker for s in window}
    owner_identified = bool(owner_label) and any(_is_owner(s, owner_label) for s in speakers)

    announce_idx: int | None = None
    announced_by_other = ""
    for idx, seg in enumerate(window):
        if not any(rx.search(_plain(seg.text)) for rx in _ANNOUNCE_RE):
            continue
        if owner_identified and not _is_owner(seg.speaker, owner_label or ""):
            announced_by_other = announced_by_other or seg.text.strip()[:300]
            continue
        result.announced = True
        result.announce_quote = seg.text.strip()[:300]
        result.timestamp = seg.start
        announce_idx = idx
        break

    if announce_idx is None:
        if announced_by_other:
            # No verbatim quote in the note: it reaches the plaintext audit trail.
            result.notes.append(
                f"the recording was announced by someone other than {owner_label}. "
                "That is them telling you they are "
                "recording, not you obtaining their consent."
            )
        else:
            result.notes.append("no recording announcement found in the opening window")
        return result

    if not owner_identified and owner_label:
        result.notes.append(
            f"could not confirm the announcement came from {owner_label}; no speaker "
            "in the opening window carries that label. Enable diarization or check "
            "diarization.owner_label if you want this verified."
        )

    announcer = window[announce_idx].speaker
    # Look only AFTER the announcement, only at a different speaker, and only
    # while the announcer is still talking about the recording. A "yes" to
    # whatever they asked next is an answer to that. Every reply in reach is
    # read, not just the first yes, because the person who says no may be the
    # second one to speak.
    question = ""
    unclear = False
    for turn in _turns(window[announce_idx : announce_idx + 9]):
        if turn.speaker == announcer:
            asked = _asked(turn.text)
            question = asked if _ON_TOPIC.search(asked) else ""
            continue
        if not question:
            continue
        answer = _read_reply(turn.text, question)
        if answer == _DECLINES:
            return _refused(result, turn.verbatim)
        if answer == _AGREES and not result.agreed:
            result.agreed = True
            result.agree_quote = turn.verbatim[:300]
        unclear = unclear or answer == _UNCLEAR

    if not result.agreed:
        if len({s.speaker for s in window}) <= 1:
            result.notes.append(
                "only one speaker detected; cannot confirm the other party agreed"
            )
        elif unclear:
            result.notes.append(
                "announcement found but the reply was not a clear yes, and an unclear "
                "answer is not treated as consent"
            )
        else:
            result.notes.append(
                "announcement found but no affirmative response from another speaker"
            )

    return result
