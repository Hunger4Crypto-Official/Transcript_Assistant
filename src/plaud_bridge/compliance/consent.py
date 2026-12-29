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

What each sentence means is decided in `phrases.py`. This module decides who
said it, to whom, and what the exchange adds up to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

from ..logging_setup import get
from ..models import Segment, Transcript, format_stamp
from . import phrases

log = get("consent")

# In the reasons of every hold a possible objection caused, and of no other.
MAY_BE_AN_OBJECTION = "may be an objection to being recorded"
# The whole reason of a hold that nothing but compliance.read_every_opening caused.
READ_FIRST = "consent was heard, and you asked to read every client call first"


@dataclass
class ConsentResult:
    announced: bool = False
    agreed: bool = False
    refused: bool = False
    # Something in the window may be an objection and could not be read as one.
    # Never consent, never a refusal, and never kept from the person: see gate.py.
    doubtful: bool = False
    doubtful_at: float | None = None
    # The recording came up, and what was said back is not a reply this knows to be
    # fine. Nothing in it reads as an objection either, so a person has to say.
    unread: bool = False
    # Every exchange behind the two above, with who said it and when. Their words:
    # it is withheld wherever the transcript is.
    exchange: str = ""
    # The question and the answer that were taken as consent, with who said them. Shown
    # with the transcript, because this can be wrong about them and a person can see it.
    consented: str = ""
    agree_quote: str = ""
    refusal_quote: str = ""
    timestamp: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def doubtful_time(self) -> str:
        """Where to start listening, as m:ss."""
        at = int(self.doubtful_at or 0)
        return f"{at // 60}:{at % 60:02d}"

    @property
    def left_open(self) -> bool:
        """Whether a person has to read what was said before anything is decided."""
        return self.doubtful or self.unread

    @property
    def complete(self) -> bool:
        """Your announcement, an affirmative response, and nobody objecting."""
        return self.announced and self.agreed and not self.refused and not self.left_open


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
    # What was said, with "my Plaud" and "the mic" put as the recorder they are.
    text: str
    segments: list[Segment]
    # The same without that. Only this can be an announcement.
    plain: str = ""

    @property
    def verbatim(self) -> str:
        return " ".join(s.text.strip() for s in self.segments)


def _turns(window: list[Segment], owner: str = "", consent_needed: bool = False) -> list[_Turn]:
    """
    Join a speaker's consecutive segments.

    The recogniser cuts segments on pauses, not on meaning, so "absolutely" and
    "not" can arrive as two of them. Read one at a time, the first is a yes.
    """
    turns: list[_Turn] = []
    things: set[str] = set()
    for seg in window:
        if not (turns and turns[-1].speaker == seg.speaker):
            turns.append(_Turn(seg.speaker, "", []))
        turns[-1].segments.append(seg)
    identified = any(_is_owner(t.speaker, owner) for t in turns)
    for turn in turns:
        turn.plain = phrases.normalise(turn.verbatim)
        # "Can I record the video?" is about this call when the person with the recorder
        # asks it, and about a recital when their child does.
        turn.text = phrases.in_other_words(turn.plain, footage=not identified or _is_owner(turn.speaker, owner))
        # Once somebody has asked to record this class, "this class" is this recording.
        things.update(phrases.recorded_here(turn.text))
        turn.text = phrases.as_this(turn.text, things)
        if not identified or _is_owner(turn.speaker, owner):
            things.update(phrases.asked_to_record(turn.text, consent_needed))
    return turns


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


def _note(result: ConsentResult, turn: _Turn) -> None:
    """Remember where the first thing to listen to is."""
    at = turn.segments[0].start
    result.doubtful_at = at if result.doubtful_at is None else min(at, result.doubtful_at)


def _quoted(turns: list[_Turn], open_turns: list[_Turn]) -> str:
    """What was said in each of these turns, and what it was said to."""
    return _lines(turns, [t for i, turn in enumerate(turns) if any(turn is o for o in open_turns)
                          for t in turns[max(0, i - 1):i + 1]])


def _lines(turns: list[_Turn], shown: list[_Turn]) -> str:
    """These turns, in the order they were said, with who said each and when."""
    return "\n".join(_line(turn.segments[0].start, turn.speaker, turn.verbatim)
                     for turn in turns if any(turn is s for s in shown))


def _line(at: float, speaker: str, text: str) -> str:
    return f"{format_stamp(at)} {speaker}: {' '.join(text.split())}"


_NO_WORDS, _ALL_OF_IT = "No words were heard", "Everything said"


def is_whole_opening(words: str) -> bool:
    """Whether these are from `opening`, and not the one exchange an earlier version kept."""
    return words.startswith(_NO_WORDS) or f"{_ALL_OF_IT} in the first" in words


def opening(transcript: Transcript, window_seconds: float, exchange: str = "", consented: str = "") -> str:
    """
    Everything said in the opening window, for whoever decides about a held recording.

    Not only what this module made something of. An objection in words it does not know
    looks to it like an ordinary call, and a person reading it sees the objection.
    `exchange` is the part that may be one, and comes first. `consented` is what was taken
    as the yes, where there is nothing against it.
    """
    span = f"in the first {window_seconds:g} seconds"
    said = [s for s in transcript.segments if any(c.isalnum() for c in s.text)]
    heard = [s for s in said if s.start <= window_seconds]
    if not heard:
        later = f" The first ones come at {format_stamp(said[0].start)}." if said else ""
        return f"{_NO_WORDS} {span}.{later} Listen to the start of the recording before you decide."
    everything = f"{_ALL_OF_IT} {span}:\n" + "\n".join(
        _line(s.start, s.speaker, s.text) for s in heard)
    first = f"This may be an objection:\n{exchange}\n\n" if exchange else (
        f"This was taken as the yes:\n{consented}\n\n" if consented else "")
    return first + everything


def _answer(turn: _Turn, ask: phrases.Ask, names: frozenset[str], settled: bool,
            interrupted: bool) -> str:
    """What this turn says back to a question about recording, if anything."""
    objects = phrases.objects(turn.text) and not (settled and phrases.names_something_else(turn.text))
    if ask.kind == phrases.NOTED and not settled and phrases.allows_it(turn.text, names):
        return phrases.AGREES  # "Hold on." "Sure." "Okay, I'm back. Yes, you can record."
    if settled or ask.kind == phrases.NOTED:
        # They have said yes and the talk goes on. Only a change of heart counts.
        return phrases.UNSURE if objects else phrases.NO_ANSWER
    answer = phrases.read_reply(turn.text, ask, names)
    if answer == phrases.DECLINES and (ask.guessed or not objects and (
            interrupted or ask.kind in (phrases.LOOSE, phrases.WARY))):
        # A bare no, and it is not certain that recording is what it is about.
        return phrases.UNSURE
    if answer == phrases.DECLINES and ask.kind in (phrases.TOLD, phrases.WARY) and phrases.only_examples(turn.text):
        # Told, not asked: "If they say no, I turn it off" is a trainee's answer to something else.
        return phrases.UNSURE
    if answer == phrases.AGREES and (interrupted or ask.kind == phrases.LOOSE):
        return phrases.UNCLEAR
    return answer


def _may_settle(ask: phrases.Ask, asking: _Turn, checking: bool, stands: str, turn: _Turn,
                names: frozenset[str]) -> bool:
    """
    Whether a yes is one to being recorded, given what the same person said about it last.

    "Are you sure?" and "all good?" confirm the last thing they said, so a yes to one counts
    only when that was a yes. "Is that okay?" may be about their hesitation as well. A
    question that asks to record, or a yes that says so, stands by itself, unless it asked
    for a part: all of it was recorded.
    """
    if phrases.asks_for_a_part(asking.text):
        return False
    if stands == phrases.AGREES or phrases.allows_it(turn.text, names):
        return True
    if checking:
        return False
    if ask.names_it:
        return stands == phrases.UNCLEAR or ask.kind in (phrases.OKAY, phrases.MIND)
    return stands == phrases.UNCLEAR and phrases.points(asking.text)


@dataclass
class _Exchange:
    """Everything the people in the window said back about being recorded."""

    refused_by: _Turn | None = None
    # Who left it open, and where. A clear yes from the same person settles it.
    unsure: dict[str, _Turn] = field(default_factory=dict)
    # The last thing each person said to the owner's announcement.
    answers: dict[str, str] = field(default_factory=dict)
    # The turn with the last clear yes from each. It settles what they said before it
    # and nothing they say after.
    agreed_at: dict[str, int] = field(default_factory=dict)
    # Each of those that was not a yes, after what it was said to.
    not_yes: list[tuple[_Turn, _Turn]] = field(default_factory=list)
    # Each of those that was, the same way.
    yes: list[tuple[_Turn, _Turn]] = field(default_factory=list)
    agree_quote: str = ""


def _listen(turns: list[_Turn], names: frozenset[str], announced_at: int | None,
            owner: str = "", consent_needed: bool = False) -> _Exchange:
    """
    Walk the turns, matching each reply to the question it answers.

    A no is heard whoever asked. A yes counts only when the owner's
    announcement is what it answers.
    """
    heard = _Exchange()
    announcer = turns[announced_at].speaker if announced_at is not None else None
    ask, asker = phrases.Ask(phrases.ELSEWHERE), ""
    asking = turns[0]
    settled: set[str] = set()
    # What each person last said about it: AGREES, UNCLEAR, or UNSURE from the moment they
    # took a yes back or hesitated.
    stands: dict[str, str] = {}
    interrupted = strayed = seconded = maybe_a_name = checking = plainly = False
    for i, turn in enumerate(turns):
        who = turn.speaker
        if ask.kind == phrases.WARY and _is_owner(who, owner):
            pass  # The owner has nothing to object to in their own recording.
        elif ask.kind and who != asker:
            answer = _answer(turn, ask, names, who in settled, interrupted)
            if seconded and phrases.seconds(turn.text):
                answer = phrases.AGREES
            if maybe_a_name:
                # "And Marcus?" asks again, and "and dental?" does not. A no may be about either.
                # Where it does not even sound like the question, it takes a no to be one.
                against = phrases.turns_it_down(turn.text) and answer != phrases.AGREES or plainly and answer in (
                    phrases.DECLINES, phrases.UNSURE)
                answer = phrases.UNSURE if against and not phrases.is_about_cover(turn.text) and not (
                    ask.kind == phrases.MIND and phrases.nobody_minds(turn.text)) and not (
                        phrases.nothing_to_add(asking.text, turn.text)) else phrases.NO_ANSWER
            if answer == phrases.AGREES and not _may_settle(
                    ask, asking, checking, stands.get(who, phrases.AGREES), turn, names):
                answer = phrases.UNSURE
            if answer == phrases.DECLINES:
                heard.refused_by = turn
                return heard
            if answer != phrases.NO_ANSWER:
                # "Is it just for you?" asks before it answers.
                asks = answer == phrases.UNSURE and turn.text.endswith("?") and not phrases.objects(turn.text)
                stands[who] = phrases.UNCLEAR if asks else answer
            if answer == phrases.UNSURE:
                heard.unsure.setdefault(who, turn)
            if answer == phrases.AGREES:
                settled.add(who)
                heard.unsure.pop(who, None)
            seconded = answer == phrases.AGREES
            to_owner = asker == announcer and announced_at is not None and i > announced_at
            if ask.kind == phrases.WARY and ask.no_is_fine and who in heard.agreed_at and answer == phrases.UNCLEAR and phrases.says_no(turn.text):
                to_owner = False  # "Yes." "Is it the recording?" "No." Their yes is as it was.
            if to_owner and answer != phrases.NO_ANSWER:
                heard.answers[who] = answer
                if answer != phrases.AGREES:
                    heard.not_yes.append((asking, turn))
                if answer == phrases.AGREES:
                    heard.agreed_at[who] = i
                    heard.yes.append((asking, turn))
                    heard.agree_quote = heard.agree_quote or turn.verbatim[:300]
            # Whoever speaks next may be answering them instead.
            interrupted = turn.text.endswith("?") and answer != phrases.AGREES
            strayed = strayed or not phrases.stays_on_recording(turn.text, names)

        if heard.agreed_at.get(who, i) < i and (
                not phrases.stands_by_it(turn.text) or phrases.unsettles(turn.text, turns[i - 1].text)
                or phrases.takes_it_back(turn.text, turns[i - 1].text)):
            stands[who] = phrases.UNSURE  # Whatever the owner had just said.

        just_said = phrases.last_sentence(turns[i - 1].text) if i else ""
        still_open = bool(ask.kind) or phrases.raises_recording(just_said)
        now = phrases.read_ask(turn.text, still_open, strayed, names)
        if now.kind in (phrases.NOTED, phrases.ELSEWHERE) and phrases.confirms(just_said, turn.text):
            now = phrases.Ask(phrases.TOLD)
        # "Are you sure?" to a "hmm" is about the hmm, whatever business came before it.
        wavered = who == announcer and i > 0 and turns[i - 1].speaker in heard.agreed_at and phrases.hesitates(turns[i - 1].text)
        again = phrases.asks_again(turn.text, names, wavered) if (who == asker and ask.kind or wavered) and now.kind in (
            phrases.NOTED, phrases.ELSEWHERE, phrases.WARY, phrases.LOOSE) else ""
        known = bool(again)
        if not again and heard.agreed_at and who == announcer and now.kind in (phrases.NOTED, phrases.ELSEWHERE) and (
                who == asker and ask.kind or phrases.asks_who_minds(turn.text)) and phrases.may_ask_again(turn.text, consent_needed):
            again = phrases.MAYBE  # "Hold on, is Lee fine with that?" Nothing else has come up yet.
        if again:
            now = phrases.ask_again(phrases.last_sentence(turn.text) if again == phrases.SAME else turn.text)
        if who == asker or not ask.kind or now.names_it:
            if now.kind == phrases.EXPLAINED:
                if i and (stands.get(turns[i - 1].speaker) == phrases.AGREES or phrases.asks_about_it(turns[i - 1].text)):
                    interrupted = False  # "What for?" "Just for my notes." The question stands.
                    continue
                # Said to a condition or a "maybe", it is no new question, and a yes to
                # it agrees with the reason.
                now = phrases.Ask(phrases.NOTED)
            strayed = strayed and not now.names_it
            ask, asker, asking, settled = now, who, turn, set()
            interrupted = seconded = False
            maybe_a_name = again == phrases.MAYBE
            plainly = known or phrases.sounds_like_it(turn.text)
            checking = bool(again)
    return heard


def _unread(turns: list[_Turn], heard: _Exchange, names: frozenset[str], owner: str) -> list[_Turn]:
    """
    Everybody who was told or asked about the recording and gave no known answer.

    The net under the wording. It does not matter how the owner put it or what the
    other person meant: the reply is on a short list of ones that are fine, or it is
    here. Whoever ended on a clear yes has settled what they said on the way there.
    """
    replies = [(before, reply) for before, reply in pairwise(turns)
               if not _is_owner(reply.speaker, owner) and phrases.brings_it_up(before.text)]
    place = {id(turn): i for i, turn in enumerate(turns)}

    def settled(before: _Turn, reply: _Turn) -> bool:
        agreed = heard.agreed_at.get(reply.speaker, -1)
        if place[id(reply)] <= agreed:
            return True
        if agreed >= 0 and not before.text.endswith("?") and phrases.leaves_it_be(reply.text, names):
            return True
        return phrases.settles_it(reply.text, before.text, names)

    return [reply for before, reply in replies + heard.not_yes if not settled(before, reply)]


def _unsettled(turns: list[_Turn], heard: _Exchange, announced_at: int | None,
               consent_needed: bool = False) -> list[_Turn]:
    """
    What was said after a yes that may take it back, in whatever words.

    The net under every pattern. Only a clear yes from the same person, later on,
    settles it.
    """
    if announced_at is None or not heard.yes:
        return []
    yes = {id(reply) for _, reply in heard.yes}
    first = next(i for i, turn in enumerate(turns) if id(turn) in yes)
    return [turn for i, turn in enumerate(turns)
            if i > first and turn.speaker != turns[announced_at].speaker and id(turn) not in yes
            and i > heard.agreed_at.get(turn.speaker, -1) and phrases.unsettles(turn.text, turns[i - 1].text, consent_needed)]


def _took_the_offer(turns: list[_Turn], owner: str, owner_identified: bool) -> tuple[_Turn | None, _Turn | None]:
    """
    Who said yes to the recording being stopped: (certainly, possibly).

    It is certain when the owner offered it by name and the next person to speak
    said yes and no more. Said to anybody else's offer, it may be about their
    own phone, and one voice later, about something else.
    """
    possibly: _Turn | None = None
    for i, turn in enumerate(turns):
        offer = phrases.offers_to_stop(turn.text, " ".join(t.text for t in turns[max(0, i - 2):i]))
        for k, reply in enumerate(turns[i + 1:i + 3]) if offer else []:
            if reply.speaker == turn.speaker:
                break
            if owner_identified and _is_owner(reply.speaker, owner):
                continue
            said = phrases.accepts_stopping(reply.text, offer)
            if said == phrases.REFUSED and not k and (
                    not owner_identified or _is_owner(turn.speaker, owner)):
                return reply, None
            if said:
                possibly = possibly or reply
    return None, possibly


# How many sentences back a reply can be answering, when one label holds the whole talk.
_ANSWERS = 6


def _asked_and_answered_alone(turn: _Turn, names: frozenset[str]) -> bool:
    """
    Whether one label holds both the question and an answer against it. With diarization
    off nobody can say who spoke, so this can only ever be a doubt.
    """
    said = phrases.sentences(turn.text)
    # What was said just before each sentence. A reply answers that and not the whole
    # page, which would be read once more for every sentence on it.
    lately = [" ".join(said[max(0, k - _ANSWERS):k]) for k in range(1, len(said))]
    if any(phrases.accepts_stopping(reply, phrases.REFUSED) == phrases.REFUSED and phrases.offers_to_stop(asked)
           for asked, reply in zip(lately, said[1:], strict=True)):
        return True
    if any(said[k - 1].endswith("?") and phrases.brings_it_up(" ".join(said[max(0, k - 2):k]))
           and phrases.yes_or_no(said[k]) and not phrases.settles_it(said[k], " ".join(said[max(0, k - 2):k]), names)
           for k in range(1, len(said))):
        return True
    asks = [phrases.read_ask(asked, False) for asked in lately]
    return any(
        ask.kind == phrases.OKAY and phrases.read_reply(reply, ask, names) == phrases.DECLINES
        # "Are you upset that I'm recording? Yes."
        or ask.kind == phrases.WARY and not ask.offer and phrases.says_yes(reply)
        for ask, reply in zip(asks, said[1:], strict=True)
    )


def detect_consent(transcript: Transcript, window_seconds: float = 90.0,
                   owner_label: str | None = None, consent_needed: bool = False) -> ConsentResult:
    """
    Read the opening window. `consent_needed` is whether the recording waits for a yes, so
    that whoever releases it is shown remarks that at home are about a television.
    """
    result = ConsentResult()
    window = [s for s in transcript.segments if s.start <= window_seconds]
    if not window:
        result.notes.append("transcript has no content in the consent window")
        return result

    turns = _turns(window, owner_label or "", consent_needed)
    open_turns: list[_Turn] = []
    _read(result, turns, open_turns, owner_label, consent_needed)
    result.exchange = "" if result.refused else _quoted(turns, open_turns)
    return result


def _read(result: ConsentResult, turns: list[_Turn], open_turns: list[_Turn],
          owner_label: str | None, consent_needed: bool = False) -> ConsentResult:
    """Fill in `result`, and put every turn a person has to read for themselves in `open_turns`."""
    def _doubt(turn: _Turn) -> None:
        _note(result, turn)
        result.doubtful = True
        open_turns.append(turn)

    owner = owner_label or ""
    owner_identified = any(_is_owner(t.speaker, owner) for t in turns)

    # An objection anywhere in the window ends the question. Nothing said
    # afterwards converts a refusal into consent.
    came_up = False
    for i, turn in enumerate(turns):
        by_owner = _is_owner(turn.speaker, owner)
        before = turns[i - 1].text if i else ""
        after = turns[i + 1].text if i + 1 < len(turns) else ""
        lately = turns[max(0, i - 2):i]
        raised = any(phrases.raises_recording(t.text) for t in [*lately, turn]) or (
            any(phrases.may_mean_recording(t.text) for t in lately)
            and not phrases.names_something_else(turn.text, before, after))
        # Whether they are answering the owner's announcement or question about it.
        direct = not by_owner and i > 0 and turns[i - 1].speaker != turn.speaker and phrases.about_this(turns[i - 1].text)
        found = phrases.objection(turn.text, raised, by_owner, direct)
        # From the moment it comes up until the window closes: a yes, and a sentence of
        # business after it, do not take away anybody's right to say "turn it off".
        # Nothing is read more kindly for having come after a yes, so what would be a
        # possible objection out of nowhere is asked about here as well.
        later = "" if by_owner else (
            (came_up or raised) and (phrases.REFUSED if phrases.bars_a_part(turn.text, came_up)
                                     else phrases.wants_it_off(turn.text, before, after, consent_needed))
            or phrases.objects_unprompted(turn.text, before, after, consent_needed))
        back = came_up and not by_owner and phrases.takes_it_back(turn.text, before, after)
        came_up = came_up or phrases.brings_it_up(turn.text) or phrases.announces(turn.text)
        if found == phrases.REFUSED:
            # Quote the segment that said it when one did, rather than opening
            # with whatever else the speaker happened to say first.
            return _refused(result, next(
                (s.text for s in turn.segments
                 if phrases.objection(phrases.in_other_words(phrases.normalise(s.text)), raised, by_owner, direct)
                 == phrases.REFUSED),
                turn.verbatim,
            ))
        if later == phrases.REFUSED:
            return _refused(result, turn.verbatim)
        if found == phrases.DOUBTFUL or later or back or not by_owner and (
                phrases.pushes_back(turn.text, before, after) or phrases.objects_to_notes(turn.text, before)):
            _doubt(turn)

    certainly, possibly = _took_the_offer(turns, owner, owner_identified)
    if certainly:
        return _refused(result, certainly.verbatim)
    if possibly:
        _doubt(possibly)

    # Whose announcement counts. COMPLIANCE section 1 requires that YOU announce
    # the recording; the other party stating that they are recording on their end
    # is not you obtaining their consent. Enforced only when the owner can
    # actually be identified among the speakers, because with diarization off
    # every segment carries the same placeholder label and no speaker-based rule
    # can mean anything.
    announced_at: int | None = None
    announced_by_other = False
    for i, turn in enumerate(turns):
        if not phrases.announces(turn.plain):
            continue
        if owner_identified and not _is_owner(turn.speaker, owner):
            announced_by_other = True
            continue
        announced_at = i
        said = next((s for s in turn.segments
                     if phrases.announces(phrases.normalise(s.text))), None)
        result.announced = True
        result.timestamp = (said or turn.segments[0]).start
        break

    labels = {t.speaker for t in turns}
    names = phrases.names_in(" ".join([*labels, owner]))
    heard = _listen(turns, names, announced_at, owner, consent_needed)
    if heard.refused_by:
        return _refused(result, heard.refused_by.verbatim)
    for turn in [*heard.unsure.values(), *_unsettled(turns, heard, announced_at, consent_needed)]:
        _doubt(turn)
    if len(labels) == 1 and _asked_and_answered_alone(turns[0], names):
        _doubt(turns[0])

    # Everybody who answered has to have ended on a yes. One person's yes does
    # not speak for the one beside them who hesitated.
    result.agreed = bool(heard.answers) and all(
        a == phrases.AGREES for a in heard.answers.values())
    result.agree_quote = heard.agree_quote if result.agreed else ""
    if result.agreed and announced_at is not None:
        result.consented = _lines(turns, [turns[announced_at], *(t for pair in heard.yes for t in pair)])

    unread = _unread(turns, heard, names, owner)
    for turn in unread:
        _note(result, turn)
        open_turns.append(turn)
    result.unread = bool(unread)

    if result.doubtful:
        # When, not what: this note reaches the plaintext audit trail.
        result.notes.append(
            f"something said in the opening window {MAY_BE_AN_OBJECTION}, "
            f"around {result.doubtful_time}. It was not clear enough to be read as one, and it "
            "is not consent. Listen to it before deciding"
        )
    elif result.unread:
        result.notes.append(
            f"the recording came up in the opening window, around {result.doubtful_time}, and what "
            f"was said back is not a reply this can read, so it {MAY_BE_AN_OBJECTION}. "
            "Read it before deciding"
        )
    if not result.announced:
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

    if not result.agreed:
        if len(labels) <= 1:
            result.notes.append(
                "only one speaker detected; cannot confirm the other party agreed"
            )
        elif heard.answers:
            result.notes.append(
                "announcement found but the reply was not a clear yes, and an unclear "
                "answer is not treated as consent"
            )
        else:
            result.notes.append(
                "announcement found but no affirmative response from another speaker"
            )

    return result
