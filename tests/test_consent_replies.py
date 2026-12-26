"""
What a reply to "I record these calls" is taken to mean.

Three answers are possible and the third one matters: yes, no, and not clear.
The two failures worth fearing are a no that is filed as a yes, and a no that is
filed as silence, because silence can be released with a click and an objection
never can. A yes read as unclear costs somebody a review, which is the cheap
mistake, so that is the direction every doubtful case here falls.
"""

from __future__ import annotations

import pytest

from _fixtures import build_sandbox, drop
from plaud_bridge.compliance.consent import detect_consent
from plaud_bridge.compliance.gate import ComplianceGate
from plaud_bridge.llm.base import LLMResponse
from plaud_bridge.models import ConsentStatus, Recording, RouteMatch, Segment, Transcript
from plaud_bridge.pipeline import Pipeline

IF_OK = "Sasson: I record these calls for my notes. Is that okay?"
IF_MIND = "Sasson: Do you mind if I record this call?"
STATED = "Sasson: Just so you know, I record these calls."


def heard(*lines: str):
    segments = []
    for i, line in enumerate(lines):
        speaker, _, text = line.partition(": ")
        segments.append(Segment(i * 4.0, i * 4.0 + 3.0, text, speaker))
    return detect_consent(Transcript(segments=segments), 90.0, owner_label="Sasson")


def verdict(*lines: str) -> str:
    result = heard(*lines)
    assert not (result.refused and result.complete)
    return "refused" if result.refused else "consent" if result.complete else "unclear"


# =========================================================================
# "Is that okay?"
# =========================================================================
@pytest.mark.parametrize("reply", [
    "Absolutely not.",
    "No, absolutely not.",
    "Of course not.",
    "Certainly not.",
    "No.",
    "Nope.",
    "Um, no.",
    "Not really.",
    "No thanks.",
    "I do not consent to that.",
    "I don't consent.",
    "I do not agree to that.",
    "I don't want that.",
    "I'd rather not.",
    "I'd rather you didn't.",
    "I’d rather you didn’t.",          # a typographic apostrophe is still a no
    "I don’t want this recorded.",
    "Please don't.",
    "I'm not comfortable with that.",
    "That's not okay.",
    "Yes, I do mind.",
    "Yes. Actually no, I don't agree.",
    "I decline.",
])
def test_a_plain_no_is_a_refusal(reply):
    assert verdict(IF_OK, f"Marcus: {reply}") == "refused"


@pytest.mark.parametrize("reply", [
    "I'm not sure about that.",
    "I guess so.",
    "Maybe.",
    "I don't know.",
    "What for?",
    "Yes?",
    "Okay.",
    "I'm sure you do.",
    "I can't hear you.",
    "Yes, as long as you send me a copy.",
    "That's fine, but not the health part.",
    "Yeah, I don't care.",
    "No, that's fine.",
    "Hold on a second.",
    "I have a term policy through work.",
])
def test_an_unclear_answer_is_neither_consent_nor_a_refusal(reply):
    result = heard(IF_OK, f"Marcus: {reply}")
    assert not result.complete and not result.refused
    assert any("not a clear yes" in note for note in result.notes), result.notes
    # The note travels into plaintext; the words must not go with it.
    assert reply.rstrip(".?") not in " ".join(result.notes)


@pytest.mark.parametrize("reply", [
    "Yes.",
    "Yeah that's fine, no problem at all.",
    "Sure.",
    "Of course.",
    "Absolutely, go ahead.",
    "No problem.",
    "I don't mind.",
    "I don't mind if you record.",
    "I consent.",
    "Yes, that's fine. I'm not sure what my premium is, though.",
])
def test_a_clear_yes_is_still_consent(reply):
    result = heard(IF_OK, f"Marcus: {reply}")
    assert result.complete, result.notes
    assert result.agree_quote == reply


# =========================================================================
# "Do you mind?" turns the short answers round
# =========================================================================
@pytest.mark.parametrize("reply,expected", [
    ("Not at all.", "consent"),
    ("No, not at all.", "consent"),
    ("No, go ahead.", "consent"),
    ("No problem.", "consent"),
    ("I don't mind.", "consent"),
    # A bare yes or no to "do you mind" is said both ways by real people.
    ("No.", "unclear"),
    ("Yes.", "unclear"),
    ("Absolutely not.", "unclear"),
    ("Okay.", "unclear"),
    ("Yes, I do mind.", "refused"),
    ("I'd rather you didn't.", "refused"),
])
def test_the_reply_is_read_against_the_question_that_was_asked(reply, expected):
    assert verdict(IF_MIND, f"Marcus: {reply}") == expected


def test_a_bare_no_after_a_flat_statement_is_unclear_but_a_firm_one_is_not():
    assert verdict(STATED, "Marcus: No.") == "unclear"
    assert verdict(STATED, "Marcus: Absolutely not.") == "refused"
    assert verdict(STATED, "Marcus: Sure.") == "consent"


# =========================================================================
# Who said it, when, and in how many pieces
# =========================================================================
def test_a_no_the_recogniser_cut_in_two_is_still_a_no():
    result = heard(IF_OK, "Marcus: Absolutely", "Marcus: not")
    assert result.refused and result.refusal_quote == "Absolutely not"


def test_an_objection_split_across_segments_is_quoted_whole():
    result = heard("Marcus: I really don't want", "Marcus: this recorded")
    assert result.refused and result.refusal_quote == "I really don't want this recorded"


def test_the_quote_is_the_sentence_that_objected_not_the_one_before_it():
    result = heard("Marcus: Morning, how are you.", "Marcus: Please don't record this.")
    assert result.refusal_quote == "Please don't record this."


def test_one_yes_does_not_outvote_a_no_from_somebody_else():
    assert verdict(IF_OK, "Marcus: Yes.", "Dana: No, I don't want that.") == "refused"
    assert verdict(IF_OK, "Marcus: Sure.", "Dana: No.") == "refused"


def test_an_unclear_answer_can_be_followed_by_a_clear_one():
    assert verdict(IF_OK, "Marcus: What for?", "Sasson: Only for my notes.",
                   "Marcus: Okay, go ahead.") == "consent"


def test_a_yes_to_the_next_question_is_not_consent():
    assert verdict(STATED, "Marcus: Okay.", "Sasson: Is your wife on the policy?",
                   "Marcus: Yes.") == "unclear"
    assert verdict("Sasson: I record these calls. Do you have life insurance?",
                   "Marcus: Yes.") == "unclear"


def test_the_question_may_come_in_the_announcers_next_breath():
    assert verdict("Sasson: I record these calls.", "Sasson: Is that all right with you?",
                   "Marcus: Yes.") == "consent"


def test_a_no_counts_even_when_nothing_matched_as_an_announcement():
    result = heard("Marcus: Are you recording?", "Sasson: Yes, is that okay?", "Marcus: No.")
    assert result.refused and not result.announced


def test_an_announcement_nobody_can_attribute_is_accepted_and_says_so():
    result = heard("Agent: I record these calls. Is that okay?", "Marcus: Yes.")
    assert result.complete
    assert any("could not confirm the announcement came from Sasson" in n for n in result.notes)


# =========================================================================
# Ordinary speech is not an objection
# =========================================================================
@pytest.mark.parametrize("lines", [
    ("Sasson: Turn it off buddy, dinner is ready.", "Kid: Okay"),
    ("Kid: I refuse to eat broccoli.",),
    ("Sasson: Did you record the game?", "Kid: Of course not!"),
    ("Sasson: I recorded the game.", "Kid: No way!"),
    ("Sasson: Don't break the record, it is my dad's.",),
    ("Sasson: Don't forget to record the game.",),
    ("Marcus: I don't think it's recording yet.",),
    ("Sasson: Did you record it?", "Kid: Yes.",
     "Sasson: Is that okay with you if we eat first?", "Kid: No."),
])
def test_everyday_talk_near_the_word_record_is_not_a_refusal(lines):
    """Every recording is checked now, so a false hit here locks away a dinner."""
    assert verdict(*lines) == "unclear"


@pytest.mark.parametrize("line", [
    "Marcus: Are you recording? Turn it off.",
    "Marcus: No recording, please.",
    "Marcus: You can't record me.",
    "Marcus: I would mind being taped.",
    "Marcus: Please turn off the recorder.",
    "Marcus: I'm uncomfortable being recorded.",
    "Marcus: I refuse to be recorded.",
    "Marcus: Please stop recording.",
    "Marcus: Don't tape this.",
])
def test_an_objection_needs_no_announcement_to_be_heard(line):
    assert verdict(line) == "refused"


def test_offering_a_way_out_is_not_an_objection():
    assert verdict("Sasson: I hope you don't mind, I'm recording this.",
                   "Marcus: Sure, go ahead.") == "consent"
    assert verdict("Sasson: I am recording this. If you'd rather not, just say so.",
                   "Marcus: That's fine.") != "refused"
    assert verdict("Sasson: This call is being recorded. If you do not consent, tell me now.",
                   "Marcus: Fine by me.") != "refused"


# =========================================================================
# Every profile
# =========================================================================
OBJECTIONS = {
    "asked not to": "Marcus: Hey, please don't record this.",
    "withheld consent": "Marcus: I do not consent to being recorded.",
}


@pytest.mark.parametrize("line", OBJECTIONS.values(), ids=OBJECTIONS.keys())
@pytest.mark.parametrize("profile", [
    "father", "husband", "insurance_agent", "sales_trainer", "unfiled"])
def test_an_objection_holds_the_recording_on_every_profile(tmp_path, monkeypatch, profile, line):
    cfg, _ = build_sandbox(tmp_path, monkeypatch,
                           overrides={"compliance": {"on_missing_consent": "flag"}})
    speaker, _, text = line.partition(": ")
    rec = Recording(source_name="talk.txt", kind="text", transcript=Transcript(
        segments=[Segment(0.0, 3.0, text, speaker), Segment(3.0, 6.0, "Understood.", "Sasson")]))
    rec.routes = [RouteMatch(profile_id=profile, confidence=0.9)]

    result = ComplianceGate(cfg).evaluate(rec)

    assert result.allow is False
    assert result.consent is ConsentStatus.REFUSED
    # Held to the encrypted standard even on a profile that is not: the index
    # is a plain file and must not keep a copy of the words of somebody who
    # asked not to be recorded.
    assert result.encrypt_at_rest is True
    assert text not in " ".join(result.reasons)


@pytest.mark.parametrize("profile", ["father", "husband", "sales_trainer", "unfiled"])
def test_nobody_objecting_still_needs_no_consent_exchange_on_those_profiles(
        tmp_path, monkeypatch, profile):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    rec = Recording(source_name="talk.txt", kind="text", transcript=Transcript(
        segments=[Segment(0.0, 3.0, "How was practice today?", "Sasson")]))
    rec.routes = [RouteMatch(profile_id=profile, confidence=0.9)]
    result = ComplianceGate(cfg).evaluate(rec)
    assert result.allow is True and result.consent is ConsentStatus.NOT_REQUIRED


DOUBT = "Sasson: How was your day?", "Dana: I hate being recorded."


def _gate(tmp_path, monkeypatch, profile, lines, released=None, **compliance):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, overrides={"compliance": compliance})
    segments = [Segment(i * 4.0, i * 4.0 + 3.0, text, speaker)
                for i, (speaker, _, text) in enumerate(line.partition(": ") for line in lines)]
    rec = Recording(source_name="talk.txt", kind="text", transcript=Transcript(segments=segments))
    rec.routes = [RouteMatch(profile_id=profile, confidence=0.9)]
    return rec, ComplianceGate(cfg).evaluate(rec, released=released)


@pytest.mark.parametrize("profile", ["father", "husband", "sales_trainer", "unfiled"])
def test_a_possible_objection_is_processed_there_and_the_person_is_told(
        tmp_path, monkeypatch, profile):
    rec, verdict = _gate(tmp_path, monkeypatch, profile, DOUBT)
    assert verdict.allow is True and verdict.consent is ConsentStatus.NOT_REQUIRED
    [warning] = verdict.warnings
    assert "may have objected" in warning and "0:04" in warning
    assert f"run.py forget {rec.id}" in warning
    assert "hate" not in warning


def test_a_possible_objection_holds_a_client_call_even_after_a_yes(tmp_path, monkeypatch):
    lines = (IF_OK, "Marcus: Yes.", "Dana: I hate being recorded.")
    _, verdict = _gate(tmp_path, monkeypatch, "insurance_agent", lines)
    assert verdict.allow is False and verdict.consent is ConsentStatus.NOT_DETECTED
    assert any("may be an objection" in reason for reason in verdict.reasons)


def test_once_a_person_has_listened_and_released_it_the_doubt_is_not_raised_again(
        tmp_path, monkeypatch):
    _, verdict = _gate(tmp_path, monkeypatch, "husband", DOUBT, released="words")
    assert verdict.allow is True and not verdict.warnings and not verdict.exchange


@pytest.mark.parametrize("scope,allowed", [("consent", False), ("words", True), ("refusal", True)])
def test_a_release_by_somebody_who_was_not_shown_the_words_does_not_pass_them(
        tmp_path, monkeypatch, scope, allowed):
    lines = (IF_OK, "Marcus: Yes.", "Dana: I hate being recorded.")
    _, verdict = _gate(tmp_path, monkeypatch, "insurance_agent", lines, released=scope)
    assert verdict.allow is allowed
    assert ("Dana: I hate being recorded." in verdict.exchange) is not allowed


@pytest.mark.parametrize("lines,said", [
    ((IF_OK, "Marcus: Yes.", "Dana: I hate being recorded."), "Dana: I hate being recorded."),
    ((IF_OK,), ""),
])
def test_where_missing_consent_is_only_flagged_a_possible_objection_is_still_said(
        tmp_path, monkeypatch, lines, said):
    _, verdict = _gate(tmp_path, monkeypatch, "insurance_agent", lines, on_missing_consent="flag")
    assert verdict.allow is True and said in verdict.exchange
    assert any("may have objected" in w for w in verdict.warnings) is bool(said) is bool(verdict.exchange)


def test_a_held_possible_objection_is_encrypted_whatever_the_profile_says(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    cfg.profiles["sales_trainer"].require_consent = True
    for lines, encrypted in (((IF_OK, "Marcus: Hmm."), True), ((IF_OK,), False)):
        rec = Recording(source_name="talk.txt", kind="text", transcript=Transcript(segments=[
            Segment(i * 4.0, i * 4.0 + 3.0, text, who)
            for i, (who, _, text) in enumerate(line.partition(": ") for line in lines)]))
        rec.routes = [RouteMatch(profile_id="sales_trainer", confidence=0.9, llm_score=0.9)]
        verdict = ComplianceGate(cfg).evaluate(rec)
        assert (verdict.allow, verdict.encrypt_at_rest) == (False, encrypted)


def test_the_doubt_reaches_the_list_the_app_and_the_command_line_print(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr("plaud_bridge.profiles.router.complete_json", _only("husband"))
    drop(cfg, "evening.txt", "\n".join(DOUBT) + "\n")
    pipe = Pipeline(cfg)
    try:
        stats = pipe.run()
    finally:
        pipe.close()
    assert (stats.processed, stats.quarantined) == (1, 0)
    [problem] = [p for p in pipe.problems if "may have objected" in p]
    assert problem.startswith("evening.txt: ")


ROLEPLAY_OBJECTION = """\
Priya: Before the role play on objection handling, please don't record this one.
Sasson: Understood.
Priya: My pipeline activity was ninety dials and the closing framework needs coaching.
"""


def test_a_trainee_who_objects_is_held_end_to_end_and_no_click_releases_it(tmp_path, monkeypatch):
    from plaud_bridge.cli import _quarantine_entries
    from plaud_bridge.db import Database

    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr("plaud_bridge.profiles.router.complete_json", _only("sales_trainer"))
    drop(cfg, "coaching.txt", ROLEPLAY_OBJECTION)
    pipe = Pipeline(cfg)
    try:
        stats = pipe.run()
    finally:
        pipe.close()
    assert (stats.quarantined, stats.processed) == (1, 0)
    assert b"please don't record this one" not in cfg.path("database").read_bytes()

    db = Database(cfg.path("database"))
    try:
        [entry] = _quarantine_entries(cfg, db)
    finally:
        db.close()
    assert entry["klass"] == "refusal"


def _only(profile_id: str):
    from plaud_bridge.llm.base import LLMResponse

    def fake(cfg, system, user, local_only=False, max_tokens=None):
        scores = [{"profile_id": pid, "score": 0.95 if pid == profile_id else 0.0, "evidence": []}
                  for pid in cfg.profiles]
        return {"scores": scores}, LLMResponse(provider="stub", model="stub")

    return fake


# =========================================================================
# A yes to "shall I turn it off?", where nothing else would catch it
# =========================================================================
@pytest.mark.parametrize("asked,said,held", [
    ("I'm recording this. Do you want me to turn it off?", "Yes please.", False),
    ("Should I stop recording?", "Yes.", True),
    ("Should I stop recording?", "No, it's fine.", None),
])
def test_an_accepted_offer_to_stop_is_held_or_reported_on_the_husband_profile(
    tmp_path, monkeypatch, asked, said, held
):
    def at_home(cfg, system, user, local_only=False, max_tokens=None):
        if '"scores"' in user:
            return {"scores": [{"profile_id": p, "score": 0.95 if p == "husband" else 0.0} for p in
                               ("husband", "father", "sales_trainer", "insurance_agent")]
                    }, LLMResponse(provider="stub", model="stub")
        return {"next_action": "Book the table"}, LLMResponse(provider="stub", model="stub")

    cfg, _ = build_sandbox(tmp_path, monkeypatch, at_home)
    drop(cfg, "kitchen.txt", f"Sasson: {asked}\nDana: {said}\nSasson: So, our anniversary dinner.\n")
    pipe = Pipeline(cfg)
    try:
        stats = pipe.run()
        row = pipe.db.query()[0]
        assert row["governing_profile"] == "husband"
        assert (stats.quarantined, stats.processed) == ((1, 0) if held else (0, 1))
        warned = [p for p in pipe.problems if "may have objected to being recorded" in p]
        assert bool(warned) is (held is False)
    finally:
        pipe.close()
