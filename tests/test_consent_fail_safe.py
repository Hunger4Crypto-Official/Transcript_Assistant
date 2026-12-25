"""
Three rules that have to hold for wording nobody has thought of yet.

`test_consent_language.py` pins exchanges one by one. That is not enough by
itself: a list of sentences that are read correctly says nothing about the next
one. So these are generated, from parts that combine into far more than anybody
would write down, and they pin the direction every mistake has to go in.

1. Consent needs a permission question, or a plain statement that this is being
   recorded. A yes to any other question about the recording is never consent.
2. Such a question, and any yes to an offer to stop, is never passed over.
3. "I do not want to be recorded" stays a refusal whoever else is in the
   sentence, and nothing in the app releases a refusal.
"""

from __future__ import annotations

from itertools import product

import pytest

from _fixtures import build_sandbox, drop
from plaud_bridge.compliance.consent import detect_consent
from plaud_bridge.desktop.controller import AppController
from plaud_bridge.llm.base import LLMResponse
from plaud_bridge.models import Segment, Transcript
from plaud_bridge.pipeline import Pipeline


def read(asked: str, said: str) -> str:
    result = detect_consent(Transcript(segments=[
        Segment(0.0, 3.0, asked, "Sasson"), Segment(4.0, 7.0, said, "Client")]), 90.0, owner_label="Sasson")
    return ("refused" if result.refused else "consent" if result.complete
            else "doubtful" if result.doubtful else "nothing")


def misread(asked, said, *allowed: str) -> list[str]:
    readings = ((a, s, read(a, s)) for a, s in product(asked, said))
    return [f"{a} / {s} -> {got}" for a, s, got in readings if got not in allowed]


# "Fishy", "gross" and "ticked off" are in no list in phrases.py, on purpose.
OPENERS = ["Is it a problem", "Is it an issue", "Does it bother you", "Are you upset", "Are you worried",
           "Are you mad", "Is it weird", "Is it wrong", "Do you hate it", "Are you uncomfortable",
           "Do you think it's fishy", "Is it gross", "Are you ticked off"]
FORMS = ["that I'm recording", "that we're recording this", "that my phone is recording", "because I'm recording",
         "now that I'm recording this", "that this call is being recorded", "about being recorded"]
YESES = ["Yes.", "Yeah.", "Sure.", "Yes, a bit.", "Absolutely."]


@pytest.mark.parametrize("end", ["?", "", "? It's just for my notes."])
def test_a_yes_to_how_they_feel_about_it_is_never_consent_and_never_silent(end):
    asked = [f"{opener} {form}{end}" for opener, form in product(OPENERS, FORMS)]
    assert not misread(asked, YESES if end == "?" else YESES[:2], "doubtful", "refused")


def test_the_same_question_pointing_back_at_the_announcement_is_heard():
    asked = [f"I'm recording this. {q}" for q in (
        "Does that upset you?", "Is that weird?", "Does that make you nervous?", "Are you worried about that?",
        "Would that be a problem?", "Are you mad?", "Will that bug you?", "Do you hate that?")]
    assert not misread(asked, YESES, "doubtful", "refused")


PERMISSION = ["Is it okay if I record this?", "Can I record this call?", "Do you mind if I record?",
              "Are you okay with me recording this?", "I record these calls, is that okay?",
              "Is it all right that I'm recording?"]


def test_a_permission_question_still_gets_its_yes():
    assert not misread(PERMISSION, ["Yes, that's fine.", "Sure, go ahead.", "That's fine with me."], "consent")


NOT_ME = ["I don't want to be recorded", "I can't be recorded", "I'm not allowed to be recorded",
          "I refuse to be recorded", "We cannot be recorded", "I'd rather not be recorded",
          "I shouldn't be recorded"]
WITH_A_REASON = ["{}, my boss says so.", "My boss says {}.", "My wife told me {}.", "Company policy says {}.",
                 "The rule is {}.", "{} as my job forbids it.", "{} as a matter of principle.",
                 "They told us it was fine, but {}.", "He asked me and I said {}.", "When people ask, I say {}.",
                 "This lady told me you record, and {}.", "The clients may say it's fine but {}."]


@pytest.mark.parametrize("asked", [PERMISSION[0], "I'm recording this call.", "So, how was the drive?"])
def test_a_first_person_refusal_is_a_refusal_whoever_else_is_named(asked):
    said = [reason.format(refusal) for reason, refusal in product(WITH_A_REASON, NOT_ME)]
    assert not misread([asked], said, "refused")


# Said to soften a refusal, in front of it or behind it, and it is still one.
NOT_AS_SUCH = ["Not that I don't trust you, but {}.", "It's not that I don't trust you, {}.", "It's not that I don't trust you but {}",
               "{}, not because I don't trust you.", "{}. It's not that I don't like you.", "I'm not saying I think you're up to something, but {}.",
               "It's not because we have anything to hide, {}.", "{} and it's not that I'm hiding anything."]
IN_PLAIN_WORDS = [*NOT_ME, "please stop recording", "no recording please", "I do not consent to being recorded",
                  "please don't record this", "I just don't want to be recorded"]


@pytest.mark.parametrize("asked", [PERMISSION[0], "I'm recording this call.", "So, how was the drive?"])
def test_a_softened_refusal_is_a_refusal(asked):
    said = [soft.format(refusal) for soft, refusal in product(NOT_AS_SUCH, IN_PLAIN_WORDS)]
    assert not misread([asked], said, "refused")


def test_said_about_an_objection_it_is_only_a_doubt():
    said = ["It's not that I mind being recorded.", "It's not that I don't want to be recorded."]
    assert not misread(["So, how was the drive?"], said, "doubtful")


# Somebody else's rule is an answer like any other, and it is the speaker's own no.
WHO = ["My boss", "My lawyer", "My company", "Our policy", "The union", "Head office", "Our compliance team"]
FORBIDS = ["doesn't allow it", "won't let me be recorded", "won't let me", "doesn't allow recording", "prohibits it",
           "forbids recording", "doesn't permit this", "told me never to agree to that", "advised me not to be recorded",
           "doesn't want me to be recorded", "has forbidden us to be recorded"]
I_MAY_NOT = ["not supposed to be recorded", "not allowed", "not allowed to do that", "forbidden from being recorded",
             "prohibited from being taped", "not permitted to let you record", "under orders not to be recorded"]
NONE_OF_US = ["None of us want this recorded.", "Nobody here wants to be recorded.", "Neither of us agreed to that.",
              "No one here is comfortable with it."]


@pytest.mark.parametrize("asked", [PERMISSION[0], PERMISSION[1], "I'm recording this call."])
def test_a_rule_given_as_the_answer_is_a_refusal(asked):
    said = ([f"{who} {verb}." for who, verb in product(WHO, FORBIDS)]
            + [f"{i} {may_not}." for i, may_not in product(["I'm", "We're", "I am"], I_MAY_NOT)] + NONE_OF_US)
    assert not misread([asked], said, "refused")


def test_a_rule_about_something_else_is_not_a_refusal():
    said = ["My doctor doesn't allow me to eat before surgery.", "I'm not supposed to drive after the surgery.",
            "I was told not to worry about it.", "My landlord won't let me paint.", "My English is not so good.",
            "The signal is not so good.", "Sorry, my connection isn't great."]
    assert not misread([PERMISSION[0], "I'm recording this call."], said, "doubtful", "nothing")


OFFERS = ["Do you want me to stop recording?", "Should I stop recording?", "I'm recording this. Should I turn it off?",
          "I can stop recording if you want.", "Would you prefer I stop recording?", "How about I stop recording?",
          "What if I turned the recorder off?", "Are you more comfortable if I don't record?",
          "I'm recording this call. I can stop if you want.", "I'm recording, is that okay? I can turn it off if not."]


def test_no_yes_to_an_offer_to_stop_is_dropped_or_taken_for_consent():
    said = ["Yes.", "Please do.", "Yes, please do.", "Yes, that's fine.", "Sure, that's fine.",
            "Yes, that's okay with me.", "Good idea.", "If you don't mind.", "Yes, it's fine if you stop."]
    assert not misread(OFFERS, said, "doubtful", "refused")


def test_turning_down_an_offer_to_stop_reports_nothing():
    assert not misread(OFFERS[:8], ["No, you're fine.", "No, leave it on.", "No, it's fine."], "nothing")


# What the lists in phrases.py do not know. None of it is listed there one by one: the
# recording comes up, and what is said back is not a reply known to be fine.
STRANGE = ["Is the recording a problem for you?", "Is my recording making you uncomfortable?",
           "I'm recording this. Do you want me not to?", "I'm recording this. Weird, right?",
           "I'm recording this, unless you'd rather I didn't.", "I'm recording this. Do you want me not to? Be honest.",
           "Does it bother you that I'm recording? Be honest.", "Are you upset that I'm recording this? I can tell.",
           "I'm recording this. Fishy, huh?", "I'm recording this. Does it give you the ick?",
           "Is the recording getting under your skin?", "Should I not be recording this?",
           "I'm recording this. Should I not?", "I hear you don't like that I'm recording this call.",
           "My wife hates that I'm recording this call.", "I'm recording this call unless you object.",
           "Is it cringe with me recording? Be honest."]


def left_open(asked: str, said: str, owner: str = "Sasson"):
    return detect_consent(Transcript(segments=[
        Segment(0.0, 3.0, asked, "Sasson"), Segment(4.0, 7.0, said, "Client")]), 90.0, owner_label=owner)


def test_nothing_said_back_about_the_recording_is_passed_over():
    for asked, said in product(STRANGE, [*YESES, "Yes, it is.", "Right.", "Mm.", "You tell me."]):
        result = left_open(asked, said)
        assert not result.complete, (asked, said)
        assert result.refused or result.left_open and said in result.exchange and asked in result.exchange, (asked, said)


def test_a_no_to_a_question_asked_backwards_is_not_taken_for_a_go_ahead():
    for asked, said in product(["Should I not be recording this?", "I'm recording this. Should I not?",
                                "I'm recording this. Do you want me not to?"], ["No.", "No, you shouldn't."]):
        assert left_open(asked, said).left_open, (asked, said)
    assert not left_open("Should I not be recording this?", "No, leave it on.").left_open


def test_a_reply_known_to_be_fine_leaves_nothing_open():
    for asked, said in (("Are you upset that I'm recording this?", "No, it's fine."),
                        ("Is it okay if I record this?", "Yes, that's fine."),
                        ("I'm recording this.", "My premium went up again."),
                        ("Is it still recording?", "Yes."), ("Did you listen to the recording?", "Yes.")):
        result = left_open(asked, said)
        assert not result.left_open and result.exchange == "", (asked, said)


def test_the_exchange_says_who_said_what_and_when():
    assert left_open("I'm recording this. Weird, right?", "Yes.").exchange == (
        "00:00 Sasson: I'm recording this. Weird, right?\n00:04 Client: Yes.")


def test_a_clear_yes_settles_what_the_same_person_said_on_the_way_there():
    lines = [("Sasson", "I'm recording this call."), ("Client", "Oh, right."),
             ("Sasson", "Is it okay if I record this?"), ("Client", "Yes, that's fine.")]
    result = detect_consent(Transcript(segments=[
        Segment(i * 4.0, i * 4.0 + 3, text, who) for i, (who, text) in enumerate(lines)]), 90.0, "Sasson")
    assert result.complete and not result.left_open


def test_an_answer_from_somebody_who_did_not_speak_next_is_read_too():
    lines = [("Sasson", "Is it okay if I record this?"), ("Marcus", "Yes, that's fine."), ("Dana", "Hmm.")]
    result = detect_consent(Transcript(segments=[
        Segment(i * 4.0, i * 4.0 + 3, text, who) for i, (who, text) in enumerate(lines)]), 90.0, "Sasson")
    assert not result.complete and result.unread and "Dana: Hmm." in result.exchange


def test_with_one_label_for_everybody_a_strange_question_and_a_yes_is_a_doubt():
    result = detect_consent(Transcript(segments=[
        Segment(0.0, 5.0, "I'm recording this. Weird, right? Yes. Oh.", "Speaker")]), 90.0, "Sasson")
    assert result.doubtful and "Weird, right? Yes." in result.exchange


def test_with_one_label_for_everybody_a_yes_to_such_a_question_is_a_doubt():
    for text, doubtful in (("Are you upset that I'm recording this? Yes. Oh.", True),
                           ("Are you upset that I'm recording this? No. Good.", False)):
        result = detect_consent(Transcript(segments=[Segment(0.0, 5.0, text, "Speaker")]), 90.0, "Sasson")
        assert (result.doubtful, result.refused, result.complete) == (doubtful, False, False)


# =========================================================================
# Through the pipeline and the app's release button
# =========================================================================
def _sandbox(tmp_path, monkeypatch, profile):
    def stub(cfg, system, user, local_only=False, max_tokens=None):
        answer = {"scores": [{"profile_id": p, "score": 0.95 if p == profile else 0.0} for p in cfg.profiles]
                  } if '"scores"' in user else {"next_action": "Call back"}
        return answer, LLMResponse(provider="stub", model="stub")

    return build_sandbox(tmp_path, monkeypatch, stub)[0]


def _run(cfg):
    pipe = Pipeline(cfg)
    try:
        pipe.run()
        return pipe.db.query()[0], pipe.problems
    finally:
        pipe.close()


@pytest.mark.parametrize("asked,said", [
    ("Is it okay if I record this?", "I don't want to be recorded as my job forbids it."),
    ("Is it okay if I record this?", "My boss says I'm not allowed to be recorded."),
    ("Hi, I'm recording this call.", "Company policy says I can't be recorded."),
    ("Is it okay if I record this?", "I don't want to be recorded, not because I don't trust you."),
    ("Is it okay if I record this?", "It's not that I don't trust you, but please stop recording."),
    ("Is it okay if I record this?", "My company doesn't allow recording."),
    ("Is it okay if I record this?", "I'm not supposed to be recorded."),
])
def test_the_app_does_not_release_a_refusal_that_gives_somebody_else_as_the_reason(
        tmp_path, monkeypatch, asked, said):
    cfg = _sandbox(tmp_path, monkeypatch, "insurance_agent")
    drop(cfg, "call.txt", f"Sasson: {asked}\nMarcus: {said}\nSasson: Okay, the policy premium then.\n")
    row, _ = _run(cfg)
    assert row["stage"] == "quarantined"
    answer = AppController(base_dir=tmp_path, template_dir=tmp_path / "config").quarantine_release(row["id"])
    assert answer["ok"] is False
    assert _run(cfg)[0]["stage"] == "quarantined"


@pytest.mark.parametrize("asked", [
    "Is it a problem that I'm recording?", "Are you upset that I'm recording this?",
    "I'm recording this. Does that make you uncomfortable?"])
def test_a_client_who_says_the_recording_is_a_problem_is_held(tmp_path, monkeypatch, asked):
    cfg = _sandbox(tmp_path, monkeypatch, "insurance_agent")
    drop(cfg, "call.txt", f"Sasson: {asked}\nMarcus: Yes.\nSasson: Okay, the policy premium then.\n")
    row, _ = _run(cfg)
    assert row["stage"] == "quarantined"


@pytest.mark.parametrize("asked,said", [
    ("Is it a problem that I'm recording?", "Yes."),
    ("Would it help if I turned the recorder off?", "Yes."),
    ("I'm recording this. Should I turn it off?", "Yes, that's okay with me."),
])
def test_at_home_the_same_answers_are_reported(tmp_path, monkeypatch, asked, said):
    cfg = _sandbox(tmp_path, monkeypatch, "husband")
    drop(cfg, "kitchen.txt", f"Sasson: {asked}\nDana: {said}\nSasson: So, our anniversary dinner.\n")
    row, problems = _run(cfg)
    assert row["stage"] == "complete"
    assert [p for p in problems if "may have objected to being recorded" in p]
