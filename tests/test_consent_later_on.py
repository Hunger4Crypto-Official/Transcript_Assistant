"""
What is said about the recording after the first question about it.

A yes is not the end of the matter. The same person may take it back a sentence
later, without saying "the recording" again; the owner may ask it again, or ask
somebody else; and the owner may never have used the word at all, because the
thing on the table has a name of its own. These are generated from parts, for
the reason `test_consent_fail_safe.py` gives, and the direction is the same: an
objection is a refusal or is shown to a person, whatever came before it.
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


def read(*lines: str, consent_needed: bool = False) -> str:
    """The reading of a few lines, said by Sasson and Marcus in turn unless one says who."""
    segments = []
    for i, line in enumerate(lines):
        who, named, said = line.partition(": ")
        segments.append(Segment(i * 4.0, i * 4.0 + 3.0, said if named else line,
                                who if named else ("Sasson", "Marcus")[i % 2]))
    result = detect_consent(Transcript(segments=segments), 90.0, "Sasson", consent_needed)
    assert not (result.complete and result.left_open)
    return ("refused" if result.refused else "consent" if result.complete
            else "open" if result.left_open else "nothing")


def misread(exchanges, *allowed: str) -> list[str]:
    readings = ((lines, read(*lines)) for lines in exchanges)
    return [f"{' / '.join(lines)} -> {got}" for lines, got in readings if got not in allowed]


# =========================================================================
# A yes taken back
# =========================================================================
AGREED = [("Is it okay if I record this?", "Yes, that's fine."), ("I record these calls, is that okay?", "Sure, go ahead."),
          ("Do you mind if I record?", "Not at all.")]
MEANWHILE = [("Great.",), ("Thanks. So, your premium.",), ("So how have you been?",), ("Perfect. Let's start with the policy.",),
             ("Great. So tell me about the car.",), ("So how is work?", "Busy.", "And the family?", "They're fine.", "So, the mortgage.")]
TURN_IT_OFF = ["Actually, can you turn it off?", "Please turn it off.", "I need you to turn that off.", "Turn that off, would you?",
               "Turn it off, I don't like this.", "Switch it off please.", "Could we turn that off?", "Would you mind turning it off?",
               "Do you mind switching it off?", "I don't consent to this.", "I refuse.", "Please don't record."]
SECOND_THOUGHTS = ["Can we pause it?", "Hold on, stop it.", "Stop it.", "Actually, no.", "I'd feel better if it was off.",
                   "Can you delete that?", "No, wait, I changed my mind.", "On second thought, I'd rather you didn't.", "Wait, no.",
                   "Hold on.", "Maybe leave it off, actually.", "Let's not have it on.", "Does it have to be on?", "I take that back, no.",
                   "I'm not comfortable with this.", "I don't think I want this after all.", "Can you put it away?"]


@pytest.mark.parametrize("said,allowed", [(TURN_IT_OFF, ("refused",)), (SECOND_THOUGHTS, ("refused", "open"))])
def test_a_yes_is_taken_back_whatever_was_said_in_between(said, allowed):
    exchanges = [(*yes, *between, back, "Okay.") for yes, between, back in product(AGREED, MEANWHILE, said)]
    assert not misread(exchanges, *allowed)


SMALL_TALK = [("So, your premium.", "It went up again."), ("So how have you been?", "Good, thanks. You?"),
              ("Is your premium still two hundred?", "Actually, no. It's two forty."), ("Do you have a mortgage?", "Actually, no."),
              ("Would you like to keep the policy?", "I'd rather drop it."), ("You wanted to cancel the old policy.", "Yes, I want to cancel it."),
              ("Can you hear me?", "Hold on, my son is at the door."), ("Is that the oven?", "Yes, can you turn it off?"),
              ("So the kids left the TV on.", "Turn the TV off."), ("Are you still working?", "I stopped last year."),
              ("Do you smoke?", "No, I quit two years ago."), ("How are you today?", "Not bad, thanks."), ("And dental?", "No."),
              ("Any other coverage?", "No, just this one."), ("The recording is for my notes.", "Okay, great."),
              ("I'll turn the heating down.", "Thanks. Don't turn it off."), ("Did you turn the oven off?", "I turned it off.")]


def test_what_comes_after_a_yes_and_is_about_something_else_leaves_it_alone():
    assert not misread([(*AGREED[0], *talk, "Okay.") for talk in SMALL_TALK], "consent")


def test_a_turn_it_off_meant_for_later_is_read_by_a_person():
    assert read(*AGREED[0], "So, your premium.", "Turn it off when we get to the medical part.") == "open"


# =========================================================================
# Asked again, or asked of somebody else
# =========================================================================
ASKED_AGAIN = ["And you, Lee?", "Lee?", "And Lee?", "And you?", "What about you, Lee?", "And you, Lee? Okay with the recording?",
               "Thanks. Lee, are you okay with it too?", "Lee, do I have your permission too?", "Lee, do you agree?", "Okay with you too?",
               "Is everybody okay with it?", "Are you sure about that?", "You sure about the recording?", "Really?",
               "Does that go for you too, Lee?", "Lee, can I record you too?"]
NOES = ["No.", "I'd rather not.", "No, actually.", "Not really.", "Turn it off.", "I'm not comfortable with that.", "No thanks."]


@pytest.mark.parametrize("who", ["Lee", "Marcus"])
def test_a_first_yes_does_not_answer_the_next_question(who):
    def after(asked, said):
        return ("Sasson: Is it okay if I record this?", "Marcus: Yes.", f"Sasson: {asked}", f"{who}: {said}", "Sasson: So, your premium.")

    # "Lee?" may be a name or a subject when nobody on the recording is called that.
    plain = [q for q in ASKED_AGAIN if who == "Lee" or q not in ("Lee?", "And Lee?")]
    assert not misread([after(q, no) for q, no in product(plain, NOES)], "refused")
    assert not misread([after(q, no) for q, no in product(ASKED_AGAIN, [*NOES, "Hmm, not sure.", "I guess.", "Not me."])], "refused", "open")
    assert not misread([after(q, yes) for q, yes in product(ASKED_AGAIN, ["Yes.", "Yes, that's fine.", "Sure."])], "consent")


def test_somebody_who_is_sure_is_sure():
    for said in ("Yes, I'm sure.", "I'm sure.", "Positive."):
        assert read("Is it okay if I record this?", "Yes.", "Are you sure?", said) == "consent", said


# =========================================================================
# A question put in the negative
# =========================================================================
WHO = ["You", "So you", "You guys", "Nobody here", "You both"]
WANTS_ME_NOT = {"You": ["don't want me to", "never want me to", "wouldn't want me to", "didn't want me to", "really don't want me to"],
                "Nobody here": ["wants me to", "would want me to"]}
TO_WHAT = ["record", "record this", "record this call", "record us"]
TAG = ["?", ", right?", ", do you?", ", is that right?"]
YESES = ["Yes.", "Yeah.", "Yes, that's right.", "Sure.", "Correct.", "Yes, that's fine."]


def test_a_yes_to_you_dont_want_me_to_record_is_never_consent():
    asked = [f"{who} {verb} {what}{tag}" for who in WHO for verb, what, tag in product(
        WANTS_ME_NOT.get(who, WANTS_ME_NOT["You"]), TO_WHAT, TAG)]
    asked += ["Don't you want me to record this?", "Do you not want me to record?", "Not everyone is okay with me recording this?",
              "Do I need your permission to record this?", "Do I need your consent to record?"]
    assert not misread(product(asked, YESES), "refused", "open")


def test_a_negative_that_governs_something_else_spoils_nothing():
    asked = ["No, can I record this?", "I can't write fast, is it okay if I record this?", "Not to be rude but can I record this?",
             "I'm not great with notes. Do you want me to record this?", "So I don't forget anything is it okay if I record this?",
             "I need your permission to record this call."]
    assert not misread(product(asked, ["Yes, that's fine."]), "consent")


# =========================================================================
# The recorder by another name, and the picture and sound of this call
# =========================================================================
BY_NAME = ["Is it okay if I use my Plaud?", "I have my Plaud on.", "The mic is on.", "The microphone is live.", "I'm transcribing this call.",
           "This call is being transcribed.", "Mind if I use an AI notetaker?", "My phone is listening for notes.", "This device takes notes for me.",
           "I'm capturing this for my notes.", "I'm taking notes with an app.", "I use an app that writes down what we say.",
           "I've got my little gadget running.", "I've switched this on so I don't miss anything.", "This call is monitored.",
           "The transcription is on."]
OBJECTIONS = ["Turn it off.", "No, please turn it off.", "I object.", "I refuse.", "Turn it off, I don't consent.",
              "Don't put this on the record.", "I'd rather you didn't."]


def test_an_objection_is_heard_whatever_the_recorder_is_called():
    assert not misread(product(BY_NAME, OBJECTIONS), "refused")
    assert not misread(product(BY_NAME, ["No.", "Hmm.", "What for?", "Not today."]), "refused", "open")


def test_a_yes_to_a_thing_with_a_name_is_not_an_announcement():
    """They may not know what it does. It is held like any call with no announcement."""
    assert not misread(product(BY_NAME, ["Yes.", "Yes, that's fine."]), "nothing", "open")


def test_turn_it_off_said_back_to_taking_notes_shows_it_was_not_on_paper():
    assert not misread(product(["I'm just taking notes.", "I'll take some notes."], OBJECTIONS[:6]), "refused")
    assert read("I'm just taking notes.", "Okay.") == "nothing"


FOOTAGE = ["Can I record the video?", "Is it okay if I record the audio?", "Can I record the sound?", "Is it okay if I record the screen?",
           "Can I record video?", "Can I record audio?", "Can I video this?", "Can I tape this?", "Mind if I record the picture?"]


def test_the_picture_and_the_sound_are_this_recording():
    asks = [q for q in FOOTAGE if not q.startswith("Mind")]
    assert not misread(product(asks, ["No.", "I'd rather you didn't.", "The sound maybe, but not the video. I don't want my face on it."]), "refused")
    told = ["I'm recording the video.", "I'm recording the audio.", "I'm recording video."]
    assert not misread(product(FOOTAGE + told, ["No.", "Hmm.", "What for?"]), "refused", "open")
    assert not misread(product(told, ["I'd rather you didn't."]), "refused")


def test_a_video_of_something_else_is_not():
    assert not misread([("Can I record the video of her recital?", "No, they don't allow it."), ("Can I record a video?", "No, it's dinner time."),
                        ("Sasson: Dinner.", "Maya: Can I record the video?", "Sasson: No, eat up.")], "nothing")


# =========================================================================
# Before anybody has mentioned it
# =========================================================================
OPENINGS = ["Hi Marcus.", "Hi, thanks for calling.", "So, your premium."]


def test_an_order_out_of_nowhere_is_shown_to_whoever_releases_a_client_call():
    for hello, said in product(OPENINGS, ["Please turn it off.", "Turn that thing off, I don't want it on.", "I object.", "I refuse."]):
        assert read(hello, said, consent_needed=True) == "open", (hello, said)
        assert read(hello, said) != "refused"
    assert read("The TV is loud.", "Turn it off.", consent_needed=True) == "nothing"


def test_some_words_can_only_be_about_a_recording():
    for hello in OPENINGS:
        assert read(hello, "Turn it off, I don't consent.") == "refused"
        assert read(hello, "Don't put this on the record.") == "open"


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


YES = "Sasson: Is it okay if I record this?\nMarcus: Yes, that's fine.\n"
REFUSALS = [YES + "Sasson: Thanks. So, your premium.\nMarcus: Actually, can you turn it off?",
            YES + "Sasson: Great.\nMarcus: Please turn it off.",
            YES + "Sasson: And you, Lee?\nLee: No.",
            YES + "Sasson: Are you sure about that?\nMarcus: No, actually.",
            "Sasson: Is it okay if I use my Plaud?\nMarcus: No, please turn it off.",
            "Sasson: Can I record the video?\nMarcus: No."]
READ_THIS = [YES + "Sasson: Thanks. So, your premium.\nMarcus: Actually, no.",
             YES + "Sasson: And you, Lee?\nLee: Hmm, not sure.",
             "Sasson: So you don't want me to record?\nMarcus: Yeah."]


@pytest.mark.parametrize("profile", ["insurance_agent", "husband"])
@pytest.mark.parametrize("said", REFUSALS)
def test_the_app_never_releases_these(tmp_path, monkeypatch, said, profile):
    cfg = _sandbox(tmp_path, monkeypatch, profile)
    drop(cfg, "call.txt", said + "\nSasson: Okay, the policy premium then.\n")
    row, _ = _run(cfg)
    assert row["stage"] == "quarantined"
    app = AppController(base_dir=tmp_path, template_dir=tmp_path / "config")
    assert app.quarantine_release(row["id"], "AGREED")["ok"] is False
    assert _run(cfg)[0]["stage"] == "quarantined"


@pytest.mark.parametrize("said", [*READ_THIS, "Sasson: Hi Marcus.\nMarcus: Please turn it off."])
def test_a_client_call_shows_these_before_it_is_released(tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch, "insurance_agent")
    drop(cfg, "call.txt", said + "\nSasson: Okay, the policy premium then.\n")
    row, _ = _run(cfg)
    app = AppController(base_dir=tmp_path, template_dir=tmp_path / "config")
    assert row["stage"] == "quarantined" and app.quarantine_release(row["id"])["ok"] is False
    assert said.rsplit(": ", 1)[1] in app.quarantine_words(row["id"])["words"]


@pytest.mark.parametrize("said", READ_THIS)
def test_at_home_these_are_reported_with_the_words(tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch, "husband")
    drop(cfg, "kitchen.txt", said + "\nSasson: So, our anniversary dinner.\n")
    row, problems = _run(cfg)
    assert row["stage"] == "complete"
    assert [p for p in problems if "may have objected" in p and said.rsplit(": ", 1)[1] in p]


def test_at_home_turn_it_off_is_still_about_the_television(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch, "husband")
    drop(cfg, "kitchen.txt", "Sasson: Dinner is ready.\nMaya: Turn it off please.\nSasson: So, our anniversary dinner.\n")
    row, problems = _run(cfg)
    assert row["stage"] == "complete" and problems == []
