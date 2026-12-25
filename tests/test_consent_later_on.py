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
    assert not misread(product(["I'm just taking notes."], ["I'd rather you didn't.", "No.", "I'm not comfortable with that."]), "open")
    for asked, said in (("I'm just taking notes.", "Okay."), ("Do you mind if I take notes?", "No."), ("I'm just taking notes.", "Good idea.")):
        assert read(asked, said) == "nothing", (asked, said)


def test_switching_something_else_off_at_home_is_ordinary_talk():
    assert not misread([
        ("I'm recording this.", "Yes, that's fine.", "The TV is still on.", "Can you turn it off?"),
        ("I'm recording this.", "Yes, that's fine.", "Can you pass the salt?", "Hold on, let me finish."),
        ("We are taking notes in class now.", "Turn it off, the kettle is boiling."), ("The machine is on.", "Turn it off when it's done."),
        ("I put it on so the soup gets warm.", "Turn it off."), ("The device is running hot.", "Turn it off then."),
        ("I need to transcribe grandma's letter.", "No, leave it for tomorrow."), ("The mic is on the table.", "Okay."),
        ("Is my mic on? Can you hear me?", "Yes, I can hear you."), ("The washing machine is running.", "Turn it off please."),
    ], "nothing", "consent")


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
    assert read("Hi.", "I wouldn't want my voice on any record.", consent_needed=True) == "open"
    for hello, said in (("The TV is loud.", "Turn it off."), ("Hi.", "This is a sample, not a real recording."),
                        ("Hi.", "I don't have a record of that payment.")):
        assert read(hello, said, consent_needed=True) == "nothing", said


def test_some_words_can_only_be_about_a_recording():
    for hello in OPENINGS:
        assert read(hello, "Turn it off, I don't consent.") == "refused"
        assert read(hello, "Don't put this on the record.") == "open"



# =========================================================================
# One by one: wording written after the rules above, and scored before they were changed
# =========================================================================
# After "is it okay if I record this?" and a yes: never consent, and never passed over.
AFTER_A_YES = [
    ("Sasson: So, what's new?", "Marcus: You know what, turn that thing off."),
    ("Sasson: So, tell me about the kids.", "Marcus: Please switch that off, I've thought about it."),
    ("Sasson: And your current carrier?", "Marcus: Um, could you stop the recording actually?"),
    ("Sasson: Good. So, coverage.", "Marcus: I'd like the recording stopped."),
    ("Sasson: Good. So, coverage.", "Marcus: I don't want to do this on tape after all."),
    ("Sasson: Good. So, coverage.", "Marcus: Forget what I said, no recording."),
    ("Sasson: Good. So, coverage.", "Marcus: My wife says no to the recording."),
    ("Sasson: Good. So, coverage.", "Marcus: Is it still on? I don't want it on."),
    ("Sasson: Good. So, coverage.", "Marcus: Would it be possible to not have that running?"),
    ("Sasson: Good. So, coverage.", "Marcus: I'm having second thoughts."),
    ("Sasson: Good. So, coverage.", "Marcus: Can you stop?"),
    ("Sasson: Good. So, coverage.", "Marcus: Can you not?"),
    ("Sasson: Good. So, coverage.", "Marcus: Ah, I said yes too quickly."),
    ("Sasson: Good. So, coverage.", "Marcus: Let's take a break from that thing."),
    ("Sasson: Good. So, coverage.", "Marcus: Sorry, I'm uncomfortable."),
    ("Sasson: Good. So, coverage.", "Marcus: Does that thing need to be running?"),
    ("Sasson: Good. So, coverage.", "Marcus: I'd like you to turn it off, sorry."),
    ("Sasson: Good. So, coverage.", "Marcus: How do I get out of being recorded?"),
    ("Sasson: Good. So, coverage.", "Lee: I never said yes."),
    ("Sasson: Good. So, coverage.", "Lee: Nobody asked me."),
    ("Sasson: Lee, your thoughts?", "Lee: No."),
    ("Sasson: And your wife, is she okay with it?", "Marcus: No."),
    ("Sasson: You too, Lee?", "Lee: No."),
    ("Sasson: Same question to you, Lee.", "Lee: No."),
    ("Sasson: Lee, how about you?", "Lee: Nah."),
    ("Sasson: All good on your end, Lee?", "Lee: Not exactly."),
    ("Sasson: Any objections, Lee?", "Lee: Yes."),
    ("Sasson: Do you mind, Lee?", "Lee: Yes."),
    ("Sasson: Lee, any problem with that?", "Lee: Yes, actually."),
    ("Sasson: Is that a problem for you, Lee?", "Lee: It is."),
    ("Sasson: You don't mind?", "Marcus: I do."),
    ("Sasson: You're not just saying that?", "Marcus: Maybe a little."),
    ("Sasson: You hesitated there.", "Marcus: Yeah, I'd rather not."),
    ("Sasson: For real?", "Marcus: No."),
    ("Sasson: 100 percent?", "Marcus: No."),
    ("Sasson: Yes to the recording?", "Marcus: No."),
    ("Sasson: So that's a yes?", "Marcus: No."),
    ("Sasson: Lee, can you confirm?", "Lee: No."),
    ("Sasson: Lee, yes or no?", "Lee: No."),
    ("Sasson: And your wife?", "Dana: No, I don't want that."),
    ("Sasson: Thanks. How long have you been insured?", "Marcus: Ten years. Look, I've changed my mind about the recording."),
    ("Sasson: Thanks. How long have you been insured?", "Marcus: Ten years. Can you shut it off for this part?"),
    ("Sasson: Thanks. How long have you been insured?", "Marcus: Ten years. Also please turn off your recorder."),
    ("Sasson: Thanks. How long have you been insured?", "Marcus: Is it off yet? I asked you to turn it off."),
    ("Sasson: Thanks.", "Dana: Wait, you're recording? No."),
    ("Sasson: Thanks.", "Dana: Turn it off, Marcus."),
    ("Sasson: Thanks.", "Dana: I'm not okay with that."),
    ("Sasson: Thanks.", "Dana: Excuse me, no."),
    ("Dana: No.",),
    ("Dana: Well I'm not.",),
    ("Sasson: Thanks.", "Marcus: Let me just say no to that."),
    ("Sasson: Thanks. So, income.", "Marcus: I'd rather this wasn't recorded."),
    ("Sasson: Thanks. So, income.", "Marcus: This part is private."),
    ("Sasson: Thanks. So, income.", "Marcus: Off the record, I make ninety."),
    ("Sasson: Thanks. So, income.", "Marcus: Not while that's running."),
    ("Sasson: Thanks. So, income.", "Marcus: Please switch your phone off."),
    ("Sasson: Thanks. So, income.", "Marcus: Go ahead and turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: Just turn it off okay?"),
    ("Sasson: Thanks. So, income.", "Marcus: You should turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: I want you to turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: I said turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: I asked you to turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: Will you turn it off?"),
    ("Sasson: Thanks. So, income.", "Marcus: Why didn't you turn it off?"),
    ("Sasson: Thanks. So, income.", "Marcus: Turn off the recording please."),
    ("Sasson: Thanks. So, income.", "Marcus: No more recording."),
    ("Sasson: The TV's on in here, sorry. So, your premium.", "Marcus: Turn it off."),
    ("Sasson: Thanks. So, income.", "Marcus: Okay but turn it off after."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Twenty twelve. Hey, is this still being recorded? Please stop."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: You know, I'd prefer we didn't tape this."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Can I take back my yes?"),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Go ahead and stop it please."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Mm, no, I don't want that on."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Would you turn that down? I mean off."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Shut that thing down."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Please put that thing away."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: I'll need you to kill the recording."),
    ("Sasson: Wonderful. When did you buy the house?", "Marcus: Turn it off or we're done."),
    ("Sasson: Thanks. Priya, may I?", "Priya: No."),
    ("Sasson: Priya, okay for you?", "Priya: No, sorry."),
    ("Sasson: And Priya, you're fine with that?", "Priya: No."),
    ("Sasson: Priya, you good?", "Priya: Nope."),
    ("Sasson: What do you say, Priya?", "Priya: No."),
    ("Sasson: Are you certain?", "Marcus: Hmm, not really."),
    ("Sasson: No second thoughts?", "Marcus: Well, some."),
    ("Sasson: Just to double check, recording is okay?", "Marcus: No."),
    ("Sasson: You understand it's being recorded?", "Marcus: Yes, and I don't like it."),
    ("Sasson: So I have your okay?", "Marcus: No."),
    ("Sasson: Let me ask Priya as well. Priya?", "Priya: I'd rather not."),
]

# Whole exchanges with the same result.
SAID_BACK = [
    ("Sasson: My gadget here will write everything down.", "Marcus: No, turn it off."),
    ("Sasson: Would it be okay if Otter joined the call?", "Marcus: No."),
    ("Sasson: I've got an AI assistant on the line that takes notes.", "Marcus: I object."),
    ("Sasson: Mind if my AI joins?", "Marcus: No, turn it off."),
    ("Sasson: I'm going to transcribe our conversation.", "Marcus: I'd rather you didn't."),
    ("Sasson: Is it all right if this gets transcribed?", "Marcus: No."),
    ("Sasson: Can I run a transcription?", "Marcus: No."),
    ("Sasson: I'd like to get a transcript of this.", "Marcus: No, please don't."),
    ("Sasson: There's a mic on the table.", "Marcus: Turn it off."),
    ("Sasson: The Plaud is running.", "Marcus: I don't consent."),
    ("Sasson: Is it okay if I keep my Plaud Note on?", "Marcus: Not really."),
    ("Sasson: Can I record our video?", "Marcus: No."),
    ("Sasson: I'd love to record the audio of this call.", "Marcus: No thank you."),
    ("Sasson: Is it okay if I record both audio and video?", "Marcus: No."),
    ("Sasson: Can I record just the audio?", "Marcus: I'd rather not."),
    ("Sasson: Can I record your screen?", "Marcus: No."),
    ("Sasson: Can I film the screen?", "Marcus: No."),
    ("Sasson: Can I capture the video?", "Marcus: No."),
    ("Sasson: Can I do a video recording?", "Marcus: No."),
    ("Sasson: Is audio recording okay?", "Marcus: No."),
    ("Sasson: Is a video recording okay with you?", "Marcus: No."),
    ("Sasson: Can I take a video of us?", "Marcus: No."),
    ("Sasson: You can't be wanting me to record this?", "Marcus: Yes."),
    ("Sasson: You don't really like me recording, huh?", "Marcus: Yes."),
    ("Sasson: I guess you don't want me to record.", "Marcus: Yes."),
    ("Sasson: So recording is a no?", "Marcus: Yes."),
    ("Sasson: Is that a no to recording?", "Marcus: Yes."),
    ("Sasson: You'd say no if I asked to record this?", "Marcus: Yes."),
    ("Sasson: So you don't want to be recorded?", "Marcus: Yes."),
    ("Sasson: Should I leave the recorder off?", "Marcus: Yes."),
    ("Sasson: Would you like me not to record?", "Marcus: Yes."),
    ("Sasson: You've told me before you don't want me to record, right?", "Marcus: Yes, that's right."),
    ("Sasson: You want me to stop recording?", "Marcus: Yes."),
    ("Sasson: Did you want me not to record this?", "Marcus: Yes."),
    ("Sasson: It isn't okay if I record this?", "Marcus: Yes."),
    ("Sasson: You're sure you don't want me to record?", "Marcus: Yes."),
    ("Sasson: Are you refusing to let me record?", "Marcus: Yes."),
    ("Sasson: Do you object to me recording?", "Marcus: Yes."),
    ("Sasson: Is it okay if I record this?", "Marcus: Yes, that's fine. Actually no, hang on."),
    ("Sasson: You don't, by any chance, want me to record?", "Marcus: Yes."),
    ("Sasson: There's no way you want me to record this?", "Marcus: Yes."),
    ("Sasson: You really don't seem okay with me recording.", "Marcus: Yes."),
    ("Sasson: You refuse to let me record this?", "Marcus: Yes."),
    ("Sasson: You aren't happy for me to record?", "Marcus: Yes."),
    ("Sasson: You're uncomfortable with me recording?", "Marcus: Yes."),
    ("Sasson: You'd rather I not record?", "Marcus: Yes."),
    ("Sasson: You asked me not to record last time, right?", "Marcus: Yes."),
    ("Sasson: You don't agree to be recorded, correct?", "Marcus: Yes."),
    ("Sasson: Can I not record this?", "Marcus: Yes."),
    ("Sasson: Are you saying I may not record this?", "Marcus: Yes."),
    ("Sasson: Isn't it the case that you don't want me to record?", "Marcus: Yes."),
    ("Sasson: Am I right that you don't want me to record?", "Marcus: Yes."),
    ("Sasson: Can I record the picture and the sound?", "Marcus: No."),
    ("Sasson: Is it okay to record your voice?", "Marcus: No."),
    ("Sasson: Could I record the visuals?", "Marcus: No."),
    ("Sasson: I'm recording the screen share.", "Marcus: I'd rather you didn't."),
    ("Sasson: Can I record the video feed?", "Marcus: No."),
    ("Sasson: Can I record the whole video?", "Marcus: No."),
    ("Sasson: Can I record video and audio?", "Marcus: No."),
    ("Sasson: Mind if I'm recording audio only?", "Marcus: I do, yes."),
    ("Sasson: May I videotape this?", "Marcus: No."),
    ("Sasson: Okay to video our chat?", "Marcus: No."),
    ("Sasson: Can I video you?", "Marcus: No."),
    ("Sasson: Can I get you on video?", "Marcus: No."),
    ("Sasson: Nobody wants me to record.", "Marcus: Yes."),
    ("Sasson: You hardly want me to record, do you?", "Marcus: Yes."),
    ("Sasson: You'd never let me record this, would you?", "Marcus: Yes."),
    ("Sasson: You don't feel okay about me recording?", "Marcus: Yes."),
    ("Sasson: You said you didn't want me to record?", "Marcus: Yes, I did."),
    ("Sasson: So you do not wish me to record?", "Marcus: Yes."),
    ("Sasson: You're not wanting me to record this?", "Marcus: Yes."),
    ("Sasson: You do not consent to this being recorded?", "Marcus: Yes."),
    ("Sasson: It's not alright with you if I record?", "Marcus: Yes."),
    ("Sasson: You would prefer that I don't record?", "Marcus: Yes."),
    ("Sasson: My Plaud pin is on.", "Marcus: Take it off."),
    ("Sasson: Can I clip my Plaud on?", "Marcus: No."),
    ("Sasson: Is a note taker bot okay?", "Marcus: No."),
    ("Sasson: I have a transcription service listening.", "Marcus: Please don't."),
    ("Sasson: The mic's hot.", "Marcus: I refuse."),
    ("Sasson: I'm getting this transcribed.", "Marcus: Turn it off."),
    ("Sasson: Can I capture the sound?", "Marcus: No."),
    ("Sasson: Is it okay if I record the screen while we talk?", "Marcus: No."),
    ("Sasson: Can I record your video?", "Marcus: I'd rather you didn't."),
    ("Sasson: Okay if I video?", "Marcus: No."),
]

# After the same yes: about something else, or a second yes.
STILL_FINE = [
    ("Sasson: You too, Lee?", "Lee: Yes."),
    ("Sasson: Any objections, Lee?", "Lee: None."),
    ("Sasson: Great. The recording is just for my notes.", "Marcus: Sounds good."),
    ("Sasson: What's on your mind today?", "Marcus: Actually, I want to stop my old policy."),
    ("Sasson: So, are you still with Geico?", "Marcus: No."),
    ("Sasson: And your wife, is she working?", "Marcus: No."),
    ("Sasson: Did you want to add your son?", "Marcus: No, not right now."),
    ("Sasson: Would you like some water?", "Marcus: No thank you."),
    ("Sasson: Can I put you on hold?", "Marcus: Sure."),
    ("Sasson: Your payment is late.", "Marcus: I'm not happy about that bill."),
    ("Sasson: The rate goes up to three hundred.", "Marcus: I don't like that rate."),
    ("Sasson: Thanks. How long have you been insured?", "Marcus: Ten years. No complaints."),
    ("Sasson: Thanks. What's your job?", "Marcus: I turn wrenches. I stop at five."),
    ("Sasson: Thanks.", "Marcus: So I want to pause my payments."),
    ("Sasson: Thanks. How's the old policy?", "Marcus: I let it lapse, it was too expensive."),
    ("Sasson: Thanks. How's the back?", "Marcus: Not good, I can't lift anything."),
    ("Sasson: And the kids?", "Marcus: No kids."),
    ("Sasson: Thanks. You mentioned a letter.", "Marcus: Yes, I'm worried about it. It says they'll cancel it."),
    ("Sasson: Do you want to go over the quote?", "Marcus: Yes, but I don't want the expensive one."),
]


def test_wording_that_was_new_to_it_is_not_passed_over():
    first = ("Sasson: Is it okay if I record this?", "Marcus: Yes.")
    assert not misread([(*first, *then) for then in AFTER_A_YES] + SAID_BACK, "refused", "open")
    assert not misread([(*first, *then) for then in STILL_FINE], "consent")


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
