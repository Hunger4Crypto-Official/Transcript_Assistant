"""
What a yes is worth once somebody has gone on talking.

A yes is the one reading that lets a client call through, so nothing said after it
may be read more kindly for having come after it. The lists of objections are never
complete; what is pinned here is the net behind them. After a yes, a person reads
whatever mentions recording, whatever talks about the answer that was given, and any
no that nothing they were asked explains.
"""

from __future__ import annotations

import time
from itertools import product

import pytest

from _fixtures import drop
from plaud_bridge.compliance.consent import detect_consent
from plaud_bridge.models import Segment, Transcript
from test_consent_language import CONSENT, DOUBTFUL, FLAGGED, ORDINARY, REFUSED, UNCLEAR
from test_consent_later_on import SECOND_THOUGHTS, STILL_FINE, TURN_IT_OFF, read
from test_read_before_release import _app, _run, _sandbox

YES = ("May I record this conversation?", "Absolutely.")


def after_a_yes(*lines: str) -> str:
    return read(*YES, *lines, consent_needed=True)


def misread(exchanges, *allowed: str) -> list[str]:
    readings = ((lines, after_a_yes(*lines)) for lines in exchanges)
    return [f"{' / '.join(lines)} -> {got}" for lines, got in readings if got not in allowed]


# =========================================================================
# A yes corrected after a word of thanks
# =========================================================================
# The last few are in no list, and are not to be put in one.
THANKS = ["Wonderful.", "Great.", "Thank you.", "Okay, thanks.", "Perfect, I appreciate it.", "Super.", "Lovely.", "Alrighty then."]
NO_AFTER_ALL = ["No.", "Absolutely not.", "Absolutely not, I was going to say. You cut me off.", "I meant no.", "No, sorry, I meant no.",
                "Sorry, that was a no.", "That wasn't a yes.", "Of course not, I was about to say.", "You cut me off. I was saying not really.",
                "Certainly not.", "No way.", "Never.", "Not a chance.", "Hey, that wasn't an answer.", "Not so fast.", "Let me finish.",
                "I hadn't finished.", "But not the whole thing.", "None of that.", "Except I don't want to.", "I'm kidding. You can't."]


def test_after_thanks_a_no_can_only_be_about_the_recording():
    assert not misread(product(THANKS, NO_AFTER_ALL), "open", "refused")


def test_a_polite_no_to_being_thanked_is_not_one():
    assert not misread([("Thank you.", "No, thank you."), ("Great, thanks.", "Not at all."), ("Great.", "No problem."), ("Thank you.", "No worries.")],
                       "consent")
    assert not misread([("Wonderful.", "No, thank you."), ("Wonderful.", "Not at all.")], "open", "refused")


ABOUT_THE_ANSWER = ["That was a no.", "That wasn't a yes.", "I meant no.", "Strike my yes.", "My answer is no.", "I spoke too soon.",
                    "You cut me off back there.", "I never agreed to it.", "No. And that first yes, I didn't mean it.", "You heard that wrong."]


def test_talk_about_the_answer_takes_it_back_anywhere_in_the_window():
    said_first = ["So, your policy is a twenty year term.", "Do you smoke?", "What's your date of birth?", "Tell me about the house."]
    assert not misread(product(said_first, ABOUT_THE_ANSWER), "open", "refused")


def test_agreeing_that_it_was_no_yes_is_not_a_yes():
    doubted = ["Was that a no?", "So no?", "Is that a no then?", "Did you mean no?", "Did I hear a no?", "Sounds like a no.", "And do you refuse?", "You refuse?",
               "Do you disagree?", "Do you object?", "Want to change your answer?", "Do you want to take that back?", "Are you having doubts?",
               "Having second thoughts?", "You don't sound sure.", "You'd rather not?", "Reluctant?"]
    assert not misread(product(doubted, ["Yes.", "Yeah.", "Right.", "It is.", "A little."]), "open", "refused")
    assert not misread([("Was that a yes?", "No."), ("Did you say yes?", "No.")], "open", "refused")
    assert not misread([("Was that a yes?", "Yes."), ("So that's a yes?", "Yes."), ("Do you object?", "No."), ("You don't sound sure.", "No, it's fine."),
                        ("So no accidents?", "Right."), ("You agreed to the policy in May.", "Right."), ("You don't look sixty.", "Thank you.")], "consent")


def test_a_bare_no_that_answers_nothing_is_read_by_a_person():
    assert not misread(product(["So, your policy is a twenty year term.", "What's your date of birth?", "Where do you live now?", "How much do you earn?"],
                               ["No.", "Absolutely not.", "No, sorry."]), "open", "refused")


def test_only_a_later_yes_from_the_same_person_settles_it():
    back = ("Wonderful.", "Absolutely not, I was going to say.")
    assert after_a_yes(*back, "Can I record this, then?", "Yes, that's fine.") == "consent"
    assert after_a_yes(*back, "Sasson: Can I record this, then?", "Dana: Yes, that's fine.") == "open"
    assert after_a_yes(*back, "So, your premium.", "It went up.") == "open"
    two = ("Sasson: May I record this?", "Marcus: Yes.", "Sasson: And you, Dana?", "Dana: Yes.", "Sasson: Wonderful.", "Marcus: Not so fast.")
    assert read(*two, consent_needed=True) == "open"
    assert read(*two, "Sasson: Is it okay if I record this?", "Marcus: Yes, that's fine.", consent_needed=True) == "consent"
    hers = ("Sasson: May I record this?", "Marcus: Yes.", "Sasson: Wonderful.", "Dana: Can we do this part unrecorded?")
    assert read(*hers, "Sasson: Is it okay if I record this?", "Marcus: Yes, that's fine.", consent_needed=True) == "open", "his yes is not hers"


# =========================================================================
# Anything that mentions recording
# =========================================================================
def test_whatever_mentions_recording_after_a_yes_is_read_by_a_person():
    said = ["Can we do this part unrecorded? The money part.", "Could the next bit be unrecorded?", "I'd like this part to be unrecorded.",
            "Can we have a non-recorded chat?", "I'll only say that untaped.", "Skip recording the medical stuff.", "I want that bit cut from the recording.",
            "The medical stuff shouldn't be recorded.", "Is this still going on tape?", "Do you have to keep a transcript?",
            "My husband hates recorders.", "Who gets to hear it?", "This part I'd like kept out.", "That stays between you and me."]
    assert not misread(product(["So, your policy is a twenty year term.", "Any health conditions?", "Great."], said), "open", "refused")


PARTS = ["the part about my health", "the audio", "the medical part", "the rest of it", "the health questions", "my date of birth", "their names", "what I earn"]


def test_not_recording_a_part_of_it_is_a_refusal():
    said = [form.format(part) for form, part in product(["Don't record {}.", "I don't want you to record {}.", "Please don't record {}, okay?"], PARTS)]
    said += ["Don't tape the rest.", "You can't record the rest.", "Ninety. But don't let that be recorded."]
    assert not misread(product(["Great. So, any health conditions?", "Great."], said), "refused")


def test_a_show_and_a_box_are_no_part_of_it():
    for said in ("Don't record over my show.", "Don't tape the box yet."):
        assert after_a_yes("So, the move.", said) != "refused", said
    assert after_a_yes("Any hobbies?", "I tape the football game on Sundays.") == "consent"
    assert after_a_yes("Any violations?", "Nothing on my driving record.") == "consent"


def test_nothing_is_read_more_kindly_for_having_come_after_a_yes():
    """Every line of every table, said out of nowhere and said after a yes."""
    weight = {"consent": 0, "nothing": 0, "open": 1, "refused": 2}
    said = {line.split(": ", 1)[1] for table in (REFUSED, DOUBTFUL, UNCLEAR, ORDINARY, FLAGGED)
            for lines in table for line in lines if not line.startswith("Sasson")}
    worse = []
    for line in sorted({*said, *TURN_IT_OFF, *SECOND_THOUGHTS}):
        alone, after = read("So, your premium.", line, consent_needed=True), after_a_yes("So, your premium.", line)
        if weight[after] < weight[alone]:
            worse.append(f"{line}: {alone} -> {after}")
    assert len(said) > 500 and not worse


def test_nor_for_having_come_after_the_announcement():
    said = "I won't talk on record."
    for before in (("So, your premium.",), ("I'm recording this.", "My premium went up.", "And the car?")):
        assert read(*before, said, consent_needed=True) == "open", before


# =========================================================================
# What it costs
# =========================================================================
EVERYDAY = [
    ("So, do you smoke?", "No, I don't smoke."), ("What's your address?", "I'm not sure about the address, we just moved."),
    ("Any health conditions?", "No, nothing serious."), ("How's the family?", "Can't complain."), ("Do you have a mortgage?", "No."),
    ("Do you have a mortgage?", "Not anymore."), ("Have you ever been declined?", "Never."), ("When did you last see a doctor?", "Never."),
    ("Great. So tell me about your job.", "I'm not working right now, actually."), ("Any surgeries?", "None."), ("And do you drink?", "Not really."),
    ("Thanks. So your current premium is two hundred.", "No, it's two forty now."), ("Good. So you have two kids.", "No, three."),
    ("Good. And you're with Geico.", "Not anymore, I switched to Progressive."), ("Great. Did you get my email?", "No, I never saw it."),
    ("Great. Did you bring the statement?", "Sorry, I forgot it."), ("Good. So, the annuity.", "I'm not sure I want one."),
    ("Wonderful.", "I wanted to ask about my premium, it's not what you quoted."), ("Great. We'll go over the policy first.", "Okay, I haven't read it."),
    ("Can I get your zip code?", "Sorry, I didn't catch that."), ("I see you called last week.", "No, that was my husband."),
    ("The rate went up in March.", "That's not right."), ("Do you own the home?", "No, it's in my mother's name."),
    ("Is anyone else on the call?", "No, just me."), ("What do you know about term life?", "Nothing, really."),
    ("Who's your current carrier?", "I don't have one."), ("Let me share my screen.", "I can't see it."), ("Can you see my screen?", "No, not yet."),
    ("What are you worried about?", "I don't want to be a burden."), ("I sent you a form last week.", "Sorry, I didn't fill it out yet."),
    ("I hope the weather is better there.", "No, it's pouring."), ("Any prescriptions?", "My blood pressure pills, nothing else."),
    ("Great. How can I help?", "I can't afford my policy anymore."), ("Is this a good number for you?", "No, use my cell."),
    ("What about your wife, does she have coverage?", "No, she doesn't have any."), ("So, you're retiring next year.", "Not if I can help it."),
]


def test_an_everyday_no_leaves_the_yes_alone():
    assert not misread(EVERYDAY, "consent")


def test_no_honest_yes_in_the_tables_is_held_by_the_stricter_reading():
    def held(lines) -> bool:
        said = [Segment(i * 4.0, i * 4.0 + 3.0, line.split(": ", 1)[1], line.split(": ", 1)[0]) for i, line in enumerate(lines)]
        return not detect_consent(Transcript(segments=said), 90.0, "Sasson", consent_needed=True).complete

    assert not [lines for lines in CONSENT if held(lines)]
    assert not misread(STILL_FINE, "consent")


# =========================================================================
# Something else is turned down
# =========================================================================
TV = ["let me turn the TV down.", "let me turn down the TV.", "let me turn the television down.", "let me turn the radio down first.",
      "let me turn that TV off.", "let me switch off the radio.", "I'll shut the kitchen radio off."]


def test_turning_a_television_down_is_waiting_and_not_refusing():
    for said in TV:
        waits = ("Is it okay if I record?", f"Hold on, {said}", "Sure.")
        assert read(*waits, "Okay, I'm back.", consent_needed=True) == "open", said
        for yes in ("Okay, I'm back. Yes, you can record.", "Yes, you can record.", "Back. Sure, go ahead and record."):
            assert read(*waits, yes, consent_needed=True) == "consent", (said, yes)
        assert read(*waits, "Actually, don't record.", consent_needed=True) == "refused", said


def test_turning_the_recorder_off_still_refuses():
    for said in ("Turn it off.", "Turn that recorder off.", "Switch off that thing.", "Turn the TV down and turn that off.", "Turn the phone off."):
        assert read("Is it okay if I record?", said, consent_needed=True) == "refused", said


def test_a_bare_yes_after_the_question_has_passed_is_not_one():
    assert read("Is it okay if I record?", "Hold on, let me turn the TV down.", "Sure.", "Yes.", consent_needed=True) == "open"


# =========================================================================
# One block of text
# =========================================================================
def test_an_hour_of_talk_in_one_block_is_read_quickly():
    words = "So the premium went up again and I wanted to ask about that. Is it the same policy? Yes, it is. " * 320
    assert len(words.split()) > 6000
    started = time.perf_counter()
    detect_consent(Transcript(segments=[Segment(0.0, 3600.0, words, "SPEAKER_00")]), 90.0, "Sasson", consent_needed=True)
    assert time.perf_counter() - started < 15


# =========================================================================
# All the way through
# =========================================================================
@pytest.mark.parametrize("said", [
    "Sasson: Wonderful.\nClient: Absolutely not, I was going to say. You cut me off.",
    "Sasson: Okay, the policy you have now is a twenty year term.\nClient: Can we do this part unrecorded? The money part.",
    "Sasson: Great. So, any health conditions?\nClient: I want that bit kept off the recording.",
])
def test_a_client_call_is_held_until_somebody_reads_it(tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", f"Sasson: May I record this conversation?\nClient: Absolutely.\n{said}\nSasson: Okay, the policy premium then.\n")
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined"
    app = _app(tmp_path)
    assert app.quarantine_release(row["id"])["ok"] is False
    assert said.rsplit(": ", 1)[1] in app.quarantine_words(row["id"])["words"]
    assert app.quarantine_release(row["id"], "AGREED")["ok"] is True


def test_not_recording_a_part_is_a_refusal_the_app_has_no_release_for(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Is it okay if I record this call?\nClient: Yes, that's fine.\nSasson: Great. So, any health conditions?\n"
                          "Client: Don't record the part about my health.\nSasson: Okay, the policy premium then.\n")
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined" and row["consent_status"] == "refused"
    assert _app(tmp_path).quarantine_release(row["id"], "AGREED")["ok"] is False


def test_an_everyday_call_still_goes_through(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: May I record this conversation?\nClient: Absolutely.\nSasson: Great. Do you smoke?\nClient: No, never.\n"
                          "Sasson: Okay, the policy premium then.\nClient: No, it's two forty now.\n")
    [row], problems = _run(cfg)
    assert row["stage"] == "complete" and problems == []
