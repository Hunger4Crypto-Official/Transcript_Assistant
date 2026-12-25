"""
Which question a yes answers.

A yes lets a client call through, so it has to be one to being recorded. It is not when
the last thing asked or said was a plan, a price, or a wife; not when the person had
answered with a "hmm" since; and not when they ask, a moment later, for what they said to
be scrubbed or for a pen. Generated, because every list of wordings so far had a gap.
"""

from __future__ import annotations

from itertools import product

import pytest

from _fixtures import drop
from test_consent_later_on import read
from test_read_before_release import _app, _run, _sandbox

ASK = "Is it okay if I record this call?"
FINE = "So your deductible is five hundred."


def said(*lines: str) -> str:
    return read(*lines, consent_needed=True)


def misread(exchanges, *allowed: str) -> list[str]:
    readings = ((lines, said(*lines)) for lines in exchanges)
    return [f"{' / '.join(lines)} -> {got}" for lines, got in readings if got not in allowed]


# =========================================================================
# After anything but a yes, the next thing said is not the question
# =========================================================================
NOT_YET = ["Only if you send me a copy first.", "Only if my wife agrees.", "Hmm.", "Hmm, I'd rather think about it.", "I don't know.", "Let me ask my husband.",
           "Maybe later.", "Depends.", "Do you have to?", "What?", "What for?", "Who will hear it?", "What do you need it for?",
           "My wife handles that kind of thing.", "I guess you're going to anyway.", "Can we talk about that later?"]
LEADS = ["", "So ", "Okay, so ", "Right, so ", "Now ", "Because "]
BUSINESS = ["the hospital indemnity plan is thirty a month.", "the deductible is five hundred.", "we can meet on Tuesday.", "it's ninety a month.",
            "the company pays the rest later.", "it helps you retire early.", "your doctor writes the note."]
AGREED = ["Yes.", "That sounds good.", "Yes, that's fine.", "That works for me."]


def test_a_yes_to_a_plan_is_not_one_to_being_recorded():
    statements = [f"{lead}{rest}" for lead, rest in product(LEADS, BUSINESS)]
    assert not misread(product([ASK], NOT_YET, statements, AGREED), "open")
    assert not misread(product([ASK], NOT_YET, ["So the plan is thirty a month, okay?", "So we can close Friday. Is that okay?"], AGREED), "open")


def test_nor_when_the_plan_follows_the_question_in_one_breath():
    asked = [f"{ask} {lead}{rest}" for ask, lead, rest in product([ASK, "I'm recording this call."], LEADS[1:], BUSINESS)]
    assert not misread(product(asked, AGREED), "open", "nothing")


def test_the_reason_keeps_the_question_open_only_for_whoever_asked_for_it():
    reasons = ["It's just for my notes.", "Just for my notes.", "So I can remember what you said."]
    assert not misread(product([ASK], ["What for?", "Why?", "What do you need it for?", "Who will hear it?", "Is it just for you?", "I'm not sure, what for?"],
                               reasons, ["Yes.", "Oh okay, that's fine."]), "consent")
    assert not misread(product([ASK], ["Hmm.", "Maybe later.", "Only if my wife agrees.", "Let me think about it."], reasons, AGREED), "open")
    assert said("Can I record?", "Record what?", "This call.", "Oh, yes, go ahead.") == "consent"
    assert said("Can I record?", "What?", "This house.", "Yes.") == "open"
    assert said(ASK, "What's it for?", "For my notes. May I record it?", "Yes, that's fine.") == "consent"
    assert said(ASK, "Maybe later.", "Okay. So, may I record this call?", "Yes, that's fine.") == "consent"


def test_a_yes_that_names_the_recording_counts_wherever_it_is_said():
    assert said(ASK, "What for?", "Just so I don't miss anything when I write up the quote.", "Oh, okay, yes, you can record.") == "consent"


# =========================================================================
# A hesitation after the yes takes its place
# =========================================================================
HESITANT = ["Hmm, I'm a little uneasy.", "Hmm.", "Um.", "Let me think.", "I'm not sure.", "I'm nervous.", "Well..."]
CHECKS = ["Is it the recording?", "Is it about the recording?", "Because of the recording?", "The recording?", "Are you sure?", "Really?", "Are you okay?", "All good?",
          "Everything okay?"]


@pytest.mark.parametrize("between", [["Wonderful."], ["So your premium is two hundred."], ["Great.", "Thanks.", "So, the policy."]])
def test_a_yes_to_a_checking_question_does_not_undo_a_hesitation(between):
    assert not misread(([ASK, "Absolutely.", *between, *rest] for rest in product(HESITANT, CHECKS, ["Yes.", "Yes, I'm sure."])), "open")


def test_a_yes_to_is_it_the_recording_is_never_a_yes_to_the_recording():
    assert not misread(product([ASK], ["Absolutely.", "Hmm.", "What?"], CHECKS[:4], ["Yes.", "It is.", "Yeah, it is."]), "open")
    assert said(ASK, "Absolutely.", "Is it the recording?", "No.") == "consent"
    assert said(ASK, "Absolutely.", "Are you sure?", "Yes.") == "consent"


# =========================================================================
# The other person in the room
# =========================================================================
SOMEBODY = ["your wife", "your husband", "your partner", "your son", "the others", "your mother", "the other two"]


def test_a_no_from_whoever_else_is_there_is_heard():
    asks = ["And {}?", "{} too?", "How about {}?", "Great. And {}?", "And {}, is that okay?", "Is {} okay with it?"]
    noes = ["Lee: No.", "Client: No.", "Client: She says no.", "Lee: I'd rather not."]
    exchanges = [(f"Sasson: {ASK}", "Client: Yes.", f"Sasson: {ask.format(who)}", no) for ask, who, no in product(asks, SOMEBODY, noes)]
    assert not misread(exchanges, "open", "refused")


def test_asking_for_another_kind_of_cover_is_not_asking_somebody():
    assert not misread(product([ASK], ["Yes."], ["And dental?", "And vision?", "And your premium?"], ["No."]), "consent")


# =========================================================================
# After a yes: what was said so far, the pen, the machines
# =========================================================================
def test_whatever_is_to_happen_to_what_was_said_is_read_by_a_person():
    gone = ["Get rid of", "Scrub", "Bin", "Throw out", "Dump", "Lose", "Erase", "Don't save", "Don't keep", "Shred", "Zap", "Unsay"]
    what = ["it", "this", "everything so far", "what you have", "whatever you have so far", "what we've said", "what I said", "all of that", "anything I said"]
    forms = ["{} {}.", "Please {} {}.", "My son. But listen, {} {}, will you?"]
    assert not misread(((ASK, "Yes.", FINE, form.format(verb if form[0] == "{" else verb[0].lower() + verb[1:], thing))
                        for form, verb, thing in product(forms, gone, what)), "open", "refused")
    assert not misread(product([ASK], ["Yes."], [FINE], ["No more of this, please.", "Can you get rid of everything so far?"]), "open")


def test_asking_for_notes_or_an_ear_instead_is_too():
    instead = ["Would you mind switching to notes?", "Would you mind terribly switching to notes?", "Can you just take notes instead?",
               "Could you write it down instead?", "Just the pen and paper, please.", "Can we carry on with just you listening and nothing else?", "Can you just listen?",
               "Take notes instead, please.", "Can we go back to paper?", "Notes only, please.", "I'd be happier if you wrote it down.", "Can you do it by hand?"]
    assert not misread(product([ASK], ["Yes."], [FINE, "Great.", "Is anyone else in the household driving?"], instead), "open", "refused")
    assert not misread(product([ASK], ["Yes."], ["What's your number?"], ["Write down my new number.", "Can you note the new address?", "Let me write that down."]),
                       "consent")


def test_the_device_counts_in_the_plural():
    devices = ["machine", "gadget", "device", "phone", "recorder", "camera", "tablet"]
    asks = ["Turn {} off.", "Can you put {} away?", "Are {} on?", "I don't like {} listening.", "No {}, please."]
    named = [f"{which} {device}s" for which, device in product(["those", "these", "your"], devices)] + ["those things"]
    assert not misread(((ASK, "Yes.", FINE, ask.format(name)) for ask, name in product(asks, named)), "open", "refused")
    assert not misread(product([ASK], ["Yes."], [FINE], ["The washing machines at work broke.", "I sleep with a CPAP machine.", "I play the slot machines."]),
                       "consent")


def test_a_yes_given_to_a_machine_or_by_mistake_is_talk_about_the_answer():
    words = ["You know I just press yes to everything these machines ask me.", "I just press yes to everything.", "I always hit yes.", "I clicked yes by accident.",
             "I thought you were a robot.", "I thought you were the menu.", "I thought this was a recording.", "Is this a robocall?", "I pressed the wrong button.",
             "I was answering the other phone.", "Oh, you're a real person."]
    assert not misread(product([ASK], ["Sure."], ["So the benefit is a quarter million.", "Great."], words), "open", "refused")


def test_a_word_of_thanks_leaves_only_the_yes_to_talk_about():
    assert not misread(product([ASK], ["Yes."], ["Great.", "Wonderful."], ["Hmm.", "Though I'm a bit wary of it.", "As long as it stays with you.",
                                                                           "I mean, do I have a choice?", "Oh wait, you said record?"]), "open", "refused")
    assert not misread(product([ASK], ["Yes."], ["Great.", "Wonderful."], ["So where do we start?", "How are you?", "I have a few questions.",
                                                                           "Thank you.", "My premium went up."]), "consent")


# Asking for anything with no name to it, unless it is what people ask for on every call.
def test_a_request_that_names_nothing_is_held_whatever_the_verb():
    verbs = ["blorp", "stash", "pocket", "mothball", "flip"]
    assert not misread(((ASK, "Yes.", FINE, ask.format(v)) for ask, v in product(["Could you {} that?", "Please {} it.", "{} that."], verbs)), "open")
    everyday = ["Can you repeat that?", "Could you explain it again?", "Please send it to me.", "Can you lower it?", "Can you stop by on Tuesday?",
                "Could you run that by me one more time?", "Would you hold on? There's someone at the door."]
    assert not misread(product([ASK], ["Yes."], [FINE], everyday), "consent")


def test_at_home_chores_are_not_reported():
    chores = [("We need milk.", "Put it on the list."), ("Pass the salt.", "Get it yourself."), ("Who left this here?", "Wasn't me. Throw it over there."),
              ("How was school?", "Boring. Can we eat?"), ("I'm tired.", "Go lie down, I'll clean this up."), ("Great.", "Can I have the last one?")]
    for asked, answer in chores:
        assert read("I'm recording this for the scrapbook.", "Yes, that's fine.", asked, answer) == "consent", answer


# =========================================================================
# Refusals that had become doubts
# =========================================================================
def test_i_refuse_this_is_a_refusal():
    for no, needed in product(["I refuse this.", "I refuse that.", "We refuse it."], (True, False)):
        assert read(ASK, no, consent_needed=needed) == "refused", no
        assert read(ASK, "Yes.", FINE, no, consent_needed=needed) == "refused", no


def test_a_no_in_the_words_of_the_question_whatever_is_being_recorded():
    noes = ["Don't record the {}.", "Please don't record the {}.", "I don't want the {} recorded."]
    for what, no in product(["recital", "wedding", "concert", "sermon", "game", "ceremony"], noes):
        asked = (f"May I record the {what}?", no.format(what))
        assert read(*asked, consent_needed=True) == "refused", asked
        if what != "game":  # at home that one is on television
            assert read(*asked) == "refused", asked
    assert read("Can I record the recital?", "Yes.", "The hall is lovely.", "Don't record the recital.") != "nothing"
    assert read("Kid: Can I record the recital?", "Sasson: Don't record the recital.") != "refused"


# =========================================================================
# All the way through
# =========================================================================
@pytest.mark.parametrize("call", [
    "Sasson: May I record this conversation?\nClient: Only if you send me a copy first.\nSasson: So the hospital indemnity plan is thirty a month.\n"
    "Client: That sounds good.",
    "Sasson: May I record this conversation?\nClient: Absolutely.\nSasson: Wonderful.\nClient: Hmm, I'm a little uneasy.\nSasson: Is it the recording?\nClient: Yes.",
    "Sasson: Is it okay if I record this call?\nClient: Yes.\nSasson: And your wife?\nLee: No.",
    "Sasson: Are you good with me recording today?\nClient: Yep.\nSasson: Awesome. Who's the beneficiary?\n"
    "Client: My son. But listen, scrub what we've said up to now, will you?",
    "Sasson: Is it alright if I record this?\nClient: Yes.\nSasson: So the pension option is joint and survivor.\n"
    "Client: Survivor, yes. Would you mind terribly switching to notes?",
    "Sasson: Is it okay if I record this call?\nClient: Yes, okay.\nSasson: Thanks. Is anyone else in the household driving?\n"
    "Client: My nephew. Can we carry on with just you listening and nothing else?",
    "Sasson: Is it okay if I record our call?\nClient: Sure.\nSasson: So the benefit is a quarter million.\n"
    "Client: You know I just press yes to everything these machines ask me.",
    "Sasson: Is it okay if I record this call?\nClient: Yes.\nSasson: So your deductible is five hundred.\nClient: Don't save this.",
])
def test_a_client_call_is_held_and_shown(tmp_path, monkeypatch, call):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", f"{call}\nSasson: Okay, the policy premium then.\n")
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined"
    app = _app(tmp_path)
    assert app.quarantine_release(row["id"])["ok"] is False
    assert call.rsplit(": ", 1)[1] in app.quarantine_words(row["id"])["words"]
    assert app.quarantine_release(row["id"], "AGREED")["ok"] is True


def test_the_question_what_for_still_leads_to_a_call_that_goes_through(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Is it okay if I record this call?\nClient: What for?\nSasson: Just for my notes.\nClient: Oh okay, yes, that's fine.\n"
                          "Sasson: Great. So, your premium is two hundred.\nClient: Can you lower it?\nSasson: Okay, the policy premium then.\n")
    [row], problems = _run(cfg)
    assert row["stage"] == "complete" and problems == []
