"""
What a yes is worth once somebody has gone on talking.

A yes is the one reading that lets a client call through, so nothing said after it
may be read more kindly for having come after it. The lists of objections are never
complete; what is pinned here is the net behind them. After a yes, a person reads
whatever mentions recording or the device, whatever asks for something unnamed to stop,
whatever talks about the answer that was given, and any no that nothing they were asked
explains.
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
# A yes to a question about the last thing they said
# =========================================================================
TAKEN_BACK = ["No.", "Absolutely not, I was going to say.", "That wasn't a yes.", "Sorry, that was a no.", "I meant no.", "I changed my mind.",
              "Can we do this part unrecorded?", "Can we pause it?", "Is this still going on tape?", "Hmm, I'd rather think about it."]
HESITATED = ["Hmm.", "Hmm, I'd rather think about it.", "I'm not sure.", "Maybe.", "I guess.", "Well...", "Um.", "If you must."]
CHECKS = ["Are you sure?", "Oh, you sure?", "Sure?", "Really?", "Are you sure about that?", "Oh. You certain?", "Is it the recording?", "Is it about the recording?",
          "Are you okay?", "Everything okay?", "All good?", "Are we good?", "Still okay?", "And you?"]
YESES = ["Yes.", "Yes, I'm sure.", "Absolutely.", "I am."]


def test_a_yes_to_are_you_sure_confirms_what_was_said_last():
    thanks = ["Wonderful.", "Thanks. So, your policy is a twenty year term."]
    assert not misread(product(thanks, TAKEN_BACK, [*CHECKS, "Is that okay?", "I'm recording this for my notes."], YESES), "open", "refused")
    hesitant = [("May I record this conversation?", *rest) for rest in product(HESITATED, CHECKS, YESES)]
    assert not [lines for lines in hesitant if read(*lines, consent_needed=True) not in ("open", "refused")]


def test_it_still_confirms_a_yes():
    checks = ["Are you sure?", "You sure?", "Really?", "Sure?"]
    assert not misread(product(checks, ["Yes.", "Yes, I'm sure.", "Absolutely."]), "consent")


def test_only_a_question_that_asks_to_record_settles_it():
    fresh = ["Is it okay if I record this?", "Can I record this, then?", "May I record this conversation?"]
    assert not misread(product(["Wonderful."], TAKEN_BACK[1:5], fresh, ["Yes, that's fine."]), "consent")
    assert read("Can I record?", "Hmm.", "Is that okay?", "Yes, that's fine.", consent_needed=True) == "consent"


def test_a_yes_to_recording_a_part_is_not_one_to_all_of_it():
    for ask in ("Is it okay if I record only the first part?", "Can I record just the beginning?", "May I record just this bit?"):
        assert read(ask, "Yes, that's fine.", consent_needed=True) == "open", ask
        assert read(ask, "No.", consent_needed=True) == read("Can I record this?", "No.", consent_needed=True), ask
        assert after_a_yes("Wonderful.", "That wasn't a yes.", ask, "Yes.") == "open", ask
    assert read("Can I record this, just for my notes?", "Yes.", consent_needed=True) == "consent"


# =========================================================================
# Something else named beside it
# =========================================================================
BESIDE_A_TV = ["The radio's off. I object to this.", "I refuse, and the TV is on.", "I don't consent. Sorry, the TV is loud.",
               "I'll turn the TV off, you turn that off.", "Turn that off, please, not the TV.", "Turn the light off and switch that off.",
               "My TV's off. Now turn yours off.", "Turn yours off.", "I changed my mind. Sorry, the TV is loud.", "Can you turn that off?"]


def test_a_television_does_not_excuse_an_objection():
    before = ["So, your premium is two hundred a month.", "Great.", "Great. That light shows it's running.", "Is that your TV I hear?"]
    assert not misread(product(before, BESIDE_A_TV), "open", "refused")
    assert not misread(product(before, BESIDE_A_TV[:3]), "refused")
    for said in BESIDE_A_TV[:3]:
        assert read("I'm recording this.", said) == "refused", (said, "on every profile")


def test_at_home_the_television_is_still_the_television():
    assert read("I'm recording this.", "Yes, that's fine.", "The TV is loud.", "Turn it off.") == "consent"


# =========================================================================
# By topic: the device, something unnamed that is to stop, and the yes itself
# =========================================================================
STOPS = ["end", "stop", "shut", "kill", "erase", "delete", "forget", "wipe", "close", "cut", "pause"]
ORDERS = ["Please {} {}.", "Can you {} {}?", "I'd like you to {} {}.", "Yes, Luis. Please {} {}.", "You can {} {} now."]
BENEFICIARY = "Thanks. So the beneficiary is your brother Luis."


def test_an_order_about_something_unnamed_is_read_by_a_person():
    for stop, form, what in product(STOPS, ORDERS, ["it", "that", "all of it", "everything so far", "that thing"]):
        assert after_a_yes(BENEFICIARY, form.format(stop, what)) in ("open", "refused"), form.format(stop, what)
    assert not misread(product([BENEFICIARY], ["End it please.", "Delete everything so far, please.", "You know what, forget the audio."]), "open", "refused")
    assert read("I'm recording this.", "End it, please.", consent_needed=True) == "open"


def test_asking_whether_it_is_still_on_is_too():
    said = ["Is that still going?", "Is it still on?", "Is that still running?", "Is this thing still on?", "Still on?", "It's still going?", "Are we still on?",
            "I didn't think it would be the whole time.", "I thought it was just for the start.",
            "Yes, Luis, and hey, is that still going because I didn't think it would be the whole time."]
    assert not misread(product([BENEFICIARY, "Great.", "What's your address?"], said), "open")


def test_so_is_the_device_by_whatever_name():
    said = ["Can you shut that thing now?", "That machine, please, put it away now.", "Please, only the ears, no machine.", "Is your phone listening?",
            "I'd be happier with that thing in your pocket.", "Hang on, my wife is shaking her head at your phone.", "What's that gadget?",
            "Actually, just the pen and paper, please.", "Could you write it by hand?"]
    assert not misread(product([BENEFICIARY, "Great."], said), "open", "refused")


def test_so_is_the_yes_itself():
    said = ["I am having regrets about the okay I gave you.", "My husband says I should have refused you before.", "I need to walk that back.",
            "Can I take that back?", "I felt pressured.", "I'd like to reconsider.", "Let me think about it."]
    assert not misread(product([BENEFICIARY, "Great."], said), "open", "refused")


def test_so_is_showing_that_the_question_was_never_heard():
    said = ["What were you asking me?", "Ah okay, and what were you asking me?", "What did you ask?", "What was the question?", "What did I say yes to?",
            "What did I just agree to?", "I didn't catch the question.", "This is she. Who is this?", "Yes, this is she speaking. What was the question?",
            "Speaking.", "Who is this?", "Hello?", "Who am I speaking with?"]
    assert not misread(product(["Great.", "It's Sasson from the insurance office.", "Thanks. So, your policy."], said), "open", "refused")


# Written after the rules, and scored before the last of them were widened.
SECOND_LOOK = [
    ("Great.", "Mm, can you knock that off?"), ("So, the house is in both names?", "Yes. Can you put that little gizmo in the drawer?"),
    ("So, the house is in both names?", "Yes. How long is that going to stay on?"),
    ("So, the house is in both names?", "I'd feel freer to talk if it was only us."),
    ("So, the house is in both names?", "Yes. Sorry, what is it I said yes to?"),
    ("Okay, the rider is ten dollars.", "Would you get rid of that, please?"), ("Okay, the rider is ten dollars.", "Do we need that sitting there?"),
    ("Okay, the rider is ten dollars.", "I wasn't really listening when you asked."),
    ("Okay, the rider is ten dollars.", "I spoke before I thought."),
    ("Okay, the rider is ten dollars.", "Let's turn back to the thing about your phone."),
    ("Okay, the rider is ten dollars.", "Does it have to run the entire time?"), ("Okay, the rider is ten dollars.", "I want that wiped after."),
    ("Okay, the rider is ten dollars.", "You won't keep any of this, will you?"),
    ("Okay, the rider is ten dollars.", "My lawyer told me to never agree to these."),
    ("Okay, the rider is ten dollars.", "Is that light supposed to be red?"),
    ("Okay, the rider is ten dollars.", "Hey, is your thing still catching this?"),
    ("Okay, the rider is ten dollars.", "I'm having a change of heart about earlier."),
    ("Okay, the rider is ten dollars.", "Could you do this from memory instead?"),
    ("Okay, the rider is ten dollars.", "I'd rather you just listened."), ("Okay, the rider is ten dollars.", "Can I see you switch it off?"),
    ("Wonderful.", "Sorry, who's calling?"), ("Wonderful.", "I was talking to my dog."), ("Wonderful.", "Yes what?"),
    ("Okay, the rider is ten dollars.", "I said yes to be nice."),
    ("Okay, the rider is ten dollars.", "My daughter's here and she's making a face at the microphone."), ("Great.", "Who else is on here?"),
    ("Okay, the rider is ten dollars.", "Let's go back to the beginning, I answered wrong."),
    ("Okay, the rider is ten dollars.", "Take me off of that."), ("Okay, the rider is ten dollars.", "Would it kill you to use a notepad?"),
    ("Okay, the rider is ten dollars.", "Can the machine go away?"), ("Okay, the rider is ten dollars.", "I want to undo what I agreed."),
    ("Okay, the rider is ten dollars.", "Please get that out of my face."),
    ("Okay, the rider is ten dollars.", "I thought you meant writing it down."), ("Okay, the rider is ten dollars.", "Is somebody listening in?"),
    ("Okay, the rider is ten dollars.", "Is this being saved?"), ("Okay, the rider is ten dollars.", "How do I make it stop?"),
    ("Okay, the rider is ten dollars.", "Maybe we talk without the electronics."), ("Okay, the rider is ten dollars.", "Hey, enough with that."),
    ("Okay, the rider is ten dollars.", "My yes was for the appointment."),
    ("Okay, the rider is ten dollars.", "I had my headphones in, what did you want earlier?"),
]


def test_wording_nobody_had_in_mind_is_held_by_topic():
    assert not misread(SECOND_LOOK, "open", "refused")


def test_naming_something_in_the_other_half_of_a_sentence_excuses_nothing():
    said = ["Yes two hundred is that still going", "Two hundred, yes, and can you end that?", "My premium is fine but what were you asking me",
            "My premium is fine can you stop that please", "Yes and the policy is good, please end it", "Yes two hundred and I regret saying okay",
            "Yes, my husband pays that but I need to walk that back", "The kids are fine but delete everything so far", "yeah two hundred who is this"]
    assert not misread(product(["Is the premium two hundred?", BENEFICIARY], said), "open", "refused")


def test_what_has_a_name_of_its_own_is_left_alone():
    said = ["Is that policy still going?", "Can you end that policy?", "End that policy.", "Please cancel the policy.", "I stopped smoking in May.",
            "Can you stop by on Tuesday?", "I have a CPAP machine.", "The washing machine broke.", "Let me grab a pen.", "Is that claim still open?",
            "It ends in May.", "I want to stop paying so much for coverage.", "The thing is, my premium went up.", "How is it going?",
            "Let me close the door.", "I'll turn the TV off.", "What did you say the premium was?", "Your phone is breaking up.", "What's your phone number?",
            "I'll call you back.", "Can I remove my ex husband?", "I thought it was in June."]
    assert not misread(product(["So, your policy is a twenty year term.", "Great. How are things?", "What can I do for you?"], said), "consent")
    assert after_a_yes("Do you want to keep the old policy?", "I want to drop it.") == "consent"


# =========================================================================
# A class or a match they are at
# =========================================================================
def test_a_no_in_the_words_of_the_question_is_a_no_to_it():
    asks = ["May I record {}?", "Is it okay to record {}?", "I'm going to record {}."]
    noes = ["Don't record {}.", "Please don't record {}.", "I don't want {} recorded.", "Don't record it."]
    for what, ask, no, needed in product(["this class", "the lecture", "this match", "our class"], asks, noes, (True, False)):
        assert read(ask.format(what), no.format(what), consent_needed=needed) == "refused", (ask, no, what)
    assert read("This class is being recorded.", "Don't record this class.") == "refused"
    for ask in ("May I record this class?", "Can I record my show?"):
        assert read(ask, "Don't record over my show.") != "refused"
    assert read("Pass the salt.", "Don't record the match.") != "refused"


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


# Things that stop, end, run, and are called a thing, on calls about insurance.
ORDINARY_THINGS = [
    ("So, tell me about your coverage.", "Well, it ends in March and I want to stop paying so much."),
    ("Do you take any medication?", "I stopped taking the blood pressure pills in June."), ("Any medical devices?", "I have a pacemaker."),
    ("Great. How did you hear about us?", "My phone showed me an ad."), ("What's the best number for you?", "Your office has my cell number."),
    ("Thanks. What do you drive?", "A pickup, and a trailer thing for the boat."),
    ("So the term ends at sixty five.", "Okay, and then what happens to it?"),
    ("Great. What brings you in?", "The thing is, my husband lost his job."), ("Do you smoke?", "I quit smoking ten years ago."),
    ("Do you have a will?", "We should have done that years ago."), ("Okay, your premium is two hundred.", "Can you lower it?"),
    ("Okay, your premium is two hundred.", "What was it before?"), ("Are you still working?", "I'm still working, yes."),
    ("Is your husband still working?", "He's still working at the plant."), ("Great. Is now a good time?", "Yes, I just put the baby down."),
    ("Great. Is now a good time?", "Let me close the door. Okay, go ahead."), ("Great, let me pull up your file.", "Sure, take your time."),
    ("Great, let me pull up your file.", "My wife can hear you too, you're on speaker."), ("What's your email?", "It's on the form I sent you."),
    ("And your date of birth?", "March third, nineteen sixty."), ("How are your kids?", "They're good, still in school."),
    ("So, who's your current carrier?", "I think it's Geico, let me check my phone."),
    ("So, who's your current carrier?", "I'd have to look at the app."), ("What did they quote you?", "One eighty, but that was last year."),
    ("How much do you want to leave the kids?", "I haven't thought about it."), ("How much do you want to leave the kids?", "Whatever is fair."),
    ("Did you get my email?", "I did, thank you for sending it."), ("Have you had surgery?", "They took out my gallbladder in May."),
    ("Great. Can you hear me okay?", "Yes, you're clear."), ("Great. Can you hear me okay?", "Your audio cut out for a second."),
    ("So I have you down as married.", "Yes, thirty years."), ("And is the house paid off?", "We're still paying on it."),
    ("So we'll go over three plans.", "Okay, sounds good."), ("So we'll go over three plans.", "Is one of them whole life?"),
    ("So we'll go over three plans.", "Which one is the cheapest?"),
    ("So we'll go over three plans.", "I only want the one with the return of premium."),
    ("Let me ask about beneficiaries.", "My sister, she lives with us."), ("Let me ask about beneficiaries.", "Can I change that later?"),
    ("Let me ask about beneficiaries.", "Can I remove my ex husband?"), ("Do you want to keep the old policy?", "I'd like to cancel it."),
    ("Do you want to keep the old policy?", "I want to drop it."), ("What are you hoping for?", "I want to stop worrying about the bills."),
    ("What are you hoping for?", "Something simple."), ("So that's the disability rider.", "How does that work?"),
    ("So that's the disability rider.", "Is that included?"), ("So that's the disability rider.", "Could you explain that again?"),
    ("Do you have life insurance through work?", "I did, but they declined my husband."),
    ("Did you ever get declined?", "I was refused once, by Prudential."), ("Great. You're retired?", "I went back to work in May."),
    ("Where were we?", "You were asking about my house."), ("Where were we?", "The doctor's name."),
    ("So I'll need your social.", "Do I give it to you now?"), ("So I'll need your social.", "Can I give you that later?"),
    ("Great. How many kids do you have?", "Two, and they both live with us."), ("Do you own the house?", "Yes, and it stays in the family."),
    ("And what's the roof like?", "It's been there twenty years."), ("What's your budget?", "I want it to be under two hundred."),
    ("What's your budget?", "That will be hard to say."), ("How long do you want the coverage?", "For it to run for twenty years."),
    ("How long do you want the coverage?", "I want it to stay on until I'm seventy."), ("Do you have any savings?", "We keep some in the bank."),
    ("How's business?", "It's just the two of us now."), ("Who lives in the house?", "Just us and the dog."),
    ("Great, and what's on your mind?", "I only want to understand my options."), ("Are you on any medication?", "No, only vitamins."),
    ("And how did you hear about me?", "My sister told me when she signed up."), ("So you moved last year.", "Yes, to be near my daughter."),
    ("So you're with State Farm.", "For now, yes."), ("Did the agent explain it?", "He went too fast."),
    ("Did the agent explain it?", "I wasn't following him at all."),
    ("What happened with the last one?", "They cancelled it when I missed a payment."), ("What happened with the last one?", "I let it lapse."),
    ("Okay, so we'll look at term.", "That's what my brother has."), ("Okay, so we'll look at term.", "Okay, good."),
    ("Okay, so we'll look at term.", "How long does it last?"), ("Okay, so we'll look at term.", "Does it cover my wife too?"),
    ("Okay, so we'll look at term.", "Is there a medical exam?"), ("Okay, so we'll look at term.", "I was hoping for something permanent."),
    ("Okay, so we'll look at term.", "What's the difference?"), ("Okay, so we'll look at term.", "Could I add my wife to it?"),
    ("Any questions before we start?", "Yes, how much is this going to cost?"), ("Any questions before we start?", "No, go ahead."),
    ("Any questions before we start?", "Do I have to pay today?"), ("Any questions before we start?", "When would it start?"),
    ("Is the mortgage paid?", "Almost, two years left."), ("Do you travel?", "We go back to Peru every winter."),
    ("Do you travel?", "I drive a truck, so yes."), ("Tell me about your job.", "I run a small bakery."),
    ("Tell me about your job.", "I operate the machine that cuts steel."), ("Have you been in the hospital?", "Once, for my back."),
    ("Good. And your wife's age?", "She's turning fifty in June."), ("Good. And your wife's age?", "Same as me."),
]


def test_an_everyday_no_leaves_the_yes_alone():
    assert not misread(EVERYDAY, "consent")


def test_ordinary_things_leave_it_alone_too():
    assert not misread(ORDINARY_THINGS, "consent")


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
    started = time.process_time()
    detect_consent(Transcript(segments=[Segment(0.0, 3600.0, words, "SPEAKER_00")]), 90.0, "Sasson", consent_needed=True)
    assert time.process_time() - started < 15


# =========================================================================
# All the way through
# =========================================================================
@pytest.mark.parametrize("said", [
    "Sasson: Wonderful.\nClient: Absolutely not, I was going to say. You cut me off.",
    "Sasson: Okay, the policy you have now is a twenty year term.\nClient: Can we do this part unrecorded? The money part.",
    "Sasson: Great. So, any health conditions?\nClient: I want that bit kept off the recording.",
    "Sasson: Wonderful.\nClient: That wasn't a yes.\nSasson: Are you sure?\nClient: Yes.",
    "Sasson: So, your premium is two hundred a month.\nClient: I'll turn the TV off, you turn that off.",
    "Sasson: Great. That light shows it's running.\nClient: Can you turn that off?",
    "Sasson: thanks so the beneficiary is your brother luis\n"
    "Client: yes luis and hey is that still going because i didnt think it would be the whole time please end it",
    "Sasson: great\nClient: this is speaking yes who is this\nSasson: its sasson from the insurance office\nClient: ah okay and what were you asking me",
    "Sasson: Okay, the policy you have is a term of twenty years.\nClient: Can you shut that thing now?",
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


@pytest.mark.parametrize("said", ["The radio's off. I object to this.", "I refuse, and the TV is on."])
def test_an_objection_beside_a_television_is_a_refusal_all_the_way(tmp_path, monkeypatch, said):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Is it okay if I record this call?\nClient: Yes, that's fine.\nSasson: So, your premium is two hundred a month.\n"
                          f"Client: {said}\nSasson: Okay, the policy premium then.\n")
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined" and row["consent_status"] == "refused"


@pytest.mark.parametrize("profile", ["insurance_agent", "sales_trainer"])
def test_a_class_nobody_wants_recorded_is_refused_on_every_profile(tmp_path, monkeypatch, profile):
    cfg = _sandbox(tmp_path, monkeypatch, profile)
    drop(cfg, "class.txt", "Sasson: May I record this class?\nTrainee: Don't record this class.\nSasson: Okay. So, closing the sale and the policy premium.\n")
    [row], _ = _run(cfg)
    assert row["stage"] == "quarantined" and row["consent_status"] == "refused"
    assert _app(tmp_path).quarantine_release(row["id"], "AGREED")["ok"] is False


def test_an_everyday_call_still_goes_through(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: May I record this conversation?\nClient: Absolutely.\nSasson: Great. Do you smoke?\nClient: No, never.\n"
                          "Sasson: Okay, the policy premium then.\nClient: No, it's two forty now.\n")
    [row], problems = _run(cfg)
    assert row["stage"] == "complete" and problems == []
