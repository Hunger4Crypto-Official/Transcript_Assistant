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


OPENERS = ["", "Actually, ", "Hold on, ", "Oh, ", "Sorry, ", "Great, and ", "Okay, ", "Quick thing, ", "One more thing, ", "One last thing: ", "Quick question, ",
           "Before we go on, ", "Alright, ", "Before I forget, ", "Two things. "]
THEM = ["Lee", "your wife", "everyone", "the two of you", "your broker"]
ASKS_THEM = ["is {} okay with that?", "is that okay with {}?", "is {} alright with it too?", "how about {}?", "{} too?", "did {} agree?", "does {} know?",
             "is {} on board?", "same for {}?", "can I record {} too?", "does that work for {}?", "have you asked {}?", "did you check with {}?", "does this suit {}?"]
ASKS_WHO_MINDS = ["does {} mind?", "would {} mind?", "any objection from {}?", "does {} object?", "is {} against it?", "does {} have a problem with that?"]


def _next(asks, them, answers):
    """Every opener, question and answer, with the people and who answers taken in turn."""
    for i, (opener, ask, answer) in enumerate(product(OPENERS, asks, answers)):
        asked = opener + ask.format(them[i % len(them)])
        yield f"Sasson: {ASK}", "Client: Yes.", f"Sasson: {asked[0].upper()}{asked[1:]}", f"{('Lee', 'Client')[i // 3 % 2]}: {answer}"


@pytest.mark.parametrize("rest", [0, 1, 2])
def test_a_short_question_right_after_the_yes_is_the_same_one_again(rest):
    them = THEM[rest:] + THEM[:rest]
    assert not misread(_next(ASKS_THEM, them, ["No.", "Nope.", "She says no.", "Not really.", "No, sorry.", "I don't think so.", "She's not.", "Nope, not at all.",
                                               "I doubt it.", "Not so much.", "He'd hate it."]), "open", "refused")
    assert not misread(_next(ASKS_WHO_MINDS, them, ["Yes.", "Yes, I do.", "Yeah, she does.", "I do, actually.", "She says no."]), "open", "refused")
    assert not misread(_next(["does anyone mind?", "anybody mind?", "is there anyone who minds?", "any objections?"], them, ["Yes.", "Yes, I do.", "I do."]),
                       "open", "refused")


@pytest.mark.parametrize("asked", ["Would it be okay to record today's call?", ASK])
def test_a_no_after_an_opener_is_heard_whatever_the_first_question_was(asked):
    questions = ["One more thing, is your daughter happy with that?", "Quick question, is Lee okay with that?", "Alright, does that work for Lee?",
                 "I forgot to ask, does your wife know I'm recording?", "Which reminds me, does Lee approve?", "Is Lee up for this?"]
    assert not misread(product([asked], ["Yes.", "Go right ahead."], questions, ["Nope, not at all.", "I don't think so.", "No."]), "open", "refused")


def test_what_comes_before_the_question_counts_when_it_says_what_it_is_about():
    assert not misread(product([ASK], ["Yes."], ["Thirty a month, is that okay?", "About Tuesday, does that work for you?", "Your premium, is that right?"], ["No."]), "consent")
    assert said(ASK, "Yes.", "Does Lee mind, or are we good?", "Lee: I do.") == "open"


# When or why it is asked is no part of the question, though it names the policy itself.
LEADS_UP = ["Before we go over your coverage", "Before we get into the policy", "And before I get your date of birth", "Since your wife's on the policy too",
            "After this I'll pull up your quote, but", "Your wife's on the plan as well"]


@pytest.mark.parametrize("asked", ["Would it be okay to record today's call?", ASK])
def test_words_of_business_in_front_of_the_question_do_not_hide_the_no(asked):
    asks = [("does your wife mind?", "Yes, she does."), ("any objections from her?", "Yes."), ("is she okay with that?", "No, she isn't."),
            ("is your husband okay with that?", "No."), ("does he know I'm recording?", "No."), ("would it bother anyone?", "It would, yes.")]
    exchanges = [[asked, "Yes.", f"{lead}{comma} {question}", no] for lead, comma, (question, no) in product(LEADS_UP, (",", ""), asks)]
    assert not misread(exchanges, "open", "refused")


def test_who_minds_counts_whatever_is_named_before_it():
    for lead in ["Thirty a month,", "And your daughter Amy, she's twelve,", "I'll need his date of birth later, but"]:
        assert said(ASK, "Yes.", f"{lead} does he mind?", "He does.") == "open", lead
    for asked, answer in product(["Does Lee mind, or are we good?", "Does Lee mind, and is everyone else okay?"], ["He does.", "Yes.", "Yes, he does."]):
        assert said(ASK, "Yes.", asked, answer) == "open", (asked, answer)
    assert said(ASK, "Yes.", "Before we start, is the policy active?", "No.") == "consent"
    assert said(ASK, "Yes.", "It's thirty a month, is that okay?", "No.") == "consent"


def test_words_in_front_never_hide_the_question_that_was_heard_without_them():
    """The question about minding stays the question, whatever is said before it or after it."""
    asks = [("your wife doesn't mind, does she?", "Yes, she does."), ("does your wife mind, do you know?", "Yes, she does."), ("does Lee mind if we do this?", "Yes, he does."),
            ("does Maria mind and is she there?", "Yes."), ("is Lee okay with that, do you think?", "No, he's not."), ("would Lee mind, or are we good?", "Yes.")]
    leads = ["", "Before we start, ", "Before we start ", "Since you're here, ", "Since you're here ", "Before we go over your coverage, ", "Before we go over your coverage "]
    assert not misread(([ASK, "Yes.", (lead + question)[0].upper() + (lead + question)[1:], no] for lead, (question, no) in product(leads, asks)), "open", "refused")
    for asked, no in [("Before we start is Lee okay with that or will he need a minute?", "No, he's not."), ("If nobody minds, can we carry on?", "Well, my wife does."), ("Does anyone mind, or is there anything I should know?", "Yes, my wife does."),
                      ("Is your wife okay with that, or is there anything I should know?", "No, she isn't."), ("Is there anything I should know about that?", "My wife does."),
                      ("Anything else I should know, is your wife okay with that?", "No."), ("Before we get into your health history, should I keep it on?", "No."),
                      ("To finish your application, is she okay with that?", "No.")]:
        assert said(ASK, "Yes.", asked, no) == "open", asked


def test_a_no_to_any_question_of_a_turn_is_heard():
    """"Shall we start?" after it does not take the place of "is your wife okay with that?"."""
    asks = [("Lee, are you okay with that too", "No, I'm not."), ("Is your wife okay with that", "No, she isn't."), ("Is that okay with everybody there", "No, it's not."),
            ("Are you still okay with that", "No, I'm not."), ("Does your wife mind", "She does."), ("Is everyone okay with that", "No, my wife isn't.")]
    after = [", shall we start?", "? Shall we start?", ", should I get her on the line?", "? Anything else I should know?", ", is there anything else I should know?"]
    assert not misread(([ASK, "Yes.", ask + then, no] for (ask, no), then in product(asks, after)), "open", "refused")
    for asked, no in [("Before I forget, does it bother anyone, and is everyone else okay?", "Yes, a little."), ("Does Lee mind, or is he okay with it?", "Yes."), ("Does Lee mind, or is he okay with it?", "No."), ("Anything else I should know?", "My wife isn't okay with it."),
                      ("Anything else I should know?", "Not everyone here agreed."), ("It's not expensive, does your wife mind?", "Yes, she does.")]:
        assert said(ASK, "Yes.", asked, no) == "open", (asked, no)
    assert said(ASK, "Yes.", "Is that okay? Do you smoke?", "No.") == "consent"
    for lead, no in product(["Oh, ", "One more, ", "Sorry, one more, ", "Last one, ", "And before we start, ", "Real quick, "], ["No.", "Definitely not.", "I'm afraid not."]):
        assert said(ASK, "Yes.", f"{lead}and your wife?", no) == "open", (lead, no)


def test_a_plain_question_lets_go_of_a_plain_no_and_of_nothing_else():
    """"Is that your wife?" "Yeah, she says no." What excuses "is that your cell?" excuses no objection."""
    for asked, answer in [("Is that your wife in the background?", "Yeah, she says no."), ("Is that your husband?", "Yes. He hates this."), (FINE, "I don't want this to hurt me later."),
                          (FINE, "This won't fly with my wife."), (FINE, "My wife does mind."), ("Is that an okay from your wife too?", "No."), ("Is that your wife's answer too?", "No."),
                          ("Is that a green light?", "No."), ("Sorry I put you on hold, is your wife still okay with it?", "No, she isn't."), ("Is that your wife I hear, is she okay with it?", "No."),
                          ("Did your wife change her mind?", "Yes."), ("And is your wife okay with that. Anything else I should know?", "No."), ("Would you rather I turned it off? Ready to go?", "I would, yeah."),
                          ("What are you hoping to get out of this?", "Honestly, for this not to be kept.")]:
        assert said(ASK, "Yes.", asked, answer) == "open", (asked, answer)
    for asked, answer in [("Is the recording okay with her?", "No."), ("Are you okay with her being recorded?", "No."), ("Do you mind? Are you sure?", "No, I'm not.")]:
        assert said(ASK, "Yes.", asked, answer) == "refused", asked


def test_an_ordinary_question_and_a_no_are_never_a_refusal():
    """"Are you retired?" "No." The word after "are you" was taken for a name."""
    asks = ["Are you retired?", "Are you diabetic?", "Are you married?", "Are you covered?", "Are you the policyholder?", "Are you busy?", "Have you moved?", "Is that your cell?",
            "Is it still on Oak Street?", "Can I put you on hold?", "Do you have a will?", "After the surgery how is that going?"]
    for asked, lead, no in product(asks, ("", "Great. "), ("No.", "No, not really.")):
        assert said(ASK, "Yes.", lead + asked, no) == read(ASK, "Yes.", lead + asked, no) == "consent", lead + asked
    for asked, answer in [("Great. Are you happy with them?", "No."), ("Is anyone else with you?", "No, just me."), ("Is it just you?", "No, my wife's here."), ("Is that you?", "No, that's the TV."),
                          ("Are you okay?", "No, I've got a cold."), ("Are you still there?", "No, sorry, you cut out."), ("Any accidents or tickets?", "No, don't have any tickets or accidents recorded."),
                          ("How do you feel about the driving app?", "Not thrilled about being recorded every time I drive.")]:
        for needed in (True, False):
            assert read(ASK, "Yes.", asked, answer, consent_needed=needed) != "refused", asked
    assert said(ASK, "Yes.", "Are you okay with that?", "No.") == said(ASK, "Yes.", "Everyone okay with that?", "No.") == "refused"
    assert said(ASK, "Yes.", "And you, Lee?", "Lee: No.") == "refused"


@pytest.mark.parametrize(("asked", "answer"), [
    ("If I send it Friday, is that okay?", "No, I'm away."), ("If we meet Tuesday, is that okay with your wife?", "No, she works."), ("After the accident, is everyone okay?", "No, my wife broke her arm."),
    ("Since the rate went up, are you still happy with them?", "No."), ("When I send the bill, is quarterly okay?", "No, monthly."), ("After lunch, are you free?", "No."),
])
def test_what_a_question_is_about_can_stand_in_front_of_it(asked, answer):
    assert said(ASK, "Yes.", asked, answer) == "consent"


def test_manners_in_front_of_a_question_are_no_question():
    for asked, answer in [("If you don't mind me asking, how old are you?", "Sixty."), ("If you don't mind me asking, are you married?", "Yes."), ("Got it, do you have a pen?", "No."),
                          ("While I pull that up, do you have kids?", "No."), ("Let me see, did you get the packet I mailed?", "No."), ("I have to ask, have you ever been arrested?", "No."),
                          ("Before we get into it, have you worked with a broker before?", "No."), ("While I get this open, do you have kids?", "No."), ("I have to ask this, have you used tobacco?", "No."), ("Can you meet Friday?", "I don't think I can do that."), (FINE, "I don't think I can afford it."),
                          ("Do you still commute?", "Every day, we hate it."), ("When you bought the house, did they record the deed?", "No, I don't think so."), (FINE, "My agent asked me not to cancel it.")]:
        assert said(ASK, "Yes.", asked, answer) == read(ASK, "Yes.", asked, answer) == "consent", asked
    for lead in ["If you don't mind, ", "Do you mind if I ask, ", "Let me ask, "]:
        assert said(ASK, "Yes.", f"{lead}is your wife okay with that?", "No.") == "open", lead


def test_everyday_questions_that_only_sound_like_it_leave_the_yes_alone():
    for asked, answer in [("Anything else I should know?", "No, that's it."), ("What are you hoping to get out of this?", "A lower price."),
                          (FINE, "My sister told me not to buy whole life."), (FINE, "My husband told me not to sign anything today.")]:
        assert said(ASK, "Yes.", asked, answer) == "consent", answer
    for asked in ["Do you want to get out of this?", "What, you want to get out of this?", "So what, do you want to get out of this?", "What made you want to get out of this?"]:
        assert said(ASK, "Yes.", asked, "Yes, please.") == "open", asked
    for line in ["My wife told me not to switch that on.", "My lawyer told me not to sign up for this.", "My lawyer said not to sign any releases.", "My lawyer said never buy into that.",
                 "My wife told me not to sign the consent form.", "My lawyer told me not to sign anything or talk to anyone.", "My wife told me not to switch my camera on."]:
        assert said(ASK, "Yes.", FINE, line) == "open", line
    for line in ["My wife prefers you don't call before nine.", "I didn't say it was okay to drop it.", "My son likes it not too hot."]:
        assert said(ASK, "Yes.", FINE, line) == "consent", line


def test_a_yes_to_it_and_nobody_who_minds_leave_the_first_yes_alone():
    assert not misread(_next(ASKS_THEM[:6], THEM, ["Yes.", "Yeah, that's fine."]), "consent")
    assert not misread(_next(ASKS_WHO_MINDS, THEM, ["No.", "No, not at all."]), "consent")
    assert not misread(_next(ASKS_WHO_MINDS[:4], THEM, ["No, she's fine with it."]), "consent")


def test_either_answer_to_a_question_with_a_not_in_it_is_read():
    assert not misread(_next(["is {} not okay with that?"], THEM, ["No.", "Yes.", "Not really."]), "open", "refused")
    assert not misread(_next(["{} doesn't mind?"], THEM[:2], ["No."]), "consent")


def test_who_minds_is_about_the_recording_whatever_came_before_it():
    asked = (f"Sasson: {ASK}", "Client: Yes.", f"Sasson: {FINE}", "Client: Okay.")
    assert said(*asked, "Sasson: Oh, does your wife mind?", "Client: Yes, she does.") == "open"
    assert said(*asked, "Sasson: Would you mind holding for a second?", "Client: Sure.") == "consent"


def test_nor_is_a_yes_to_any_objections_a_yes():
    for ask in ("Any objections?", "Okay, any objections?", "Okay, anybody mind?"):
        assert said(f"I'm recording this call. {ask}", "Yes.") == "open", ask


# A no to these is an everyday answer: what they are about is said.
@pytest.mark.parametrize(("asked", "answer"), [
    ("Do you have kids?", "No."), ("No kids?", "No."), ("Do you smoke?", "Not anymore."), ("Are you married?", "No, divorced."), ("Are you driving?", "No."),
    ("Did you get my email?", "No."), ("Is this a good time?", "Not really, can you call back?"), ("Is your son still on the plan?", "No."),
    ("Is your husband joining us?", "No, he's at work."), ("Is your wife okay with the price?", "Not really."), ("Does your wife want the rider?", "She says no."),
    ("Do you have your card in front of you?", "No."), ("You're in Tampa, right?", "No, Orlando."), ("Do you have any questions before we start?", "No."),
    ("Did you watch the game?", "Yes."), ("Do both of you drive?", "No, just me."),
    ("Okay, did Ray refer you?", "He went on and on about you."), ("Did the agent explain it?", "He went too fast."),
])
def test_a_question_that_says_what_it_is_about_is_not_asking_again(asked, answer):
    assert said(ASK, "Yes.", asked, answer) == "consent"


def test_is_this_for_you_is_no_question_a_no_refuses():
    assert said(ASK, "Yes.", "Is this for you?", "No, it's for my dad.") == "open"


def test_at_home_a_question_has_to_sound_like_it():
    asked = "Is it okay if I record this for Grandma?"
    assert read(asked, "Yes.", "Great. Want some cake?", "No.") == "consent"
    assert read(asked, "Yes.", "Hold on, is Lee good with that?", "No.") == "open"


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


# =========================================================================
# After a yes: what somebody else says, what you may not do, and a part cut out
# =========================================================================
BEFORE = [FINE, "Great, let's start.", "Who's the beneficiary?", "Is thirty a month okay?", "So how's the family?", "Perfect. Do you have life insurance now?"]
AFTER = [[], ["Would Tuesday work?", "Tuesday works."], ["Great, let's start.", "Yes."]]


def _withdrawn(lines):
    for i, (line, before) in enumerate(product(lines, BEFORE)):
        yield [ASK, "Yep.", *(["How old are you now?", "I'm fifty two."] if i % 2 else []), before, line, *AFTER[i % 3]]


def test_a_no_from_another_room_is_read_unless_they_were_asked_about_cover():
    who = ["My husband", "My wife", "She", "My boss", "Lee"]
    noes = ["says no", "said no to that", "won't have it", "isn't happy with it", "told me not to do this", "hates this", "is against it", "wouldn't allow that", "is shaking her head"]
    assert not misread(_withdrawn(f"{w} {no}." for w, no in product(who, noes)), "open", "refused")
    assert not misread([(ASK, "Yes.", "Does your husband want the bigger policy?", "He says no."), (ASK, "Yes.", "Does he have insurance at work?", "She says no."),
                        (ASK, "Yes.", FINE, "My doctor says I'm fine."), (ASK, "Yes.", FINE, "My son isn't covered by it."),
                        (ASK, "Yes.", FINE, "My wife says no problem.")], "consent")


def test_what_you_may_not_do_with_it_is_read_whatever_the_verb():
    barred = [f"{bar} {verb} {it}." for bar, verb, it in product(["You can't", "You may not", "You're not allowed to", "You shouldn't"], ["use", "keep", "share", "blorp"],
                                                                 ["this", "that"])]
    kept = [f"I {want} {what} {done}." for want, what, done in product(["don't want", "wouldn't like"], ["this", "it", "that"], ["kept", "saved", "stored", "used", "heard"])]
    asked = [f"{ask} {verb} {it}?" for ask, verb, it in product(["Could you not", "Would you please not", "Can you maybe not"], ["save", "store", "keep"], ["this", "that"])]
    others = ["I don't want anyone listening to this later.", "I don't want anybody to hear that.", "You're not saving this, right?", "Make sure this goes nowhere.",
              "Can this be thrown out after?"]
    assert not misread(_withdrawn(barred + kept + asked + others), "open", "refused")
    assert not misread(product([ASK], ["Yes."], [FINE], ["You can't beat that.", "I don't want it to go up every year.", "Could you not go any lower?",
                                                         "I don't want anything fancy."]), "consent")


def test_a_part_to_be_cut_out_is_read_whatever_it_is_about():
    cuts = ["Please delete", "Can you cut", "Take out", "Could you erase", "Lose"]
    parts = ["the part about my mother", "the bit about my job", "the last five minutes", "the last thing I said", "the part where I cried"]
    assert not misread(_withdrawn(["Don't use the part about my mother.", "Leave my mother out of it."]), "open", "refused")
    assert not misread(_withdrawn(f"{cut} {part}{'?' if cut.startswith('C') else '.'}" for cut, part in product(cuts, parts)), "open", "refused")
    assert said(ASK, "Yes.", FINE, "Let me take a minute to write that.") == "consent"


def test_a_wish_to_be_alone_is_read():
    asks = ["Can we talk", "Could we do this", "I'd like to talk", "Let's do this"]
    how = ["in private", "privately", "alone", "just the two of us", "one on one"]
    assert not misread(_withdrawn([*(f"{ask} {h}." for ask, h in product(asks, how)), "Could it be just the two of us?", "Can it be only the two of us?"]), "open", "refused")
    assert not misread([(ASK, "Yes.", "Who's in the household?", "Just the two of us."), (ASK, "Yes.", FINE, "Can we get that for just the two of us?"),
                        (ASK, "Yes.", FINE, "I live alone, so that's okay.")], "consent")


def test_a_yes_that_is_over_is_read():
    over = ["Not anymore.", "Not any longer.", "Actually, no.", "No, actually.", "Enough.", "That's enough.", "Okay, enough now.", "Put away the app.", "Close the app, please."]
    assert not misread(_withdrawn(over), "open", "refused")
    assert not misread([(ASK, "Yes.", "Do you have a mortgage?", "Not anymore."), (ASK, "Yes.", "How much coverage do you have?", "Enough."),
                        (ASK, "Yes.", "And you're with Geico.", "Not anymore, I switched to Progressive.")], "consent")


# Said right after a statement, a question about something else, and a question for a fact.
AGAINST = {
    "the button": ["Hit stop.", "Press stop, please.", "Hit pause for me.", "Push the red button again.", "Tap the off button."],
    "who may have it": ["I don't want you to have a copy of this.", "I don't want you to have this.", "I don't want your company to keep that.", "No copies, please.",
                        "I want the only copy.", "Are you saving this?"],
    "who may know": ["This is confidential, please.", "It's a private matter.", "This is private.", "I'd like some privacy.", "I don't want this to leave the room.",
                     "This goes no further.", "Don't tell anyone about this.", "This is for your ears only.", "It's a secret.", "Will this be shared?", "Is this going online?"],
    "the yes": ["Yes was a mistake.", "My yes was a mistake.", "The yes was wrong.", "Saying yes was a mistake.", "Yes slipped out.", "I agreed too quickly.",
                "I withdraw.", "It's still no.", "I told you no.", "I didn't say it was okay.", "I never said you could.", "We didn't give you permission."],
    "somebody else": ["He's shaking his head no.", "She's giving me a thumbs down.", "My wife is upset about this.", "My wife would kill me.", "My wife didn't agree.",
                      "Nobody asked my wife.", "She'd be furious.", "My wife prefers you don't.", "He'd rather you didn't.", "My husband would rather not.", "My boss wants us not to.", "She'd prefer not to.", "None of us agreed.", "My husband can't know."],
    "the rules": ["That's illegal here.", "Is this even legal?", "It's against company policy.", "I'm not allowed to do this.", "I know my rights."],
    "whether to": ["Actually, can we not?", "Is this necessary?", "Do I have to?", "Can we do it another way?", "I'm not doing this.", "I didn't sign up for this.",
                   "I'd like out.", "I'm going to hang up.", "Not this time.", "This has to stop.", "Why is it on?"],
    "no words anybody listed": ["I'm not so sure about this now.", "I'm not into this.", "I'm against it.", "This feels wrong.", "This isn't for anyone else.",
                                "I can't trust this.", "Nobody should be keeping this.", "I'm no longer okay with that.", "I don't think I'm comfortable with this.", "I'm not sure I'm okay with it.", "I hate this.",
                                "I don't think that's okay.", "I don't think we should do that.", "I'm not okay with that anymore.", "I'm not comfortable with it right now.",
                                "I don't feel good about this, to be honest.", "I'm not happy with that at the moment.", "I'm having doubts.", "They could use this against me."],
}


@pytest.mark.parametrize("asked", ["Would it be okay to record today's call?", ASK])
@pytest.mark.parametrize("topic", AGAINST)
def test_a_withdrawal_is_read_by_topic_whatever_was_said_just_before(topic, asked):
    before = [[FINE], ["Do you have any kids?"], ["How's the weather there?", "It's raining.", "What's your date of birth?"]]
    assert not misread(([asked, "That's fine with me.", *lines, line] for lines, line in product(before, AGAINST[topic])), "open", "refused")


# The same words about a plan, a school or a letter.
@pytest.mark.parametrize(("asked", "answer"), [
    ("Is your plan through work?", "I had a private policy."), ("Do the kids go to public school?", "No, a private school."), (FINE, "Is a medical exam necessary?"),
    (FINE, "Can I get a copy of the brochure?"), ("You press a button on the website.", "I clicked it already."), ("How's work?", "I used to run a stop sign factory."),
    ("You mentioned a letter.", "Yes, I'm worried about it."), (FINE, "That doesn't sound right, I thought it was two fifty."), ("Your birthday is in May, right?", "That's right."),
    ("The rate went up in March.", "That's not right."), ("Do you smoke?", "I don't do that anymore."), (FINE, "I didn't know that."), (FINE, "I can't do that."),
    ("Great, let me pull up your file.", "My wife can hear you too, you're on speaker."), ("This one builds cash value.", "I don't care about that."),
    ("It pays into the account.", "Can I withdraw money from it?"), (FINE, "I'm not familiar with this."), (FINE, "I don't really understand this."),
])
def test_the_same_words_about_something_else_leave_the_yes_alone(asked, answer):
    assert said(ASK, "Yes.", asked, answer) == "consent"


def test_taking_you_for_a_machine_and_asking_for_memory_are_read():
    lines = ["Do I press one?", "Am I talking to a person?", "Can't you just remember it?", "Notes would be fine for me."]
    assert not misread(_withdrawn(lines), "open", "refused")
    assert said("Sasson: " + ASK, "Client: Yes.", "Sasson: Let me call the carrier.", "Menu: For existing policies press two.") == "consent"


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


def test_i_do_not_do_recordings_is_a_refusal():
    noes = ["I don't do recordings.", "We don't do recorded calls.", "Sorry, I never do recordings."]
    for asked, no, needed in product([ASK, "Would it be okay to record today's call?", "I'm recording this call."], noes, (True, False)):
        assert read(asked, no, consent_needed=needed) == "refused", (asked, no)
    assert read("What do you do for work?", "Sound. I don't do recordings of weddings.") != "refused"


def test_a_part_that_comes_before_the_word_recorded_is_a_refusal_too():
    noes = ["I don't want {} recorded.", "I don't want {} on a recording.", "I'm not comfortable with {} being recorded.", "I'd prefer {} not be recorded.",
            "I do not consent to {} being recorded.", "I don't want {} on tape."]
    parts = ["my social security number", "my private life", "my medical stuff", "the kids' names", "anything I say", "what I earn", "our conversation", "anything about my practice", "my prescriptions",
             "a word of this"]
    for no, part, needed in product(noes, parts, (True, False)):
        line = no.format(part)
        assert read(ASK, line, consent_needed=needed) == "refused", line
        assert read(ASK, "Yes.", FINE, line, consent_needed=needed) == "refused", line
    for no in ["Not okay with you recording this.", "Sorry, not comfortable being recorded.", "And not okay with you recording my wife.", "Not okay with recording this.",
               "I'm not comfortable with my health being recorded as well.", "I don't want my health recorded as we talk.", "I don't want to have my health recorded.",
               "I don't want my social security number recorded anywhere.", "I'm not comfortable with my medical stuff being recorded on your phone.", "I don't want my health recorded if that's okay.",
               "I'm not comfortable having my medical history recorded.", "Don't let my date of birth be recorded.", "I refuse to have my social recorded.", "I don't want myself recorded.", "I don't think I should be recorded."]:
        assert read(ASK, no) == read(ASK, "Yes.", FINE, no) == "refused", no
    # One that exists already, and what is typed into a form.
    for line in ["I don't want the game recorded, I'll watch it live.", "I want my address recorded correctly.", "I don't want my hours recorded as overtime.",
                 "I don't like how I sounded on the recording.", "I'm not happy with my tone on the recording.", "I don't want the calls I recorded to get lost.",
                 "I'm not happy with the amount recorded on my bill.", "I don't want my husband's name recorded on the deed.", "I don't want my payment recorded late again.",
                 "My mom didn't want her weight recorded.", "I didn't want my time recorded, I was slow.", "I don't want my fingers on the tape.", "I don't want the video my brother recorded.",
                 "I don't want my kids to forget his voice so I had him on tape.", "I don't want my daughter's third grade piano recital recorded.",
                 "I don't want my driving recorded.", "We don't want the claim recorded, we'll just pay the body shop.", "I don't like my knee being taped.", "I don't like my breaks being recorded.",
                 "Not up for recording tonight, my throat hurts.", "Not interested in recording anymore, we just play live."]:
        assert read(ASK, "Yes.", FINE, line, consent_needed=True) != "refused", line
        assert read("How was the training?", "Good.", "And the review?", line) != "refused", line


def test_a_part_is_refused_only_once_recording_came_up():
    for asked, answer in [("Is Dad bringing the camcorder?", "Yes, but she doesn't want her labor on tape."), ("How did your sales call go?", "He doesn't want his numbers on tape, so I took notes."),
                          ("How was the call?", "He wasn't comfortable with his income being recorded."), ("How was the call?", "If they don't want their information recorded, I stop."),
                          ("How was class online?", "Fine, but I don't like my room being on camera.")]:
        for needed in (True, False):
            assert read(asked, answer, consent_needed=needed) != "refused", answer


def test_your_own_offer_to_stop_is_no_refusal():
    assert read("Not okay with being recorded? Just say so. Is it okay if I record?", "Yes, that's fine.", consent_needed=True) == "consent"
    assert read("I'm recording this for my notes. Not okay with being recorded? No problem, I can turn it off.", "No, it's fine, go ahead.") != "refused"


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
    "Sasson: May I record this call?\nClient: Yes.\nSasson: Hold on, does anyone mind?\nLee: Yes, I do.",
    "Sasson: May I record this call?\nClient: Yes.\nSasson: So your deductible is five hundred.\nClient: My husband says no.",
    "Sasson: Would it be okay to record today's call?\nClient: Sure.\nSasson: One more thing, is your daughter happy with that?\nClient: Nope, not at all.",
    "Sasson: Would it be okay to record today's call?\nClient: That's fine with me.\nSasson: So your deductible is five hundred.\nClient: Hit stop.",
    "Sasson: Would it be okay to record today's call?\nClient: That's fine with me.\nSasson: Before we go over your coverage, does anyone there mind?\n"
    "Client: Yes, my wife does.",
    "Sasson: Is it okay if I record this call?\nClient: Yes.\nSasson: So your deductible is five hundred.\nClient: I don't want you to have a copy of this.",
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


def test_a_part_refused_before_the_word_recorded_is_not_released_by_a_click(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Is it okay if I record this call?\nClient: Yes.\nSasson: So your deductible is five hundred.\n"
                          "Client: I don't want my social security number recorded.\nSasson: Okay, the policy premium then.\n")
    [row], _ = _run(cfg)
    app = _app(tmp_path)
    assert row["stage"] == "quarantined"
    assert app.quarantine_release(row["id"], "AGREED")["ok"] is False


def test_the_question_what_for_still_leads_to_a_call_that_goes_through(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch)
    drop(cfg, "call.txt", "Sasson: Is it okay if I record this call?\nClient: What for?\nSasson: Just for my notes.\nClient: Oh okay, yes, that's fine.\n"
                          "Sasson: Great. So, your premium is two hundred.\nClient: Can you lower it?\nSasson: Okay, the policy premium then.\n")
    [row], problems = _run(cfg)
    assert row["stage"] == "complete" and problems == []
