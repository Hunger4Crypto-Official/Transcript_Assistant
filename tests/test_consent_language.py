"""
Whole exchanges, and what each one has to be read as.

One table per answer. `CONSENT` and `REFUSED` speak for themselves. `DOUBTFUL`
may be an objection: it is never consent, never a refusal, and never dropped
without the person being told. `UNCLEAR` is not consent and nothing more is
claimed. `ORDINARY` is talk that has the word "record" in it and must cause
nothing at all, because a false refusal cannot be clicked away.

The phrases are written the way people talk and the way speech models write it
down: apostrophes missing, punctuation missing, everything in lower case, one
sentence cut into two segments. When a phrase is misread in real use, add it
here first.
"""

from __future__ import annotations

import pytest

from plaud_bridge.compliance.consent import detect_consent
from plaud_bridge.models import Segment, Transcript

ASK = "Sasson: I record these calls, is that okay?"
MIND = "Sasson: Do you mind if I record this call?"
MAY_I = "Sasson: Can I record this?"
TOLD = "Sasson: Just so you know, this call is being recorded."


def heard(*lines: str):
    segments = []
    for i, line in enumerate(lines):
        speaker, _, text = line.partition(": ")
        segments.append(Segment(i * 4.0, i * 4.0 + 3.0, text, speaker))
    return detect_consent(Transcript(segments=segments), 90.0, owner_label="Sasson")


def reading(*lines: str) -> tuple[str, bool]:
    result = heard(*lines)
    assert not (result.refused and result.complete)
    word = "refused" if result.refused else "consent" if result.complete else "unclear"
    return word, result.doubtful


def _ids(case):
    return " / ".join(case)[-110:]


CONSENT = [
    # from the review
    (ASK, "Client: Yeah, I don't have a problem with you recording."),
    (ASK, "Client: I don't care if you record."),
    (ASK, "Client: I don't object to being recorded."),
    ("Sasson: I don't want to miss anything so I'm recording this, is that okay?",
     "Client: Yes, that's fine."),
    ("Sasson: I don't take great notes, so I record these calls. Is that okay?", "Client: Sure."),
    # plain yeses
    (ASK, "Client: yes"),
    (ASK, "Client: yeah sure"),
    (ASK, "Client: yep thats fine"),
    (ASK, "Client: Oh yeah, totally fine."),
    (ASK, "Client: Sure, no problem."),
    (ASK, "Client: Sure thing, go ahead."),
    (ASK, "Client: Okay, sure."),
    (ASK, "Client: That works for me."),
    (ASK, "Client: Yes, you can record."),
    (ASK, "Client: yes you have my permission"),
    (ASK, "Client: Yeah, that's okay with me, thanks for asking."),
    (ASK, "Client: I'm fine with that."),
    (ASK, "Client: I'm okay with being recorded."),
    (ASK, "Client: Fine by me."),
    (ASK, "Client: By all means."),
    (ASK, "Client: Yes, it is."),
    (ASK, "Client: No problem at all, Sasson."),
    (ASK, "Client: Yes. How are you doing today?"),
    (ASK, "Client: Yes, that's fine. My premium went up last month."),
    (ASK, "Client: yeah thats fine so i was calling about my mortgage"),
    (MIND, "Client: No, I don't mind."),
    (MIND, "Client: no not at all go ahead"),
    (MIND, "Client: Nope, go for it."),
    (MIND, "Client: Yeah, go ahead."),
    (MAY_I, "Client: Yes you can."),
    (MAY_I, "Client: Yes, of course."),
    (TOLD, "Client: That's fine."),
    (TOLD, "Client: Yep, no problem."),
    # the question in other words
    ("Sasson: This call is recorded for quality and training. Are you okay with that?", "Client: Yes."),
    ("Sasson: Is it all right if I record our conversation today?", "Client: Yes."),
    ("Sasson: do i have your permission to record this call", "Client: yes you do"),
    ("Sasson: hi dana i record these calls for my notes is that okay with you", "Client: yeah thats fine"),
    ("Sasson: I'm going to record this so I can focus on you instead of taking notes. Is that okay with you, Marcus?",
     "Marcus: Absolutely."),
    ("Sasson: We're on a recorded line, okay?", "Client: Yes."),
    ("Sasson: I'd like to record this if that's okay with you.", "Client: Sure, that's fine."),
    ("Sasson: Before we start, do you consent to being recorded?", "Client: Yes, I consent."),
    # pieces and people
    ("Sasson: I record", "Sasson: these calls", "Sasson: is that okay", "Client: yes", "Client: thats fine"),
    (ASK, "Client: Yes.", "Dana: Yeah, me too."),
    (ASK, "Client: Why?", "Sasson: Just for my notes.", "Client: Sure, that's fine."),
    (ASK, "Client: Yes.", "Sasson: Great, thanks.", "Client: So my mortgage is about four hundred thousand."),
    (ASK, "Client: Yes.", "Sasson: Is this a good time?", "Client: No, not really."),
    # second round: written after the first was green, and run once before fixing
    ("Sasson: Quick heads up, I record my calls so I don't forget anything. You good with that?", "Lena: Yeah I'm good with that."),
    ("Sasson: Hi Rosa, I like to record our meetings for accuracy, is that alright?", "Rosa: Oh sure, that's no problem."),
    ("Sasson: mind if i record this so i dont have to write everything down", "Client: no go right ahead"),
    ("Sasson: Is it okay if I tape our conversation?", "Client: Yeah, you can tape it."),
    ("Sasson: These calls are recorded for compliance. Is that okay?", "Client: Yes sir."),
    ("Sasson: This meeting is being recorded, are you both okay with that?", "Tom: Yes.", "Ann: Yes, that's okay."),
    ("Sasson: I have to let you know the call is recorded. Do you agree to that?", "Client: I do."),
    ("Sasson: I'll be recording today. Any objections?", "Client: None at all."),
    ("Sasson: I record these calls for my notes, okay?", "Client: Mm, yeah, okay, that's fine with me."),
    ("Sasson: Would it be okay to record this?", "Client: Yes, it would."),
    ("Sasson: Would you mind if I recorded this?", "Client: I wouldn't mind at all."),
    ("Sasson: I'm recording, is that cool with you?", "Client: Yeah, that's cool."),
    ("Sasson: I record all my client calls. Is that something you're okay with?", "Client: Yes I am."),
    ("Sasson: Can I get your permission to record?", "Client: You've got it."),
    (ASK, "Client: Sure, I do the same thing."),
    # third round
    ("Sasson: So before we dive in, I always record these so my notes are right. Is that okay with you?", "Client: Yeah, of course, no worries."),
    ("Sasson: hey just letting you know this is being recorded", "Client: okay thats fine"),
    ("Sasson: Can I record our call today?", "Client: Yes, please."),
    ("Sasson: I'm going to hit record, okay?", "Client: Yep, go ahead."),
    (ASK, "Client: Absolutely fine."),
    (ASK, "Client: That is totally okay."),
    (ASK, "Client: Yes, thank you for letting me know."),
    (ASK, "Client: Um, yes, that's all right."),
    (ASK, "Client: You can record, that's fine."),
    ("Sasson: Do you mind if I record?", "Client: Oh no, not at all."),
    ("Sasson: Do you mind if I record?", "Client: No, I don't mind, go ahead."),
    (ASK, "Client: Yeah no problem man."),
    (ASK, "Client: Yes. Yes, it's fine."),
    (ASK, "Client: Sure. So what do you need from me?"),
    ("Sasson: Are you comfortable with me recording this conversation?", "Client: Yes, I'm comfortable with that."),
    ("Agent: This call may be recorded for quality assurance. Is that okay?", "Client: Yes."),
    # fourth round
    ("Sasson: Real quick, I tape my calls so I can listen back later. Is that okay?", "Client: Sure, that's fine with me."),
    ("Sasson: This is a recorded line. Is that alright?", "Client: Yes it is."),
    ("Sasson: Can we record this session for training?", "Priya: Yes, go ahead."),
    ("Sasson: I have the recorder running so I can focus. Are you okay with that?", "Client: Yep."),
    ("Sasson: Is it okay with you if I record us today?", "Client: Yeah, sure, go for it."),
    ("Sasson: I will be recording this conversation for my records, is that okay with everybody?", "Tom: Yes.", "Ann: Sure."),
    ("Sasson: i just want to let you know im recording is that ok", "client: yes thats okay"),
    (ASK, "Client: Oh, absolutely."),
    (ASK, "Client: I'm totally okay with that."),
    (ASK, "Client: Yes, please do."),
    (ASK, "Client: Yes, I'm fine with it."),
    ("Sasson: Do you mind being recorded?", "Client: No, that's fine."),
    # fifth round
    ("Sasson: Heads up that I'm recording this call for my own notes. Is that all right?", "Client: Yeah, not a problem."),
    ("Sasson: Would it be alright if I recorded our chat?", "Client: Sure, go ahead."),
    ("Sasson: We record all of our calls. Are you good with that?", "Client: Yes, I'm good with that."),
    ("Sasson: So this call is being recorded, just so I don't miss anything. Okay with you?", "Client: Yes, okay with me."),
    (ASK, "Client: Yes, by all means, go ahead."),
    (ASK, "Client: Yes, totally."),
    (ASK, "Client: Yes, you may."),
    (ASK, "Client: I have no issue with that."),
    ("Sasson: May I have your permission to record?", "Client: Yes, you have my permission."),
    ("Sasson: im gonna record this if thats cool", "client: yeah thats cool"),
    # last round
    ("Sasson: Good morning, this call is recorded so I can go back and check details. Is that okay with you?", "Client: Yes, good morning, that's fine."),
    (ASK, "Client: Yep, all good with me."),
    (ASK, "Client: Yeah, I don't have any issue with that at all."),
    (ASK, "Client: Yes, feel free."),
    ("Sasson: Can I tape this so I remember it?", "Client: Sure you can."),
    ("Sasson: Is everybody okay with me recording this?", "Tom: Yeah.", "Ann: Yep."),
    ("Sasson: Do you have any objection to being recorded?", "Client: No objection."),
]

REFUSED = [
    # from the review
    ("Client: I never agreed to be recorded.",),
    ("Client: I haven't agreed to be recorded.",),
    ("Client: You're not allowed to record me.",),
    ("Client: I'd appreciate it if you didn't record this.",),
    ("Client: Can you not record this?",),
    ("Client: I didn't give you permission to record this.",),
    ("Client: I'm not giving you permission to record.",),
    ("Client: I won't be recorded.",),
    ("Client: Absolutely no recording.",),
    ("Client: I don't want this on tape.",),
    ("Client: Stop taping.",),
    ("Client: Off the record, please.",),
    ("Client: Shut the thing off, I don't like recordings.",),
    (MAY_I, "Client: Hell no."),
    (MAY_I, "Client: I said no."),
    (MAY_I, "Client: Not a chance."),
    (MAY_I, "Client: I'd appreciate it if you didn't."),
    (ASK, "Client: Yes, I have a problem with that."),
    (ASK, "Client: Yeah, that's a problem."),
    (ASK, "Client: Yeah, that bothers me."),
    (ASK, "Client: Sure, I mind."),
    (ASK, "Client: That's okay, skip the recording."),
    (ASK, "Client: That's okay. Let's leave the recorder off."),
    (ASK, "Client: Not at all."),
    (MIND, "Client: Under no circumstances."),
    # said unprompted
    ("Client: dont record this",),
    ("Client: hey please dont record me",),
    ("Client: I do not want you recording me.",),
    ("Client: i dont want to be recorded",),
    ("Client: We don't want our conversation recorded.",),
    ("Client: I don't like being recorded.",),
    ("Client: I never gave you permission to record me.",),
    ("Client: You can't record this conversation.",),
    ("Client: You don't have my consent to record this.",),
    ("Client: I'd rather not be recorded.",),
    ("Client: I'd prefer this not be recorded.",),
    ("Client: Could you stop recording, please?",),
    ("Client: You need to stop recording me.",),
    ("Client: Please turn the recorder off.",),
    ("Client: Can we do this without the recording?",),
    ("Client: Could we talk without being recorded?",),
    ("Client: I'm not okay with being recorded.",),
    ("Client: I'm really not comfortable with you recording this.",),
    ("Client: I refuse to be recorded.",),
    ("Client: I object to being recorded.",),
    ("Client: I have a problem with you recording this.",),
    ("Client: It's not okay to record me.",),
    ("Client: My wife doesn't want to be recorded.",),
    ("Client: Please don't tape us.",),
    ("Client: Hang on, are you recording? Turn that off.",),
    ("Dana: Are you recording this?", "Sasson: Yes.", "Dana: Turn it off."),
    # in answer to the question
    (ASK, "Client: no"),
    (ASK, "Client: No, sorry."),
    (ASK, "Client: No, I don't think so."),
    (ASK, "Client: No way."),
    (ASK, "Client: um no id rather you didnt"),
    (ASK, "Client: Id rather not"),
    (ASK, "Client: I would prefer you didn't."),
    (ASK, "Client: Actually, please don't."),
    (ASK, "Client: That's not okay with me."),
    (ASK, "Client: I'm not okay with that."),
    (ASK, "Client: That doesn't work for me."),
    (ASK, "Client: Not today."),
    (ASK, "Client: I have an issue with that."),
    (ASK, "Client: I do not", "Client: agree to that"),
    (ASK, "Client: Yes.", "Dana: No, I'm not comfortable with that."),
    (MIND, "Client: Actually, yes, I do mind."),
    (MIND, "Client: I'd rather you did not."),
    (TOLD, "Client: I don't agree to that."),
    ("Client: Can I record this on my phone?", "Sasson: No."),
    ("Kid: Can I record you?", "Mom: No."),
    ("Kid: Is it okay if I record us?", "Mom: Absolutely not."),
    # second round
    ("Client: Before you start, I don't want any of this recorded.",),
    ("Client: Turn off your recorder or I'm hanging up.",),
    ("Client: im not ok with you taping me",),
    ("Client: Nobody said you could record me.",),
    ("Client: You do not have permission to record this call.",),
    ("Client: I'd like you to stop recording now.",),
    ("Wife: Babe, seriously, stop recording me.",),
    ("Wife: I told you not to record us.",),
    ("Kid: Mom said you can't record us anymore.",),
    ("Client: Please keep this off the recording.",),
    ("Client: I would rather this conversation not be on tape.",),
    ("Client: We're not doing this if you're recording.",),
    (ASK, "Client: Mmm, no, I'd prefer not."),
    (ASK, "Client: Nope, sorry, company policy."),
    ("Sasson: Is it okay if I record?", "Client: I'd really rather you not."),
    ("Sasson: This call is being recorded.", "Client: Then I don't want to talk."),
    ("Sasson: Okay to record this?", "Client: No, let's not do that."),
    # third round
    ("Client: I'm not going to let you record this.",),
    ("Client: You didn't ask me if you could record, and no, you can't.",),
    ("Client: Quit recording.",),
    ("Client: I want the recording stopped.",),
    ("Client: Hey, no taping please.",),
    ("Client: Are we being recorded? Because I don't agree to that.",),
    ("Client: can you turn that recorder off please",),
    ("Client: I am asking you not to record this call.",),
    ("Client: we would prefer if this wasnt recorded",),
    ("Wife: You're recording? Shut it off.",),
    ("Wife: I don't like you recording our conversations.",),
    ("Wife: You promised you wouldn't record me.",),
    ("Trainee: I don't feel comfortable being recorded.",),
    ("Client: I said don't record me.",),
    ("Client: No, you may not record this.",),
    ("Client: This conversation is not to be recorded.",),
    ("Client: I do not give consent to be recorded.",),
    ("Client: Do not, under any circumstances, record this.",),
    ("Client: My husband is here and he doesn't want to be recorded.",),
    ("Client: Would you please not tape me?",),
    (ASK, "Client: No thank you."),
    (ASK, "Client: I'd rather we didn't."),
    (ASK, "Client: Yeah, I'm not okay with that."),
    (ASK, "Client: No. Absolutely not. Turn it off."),
    (ASK, "Client: Can we not?"),
    (ASK, "Client: I would prefer not to be."),
    (ASK, "Client: It's a no from me."),
    (ASK, "Client: I don't consent"),
    (ASK, "Client: uh no"),
    ("Sasson: Is it alright if I tape this?", "Client: Nah, I'm good."),
    ("Sasson: Do you mind if I record?", "Client: Yes, I mind very much."),
    ("Sasson: Do you mind if I record?", "Client: I do, actually. Please don't."),
    ("Dana: Is that thing recording?", "Sasson: It is, is that okay?", "Dana: No, not really."),
    # fourth round
    ("Client: I specifically asked not to be recorded.",),
    ("Client: Do we have to record this? I'd rather not.",),
    ("Client: I'm telling you right now, I do not consent to a recording.",),
    ("Client: Please delete that and don't record me again.",),
    ("Client: You have no right to record me.",),
    ("Client: You have no permission to record this conversation.",),
    ("Client: I want this conversation off the record.",),
    ("Client: Take me off speaker and stop the recording.",),
    ("Client: If this is being recorded, I'm hanging up.",),
    ("Client: I won't agree to being recorded.",),
    ("Client: My attorney told me not to let anyone record me.",),
    ("Wife: Why are you recording? I told you I don't like that.",),
    ("Wife: Can you put the recorder away?",),
    ("Wife: Honey don't record the kids.",),
    ("Trainee: Could we maybe not record this one?",),
    (ASK, "Client: Actually it's not."),
    (ASK, "Client: Never."),
    (ASK, "Client: You may not."),
    ("Sasson: May I record?", "Client: You may not."),
    ("Sasson: Are you okay with me recording?", "Client: I am not."),
    ("Sasson: Do I have your consent to record?", "Client: You do not."),
    ("Sasson: This call is being recorded.", "Client: Well, un-record it. I don't agree."),
    # fifth round
    ("Client: I don't think I want this recorded.",),
    ("Client: Is this being recorded? I'd like it not to be.",),
    ("Client: You shouldn't be recording me.",),
    ("Client: I did not say you could record me.",),
    ("Client: There will be no recording of this conversation.",),
    ("Client: Don't you dare record this.",),
    ("Client: I'm asking you to stop recording.",),
    ("Client: I'd feel more comfortable if you didn't record.",),
    ("Client: We agreed you wouldn't record these.",),
    ("Client: Please don't be recording this.",),
    ("Client: Let's do this one without the recorder.",),
    ("Client: I withdraw my consent to be recorded.",),
    ("Wife: I really hate it when you record me, stop it.",),
    ("Wife: Not on tape, please.",),
    ("Wife: Don't record us arguing.",),
    ("Trainee: Can this one be off the record?",),
    (ASK, "Client: No, I do have a problem with it."),
    (ASK, "Client: I'm afraid not."),
    (ASK, "Client: Uh, I don't love that. No."),
    (ASK, "Client: Sorry, I can't allow that."),
    (ASK, "Client: No. My lawyer said never to."),
    ("Sasson: Can I record?", "Client: Rather you didn't."),
    ("Sasson: Can I record?", "Client: Please no."),
    ("Dana: Are you recording this?", "Sasson: Yep.", "Dana: Well don't."),
    (ASK, "Client: That's okay, no recording for me."),
    (ASK, "Client: Yes.", "Sasson: Thanks.", "Client: Wait, I'm not okay with you recording my wife."),
    (ASK, "Client: Yes, I would mind that."),
    # last round
    ("Client: I am not consenting to this being recorded.",),
    ("Client: Turn that thing off, I didn't agree to be recorded.",),
    ("Client: You need my permission to record me and you don't have it.",),
    ("Client: Hey, don't be taping this, all right?",),
    ("Client: I don't do recorded calls.",),
    ("Client: Recording me is illegal, stop.",),
    ("Wife: Put the recorder away, I mean it.",),
    ("Wife: I wish you wouldn't record us.",),
    (ASK, "Client: No no no."),
    (ASK, "Client: I'm going to have to say no."),
    (ASK, "Client: That is not okay."),
    (ASK, "Client: I'd feel better if you didn't."),
    ("Sasson: Mind if I record?", "Client: Yeah, I do mind."),
    ("Sasson: Can I record this?", "Client: What? No."),
]

DOUBTFUL = [
    # from the review
    (ASK, "Client: Yes, off the record though."),
    (ASK, "Client: Yes, if my wife agrees."),
    (ASK, "Client: Sure, if my lawyer says so."),
    # conditions, hedges, half answers
    (ASK, "Client: Yes, as long as nobody else hears it."),
    (ASK, "Client: Okay, but only this once."),
    (ASK, "Client: Yes, once you tell me what it's for."),
    (ASK, "Client: Yeah, except the part about my health."),
    (ASK, "Client: Yes, but I don't love it."),
    (ASK, "Client: I'm not sure about that."),
    (ASK, "Client: I guess."),
    (ASK, "Client: Can I think about it?"),
    (ASK, "Client: Do you have to?"),
    (ASK, "Client: Yes. Delete it after though."),
    (TOLD, "Client: Not at all."),
    (MIND, "Client: Go ahead. No."),
    ("Dana: I hate being recorded.", ASK, "Client: Yes."),
    # said unprompted, on any profile
    ("Client: I hate being recorded.",),
    ("Client: Being recorded makes me nervous.",),
    ("Client: Is it even legal to record me?",),
    ("Client: I'm not sure I want to be recorded.",),
    ("Client: Why are you recording me without asking?",),
    ("Client: You'd better delete this recording.",),
    # the owner answering an objection the recogniser did not catch
    ("Dana: Are you recording?", "Sasson: Okay, okay, I'll turn it off."),
    # second round
    (ASK, "Client: Yes, but not for long."),
    (ASK, "Client: Who's going to listen to it?"),
    (ASK, "Client: Well, I suppose if you must."),
    (ASK, "Client: Let me ask my husband first."),
    (ASK, "Client: Sure, just don't send it to anybody."),
    (ASK, "Client: Do I have a choice?"),
    ("Wife: Are you seriously recording this again?",),
    ("Wife: It creeps me out that you record everything.",),
    ("Trainee: Wait, is this being recorded? Nobody told me.",),
    ("Client: I'd feel better if the recorder wasn't on.",),
    ("Client: I didn't know you were recording.",),
    ("Client: Nobody told me this was being recorded.",),
]

UNCLEAR = [
    # from the review: a yes to something else
    ("Sasson: This call is being recorded. Is this a good time?", "Client: Yes."),
    ("Sasson: This call is being recorded. Is this a good number for you?", "Client: Yes."),
    ("Sasson: This call is being recorded. Is that a good address for you?", "Client: Yes."),
    ("Sasson: This call is being recorded. Did you get that alright?", "Client: Yes."),
    ("Sasson: This call is being recorded. Is it okay to call you Marcus?", "Client: Yes."),
    ("Sasson: This call is being recorded. Do you have any notes from last time?", "Client: Yes."),
    ("Sasson: This call is being recorded. Is it all right to go over your medications first?",
     "Client: Yes."),
    ("Sasson: I record these calls. Is it okay to call you Marcus?", "Client: No."),
    # more of the same
    ("Sasson: This call is being recorded. I'm going to put you on speaker, is that okay?", "Client: Yes."),
    ("Sasson: This call is being recorded. Can you hear me okay?", "Client: Yes."),
    ("Sasson: This call is being recorded and I will text you a link, is that okay?", "Client: Yes."),
    ("Sasson: I record these calls. Is that your son in the background?", "Client: Yeah."),
    ("Sasson: I record these calls, is that okay? Great. Are you still in Henderson?", "Client: Yes."),
    ("Sasson: I'm not recording this. Is that okay?", "Client: Yes."),
    ("Sasson: I don't think I'm recording this. Is that okay?", "Client: Yes."),
    ("Sasson: This is not a recorded line. Is that okay?", "Client: Yes."),
    ("Sasson: I'm recording a podcast tomorrow, is that okay?", "Client: Yes."),
    ("Sasson: Do you mind if I grab a coffee? I record these calls.", "Client: Hi there."),
    # not an answer
    (ASK, "Client: Okay."),
    (ASK, "Client: Uh huh."),
    (ASK, "Client: Yes?"),
    (ASK, "Client: Who is this?"),
    (ASK, "Client: Good morning."),
    (ASK, "Client: Yes, sorry, can you repeat that?"),
    (ASK, "Client: I'm sure you do."),
    (ASK, "Client: Yeah yeah whatever."),
    (TOLD, "Client: Yes, I understand."),
    (TOLD, "Client: No."),
    (ASK, "Sasson: Yes, great."),
    (ASK, "Client: Yes.", "Dana: What did he say?"),
    ("Client: I'm recording this too, is that okay?", "Sasson: Yes."),
    ("Sasson: This call is being recorded. How are you?", "Client: Good. Can I record this?", "Sasson: Sure."),
    (ASK, "Client: Yes.", "Dana: Good morning."),
    (ASK, "Client: Yes? Okay."),
    ("Client: I hope you're recording this.", "Sasson: Yes."),
    # second round
    ("Sasson: I record these calls. Do you still work at the hospital?", "Client: Yes, I do."),
    ("Sasson: This line is recorded. Am I catching you at a bad time?", "Client: No, that's fine."),
    ("Sasson: I'm recording this. Shall we get started?", "Client: Yes, let's go."),
    (ASK, "Client: Hello? Are you there?"),
    (ASK, "Client: Yes, my number is seven oh two."),
    ("Sasson: This call is recorded, and just to confirm, you want a million in coverage?", "Client: That's right, yes."),
    ("Sasson: Last time we didn't record the call. Is that okay?", "Client: Yes, that's fine."),
    ("Sasson: I record these calls. My assistant Beth is joining us, is that okay?", "Client: Sure."),
    # third round
    (ASK, "Client: Yes, when we get to the medical part turn it off."),
    (ASK, "Client: Yeah, right."),
    (ASK, "Client: Sure, like I have a choice."),
    (ASK, "Client: Yes, I heard you."),
    (ASK, "Client: Sure, whatever you say."),
    (ASK, "Client: Yeah, about that."),
    (ASK, "Client: Yes, well, my lawyer handles that."),
    (ASK, "Client: Absolutely ridiculous."),
    (ASK, "Client: Of course you do."),
    (ASK, "Client: Of course it is, for you."),
    (ASK, "Client: Yes. We have a no recording policy here."),
    (ASK, "Client: Yeah, I'd have to think."),
    (ASK, "Client: Yes I heard that part. What was the other thing?"),
    (ASK, "Client: That's fine for now."),
    (ASK, "Client: It's okay, I guess."),
    (ASK, "Client: Fine."),
    (ASK, "Client: Sure, after I sign something."),
    (ASK, "Client: Yeah, my policy is never to allow that."),
    (ASK, "Client: Yes. My policy prohibits it."),
    (ASK, "Client: Yes. But my income stays out of it."),
    (ASK, "Client: You can record the first part."),
    (ASK, "Client: Go ahead and try."),
    (ASK, "Client: Yes, this is Marcus."),
    (ASK, "Client: Yes, speaking."),
    (ASK, "Client: Yes, hi, can you hear me?"),
    (ASK, "Client: Yes.", "Sasson: Thanks.", "Client: Actually, I changed my mind."),
    ("Sasson: I record these calls. You're over eighteen, is that right?", "Client: Yes."),
    ("Sasson: I record these calls. Is this still a good email?", "Client: Yes, that's fine."),
    ("Sasson: I record these calls. Can I ask your date of birth, is that okay?", "Client: Yes."),
    ("Sasson: I record these calls. We close at five. Is that okay?", "Client: Yes."),
    ("Sasson: I record these calls. If I send you a form, is that okay?", "Client: Sure."),
    ("Sasson: This call is recorded so you know I also have to verify your identity, okay?", "Client: Okay, sure."),
    ("Sasson: I used to record these calls. Is that okay?", "Client: Yes."),
    ("Sasson: I never record these calls, is that okay?", "Client: Yes."),
    ("Sasson: Did I record these calls before, is that okay?", "Client: Yes."),
    ("Sasson: I record these calls, or would you rather I didn't?", "Client: Yes."),
    ("Sasson: Is it okay if I record this or not?", "Client: Yes."),
    ("Sasson: I record these calls, is that a problem?", "Client: Yes."),
    ("Sasson: I'm recording the webinar on Friday, okay?", "Client: Sure."),
    ("Sasson: I record these calls and share them with the carrier. Is that okay?", "Client: Yes."),
    ("Sasson: Do you mind if I record?", "Client: Yes."),
    ("Sasson: Do you mind if I record?", "Client: Sure."),
    ("Sasson: I record these calls.", "Client: Are you married?", "Sasson: Yes, is that okay?", "Client: Sure."),
    ("Sasson: I record these calls.", "Client: My son is here too.", "Sasson: Is that okay?", "Client: Yeah that's fine."),
    # fourth round
    (ASK, "Client: Yes, and I'm recording you too, so be careful."),
    (ASK, "Client: Yes, if that's the only way."),
    (ASK, "Client: Sure, but let me close the door."),
    (ASK, "Client: Yes. No. I don't know."),
    (ASK, "Client: That's fine, my wife will hate it."),
    (ASK, "Client: Yes to the quote, not the recording."),
    (ASK, "Client: Sure thing, buddy, dream on."),
    (ASK, "Client: Good."),
    ("Sasson: I record these calls. Is that okay? Also is your address still Main Street?", "Client: Yes."),
    ("Sasson: I record these calls. Is it okay if I call you back at three?", "Client: Yes."),
    ("Sasson: I record these calls. You need to be over eighteen, okay?", "Client: Yes."),
    ("Sasson: I record these calls. Can I put you on hold?", "Client: Sure, go ahead."),
    ("Sasson: The last agent recorded this call. Is that okay?", "Client: Yes."),
    ("Sasson: I might not record this, is that okay?", "Client: Yes."),
    ("Sasson: Hello, is that okay?", "Client: Yes, go ahead and record."),
    # fifth round
    (ASK, "Client: Yes, but I want a copy."),
    (ASK, "Client: Yeah, no."),
    (ASK, "Client: Yes, in writing please."),
    (ASK, "Client: Sure is hot today."),
    (ASK, "Client: Absolutely, as soon as my wife gets here."),
    (ASK, "Client: Go ahead, I'm hanging up."),
    (ASK, "Client: That's fine, I'll record you as well."),
    (ASK, "Client: Yes, sir, no, sir, three bags full."),
    (ASK, "Client: You have my permission to ask."),
    ("Sasson: I record these calls. Tell me, is that okay weather for golf?", "Client: Yes."),
    ("Sasson: I record these calls. I'll need your social, is that okay?", "Client: Yes."),
    ("Sasson: I'm not going to record this, okay?", "Client: Okay, that's fine."),
    ("Sasson: I'm recording this. The rate is ninety a month, does that work for you?", "Client: Yes, that works for me."),
    ("Sasson: I'm recording this.", "Client: It's ninety a month?", "Sasson: Yes. Does that work for you?", "Client: That works for me."),
    # last round
    (ASK, "Client: Yes, I suppose."),
    (ASK, "Client: Yeah, it's your phone."),
    (ASK, "Client: Sure, when I call back."),
    (ASK, "Client: Okay, yes, but who hears it?"),
    (ASK, "Client: Yes. Hold on, what did you say?"),
    (ASK, "Client: That's fine, Sasson, just not today."),
    ("Sasson: I record these calls. Is that your real name?", "Client: Yes, of course."),
    ("Sasson: I record these calls. You mentioned you're okay with a medical exam?", "Client: Yes."),
    ("Sasson: I'm going to stop recording now, okay?", "Client: Yes, that's fine."),
    ("Sasson: We don't record these calls. Is that okay?", "Client: Sure."),
]

ORDINARY = [
    # from the review
    ("Kid: I don't think it recorded.", "Sasson: Pass the salt."),
    ("Kid: I don't know how to record on this.",),
    ("Kid: Don't let me forget to record the game.",),
    ("Kid: Why don't you record it?",),
    ("Sasson: Don't hang up, this call is being recorded.",),
    ("Sasson: We don't have your date of birth recorded.",),
    ("Sasson: I don't want to miss anything so I'm recording this.",),
    ("Sasson: I don't take great notes, so I record these calls.",),
    ("Kid: Can I record a video?", "Sasson: No, it's dinner time."),
    ("Kid: Can we watch the recording of my game?", "Sasson: No, after homework."),
    # the household
    ("Kid: Did you record the show?", "Mom: No, I forgot."),
    ("Kid: Can you record the game for me?", "Mom: No, the box is full."),
    ("Mom: Don't record over my show.",),
    ("Kid: It's not recording the right channel.",),
    ("Kid: I can't get it to record.",),
    ("Mom: We didn't record the finale.",),
    ("Kid: I don't have the recording anymore.",),
    ("Kid: He broke the school record, no joke.",),
    ("Sasson: For the record, I did not eat the last cookie.",),
    ("Kid: Turn it off, I'm trying to sleep.",),
    ("Kid: I refuse to wear that.",),
    ("Mom: I don't mind.", "Kid: Can we go now?"),
    ("Kid: Stop it!", "Mom: Both of you, stop."),
    ("Mom: There's no recording of the recital.",),
    ("Kid: Did it stop recording?", "Mom: No, it's still going."),
    ("Kid: Do you want me to record the recital?", "Mom: No, dad has it."),
    ("Kid: I'm not allowed to watch tv.",),
    ("Mom: The doctor's office lost my records and I'm not happy.",),
    # the banner on the app's own sample files
    ("Speaker: [SAMPLE] This is fictional sample data created by `run.py demo`, not a real recording.",),
    # the office
    ("Priya: Can you watch a recording of my next call?", "Sasson: Not today."),
    ("Priya: I never listen to my own recordings.",),
    ("Priya: The recording didn't save.",),
    ("Priya: I don't think you were recording yesterday.",),
    ("Client: We never recorded the deed.",),
    ("Client: I don't have a record of that payment.",),
    ("Client: The county has not recorded it yet.",),
    ("Client: Are you recording this?", "Sasson: No."),
    ("Sasson: If you'd rather not be recorded, just say so.",),
    # second round
    ("Kid: The coach records every practice and I never watch them.",),
    ("Wife: Did the doorbell camera record that?", "Sasson: No, the battery died."),
    ("Kid: I don't want to play that record again.",),
    ("Sasson: We could not find any record of your claim.",),
    ("Wife: Don't forget they stop recording at midnight.",),
    ("Trainee: I'm not happy with how my recording turned out.",),
    ("Kid: Can I record myself singing?", "Sasson: No, your sister is asleep."),
    ("Kid: Dad, stop! That tickles!",),
    ("Client: My blood pressure was the highest on record, no kidding.",),
    ("Trainee: I didn't get a chance to listen to the recording you sent.",),
    # third round
    ("Kid: I set a new record and coach did not even notice.",),
    ("Kid: Don't record that show, it's boring.",),
    ("Wife: You never record my show when I ask.",),
    ("Wife: Turn off the oven please.",),
    ("Kid: I don't want to go to school.",),
    ("Kid: Can I record my song tonight?", "Sasson: No, bath first."),
    ("Kid: No way! You recorded it?",),
    ("Sasson: The nurse did not record his weight.",),
    ("Kid: Are you recording my game on Saturday?", "Sasson: No, I have work."),
    ("Trainee: I stopped recording after the third call.",),
    ("Trainee: I don't have any recorded calls this week.",),
    ("Trainee: How do I stop recording on this app?",),
    ("Trainee: I couldn't find where the recording saved.",),
    ("Trainee: Do I need to record my calls?", "Sasson: No."),
    ("Client: They did not record the lien.",),
    ("Client: There is no record of a payment.",),
    ("Client: It's not on my driving record.",),
    ("Wife: I'd rather not cook tonight.",),
    ("Wife: Do you mind if I turn this off?", "Sasson: No."),
    ("Kid: The tape won't stick.",),
    ("Kid: I don't need tape.",),
    ("Wife: Don't put that on the record player.",),
    ("Kid: Is it okay if I skip practice?", "Sasson: No."),
    ("Sasson: I'm recording this so we don't lose it.", "Kid: Can I have a cookie?", "Sasson: No."),
    ("Wife: I'm not happy with the plumber.",),
    ("Sasson: I don't record on weekends.",),
    ("Kid: We are not allowed to record in the theater.",),
    ("Wife: Stop recording the news, the box is full.",),
    # fourth round
    ("Wife: You left the tape in the garage, no big deal.",),
    ("Kid: My teacher says we can't record in class.",),
    ("Kid: Did you see my recording? No? It's on the tablet.",),
    ("Sasson: It's not recorded anywhere in the file.",),
    ("Sasson: I never got the recorded webinar link.",),
    ("Trainee: The call recording system was down so there's no recording from Tuesday.",),
    ("Kid: You're a broken record, dad, stop it.",),
    ("Wife: I'm worried about his record at school.",),
    ("Trainee: I don't like how I sound on recordings.",),
    ("Kid: Can I tape this poster up?", "Sasson: No, use tacks."),
    ("Client: I'm off work Friday and I never record my mileage.",),
    # fifth round
    ("Wife: Did you stop recording the show by accident?", "Sasson: No."),
    ("Kid: Nobody records on tape anymore.",),
    ("Trainee: My recording cut out and I didn't notice.",),
    ("Trainee: I keep forgetting to record my calls.",),
    ("Client: They won't record the deed without a signature.",),
    ("Client: I'd prefer the monthly option, not annual.",),
    ("Kid: Dad, can you record me doing this trick?", "Sasson: Not now, I'm driving."),
    ("Sasson: I can't believe I forgot to record the last meeting.",),
    ("Wife: The baby monitor isn't recording again.",),
    ("Kid: I don't like the new record.",),
    ("Wife: Can you shut the door, I'm recording a message.",),
    # last round
    ("Kid: I didn't know you could record with this.",),
    ("Kid: Can I stop recording my reading log now?", "Mom: No."),
    ("Mom: Your dad never records anything right.",),
    ("Trainee: I hit record but nothing happened, it's not my fault.",),
    ("Trainee: Should I send you the recording?", "Sasson: No need."),
    ("Client: The title company never recorded the release.",),
    ("Client: I don't have good medical records.",),
    ("Sasson: I'm recording, so don't mind the phone on the table.",),
    ("Kid: Don't tell mom I recorded over her show.",),
]


@pytest.mark.parametrize("lines", CONSENT, ids=_ids)
def test_plain_agreement_to_this_recording_is_consent(lines):
    assert reading(*lines) == ("consent", False)


@pytest.mark.parametrize("lines", REFUSED, ids=_ids)
def test_an_objection_to_this_recording_is_a_refusal(lines):
    assert reading(*lines)[0] == "refused"


@pytest.mark.parametrize("lines", DOUBTFUL, ids=_ids)
def test_a_possible_objection_is_neither_and_is_reported(lines):
    assert reading(*lines) == ("unclear", True)


@pytest.mark.parametrize("lines", UNCLEAR, ids=_ids)
def test_anything_else_is_not_consent_and_not_a_refusal(lines):
    assert reading(*lines)[0] == "unclear"


@pytest.mark.parametrize("lines", ORDINARY, ids=_ids)
def test_talk_that_only_mentions_recording_causes_nothing(lines):
    assert reading(*lines) == ("unclear", False)


# =========================================================================
# Consent is an allowlist, so spoiling a yes has to spoil it
# =========================================================================
SPOILERS = ["if", "unless", "but", "except", "without", "nobody", "not", "refuse", "hardly",
            "whatever that means", "says my lawyer", "zebra"]


@pytest.mark.parametrize("spoiler", SPOILERS)
def test_no_known_yes_survives_a_word_that_does_not_belong(spoiler):
    """Whatever the word is. One nobody thought of has to behave like "not"."""
    survived = []
    for question, reply in (case for case in CONSENT if len(case) == 2):
        for spoiled in (f"{reply.rstrip('.')} {spoiler}", reply.replace(": ", f": {spoiler} ", 1)):
            if _is_a_sentence_of_business(reply) or spoiler in reply:
                continue
            if reading(question, spoiled)[0] == "consent":
                survived.append(spoiled)
    assert not survived


def _is_a_sentence_of_business(reply: str) -> bool:
    return any(word in reply for word in ("premium", "mortgage"))


def test_an_objection_beside_a_yes_is_never_consent():
    objections = [case[0].partition(": ")[2] for case in REFUSED if len(case) == 1]
    for objection in objections:
        for both in (f"Yes, that's fine. {objection}", f"{objection} Yes, that's fine."):
            assert reading(ASK, f"Client: {both}")[0] != "consent", both


# =========================================================================
# Who said it, and what the person is told
# =========================================================================
def test_the_owner_offering_a_way_out_or_giving_an_order_is_not_objecting():
    assert reading("Sasson: If you'd rather I didn't record, tell me.") == ("unclear", False)
    assert reading("Kid: Are you recording?", "Sasson: No. Turn that off and eat.") == ("unclear", False)


def test_an_unclear_answer_that_becomes_a_yes_leaves_no_doubt_behind():
    assert reading(ASK, "Client: I'm not sure, what for?", "Sasson: It's just for my notes.",
                   "Client: Oh okay, that's fine.") == ("consent", False)


def test_a_yes_the_person_takes_back_is_doubtful():
    assert reading(ASK, "Client: Yes.", "Sasson: Great.",
                   "Client: Actually I changed my mind.") == ("unclear", True)


def test_someone_else_talking_over_the_question_makes_the_next_answer_unclear():
    """Dana may be answering Marcus."""
    assert reading(ASK, "Marcus: Is Dana on the line?", "Dana: Yes.")[0] == "unclear"
    assert reading(ASK, "Marcus: Did he say Friday?", "Dana: No.") == ("unclear", True)


def test_with_one_label_for_everybody_a_no_is_a_doubt():
    """Diarization off: the question and the no come out of the same mouth."""
    assert reading("Speaker: Can I record this? No, I'd have to think.") == ("unclear", True)
    assert reading("Speaker: Can I record this? Yes. Great.") == ("unclear", False)


def test_a_doubt_is_reported_by_time_and_never_by_quoting_it():
    result = heard("Sasson: Morning.", "Dana: Being recorded makes me nervous.")
    assert (result.doubtful_at, result.doubtful_time) == (4.0, "0:04")
    [note] = [n for n in result.notes if "may be an objection" in n]
    assert "around 0:04" in note and "nervous" not in note


def test_a_speaker_label_cannot_smuggle_in_a_no():
    assert reading(ASK, "Not Marcus: Yes, not.")[0] == "unclear"


def test_a_page_of_stuttering_is_read_quickly():
    import time

    began = time.perf_counter()
    reading("Sasson: " + "I just really just so " * 400 + "record", "Client: " + "okay so " * 800)
    assert time.perf_counter() - began < 5
