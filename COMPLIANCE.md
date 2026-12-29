# COMPLIANCE.md

Operational policy for this repository. Written down so it survives you
forgetting it in six months.

**This is not legal advice and this tool is not a lawyer.** Verify anything
here with counsel before relying on it. What follows is how the software
behaves and the reasoning behind it.

---

## 1. Consent

### The rule that makes everything else moot

**Announce every time. Get a verbal yes on tape. Every call, every state.**

It costs eight seconds and it removes the entire risk category. Do not build a
workflow that depends on knowing which state the person on the other end is
sitting in, because you often will not.

A script that works:

> "Before we get started, I record these conversations so I can focus on you
> instead of taking notes. Is that okay with you?"

Wait for the answer. Get it on the recording. Then proceed.

### What the software checks

The consent detector scans the first 90 seconds for three things:

1. **Nobody objecting.** An objection anywhere in the window ends the question
   immediately. Nothing said afterwards converts a refusal into consent — a
   client saying "hold on, I really don't want this recorded" followed by your
   "yeah, of course" is a refusal, and it is quarantined. **This one is checked
   on every recording, whichever profile it lands in**; see below.
2. **You** announcing the recording. When your speaker label can be identified
   (`diarization.owner_label`), the announcement has to be yours. The other
   party telling you *they* are recording is not you obtaining their consent.
   When speakers cannot be identified at all, the announcement is accepted and
   the verdict says it could not be attributed.
3. **A different speaker** agreeing, clearly, to that question. The reply is read
   against what was asked:

   | You asked | They said | Read as |
   |---|---|---|
   | "Is that okay?" | "Yes", "That's fine", "I don't have a problem with that" | consent |
   | "Is that okay?" | "No", "Absolutely not", "I'd rather not", "Yes, I have a problem with that" | **refusal** |
   | "Is that okay?" | "I'm not sure", "I guess", "Yes, if my wife agrees" | not consent |
   | "Do you mind?" | "Not at all", "Go ahead" | consent |
   | "Do you mind?" | a bare "Yes" or "No" | not consent |
   | "Any objections?" | "No", "None" | consent |
   | "Would it bother you?" | "It would", "Yes, it would" | **refusal** |
   | any of them | "Okay", "Mm-hm", "Fine", and nothing else | not consent |
   | any of them | something it does not understand | not consent, and reported as a possible objection |
   | "Is it a problem that I'm recording?" | "No, not at all" | consent |
   | "Is it a problem that I'm recording?", "Are you upset that I'm recording?" | "Yes" | not consent, and reported as a possible objection |
   | "I can stop recording if you want" | "Yes, that's fine" | not consent, and reported as a possible objection |
   | "You don't want me to record, do you?" | "Yes" | not consent, and reported as a possible objection |
   | "Is this a good time?" | anything | not consent |

   **Every word of the yes has to be understood.** A reply is consent when it is
   plain agreement and nothing else: one condition, one "but", or one clause the
   software cannot place, and it is not consent. A sentence of its own that goes
   straight on to business or to everyday things ("Yes, that's fine. My premium
   went up", "Sure. How was your weekend?") does not spoil it. Anything the
   software cannot place does, so expect to release some honest yeses by hand:
   "Of course. My memory's not what it was" waits for you.

   **The yes has to answer a question that asks to record**, or follow a plain
   statement that you are recording. The software knows a list of ways to ask. A
   question about the recording that is not on it ("does that make you
   uncomfortable?", "do you want to be recorded?") is never an announcement, and a
   yes to it never counts, however friendly it was. If several people answer, each of
   them has to have said yes. A yes when you asked two things at once ("I record these
   calls and I'll put you on speaker, is that okay?") does not count either. Ask it by
   itself.

   **A yes answers the last thing you said, and nothing before it.** Whatever they said
   that was not a yes ("maybe", "let me ask my wife", "only if you send me a copy") stands
   until you ask to record again, in those words. A yes to your next question or to the
   next thing on the agenda ("So the plan is thirty a month." / "That sounds good.") is
   not an answer to this one. The one exception is a question of theirs: after "what for?",
   "record what?" or "who will hear it?" you may say what the recording is for ("just for
   my notes", "this call"), and a yes to that counts.

   If you ask again ("are you sure?") or ask the next person ("and you, Lee?"), the first
   yes does not answer that: a no there is a refusal, and an unclear answer is reported.
   After "and your wife?" a no is a possible objection, because it may be about her policy.
   A yes to "are you sure?" or "all good?" confirms the last thing they said, so it counts
   only when that was a clear yes, and not after "hmm" or "that wasn't a yes". A yes to "is
   it the recording?" says what is wrong: it is always a possible objection. A yes to "can I
   record just the first part?" is
   not consent, because all of it was recorded. "Is that okay with you?" gets you a cleaner
   recording than "do you mind?".

All three are required on a profile that requires consent. You agreeing with yourself does not count, and there is
a test that enforces that. If they are not all satisfied on a profile that
requires consent, the recording is **quarantined**: not analysed, and not
searchable. `data/quarantine/<id>/WHY.md` explains why and what to do.

The original is moved out of the inbox, not copied. If any matched profile
encrypts at rest, or somebody objected, it goes into the vault; otherwise it sits
beside its `WHY.md`, readable only by your user account. Either way it plays in
the app's Library, and it expires on its own clock (section 5) if nobody decides.
If the vault is locked at that moment the original stays in the inbox, the run
says so, and the next run with the passphrase set puts it away.

**Nothing held is released unread.** The checks above know some ways to object and not
others, and "no announcement was found" can be an objection in words they do not know. So
whatever a recording was held for, you are shown everything that was said in those 90
seconds, with who said it and when, before you can release it. If a part of it may be an
objection, that part comes first. In the app: Held, "Read what was said", then type
AGREED under it. On the command line, which shows the same and asks for the same word
(a refusal, which only the command line releases, asks for RELEASE):

```bash
python run.py release <recording_id>
python run.py run
```

What was said is kept where the held original is, and as long: in the vault, or beside it
in a file only your account can read. It goes when the recording is released, forgotten,
or expires, and is never in the index, the log, the audit log, or `WHY.md`. If it is
missing, because an earlier version held the recording or the vault was locked, it is
read from the original again, on this computer. The exception is audio already in the
vault: reading that again would put a readable copy on the disk. Then the app says so and
does not release it. Listen to it, and use `run.py release <id>`.

`quarantine --release-all` prints what was said in each recording before its one
confirmation, and leaves out any whose words it cannot show. With `--yes`, here and on
`release <id>`, nobody confirms them and the audit log says that; output that is not a
terminal leaves them out, because it is often kept in a file.

The release is written to the audit log with `actor=human`, and kept against the
content of that recording, so the gate accepts it on this run and on any later
one. The recording is then marked `attested` rather than `detected`: the software
still did not hear it. Forgetting the recording forgets the release.

A release does not override a consent flag that is switched off
(`family_consent`, `spousal_consent`). Those speak for everybody the profile
covers. The command says so instead of moving the file.

### An objection counts on every profile

Requiring consent on tape is a policy each profile sets, and only Insurance
Agent sets it. Listening to somebody who says "please don't record this" is not
a policy. A spouse, a child, a trainee, or a stranger in a recording nothing
could classify is as much a party as a client is, so the check for an objection
runs on every recording: Father, Husband, Insurance Agent, Sales Trainer, and
Unfiled alike. A hit is quarantined exactly as it is on a client call. It is not
analysed, it is not remembered, their words are kept in the vault
even on a profile that does not encrypt, `on_missing_consent: flag` does not
wave it through, and the app has no button that releases it. The only way back
is `run.py release <id>` on the command line, one recording at a time. No other
release carries a recording past an objection found when it is processed again, and
`--release-all` does not carry it past a possible one either.

Ordinary talk is not an objection. The negative has to be about recording this
conversation ("I don't want you recording this", "I never agreed to be recorded",
"off the record, please"), or be a no to somebody who asked to record it. "I
don't think it recorded" and "can I record a video?" / "no, it's dinner time" are
neither. "Turn it off" and "I refuse" count from the moment being recorded has come
up until the 90 seconds are over, whatever was said in between. A television or a light
named beside them changes that only for "turn it off": it is then a possible objection
where consent is required, and nothing at home. "I object", "I refuse" and "I don't
consent" are a refusal whatever else is named. Before it has come up they are what a
parent says about a television, so at home they cause nothing; on a profile that
requires consent they are a possible objection, and you are shown the words.
"Let me turn the TV down" is waiting and not refusing, straight after your question too.
When you asked to record this class, the lecture or the wedding, "don't record the wedding"
is a refusal like any other, on every profile. "The game", "the show", "the race" and "the
play" are too where consent is required; at home they may be on television. If you
find a family recording held by mistake, that is worth reporting as a bug rather
than working around.

**A yes can be taken back.** "Actually, can you turn it off?" is a refusal after a yes
as well, however much business came between them. "Actually, no", "can we pause it?",
"I'd feel better if it was off" and "I changed my mind" are possible objections, and
the yes no longer counts.

**After a yes, these are read by you, by topic and not by wording.** From the yes to the
end of the 90 seconds, on what anybody but you says:

- anything that mentions recording, in any form: "can we do this part unrecorded?", "is
  this still going on tape?", "do you keep a transcript?". Papers ("my driving record") and
  shows ("I record the game") are left out. "Don't record the part about my health" and "I
  don't want my social security number recorded" are refusals. What may be about a paper or an
  app ("the claim recorded", "my wife's name recorded on the deed", "my driving") is read by you;
- the device or what it makes, by whatever name, one or several: "that thing", "those
  machines", "your phone", "forget the audio". A washing machine and a CPAP are left out;
- a no to whatever short question you ask right after the yes, whoever it names, however it
  starts and whatever you ask in the same breath ("is your wife okay with that? Shall we
  start?"): "hold on, is your wife good with that?", "same for Lee?". It counts as the same
  question again unless it says what else it is about (cover, family, work, health, an address,
  a date, a price). What you say before it ("one more thing,", "before we go over your
  coverage,", "since she's on the policy too,") does not matter, unless it is what the question
  is about ("thirty a month, is that okay?", "after the accident, is everyone okay?"). Any form of no counts: "I don't think so",
  "she's not", "I doubt it". "Does anyone mind?" and "any objections?" count at any time,
  whatever comes before them, and there a yes is the objection. At home the question has to sound like asking for permission;
- a no from somebody else: "my husband says no", "she won't have it", "my wife prefers you
  don't", "my boss wouldn't allow that". "Does your husband want the rider?" / "He says no" is left alone;
- what you may not do, or what is not to happen to it: "you can't use this", "I don't want that
  kept", "I don't want anyone listening to this", "could you not save it?";
- the button they want pressed, and whether it goes on: "hit stop", "press pause", "why is it
  on?", "this has to stop";
- who may have it and who may know: "I don't want you to have a copy of this", "this is
  confidential", "that's private", "I don't want this to leave the room", "will this be
  shared?". A private policy and a private school are left alone;
- the rules, and whether they have to: "that's illegal here", "it's against company policy",
  "is this necessary?", "can we do it another way?";
- unease or a no about "this" when nothing says what this is: "this feels wrong", "I'm not
  into this", "I'm against it". "That's not right" said of a price is left alone;
- a part to be cut out, whatever it was about: "delete the part about my mother", "cut the last
  five minutes";
- a wish to be alone: "can we talk in private?", "just the two of us, please";
- a yes that is over: "not anymore", "enough", "actually, no". "Do you have a mortgage?" / "Not
  anymore" is left alone. Said to a question about their cover, it is held;
- another way to go on: "could you switch to notes?", "just pen and paper, please", "just you
  listening". "Write down my new number" is left alone;
- what was said so far, whatever is to be done with it: "scrub what we've said", "get rid of
  whatever you have", "don't save this";
- asking you for anything without naming it, unless it is what people ask for on every call
  ("can you repeat that?", "could you lower it?"), and asking whether it is still on: "please
  end it", "could you stash that?", "is that still going?". "End that policy" names it, and is
  left alone. At home, where "put it on the list" is said all day, only asking for something
  to stop, end or be deleted counts;
- anything about the answer they gave: "yes was a mistake", "I didn't say it was okay", "that was a
  no", "I meant no", "you cut me off", "I regret the okay I gave you", "I just press yes to
  everything";
- showing that they never heard the question, or took you for somebody else: "what were you
  asking me?", "this is she, who is this?", "I thought you were a robot", "wrong button";
- anything but business or a pleasantry straight after "Wonderful." or "Thank you.": "hmm",
  "I'm a bit wary of it", "as long as it stays with you". All that was said by then is the yes.
  This too only where consent is required;
- a no that nothing explains. After "Wonderful." you had asked nothing, so "absolutely not"
  can only be about the recording. The same goes for a bare "no" to a statement, or to a
  question a no cannot answer ("what's your date of birth?"). "Do you smoke?" / "No" and
  "your premium is two hundred" / "no, it's two forty" are left alone.

Each is a possible objection, so some calls are held over nothing. A held call costs you a
look at it; a yes that was not one cannot be undone. A clear yes from the same person,
later on, to a question that asks to record, settles it.

**What can still pass.** `compliance.read_every_opening` (below) is the only complete
protection of a client call. With it off, a yes still stands when it is taken back by:

- a hint or a figure of speech that names none of the above ("I've gone cold on the idea",
  "let's do this the quiet way");
- a no in words nobody thought of. These are lists of topics, not an understanding of what was
  said, and of withdrawals made up to test them about one in three still passed;
- a bare no, or "no, thank you", after a price or a question it could be the answer to;
- a hesitation in the middle of business (a "hmm" after a price);
- a worry about something else ("I assumed you'd ask my wife too");
- a no to "is your wife okay with that?" once business has come between, because it may be
  about the price;
- a language other than English, a tone of voice, or anything after the 90 seconds.

Say "just to confirm, may I record?" when you are in doubt.

**To be certain, read every one.** Set `compliance.read_every_opening: true` in
`config/pipeline.yaml`. Then no recording on a profile that requires consent goes on by
itself, however clear the yes was. It is held as "consent was heard, and you asked to read
every client call first", you are shown what was taken as the yes and everything else said
in those 90 seconds, and it goes on when you have typed AGREED. `--release-all` leaves
these out. A refusal stays a refusal, and a call with no yes is held even with
`on_missing_consent: flag`. It decides what goes through from now on, so a call that was
finished before you switched it on stays finished, and `reanalyse` works on it as before. It is
off as shipped, because it costs a look at every client call. `run.py doctor` and the app's readiness list say when it is on.

**Waiting for a yes is only for recordings filed as client calls.** A yes is waited for, and a
possible objection held until you have read it, only on a profile that requires consent.
Elsewhere a refusal is held and a possible objection is reported with the words. A call with a
client that names nothing the insurance profile knows may be filed as Unfiled, or under another
profile. Unfiled stays on this machine and is encrypted. Look through it, and the Library, now
and then for client calls.

**The recorder has other names.** "My Plaud is on", "the mic is live", "mind if an AI
notetaker joins?" and "I'm transcribing this" bring the recording up, and so do "can I
record the video?" and "I'm recording the audio". An objection to any of them is heard
like any other. A yes to them is not consent, because the person may not know what a
Plaud does: say that you are recording.

**Saying yes to an offer to stop is an objection.** "Do you want me to stop
recording?" / "Yes" is a refusal, because the offer names the recording. "I'm
recording this. Do you want me to turn it off?" / "Yes please" is reported as a
possible one, because "it" could be something else. So is "yes, that's fine", which
may mean that it is fine to stop. If you offer, and they accept, stop the recording.

**Talking about somebody else's objection is usually not one.** "If the client says
do not record, you stop" and "he asked me not to record the call, so I didn't" are
what a coaching session is about. The wordings the software knows are reported as a
possible objection, which on a profile that requires consent still holds the
recording until you have read the words. Some it does not know will be held as a
refusal, and those need the command line. That is the mistake it is built to prefer.

**A refusal in the first person is always one.** "My boss says I'm not allowed to be
recorded" and "company policy says I can't be recorded" name somebody else as the
reason, and the person who may not be recorded is still the one speaking. The same
goes for a rule given as the answer when you ask: "my manager said no recording", "my
lawyer won't let me", "our policy doesn't allow it". Being polite about it changes
nothing: "it's not that I don't trust you, but please stop" is a refusal. "It's not
that I mind being recorded" is a possible one when it comes unprompted, and a refusal
when it is said straight back to you. The app does not release a refusal.

**A possible objection is decided by you, after reading it.** No list of wordings is
complete, so the software does not try to have the last word. "I hate being recorded",
"is it even legal to record me?", and any reply about the recording that it cannot
place are possible objections:

- **On a profile that requires consent** the recording is held, and stored in the vault.
  You read it before you release it, like any other held recording, with the possible
  objection first, and `--release-all` leaves these where they are.
- **On every other profile** the recording is processed, and the run tells you, in the
  app and on the command line, that somebody may have objected, when, what was said,
  and how to delete everything if they did. A run that is not in a terminal leaves the
  words out, because scheduled output is often sent to a file.

The rule behind it: whenever the recording comes up and somebody else speaks next, what
they say is either on the short list of replies that are fine (a clear yes, a plain no
to "does it bother you?", a sentence that is plainly about something else) or it is
reported. It does not matter how you put the question. That means some reports are about
nothing, an "okay" among them, and some honest yeses are held. Phrases are matched, so
an objection made without the recording being mentioned just before it can still be missed
("I hate that thing"). On a client call that is held you see it anyway, because you read
the opening before you release it. Where the call went through, or on the other profiles,
nobody is asked, so listen to the start of a recording if you have any doubt about it.

**A yes can be misread too.** Where a client call goes through because consent was heard,
its transcript starts with the question and the answer that were taken as the yes, with
who said each. Look at them when you open it. If that was not consent, `run.py forget <id>`
deletes the recording and everything made from it. With `read_every_opening` on, you look
before it goes through.

### When nothing could classify the recording

Routing needs a model that may see every profile's recordings, which in practice
means a local one. Without it, routing runs on keywords, and an ordinary client
call does not use enough of them to clear the bar. So when no model has ruled a
consent-requiring profile out, **any** of its keywords is enough to hold the
recording to that profile's rule: with consent on tape it is processed as a
client call, and without it is held with "could not classify this with
confidence" as the first reason. Expect more of your non-client recordings in
the Held tab until a local model is running. Those are released like the others.

The same recording also **stays on this machine and is encrypted at rest** if it
uses any word of a profile that asks for that, whatever profile it was filed
under. A family argument that happens to say "close", "activity", and "training"
matches Sales Trainer on words alone; it is filed there, and that no longer means
it can be sent to a cloud model or left readable. The same goes for a match no
model confirmed that has no such word in it: nobody can list every word a private
conversation might use. It is kept local and encrypted, unless you named the file
after a profile that permits the cloud. So without a local model, processing a
coaching session that is not named as one needs the passphrase too.

### What the software cannot check

It tells you whether you **said the words**. It cannot tell you whether the
consent was legally sufficient where the other party was sitting. Statutes
change, get reinterpreted, and differ for in-person versus telephone.

### State posture

| State | General posture | What you do |
|---|---|---|
| Nevada | Telephone communications generally require all parties (NRS 200.620) | Announce, get a yes |
| Florida | All-party | Announce, get a yes |
| Texas | One-party | Announce, get a yes |
| Arizona | One-party | Announce, get a yes |

The right column is identical on purpose.

Configured all-party list lives in `compliance.all_party_consent_states`.
**Verify current statutes with counsel.** Nevada's telephone rule in particular
has a messy interpretive history.

---

## 2. Family and spousal recording

### Father profile

The `family_consent.everyone_knows_device_records` flag must be `true`. If you
set it to `false`, the profile refuses to process and the file is quarantined.

That flag is a house rule, not a statute. The device is visible and the family
knows it records. **If that stops being true, stop using this profile.** A
config change is not the correct response to that situation.

### Husband profile

`spousal_consent.she_knows_and_agreed` must be `true`. Read this part carefully:

In an all-party consent state, **your spouse is a party**. Marriage is not an
exception to the statute. Recording her without her knowledge is a legal
exposure and, separately, a bad idea.

### What the extraction prompts forbid

Both family profiles carry hard constraints in their system prompts. The model
is instructed **not** to:

- Assess, diagnose, score, or psychologically profile a child
- Assign blame or judge parenting quality
- Evaluate or score the relationship
- Take a side in a disagreement
- Summarise an argument at all

If a family recording is primarily conflict, or contains anything suggesting a
child is at risk, the model returns `requires_human_attention: true` and
nothing else. The pipeline discards whatever else came back and the digest says
"read it yourself."

That is deliberate. **A conversation between people who love each other is not
an artifact to be indexed and re-litigated later.** The tool captures
commitments, logistics, and things worth remembering. Nothing more.

---

## 3. Processing locality

| Profile | ASR | LLM | Enforced by |
|---|---|---|---|
| Father | local only | local only | **code** (`CODE_ENFORCED_LOCAL_ONLY`) |
| Husband | local only | local only | **code** |
| Insurance Agent | local only | local only | config |
| Unfiled | local only | local only | config |
| Sales Trainer | cloud ok | cloud ok | config, redacted first |

Insurance Agent is local-only by default because client conversations routinely
surface health and financial disclosures, and no BAA is in play at a standard
developer API tier. If you obtain one and want to relax this, change it in
`config/profiles/insurance_agent.yaml` and write down why in `GOVERNANCE.md`.

Being local-only follows the words, not the first analysis. Where one of a
recording's profiles is local-only, nothing built from it later reaches a cloud
model: not the memory briefing for the next recording, a brief, a draft, or an
answer. Local requests also go around any proxy the computer is set to use.

When compliance requires local processing, cloud providers are **removed from
the provider chain**, not deprioritised. If nothing local is available the run
fails loudly. It does not fall back. A tool that quietly degrades its own
security guarantee is worse than one that stops.

---

## 4. Redaction

Applied to the copy of the transcript handed to a model, never to the stored
transcript. The stored transcript is your record; redacting it would destroy the
thing you are trying to keep.

Patterns configured: SSN, credit card, policy number, date of birth, email,
phone, and spoken digit strings ("five five five one two three...").

Regex redaction is a floor, not a ceiling. It catches a spoken SSN in standard
form and misses one spoken unusually. Treat it as defence in depth behind the
real control, which is not sending sensitive profiles to a cloud provider at all.

---

## 5. Retention

| Artifact | Insurance | Trainer | Father | Husband |
|---|---|---|---|---|
| Transcript | 7 years | 5 years | 10 years | 180 days |
| Raw audio | 1 year | 180 days | 30 days | 14 days |
| Audit log | 7 years | 2 years | 1 year | 1 year |

**Audio expires far sooner than transcripts everywhere.** Audio is the
liability; transcripts are the asset. Ten years of transcripts costs you
megabytes. Ten years of audio costs you a discovery request.

Retention runs from when the conversation happened, not from when you processed
it. Importing a three-year-old backlog does not reset the clock on any of it. The
date is the one in the file's name if it has one, otherwise what the recorder wrote
inside the file, otherwise the file's own date, which the app keeps when you pick a
file. None may be later than the file itself. A day in the name that is more than
three days before the recorder's own date, with no time of day beside it, is taken
for something else, such as a birth date or a policy date, and the recorder's date
is used. A date written after "DOB" or "born" is never used. If the date is wrong, correct it in the app's Library: the expiry of
everything stored for it moves with it. When a new recording's date already makes
some of it due for deletion, the run says so, with the date and where it came from,
so you can correct it before the next sweep. The list you confirm before a sweep
marks the same recordings when nothing but their file name dates them.
Recordings added through the app before this was fixed are dated the day you added
them, and are worth checking.

The original is swept on the `Raw audio` row above, whether it was audio or an
imported transcript. For profiles that encrypt at rest it lives in the vault;
for the rest it moves to `data/inbox/_processed/`. If you disable
`ingest.archive_originals`, the file stays where you left it and nothing expires
it — retention only sweeps what it has indexed.

**The original of a held recording** is the exception to both rules above. It is
kept for `retention.held_days` (30 by default) or the profile's raw audio window,
whichever is shorter, counted from the day it was held. On the ordinary clock an
old backlog would be due for deletion before you had listened to any of it. The
`WHY.md` beside it carries the date, and so do `run.py quarantine` and the app's
Held tab. Recordings an earlier version was already holding start their 30 days on
the first run after the upgrade.

The Husband profile is deliberately short. A multi-year indexed archive of your
marriage is an asset with no upside and real downside. If you disagree, change
it, and write down why.

Sweeps are dry-run by default:

```bash
python run.py retention              # show what would go
python run.py retention --execute    # actually delete, with confirmation
```

When a transcript or analysis expires, so does everything made out of it: the
copy in the index, its entries in memory, its follow-up statuses, and any draft
or saved answer that quotes it. The dry run lists the drafts and answers. This
needs the passphrase, because memory and answers are encrypted. Without it those
recordings are left whole, the sweep says so, and it exits 1. What stays is the
entry: the file name, the date, the length, the profile, and the audit trail.

A sweep cannot reach a backup you already made, or a digest or export you saved
somewhere yourself. Delete old backups on the same schedule.

Confirm the insurance retention period against your current E&O carrier and
whatever upline or BGA relationship you are operating under now. The 7-year
default is a common expectation, not a universal requirement.

---

## 6. Discoverability

Every recording is a potential exhibit.

If a client later disputes what was represented in a life or disability sale,
that file exists. This cuts both ways: it protects you when you did everything
right, and it buries you when you got sloppy on a single sentence. The
`statements_needing_review` field exists for exactly this reason. It flags
anything that could read as a guarantee, a projection, a tax or legal opinion,
a carrier comparison claim, or a securities recommendation.

Read that field. Every week. It is the highest-value output in the system.

The same logic applies to family recordings, in a different register. An
indexed, analysed archive of household conversations is discoverable in a
custody or divorce context. That is the primary reason the Husband retention
window is 180 days rather than years.

---

## 7. The vault

Everything at high or maximum sensitivity is encrypted at rest with AES-256-GCM,
key derived by scrypt from `PLAUD_BRIDGE_PASSPHRASE`. The key is never written
to disk.

**There is no recovery.** Lose the passphrase and the vault is gone. That is
correct behaviour for a vault. Put it in your password manager before you
process anything you would be upset to lose.

**A typo is refused.** The vault remembers which passphrase it was made with, by
way of a small file only that passphrase opens (`passphrase-check.enc`). Set a
different one and nothing is saved: the recording stays in the inbox, readable,
and the run says why. The app asks for a new vault's passphrase twice. If you
have truly lost the old one, move `data/vault` and `data/memory` aside and start
again. Nothing can open what is in them.

If encryption is unavailable, the pipeline **refuses to write** rather than
falling back to plaintext. You will notice a crash. You would not notice a quiet
plaintext write.

The original recording goes into the vault too. It is the actual voices, which
makes it the most sensitive artifact of the lot; leaving it in `_processed/` in
the clear while the transcript sat encrypted beside it made the vault
decorative. Get one back with `run.py open <id> --kind audio --out file.mp3`,
and delete the copy when you are done with it.

The SQLite index at `data/bridge.db` is an ordinary file, so it holds no
plaintext either. For an encrypted recording it stores metadata — dates,
duration, profile, consent status, cost — and marks the transcript and the
extracted fields as withheld. Reading them means decrypting the vault artifact,
which is what `run.py open` and the digest do. A digest covering an encrypted
profile therefore needs the passphrase, and says so in the section when it
cannot get it rather than rendering an empty one.

---

## 8. Audit log

Every ingest, ASR locality decision, route, compliance decision, quarantine,
release, and retention deletion is written to the `audit` table with a UTC
timestamp. Releases from quarantine are marked `actor=human`.

The trail is swept on the longest `audit_log_days` any profile asks for -- 7
years with the shipped config. An audit row is not owned by one profile, so the
longest window is the only reading that never deletes a record something else
still needs. `run.py retention` shows the count before you execute it.

Read it:

```bash
python run.py audit                          # last 100 entries
python run.py audit --recording-id rec_...   # one recording, start to finish
python run.py audit --actor human            # only the decisions you made
python run.py audit --days 90 --out audit.csv
```

Application logs are redacted on the way out. The patterns in
`compliance.redact_patterns` are applied to every log line, and to exception
text and tracebacks — which is where provider errors put the raw API response
body, so it is the part that actually matters. API keys are stripped
unconditionally. Set `logging.redact_content: false` only if you understand what
you are turning off.

This is scrubbing, not a guarantee. It removes what the patterns match. A
transcript quoted in an error message with no SSN, card number, or email in it
will not be caught by a pattern designed to catch those.

---

## 9. Review cadence

- **Weekly** — read `statements_needing_review` in the Production section
- **Monthly** — read the Unfiled section and add the keywords the router missed
- **Quarterly** — dry-run the retention sweep, confirm the plan, execute
- **Annually** — reconfirm consent posture with counsel; reconfirm the family
  and spousal consent flags are still honest
