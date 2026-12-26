# Changelog

**Before you upgrade: copy the `data` and `config` folders.** Opening an index
converts it, and earlier versions cannot read it afterwards. README, "Upgrading an
existing archive", has the steps. If a cron line says `plaud-bridge run`, change it
to `watch --once`.

## Unreleased: versions, locks, and the Windows package

- **Python 3.11 is the oldest version supported.** 3.10 stopped getting security
  fixes in October 2026. 3.14 is tested now.
- **Installs are reproducible.** `requirements/` has a lock file with checksums for
  running, developing, and building the Windows app, and CI, the Windows build, and
  the README install from them. Every range stops before the next major version.
  Dependabot proposes updates.
- **The Windows app can find what it carries.** The build left out the voice
  detection model, so every local transcription would have failed, and put ffmpeg in
  a folder the app never looked in. `PlaudBridge.exe --probe` uses each part and
  fails when one does not work; the build runs it before offering the download.
- **An update cannot leave the app broken.** It waits for the app's own process to
  end, where it used to take a rename as proof, unpacks beside the old version
  instead of over it, swaps the folders, and puts the old one back if the new one
  does not start. It refuses to run when the recordings are inside the app's folder.
- **Updates work from a private repository** with a token. The download ignored it.
  The token goes to GitHub and is not repeated to the storage host it redirects to.
- **The licence is declared in the form setuptools keeps.** The old one stops
  building in February 2027.
- **A tagged build can publish its release.** The workflow's token could only read, so
  the first release would have been built and then refused. Publishing is now a job of
  its own, and the only one that may write to the repository.
- **The ffmpeg inside the Windows app is checked.** The build stops unless the download
  is the exact file expected. Every GitHub action is pinned to a commit and every
  runner names its system version.
- **CI runs each commit once,** where it ran the suite nine times. Each supported
  Python runs it once, one of them with ffmpeg, so the tests that need real audio run
  somewhere. The log says how many tests ran and why any was skipped. A branch of
  documents skips the long jobs. One check, `all checks`, answers for the rest.
- **The coverage floor is 99.3**, from 99, which was rounded and let 98.5 pass.
- **The documents are held to the code.** Test counts are gone from the README, the
  app's description of what it listens on is right about phone mode, and
  `tests/test_doc_claims.py` fails when a claim it can check stops being true. The
  README has the steps for protecting `main` and for making the repository private.

- **Speaker labels work with pyannote.audio 4, and need it.** Version 4 renamed the
  token argument and wrapped the result, so every recording came back in one voice
  with only a line in the log. An older version is now named by the readiness
  checks instead of failing on each recording. The default model is
  `pyannote/speaker-diarization-community-1`, which has all its parts in one
  repository: one licence to accept, and an offline copy that is complete. **Accept
  its terms on huggingface.co once.** The 3.1 model still loads if your config names
  it, but on version 4 it fetches a part from the new one as well.
- **pyannote.audio's usage reporting is switched off.** Since version 4 it sends its
  makers the length of every recording it processes unless told not to.
- **It is given audio, not a file name.** Reading a file itself takes ffmpeg's shared
  libraries, which a computer with only the ffmpeg program does not have.

## Unreleased: the app, without a terminal

ADR-035 has the reasoning.

- **Uploads lose nothing.** Two files with one name are two recordings, where the
  second used to replace the first. Names with curly quotes or emoji arrive, where
  they used to leave the page stuck on "Uploading". Every file is listed as taken,
  skipped, or not taken, with the reason. One already in the Library is not copied
  in again.
  A request over the size limit is told so, where a slow one could lose the
  connection instead of the answer. `AUX.wav` and the other names Windows keeps for
  devices are saved with an underscore in front.
- **A recording is dated when it was made.** The app used to date everything the day
  it was added, which started its retention again. A picked file now keeps its date;
  a date in the file name, or one the recorder wrote inside the file, comes first.
  A plain day in the name, more than three days before the recorder's own date, is
  taken for a birth date or a policy date and not used, and one written beside "DOB" or
  "born" never is. A new recording that is
  already old enough to be deleted is named when the run ends.
  This applies to files dropped in the inbox too. The Library shows where the date
  came from and can correct it. **Check recordings you added through the app before
  this**: they carry the day you added them.
  The list you confirm before a retention sweep marks recordings that were already
  past their window when they were added and that only a file name dates. A date you
  gave is called that.
- **Setup shows the key box straight away,** says when a passphrase or key is
  already set, and saves only what you type. An empty box used to wipe both. **Lock**
  is now its own button.
- **The Library goes past fifty.** It shows how many there are, loads the rest, and
  filters by name, profile, and state. Search hits, citations, follow-ups, and the
  recordings on a person's page open the player at that moment.
- **Delete, clear out, restore.** One recording from the Library; what has expired,
  and a backup, from Tools. Each shows what it will do and asks for a typed word.
- **Local models are suggested by how much memory the computer has.** The readiness
  list no longer tells a laptop to download a 43 GB model.
  `scripts/bench.py --extraction` scores the ones you have.
- **`plaud-bridge.exe` ships beside the app**: the whole command line, over the same
  recordings. Messages in the packaged app name it instead of `run.py`.
- **The readiness list says when voices cannot be told apart** and what that means
  for client calls. The Windows build does not include that model.
- **The app works from a keyboard and with a screen reader.** Every field has a
  label, rows open with real buttons, tabs use the arrow keys, and progress is
  announced. Text on buttons and badges passes WCAG AA in light and dark.
- **Follow-ups can include personal ones,** as the other tabs already could.

## Unreleased: private words stay private after the gate, too

ADR-034 has the reasoning for what follows.

**Behaviour changes.**

- **A recording that is private and something else is private everywhere.** A talk
  filed under Husband and Sales Trainer stayed local while it was processed, and
  then its Sales Trainer half was used like any coaching note: in the briefing for
  the next coaching session, in the default brief and digest, and in drafts, all of
  which may use the cloud. Every one of them now decides from all of a recording's
  profiles. The digest and brief say how many they left out. Entries already in a
  memory ledger are removed before it is next used for a cloud prompt.
- **A recording no model could classify is not sent to the cloud**, and neither is one
  where the model answered for some of the day and not the rest. With a cloud key
  and no local model, a few everyday words were enough to file a family recording
  as Sales Trainer, unencrypted, and send it. Now it stays local and is encrypted,
  whatever words it uses, so processing one needs the passphrase. To have a coaching session
  analysed in the cloud without a local model, name the file after the profile:
  `sales_trainer-july.mp3`. The same goes for cloud transcription, where a file
  named `next time.mp3` used to qualify.
- **Requests to a local model go around the computer's proxy.** They used to follow
  the system setting, which could hand a work proxy the whole transcript.
- **Error messages no longer contain what was said.** A model that answered in prose
  had the start of its answer stored in the index, the audit trail, and the log.
  Stored ones are cleaned when the index is first opened. Old logs are yours to
  delete.
- **Deleting and playing take a recording's id and nothing else.** An empty id, or
  one with a path or a wildcard in it, is refused.
- **`reanalyse` holds a recording it finds an objection in**, instead of saying the
  gate would and leaving it searchable. Whenever a second look ends in a hold, the
  drafts, saved answers, and follow-up statuses made from the recording go too.
  With the vault locked it changes nothing and says so. Nothing it cannot move into
  the vault is deleted.
- **One run at a time.** Two at once could mark a finished recording as failed. The
  second now says another is in progress and exits 0. `forget`, `quarantine
  --forget-all`, and `retention --execute` delete nothing while a run is going, and
  exit 1: the run would have written the recording back.
- **A scheduled `run` waits an hour before retrying a failure**, as `watch` does. In a
  terminal it still tries at once.
- **Held recordings show the day their original is deleted**, in `quarantine` and the
  Held tab. Ones already held start a 30 day clock on the first run.
  Dropping the same file in again does not start the clock again.
- **The app's page needs its link.** Opening the bare address no longer works, because
  every account on a computer shares it. Use the link in the app's own window.
- **A damaged encrypted recording fails to play** instead of ending early.

## Unreleased: nothing held is released unread

**Behaviour changes.** ADR-031 has the reasoning, `COMPLIANCE.md` section 1 the rule.

- **You read what was said before you release any held recording.** Only a possible
  objection was shown, so an objection in words the check did not know was held as "no
  announcement", and one click released it. The Held tab has one button for all of them
  now, "Read what was said", and takes the word AGREED under it; the server checks it.
  `run.py release <id>` prints the same and asks for AGREED where it asked for RELEASE.
  A refusal is still only released on the command line, with RELEASE.
- **The whole opening is shown,** with who said it and when, not only the part that may be
  an objection, which comes first. It is stored with the held original and goes with it.
  For a recording held earlier it is read from the original again, on this computer.
- **`quarantine --release-all` prints the opening of each recording** before it asks, and
  leaves out any it cannot show. `--yes` still releases them all without asking; a run
  that is not in a terminal leaves the words out, and the audit log says nobody
  confirmed them.
- **`release <id> --yes` leaves the words out as well** when it is not in a terminal.
- **A held file dropped in again is not blamed on the passphrase** when the vault is open.
- **A transcript shows what was taken as consent**: the question and the answer, with who
  said each. It quoted only the announcement.
- **A held recording's transcript stays out of the index** on a profile that does not
  encrypt, too. The page says when a held original is still in the inbox, or gone.
- **A release waits for a run in progress,** and so do `memory --rebuild` and `memory
  --forget`. The run could drop the release, or save its own copy of a memory ledger over
  the new one and bring back what was just taken out.
- **The app's link is not in the process list on Linux and macOS.** Starting the browser
  with it showed it to every account on the computer. The browser is given a page in your
  home folder that only you can read, which is removed as soon as it has been used.

## Unreleased: what counts as a yes, and what counts as a no

**Behaviour changes.** ADR-031 has the reasoning, `COMPLIANCE.md` section 1 the rule.

- **Consent has to be plain agreement to this recording.** "Is this a good time?" /
  "Yes" straight after the announcement is no longer consent, and neither is a yes
  with a condition, an objection, or anything else in it ("Yes, if my wife
  agrees"). If several people answer, each has to have said yes. Expect some
  recordings that used to pass to be held.
- **The question can be put many more ways.** "Would you be comfortable if I
  recorded this?", "I've got the recorder going, any concerns?", "Permission to
  record?" and the like are understood, and so are the ways people say yes to them:
  "that'd be fine", "works for me", "I'm good with that", "no" to "any objections?".
  A bare "okay", and a bare "yes" or "no" to "do you mind?", are still held.
  Measured on exchanges written after the code was fixed in place, and scored once
  before anything was changed: 23 of 40 plain yeses accepted in the first trial, 34
  of 40 in the second, 5 of 5 in the third. Objections refused or reported: 29 of
  30, 26 of 30, and 26 of 30. No false consent and no false refusal in any of the
  258. The misses were then fixed, so expect real speech to do about as well as
  those first scores, not better.
- **Two false yeses are gone.** "Yes, hello?" from somebody who did not hear the
  question, and a yes to something raised after the announcement in a sentence of
  its own ("So we can close Friday, is that alright?").
- **Saying you do not mind is a yes.** "I don't have a problem with you recording"
  was held as a refusal, which no click releases. So were "I don't think it
  recorded", "don't let me forget to record the game", and your own "I don't want
  to miss anything so I'm recording this".
- **More objections are heard**: "I never agreed to be recorded", "can you not
  record this?", "I don't want this on tape", "off the record, please", and "hell
  no", "not a chance" or "I have a problem with that" in reply.
- **A yes to "do you want me to stop recording?" is an objection.** It was dropped
  without a word on the profiles that do not require consent. The offer itself was
  read as a refusal, whatever the answer; now the answer decides. "Do you want me
  to turn it off?" is reported when somebody says yes to it.
- **Coaching about consent is not a refusal.** "If the client says do not record,
  you stop" and "he asked me not to record the call" were held in a way only the
  command line can release. The wordings it knows are reported as a possible
  objection; some it does not know are still held.
- **"My boss says I'm not allowed to be recorded" is a refusal.** So is every other
  first-person refusal that names somebody else, or a reason, in the same sentence.
  The rule for coaching talk had made them a possible objection.
- **Nobody releases a possible objection without reading it.** It took one click, or
  `--release-all`, which leaves these recordings out now. A release given without the
  words, by an earlier version or for another reason, does not carry a recording past one.
- **Whatever is said back about the recording is read or reported.** "Do you want me not
  to?" / "Yes", "is the recording a problem for you?" / "Yes, it is" and other wording no
  list had were passed over on the profiles that do not require consent. Now a reply is
  known to be fine or it is reported, with both lines, so expect a few more notes about
  nothing. The words are never logged, and not printed by a run outside a terminal.
- **A refusal that is softened, or given as somebody else's rule, is a refusal.** "It's
  not that I don't trust you, but please stop recording" was a possible objection, and
  so were "my lawyer won't let me", "I'm not supposed to be recorded" and "our policy
  doesn't allow it" said in answer to you. "My English is not so good" and "the line
  isn't great" were refusals, and are not.
- **A yes to "is it a problem that I'm recording?" is not consent.** Nor is a yes to
  any other question about the recording that does not ask to make it ("are you
  upset that I'm recording this?", "does that make you uncomfortable?"). It was read
  as agreement to an announcement. It is reported as a possible objection now, and
  tests generate these questions instead of listing them.
- **"Yes, that's fine" to "I can stop recording if you want" is not consent** and is
  no longer passed over: it may be fine to stop. "Please do" is a refusal.
- **"I want you to erase this conversation" is reported,** and "I won't be recorded
  as absent" is no longer a refusal.
- **A yes can be taken back later.** "Actually, can you turn it off?" was ignored when
  a sentence of business came between it and the yes. It is a refusal until the opening
  window closes. "Actually, no", "can we pause it?" and the like cancel the yes and are
  shown to you.
- **What is said after a yes is read more strictly, not less.** "Don't record the part about
  my health" after a yes was passed over, and is a refusal. So that this does not depend
  on a list, a client call is now held after a yes when somebody other than you mentions
  recording in any form ("can we do this part unrecorded?"), talks about their answer
  ("that was a no", "you cut me off"), or says a no that nothing you asked explains
  ("Wonderful." / "Absolutely not."). Measured on 127 everyday openings with a no in
  them, written for this, 6 are held, as many as before.
- **A setting to read every client call first.** `compliance.read_every_opening: true` holds
  each one, however clear the yes, until you have read how it starts and typed AGREED. It is
  off by default, and a config without it stays valid.
- **After a yes, more is held by topic.** The device by any name ("can you shut that thing
  now?"), something unnamed that is to stop or may still be on ("please end it", "is that
  still going?"), the yes itself ("the okay I gave you"), and signs that the question was
  never heard ("what were you asking me?"). Each let a client call through.
- **"Are you sure?" confirms the last thing said.** After "that wasn't a yes" or "hmm", a yes
  to it was consent. Now only a question that asks to record settles it.
- **A yes to a plan is not a yes to being recorded.** "May I record?" / "Only if my wife
  agrees." / "So the plan is thirty a month." / "That sounds good." went through, because "So
  the" was read as a reason for recording. After anything but a yes, only being asked to
  record again counts, or the reason itself where they had asked for it ("what for?"). A
  "hmm" after a yes takes its place, and a yes to "is it the recording?" is always read by
  you.
- **After a yes, a request is held by what it leaves out, not by its verb.** "Scrub what
  we've said", "could you switch to notes?", "turn those machines off", "don't save this"
  and "I just press yes to everything" went through. Now asking you for something without
  naming it is read by you, unless it is one of the things people ask on every call. On 171
  fresh everyday openings 12 are held, where 8 were.
- **"And your wife?" / "No" is heard,** as "and Lee?" was. So is a no to any short question
  right after the yes that does not say what else it is about ("hold on, is Lee good with
  that?"), and a yes to "does anyone mind?". "I'm recording this. Okay, any objections?" /
  "Yes" was consent, because "any objections" was taken for a name, and is held.
- **More kinds of second thoughts after a yes are read by you:** a no from somebody else ("my
  husband says no"), what you may not do ("you can't use this", "I don't want this kept",
  "could you not save it?"), a part to be cut out ("delete the last five minutes"), a wish to
  talk alone, and a yes that is over ("not anymore", "enough"). "Do you have life insurance
  now?" / "Not anymore" is held with them.
- **"One more thing, is your daughter happy with that?" / "Nope" is heard.** What stands in
  front of the question no longer hides it, unless it says what the question is about
  ("thirty a month, is that okay?"), and "I don't think so" or "she's not" is a no like any
  other. "Does that work for Lee?" and "have you asked your wife?" count too.
- **Withdrawals that named none of the topics are read by you after a yes:** the button ("hit
  stop"), who may have it or know ("I don't want you to have a copy of this", "this is
  confidential"), the rules ("that's illegal here"), the yes as a thing ("yes was a mistake"),
  a shaken head whatever was asked before, and unease about "this" with nothing else named. Of
  87 withdrawals made up afterwards 29 still passed, where 42 did before; COMPLIANCE.md says
  so, and `read_every_opening` is the answer. Of the same 171 everyday openings 12 are held, as
  before. Of 71 fresh ones 7 were, where 4 were before; two everyday questions and "told me not
  to buy" have been let go since.
- **"Before we go over your coverage, does anyone there mind?" / "Yes, my wife does" is
  heard.** When or why you ask no longer counts as what the question is about, with a comma
  or without, and a second question in the same breath ("shall we start?") does not take its
  place. "My wife prefers you don't", "I didn't say it was okay" and "I'm no longer okay with
  that" are read by you too.
- **"Are you retired?" / "No" after a yes is no refusal.** The word after "are you" was taken
  for a name, on every profile, and nothing in the app released the call. "Are you covered?",
  "is that your cell?" and most other plain questions are not held at all any more. "Is anyone
  else with you?" / "No, just me" is read by you, and was a refusal.
- **"I don't want my social security number recorded" is a refusal again,** and so are other
  things people say or are, named before the word: "I'm not comfortable with my health being
  recorded", "I don't want anything I say on tape". The app released these once AGREED was
  typed. "Not okay with you recording this" needs no "I'm" in front of it. "I don't want my
  wife's name recorded on the deed", "the amount recorded on my bill" and "my driving" are read by
  you, and are no refusals.
- COMPLIANCE.md says which recordings wait for a yes: those filed as client calls. One that
  was filed as Unfiled is held only by a refusal.
- **"I don't do recordings" is a refusal** when it answers you.
- **"Are you driving?" / "No" after a yes is no refusal.** "Driving" was taken for a name.
- **"I refuse this" is a refusal again,** and so is "don't record the wedding" when you asked
  to record the wedding.
- **A finished call can be analysed again with `read_every_opening` on.** `reanalyse` said to
  release it, and `release` said that nothing was held.
- **A yes to recording a part is not a yes to all of it.** "Can I record just the first
  part?" / "Yes" holds the call.
- **A television named nearby excuses nobody's objection.** "The radio's off. I object to
  this." is a refusal, and "I'll turn the TV off, you turn that off" is read by a person.
- **"Don't record this class" is a refusal when you asked to record the class,** on every
  profile. The same goes for a lecture or a match.
- **"What can I do for you?" after a yes no longer holds the call** whatever is answered.
- **Turning a television down is not a refusal.** "Hold on, let me turn the TV down" said
  back to your question could only be released on the command line. It is waiting, and
  "okay, I'm back, yes, you can record" after it is consent. "And do you drink?" / "Not
  really" was a refusal too, because "drink" was taken for a name.
- **A transcript that is one block of text is read in seconds.** 6,000 words without a line
  break took a minute.
- **A second question gets its own answer.** After one yes, "and you, Lee?" / "No" and
  "are you sure?" / "not really" were filed as consent.
- **"You don't want me to record, do you?" / "Yes" is not consent.** Neither is a yes to
  any other question put in the negative, or to "do I need your permission?".
- **The recorder is known by its other names.** "Turn it off" after "I have my Plaud
  on", "the mic is on", "I'm transcribing this" or "can I use an AI notetaker?" was not
  linked to the recording, so one click released it. So was a no to "can I record the
  video?".
- **A possible objection is reported.** On a client call it holds the recording.
  On the other profiles the recording is processed, and the run says somebody may
  have objected and around what time. That now includes any reply to "can I record
  this?" that cannot be read, "that makes me nervous", "delete that", and "turn
  that off" with nothing else it could be about, so expect the odd report about
  nothing. Other warnings from the compliance gate now
  appear in the same place, instead of only in the log.

## Unreleased: what is kept, for how long, and under which passphrase

**Behaviour changes.** ADR-033 has the reasoning.

- **A mistyped passphrase is refused** instead of locking new recordings under it
  for good. The vault now checks itself; an existing vault is recognised from what
  it holds. The app's readiness row tells a wrong passphrase, a short one, and a
  new vault apart, asks for a new one twice, and can show what you typed. A memory
  ledger that will not open is no longer replaced with an empty one, a follow-up
  status is no longer saved unencrypted because of a typo, and a backup is not made
  under one.
- **A backup restores into any folder, on any machine.** The index stores paths
  relative to itself. Existing indexes are converted when they open, including one
  already restored somewhere else and broken since. An earlier version of the tool
  will refuse the converted index and say to upgrade.
- **Backups include the memory ledgers and the kept originals of unencrypted
  recordings** (`data/inbox/_processed`). Backups made before this still restore.
- **A retention sweep removes the words, not only the files.** The copy in the
  index, memory, follow-up statuses, and the drafts and saved answers that quote
  the recording all go with it. Without the passphrase those recordings are left
  whole and the command exits 1. Sweeps already done by earlier versions are
  finished on the next run. Deleted text is overwritten in the index file.
- **The app no longer writes the digest to disk.** The page it used to leave in
  `data/outbox/digest.html` is removed when the app opens, by `forget`, by a sweep,
  and before a backup.
- **Report pages cannot run scripts.** Links in them go to your own files and
  nowhere else, and every report page carries a policy that blocks scripts, saved
  copies included.
- **A digest that does not show everything says so.** Past
  `digest.max_items_per_section` it prints "Showing the newest 40 of 45", counts
  all of them in every total and chart, and still names the ones that need you.
  The brief, `export`, and `search` say the same about their limits, and `review`
  no longer stops at 200 recordings.

## Unreleased: recordings that did not go straight through

**Behaviour changes.** ADR-032 has the reasoning.

- **Releasing a held recording now works.** It was held again on the next run, for
  ever, because the gate never heard about the release. A release is kept against
  the recording's content; the next ordinary `run`, or Process with nothing
  picked, finishes it, marked `attested`. It keeps its original date. Only
  `release <id>` gets a recording past an objection, and nothing releases past a
  family or spousal consent flag that is off: the command says so instead.
- **Held originals are encrypted, private, and expire.** They were kept as two
  readable copies, one in the inbox, neither indexed. Now the one original is
  moved into the vault (or beside its `WHY.md` on a profile that does not
  encrypt), plays in the Library, and expires after `retention.held_days` (new,
  30) or the profile's raw audio window if shorter. Copies held by earlier
  versions are put away on the next run.
- **`forget` finds the recording in the inbox too,** by content, whatever the file
  is called, so the next run has nothing to read back in.
- **A recording that failed is tried again** instead of being skipped as "already
  processed". The Library shows it as failed, with the reason and a Retry button.
  `watch` waits an hour between attempts.
- **`run --force` no longer deletes the old version first.** New files are saved,
  then the old ones go. If the run fails, the previous version is kept. If it is cut
  off in between, or another program has an old file open, the next run removes what
  is left, and until then `forget` and the retention sweep find it by its name.
- **A failed analysis is reported as one.** The run summary counts
  `analysis_failed` and exits 2, and **`run.py reanalyse`** (new), or Re-analyse
  in the Library, redoes it from the stored transcript. The app says before a
  cloud run which profiles the cloud key does not cover.
- **`release` exits 1 with a sentence** when there is nothing it can usefully do.

## Unreleased: consent, phone mode, and two engines that had stopped working

**Behaviour changes. Expect more in the Held tab, on purpose.**

- **An objection is honoured on every profile.** The check for "please don't
  record this" ran only on the one profile that requires consent. It now runs on
  Father, Husband, Sales Trainer, and Unfiled too, and holds the recording the
  same way: not analysed, never released by a click. ADR-031.
- **A reply is read as yes, no, or unclear.** "Absolutely not" and "of course
  not" were taken for agreement because they contain an agreeing word; "no" and
  "I do not consent" were taken for silence, which a click can release. A no is
  now a refusal, an uncertain or conditional answer is not consent, "do you
  mind?" is read the right way round, a yes to the next question no longer
  counts, and a typographic apostrophe no longer hides a "don't".
- **Fewer false refusals.** "I don't mind if you record" and "if you'd rather
  not, just say so" were read as objections. They are not.
- **A client call is not waved past the gate when no model can route it.** On
  keywords alone an ordinary client call fell short of its profile's threshold
  and was filed as Unfiled, where consent is never asked about. Any keyword of a
  consent-requiring profile now applies that profile's rule until a model says
  otherwise. This is the app's default setup (cloud brain, no local model), and
  the sample set now shows the gate holding one recording in it.
- **Phone mode asks the connection, not the caller, whether it is local.** The
  page that carries the session key is served without the key only to a loopback
  connection. A request with no Host header is refused.
- **Local transcription works on a fresh install again.** faster-whisper does
  not cap its audio library, and version 19 of it broke every file. It is capped
  here, and the readiness checks now decode a moment of real audio instead of
  only importing the package. A CI job installs `requirements.txt` fresh and
  does the same with an mp3.
- **The Groq analysis model was shut down by Groq on 2026-08-16.** The config
  moves to `openai/gpt-oss-120b` with its published rates. An installed app
  updates its own copy once and keeps the old file beside it. The app's
  readiness check and `run.py doctor` now ask the provider whether the
  configured model is still offered, instead of trusting that a key is enough.

## Unreleased — charts on every page, and two bugs found by looking

The digest had the only charts in the product. Now every page that summarises
draws, from one shared module (`viz.py`) with one set of rules:

- **Insights** (new `--format html`, and "Open with charts" in the app) — your
  share of each conversation, your pace and question rate conversation by
  conversation, this month against the month before, and your share by
  profile. One conversation (`--recording`) shows who held the floor.
- **People** — minutes heard per person, and how long since you last heard
  each one, longest silence first. Each person's page charts every
  conversation they were in.
- **Brief** — where the week's minutes went, and how old the open promises
  are, stacked by profile.
- **Follow-ups** — open items by age (0–2, 3–7, 8–14, 15–30, 31+ days) and by
  profile.

The rules every chart keeps, pinned in `tests/test_visuals.py`: a chart
redraws numbers its page already prints — Insights gained a per-conversation
table so its charts have one — as inert SVG with no script and nothing
fetched, a `<title>` on every chart for screen readers, and hue never the only
signal: one color per role or profile, held across every chart on a page, and
named once in a legend.

**Found by rendering every page and looking at it:**

- **Bars labelled "0" that visibly stood tall.** Any day, person, or profile
  under a minute rounded down to zero — the digest's per-day chart, the People
  table (two conversations, "0 minutes"), the brief's numbers. One formatter
  now labels everything: a decimal under ten minutes, `<0.1` for a sliver,
  and `0` only for a true zero. Where every column is a real observation (a
  conversation with no questions), a measured zero is printed rather than
  left blank; two conversations on one day read `09-23` and `09-23 (2)`.
- **The brief's "People waiting on you" ran backwards.** It listed whoever
  *said* each promise: your own promise to a client showed *you* waiting on
  yourself, and the client's promise to you showed *them* waiting on you. The
  brief now asks the People engine, which already files direction correctly,
  and prints both halves — "Waiting on you" and "You are waiting on" — under
  the heading "Who is waiting on whom". The material a model narrates from
  states each promise's direction instead of the ambiguous "said by".

## Earlier unreleased — tested to 99%, measured rather than claimed

The suite went from "all tests pass" to a measured number, and then the
number went up. Coverage is line **and** branch, enforced in CI by a floor
that only ever rises (`make coverage`, `COVERAGE_FLOOR` in the Makefile).

- **Before:** 829 tests, 87% line, 85% line+branch — 1,240 statements never
  executed, including fourteen in the consent gate.
- **After:** 1,477 tests, **99.32% line+branch** — 11 statements and 73
  partial branches remain, each named in CLAUDE.md with the reason. The
  consent gate is at 100% line and branch, mutation-verified.

"Needs network" turned out to be an excuse, not a fact. `http_util`, both ASR
providers, both LLM providers, and the diarization engine — the pile that had
been written off as untestable in a sandbox — are driven by loopback stub
servers scripted per test (503 twice then 200; a hang-up mid-reply; a stall
past the timeout) and by fake `faster_whisper` / `pyannote.audio` modules
injected into `sys.modules`. Nothing in the suite reaches a real network.

**Writing the tests found three real bugs.** Each is fixed and pinned:

- `review` read keyword suggestions for unfiled recordings straight off the
  index row. The fallback profile encrypts at rest, so the index withholds
  those fields — every encrypted unfiled recording answered "no keyword
  suggestions", a false statement about the one thing that section exists to
  report. It now opens the record through the archive and counts what would
  not open rather than reading locked as empty.
- A failure while *reading* an HTTP reply — a server that accepted the upload
  and hung up, a reset mid-response — escaped `http_util` as a raw
  `RemoteDisconnected`, skipping the retry loop, the provider's own error
  handling, and the registry's failover to the next provider. The recording
  crashed instead of falling back to local. Those are now retryable
  `HttpError`s, pinned by a test whose server really hangs up.
- A transcript line carrying only a speaker label (`Marcus:` with nothing
  after it, which exporters emit on a speaker change) did not match the
  speaker regex, so it fell through as literal text credited to `SPEAKER`:
  the archive held an utterance whose words were somebody's name, bound for
  search, the insights bucket, and the player. The guard written for exactly
  that case could never fire. The regex now admits a bare label, narrowly.

Every new test is named as a sentence for the behavior it pins, asserts
outcomes rather than touching lines (assertion density across the 25 new files
runs 1.8–5.5 per test), and the important ones were mutation-verified: the fix
was broken deliberately, the test was confirmed to fail, and the fix was
restored.

## Earlier unreleased — a furnished first five minutes, and proofs instead of examples

- **`demo`** — a fresh install no longer opens onto seven empty tabs. The
  command writes fictional sample recordings into the inbox and (with
  `--process`) runs them through the ordinary pipeline: no pre-baked database,
  no path the real code would never take. The set is chosen to show several
  states at once — a consented client call (encrypted), a coaching session
  (plaintext at rest, so the player can scrub it), a family conversation
  (forced local, kept out of shared digests), and a call with no consent
  exchange, which the gate holds so you watch it work rather than read about
  it. Every sample announces itself as fiction in its own first line, so the
  label survives into the transcript, search, and the player; nothing already
  in the inbox is ever overwritten, and `--clean` removes only files from the
  catalogue. The app's empty Library offers the same thing as a button.
- **`app`** — the local app started from the terminal, and `app --probe`: it
  stands the whole server stack up, checks it really serves a token-guarded
  page, prints the verdict, and exits. That makes the app itself a headless,
  scriptable self-test, and it now runs as part of the smoke suite — the one
  gate that previously covered every route except the app.
- **Property-based tests** (`hypothesis`) over the parts where "we tried some
  examples" is too weak a claim. The load-bearing one, stated as an invariant
  rather than a case: *a vault artifact either returns exactly the bytes that
  were written, or raises — there is no third outcome.* Generated plaintexts,
  arbitrary single-byte mutations anywhere in the file, arbitrary truncations,
  and reads under the wrong recording id all have to end in exact bytes or a
  `VaultError`. Verified to have teeth by defeating both of the vault's guard
  layers at once and watching the properties fail. Also covers the upload
  filename sanitiser (it can never escape the inbox), question detection
  (total and deterministic over any recogniser output), content types, and
  Range serving (never a byte outside what was asked for).
- **Command palette** (Ctrl-K) and a sample-loading empty state in the app.
- **The audio path has now actually run on audio.** Every previous test fed
  the pipeline text transcripts, which left the code that decodes, normalises,
  chunks and probes real media unexercised. Two new suites generate real audio
  with ffmpeg (no fixture binaries in the repository) and run the real
  `AudioPreparer` and the real `Pipeline` over it: mono/16-bit/sample-rate
  conversion verified by decoding the output with Python's own `wave` module,
  every accepted container decoded rather than merely listed, the
  duration-budget refusal proven to happen *before* anything is written, and
  chunk coverage asserted so no second of a recording can end up in no chunk.
  The end-to-end run stubs only the recogniser — and the stub validates the
  audio it is handed, so "stubbed" cannot quietly mean "skipped". A real mp3
  goes in and comes back out of the vault byte-identical and still playable.
  They skip with a reason when ffmpeg is absent rather than passing hollowly.
- **Documented a design truth that would have surprised the first real user**:
  with diarization off (the default — it needs a HuggingFace token), every
  audio segment is labelled `SPEAKER`, so the consent detector cannot tell who
  announced the recording or who agreed and honestly refuses to certify
  consent. A consented client call is therefore held for review. That is
  correct behaviour, it is now pinned by a test, and it is called out in the
  README along with its effect on People and Insights.

## Earlier unreleased — the second brain: brief, people, insights, and the player

Four engines that turn an archive of recordings into something no note-taker
ships, each headless-first (a CLI route wired into the smoke suite) and then
surfaced in the app:

- **`brief`** — the week synthesised across every recording: what moved, which
  promises are aging, who is waiting on you, what to do next. Built in two
  layers with a hard line between them: a deterministic skeleton read entirely
  off disk (renders completely with no model at all, labelled **assembled**),
  and a narrative layer whose every quoted receipt is verified verbatim with
  the extractor's own `quote_is_present` — a fabricated quote or an un-sent
  recording id is dropped, counted, and reported, never rendered. Locality and
  redaction verdicts come from `ask`'s own functions, so the brief can never
  reach a softer privacy conclusion than a question would.
- **`people`** — one page per person, assembled from everywhere they were
  heard: minutes, topics, verified quotes, commitments in both directions, and
  every appearance. Two honesty rules are baked into the data: a speaker label
  is attribution, not verified identity (`voice_verified` says which, and
  placeholder labels are bucketed as "(unidentified speakers)" rather than
  invented into a person), and nothing is shown that was not already verified
  verbatim upstream. Personal recordings stay off the roster unless asked.
- **`insights`** — how you actually talk, measured rather than remembered:
  talk share, pace, question rate, longest monologue, silence share, and
  overlap-based `interruptions_approx` (named so nobody quotes it without the
  caveat), per speaker, per recording, and as a 30-day-vs-prior trend. Pure
  arithmetic over the stored segments — no model, and nothing stored, so
  `forget` has nothing new to chase.
- **The moment player** — click a recording in the Library and hear it. The
  original streams from the vault decrypted chunk by chunk straight into the
  response; **plaintext never touches disk** — no temp files, no
  decrypt-then-serve staging. Range requests are honoured exactly on plaintext
  originals (scrubbing works) and refused on encrypted ones rather than staging
  a decrypted copy to satisfy the seek — players buffer forward instead. The
  synced transcript highlights the line under the playhead and clicking a line
  jumps the audio. A tampered or truncated vault stream still dies loudly
  mid-body; silent truncation stays impossible.

The app grew **Brief**, **People**, and **Insights** tabs on the same
token-guarded loopback server, all escaped before touching the DOM, all
invalidated when a processing run finishes.

## Earlier unreleased — the clickable app, the charts, and the safety net

### A window instead of a terminal

Double-click and use it from a browser: `desktop_app.py` (and the packaged
Windows build under `packaging/`) opens a local app that is a thin skin over
the same pipeline; the locality locks, consent gate, and vault keep their
single implementation. Seven tabs:

- **Process** — passphrase, the Offline/free-cloud-key brain switch, readiness
  checks, drop recordings, watch the run. A run that holds recordings points
  you at the Held tab.
- **Library** — every recording with profile, minutes, and encrypted/held
  badges, plus digest controls: a time window and an include-personal toggle
  (with the over-someone's-shoulder warning), opening the charts digest.
- **Search** — what was actually said, with the honesty line intact: it says
  how many recordings were searched and how many could not be opened, so a
  partial search never presents as a complete one.
- **Ask** — a question answered with citations; with no model reachable it
  says plainly that it is showing ranked excerpts, never a fabricated answer.
- **Follow-ups** — the commitments worklist, oldest first, with Done/Drop/
  Reopen persisting through the engine's own status rules.
- **Held** — quarantine triage with the reason classed and badged. Releasing
  is a human affirmation; a recording where someone *objected* has no release
  button at all and says why — a refusal is not a click. Forget requires
  typing the word and routes through the real `forget`.
- **Tools** — one-click encrypted backup, and the app's version.

Everything the page renders is escaped before it touches the DOM — transcript
text is untrusted content even in your own browser.

**Phone mode** (`--phone`, or `PLAUD_BRIDGE_PHONE=1`): the app also answers on
your Wi-Fi address, so a phone on the same network opens the same tabs and
"Add to Home Screen" installs it like an app — no cloud involved. Opt-in every
launch, never a default. The token stays mandatory on every request, and over
the network that includes the page itself, so nobody on the Wi-Fi can be handed
the key by asking; a served manifest makes the install real. Home network only:
the link carries the session's key and Wi-Fi traffic is unencrypted.

- Loopback-only, token-guarded, Host-checked. Another machine — or a hostile
  website you happen to have open — cannot drive it.
- The Offline brain diagnoses itself: it probes the local model server and
  tells you the one command to run — "install from ollama.com" vs
  `ollama pull <model>` vs ready. Choosing Offline enables `llm.local` in
  memory; the file on disk is never rewritten.
- `.github/workflows/build-windows.yml` builds the double-clickable
  `PlaudBridge.exe` on a Windows runner; see `packaging/README.md`.
- The app keeps itself current: it checks GitHub Releases on launch and shows
  an "Update available" banner; one click downloads the new build, verifies it
  against the SHA-256 the CI published beside it, and swaps itself out.
  Deliberately not silent -- an app that replaces its own executable in the
  background is a supply-chain attack with a release schedule. A release
  without its checksum is refused. `PLAUD_BRIDGE_NO_UPDATE_CHECK=1` turns the
  check off; a private repo needs `GITHUB_TOKEN` for the check to see releases.

### The digest grew charts

`digest --format html` now opens with an "In Charts" section: minutes per
section, minutes per day across the window (weeks when the window is long),
and API spend per section. Pure inline SVG — no scripts, no network, prints
cleanly, light and dark. Charts are computed from the same sections the text
was rendered from, so an excluded personal profile cannot appear in a chart by
construction.

### One file that brings the archive back

`backup` writes the vault, index, outbox, quarantine, and your tuned config
into a single file encrypted with the vault's own streaming cipher — safe on
an external drive or in a cloud folder, and refused outright without a
passphrase. `restore` decrypts, unpacks, and verifies everything in a staging
directory first; a wrong passphrase or tampered file changes nothing. The
index is snapshotted through SQLite's backup API so a live database cannot
restore as corruption.

### Triage the quarantine at scale

`quarantine` lists everything held, with the reason distilled: explicit
refusal, no announcement found, or a static consent gate. `--release-all`
demands its own typed confirmation and never includes a refusal — those stay
one-at-a-time on purpose. `--forget-all` routes through the real `forget`,
inheriting its locked-vault refusal and derived-store purging. A run that
quarantines now points you here.

### Measure before you migrate

`python scripts/bench.py recording.mp3` times ffmpeg and local transcription
on one real file and projects your backlog: the realtime factor on *this*
machine is the number that decides local-versus-cloud, and specs do not know
it.

## Unreleased — names, answers, memory, and follow-through

### Ask the archive a question

`ask "what did I promise the Hendersons?"` answers from what was actually said.
Retrieval runs first and is deterministic; only the excerpts it found are ever
shown to a model.

- Every citation is validated against the bundle that was actually sent. One
  naming a recording that was never sent is dropped and reported by id. See
  ADR-024, and the mutation test that deletes the check to prove it matters.
- With no model configured the command still works, returning ranked excerpts
  and saying plainly that they are search output rather than an answer.
- Exits 2 when the answer is incomplete; 0 when "nothing matched" is the
  complete and honest answer.
- The strictest profile in the bundle decides whether the call may leave the
  machine. Personal profiles stay out unless asked for.

### It carries what it knows forward

Every recording used to be analysed as though it were the first one ever seen.

- Each profile keeps a ledger of people, open commitments, and recurring topics,
  and the next analysis for that profile is made knowing them.
- The ledger is derived and rebuildable — `memory --rebuild` replays the archive
  — so it can never quietly become a second uncontrolled copy of it. ADR-026.
- Profile isolation is enforced by the cipher, not by convention: each ledger is
  encrypted under its own AAD.
- Entries decay. A commitment closes only when a later recording says it was
  done, because guessing closure from repetition would be inventing. ADR-027.
- `forget` now reaches memory, or its promise would be false.

### Follow-ups, drafted and never sent

- Commitments are collected across recordings, deduplicated by content so the
  same promise in three conversations is one item, and aged so the oldest debt
  sorts first.
- `--done` persists, so a closed item stops resurfacing.
- `--draft` writes into the outbox. There is no send path in the code at all —
  no SMTP, no mail API, no configuration for one. ADR-025.
- Drafts are redacted unconditionally, diverging from `export` on purpose: a
  draft is outbound by definition.

### The inbox takes what note takers actually produce

"Works with your recorder" and "works with everything that records" are
different products, and the difference was an extension list and a parser.

- WebVTT is now a first-class transcript format — Zoom, Teams, Fireflies,
  tl;dv, and YouTube all export it. Header, NOTE, STYLE, and cue-identifier
  handling included, hourless timestamps and comma milliseconds tolerated,
  markup stripped.
- **Teams voice tags become named speakers.** `<v Marcus Reed>` is the platform
  stating who spoke from its own per-participant channels, so it is treated as
  authoritative and flows into the stored transcript unchanged — named speakers
  with no diarization, no enrollment, and no model.
- The audio list grew from five extensions to fifteen: phone memos (`.m4a`
  `.m4b`), WhatsApp and Telegram voice notes (`.opus` `.oga` `.amr`), and
  meeting recordings (`.mp4` `.mov` `.webm`, audio extracted). ffmpeg already
  normalised any container; the extension list was the only gate.
- Unsupported files are still refused by name, never silently ignored.

### The brain, brought up to date

The analysis model was two generations stale, and upgrading it would have failed
on the first call.

- `claude-opus-5` replaces `claude-sonnet-4-6`, with the rate table updated to
  match. The pricing tests now read the rates from config instead of restating
  them, so they stop failing the day a price moves.
- **No sampling parameter is sent to Anthropic.** `temperature` was pinned to
  0.0 for determinism it never provided; the current models reject it outright,
  so it was a 400 waiting for the next model bump rather than a harmless
  leftover.
- **The system prompt is cached.** A profile's instructions and schema are
  identical across every recording and every episode, and were being paid for at
  full price every time. ADR-030.
- `max_tokens` raised, because thinking is on by default on this generation and
  shares that ceiling with the response — the old budget truncated mid-JSON.
- `effort` is now a config key, and it is the cost lever that replaced the token
  budget.

**The free Groq key is untouched** — its LLM and its Whisper ASR both keep
working exactly as before. The sampling parameter was removed on one vendor's
models, not on every endpoint that speaks the same wire format, and a test now
fails if anyone "helpfully" strips Groq's too.

### A quote is findable, or it is dropped

`ask` validated its citations. The extractor, which produces the promises that
flow into memory and the follow-up worklist, was on the honour system — the
prompt said "the speaker's exact words" and nothing checked.

Now every `quote` field is checked against the text the model was actually shown
— redacted, when compliance redacted it, since that is all the model could have
quoted. Case, punctuation, and whitespace are forgiven; different words are not.
Dropped quotes are counted on the analysis and named in the log. ADR-029.

### A transcript it was guessing at now says so

Speech recognition does not decline. Given music, a restaurant, or a device in a
pocket it returns fluent English that nobody said -- and everything here treated
the transcript as fact, so an invented sentence became a promise the worklist
put in front of you.

Every segment has carried a confidence score since the first version and nothing
read it. Now the pipeline does, along with the recogniser's own estimate that a
span held no speech at all, which is the signature that catches the confident
inventions the log probability alone misses.

- A bad transcript is marked, audited, and announced in the digest **above** the
  analysis, because everything below that line came out of it.
- The extraction prompt is told to prefer empty fields, last, beside the
  instruction -- a caveat given as background gets noted and ignored.
- Weighted by duration, so four minutes of invented music cannot hide behind a
  crowd of real two-second replies.
- Imported text reports *unknown*, not clean. It has no scores, and calling it
  clean would claim a check that never ran.
- Nothing is deleted or refused. A quiet conversation in a car scores badly and
  is still the conversation you wanted. See ADR-028.

The thresholds are guesses. Check them against your own microphone.

### Two things the new features quietly broke, found afterwards

- `verify` reported voiceprints, saved answers, and drafts as "files on disk
  that the index does not know about", next to advice about rebuilt databases
  that could not apply to them. Three features had started writing into the
  vault and the outbox on purpose. They are now counted and named as
  non-artifacts, and a real orphan still stands out beside them -- the fix is
  not "stop looking in the vault".
- `ask` and LLM-phrased drafts spent money that `status` could not see, which
  contradicts ADR-014. Spend that belongs to no recording now has a table of its
  own, and `status` breaks the total down by where it went.

### A smoke suite that drives the real command line

`scripts/smoke.py` stands up a throwaway project, serves its own model on
loopback, and runs every route as real subprocesses — no ffmpeg, no weights, no
keys, and it verifies your own `data/` is byte for byte unchanged afterwards.

The route list is read from the parser at runtime, so a new subcommand with no
coverage fails the run instead of quietly shrinking what "every route" means.

**Two defects it found, both fixed:**

- A quarantined recording made `search --content`, `export`, and `ask` exit 2
  forever, advising a passphrase fix that could not help. The gate stops those
  recordings before anything is written, and the archive was reporting "could
  not open" for content that had deliberately never been stored.
- `run --force` on a still-quarantined file minted a new recording id, wrote a
  second quarantine folder, then failed to index it on the UNIQUE content hash
  and blamed a concurrent process. The surviving folder belonged to a recording
  no index knew about.

## Previously — named speakers

### Speakers have names now, or they stay numbered

Diarization could tell three people apart but had never heard any of them
before, so the best it could write was `Speaker 2`.

- `speakers enroll "Marcus" --audio clip.wav` learns a voice. `--start/--end`
  trim to a clean stretch; a second clip from a different room improves it.
- `speakers identify <audio>` prints every cluster, its length, and its
  similarity to everyone enrolled, and writes nothing. It is how you pick a
  threshold for your own microphone instead of trusting a default.
- `speakers list` and `speakers forget` complete the set. `doctor` reports the
  embedding model and who is enrolled.
- Enrolling yourself beats `assume_owner_is_dominant_speaker`, which is a guess
  that is usually right and occasionally embarrassing.

### It would rather say nothing than guess

A name is believed in a way `Speaker 2` is not, so two guards stand between a
similarity score and a transcript: an absolute threshold, and a margin over the
runner-up. Two brothers at 0.61 and 0.60 is a tie, not an identification, and
both stay numbered. A person is used at most once per recording. See ADR-022.

### Voiceprints are encrypted or they are not stored

Enrollment requires a working vault passphrase, with no plaintext fallback and
no flag to ask for one. A voiceprint is biometric data about people who did not
install this software; a plaintext copy of it is a biometric database in a user
directory. See ADR-023.

Nothing is uploaded — the embedding model runs locally like everything else.
`scripts/fetch_models.py --embedding` collects it for an air-gapped machine.

## Previously — day-length recordings

### Episodes: a day becomes a rundown per profile

Wear the device from 8am to 6pm and the pipeline classified all of it as one
thing from a 14,000 character sample — about twenty minutes of speech — and
produced one summary of everything.

- Long recordings are cut into episodes, each routed on its own, and each
  profile's analysis is built only from the episodes that belong to it.
- Segmentation is deterministic and local: a silence gap, a change in who is
  talking, a drop in vocabulary overlap, and a maximum length. Every boundary
  records which signal produced it.
- A silence gap overrides the minimum-length rule. A two minute client call with
  five minutes of driving either side is its own conversation however short it
  is; merging it into the coaching session before it put two unrelated
  conversations into one profile's rundown.
- ADR-002 is unchanged: the strictest profile matched by any episode still
  governs the whole file.

### Offline is now an assertion

- `runtime.offline` refuses to load while any cloud provider is enabled.
- Models resolve against `runtime.models_dir`; missing offline, the error names
  the directory it wanted and the command that fills it.
- Diarization no longer needs a HuggingFace token once the weights are on disk.
- `scripts/fetch_models.py` collects models and wheels for the one trip across.
  `doctor --offline` audits it rather than assuming.

### Large files

A full working day is roughly 450MB as a 128kbps mp3, and encrypting the
original needed the plaintext and the ciphertext resident at once — so the
longest recording you own was the one that ran the machine out of memory.

- Originals are encrypted a chunk at a time. Measured: a 419MB file round-trips
  at 61MB peak RSS, against ~839MB for the one-shot path.
- Each chunk is bound by AAD to the recording id, its index, and whether it is
  the last one. That is what makes reordering, dropping a chunk, and truncation
  fail loudly instead of handing back a shorter recording.
- `verify` decrypts streamed artifacts to `os.devnull`, so checking a day of
  audio opens does not load it or leave a plaintext copy behind.
- `open --kind audio --out` streams out the same way.
- `ingest.max_file_mb` raised 512 → 2048. It is a disk budget now, not a memory
  one.
- Artifacts written before this format still open unchanged.

---

## Previously — full audit

A deliberate audit of the code against its own claims. Everything below shipped,
and none of it raised an exception — which is what made it worth finding.

### Content that should not have been in the clear

- **A recording that failed between transcription and the compliance gate wrote
  its full plaintext transcript into the unencrypted index, permanently.** The
  gate decides whether content may sit in the clear, and it had not run yet, so
  the flag still said "not encrypted". Reproduced with a family recording and a
  simulated router outage. `encrypt_at_rest` now defaults to True and is only
  relaxed by the gate once it knows the governing profile.
- **Encryption had two sources of truth.** `is_encrypted` came from sensitivity
  while persistence used the profile's `encrypt_at_rest`. A legal profile — high
  sensitivity, encryption off — made them disagree: artifacts written in
  plaintext while the index withheld them as encrypted, so the digest could
  never render that recording again. One field now, read by both.
- **The original recording was archived in the clear.** The most sensitive
  artifact there is — the actual voices — sat in `inbox/_processed/` while the
  transcript derived from it was encrypted beside it. Originals now go into the
  vault when the governing profile encrypts at rest. Retrieve with
  `run.py open <id> --kind audio --out file.mp3`.

### A search that did not look

- **`search --content` silently scanned only the 50 most recent recordings** and
  reported "nothing matching X was said". The CLI's `--limit`, which reads as
  "results to show", was being used as "recordings to open". It now scans
  everything by default, reports what it scanned, and exits non-zero when the
  answer is incomplete. `--scan-limit` bounds work explicitly and says so.

### Deletes that reached outside the tool

- **`forget` and `retention --execute` would unlink any path the index named.**
  Verified: a row pointing at an unrelated PDF outside the data directory
  deleted it. Both now refuse anything outside the configured directories, and
  log, audit, and report the refusal.

### Also fixed

- Audit retention was never applied; `audit_log_days` was parsed and read by
  nothing. Now swept, keeping the longest window any profile asks for, and
  visible in the dry run before you execute it.
- A file still being copied into the inbox could be ingested half-written, and
  the partial file's content hash is what dedupe remembers forever.
  `ingest.settle_seconds` skips it; a run that processed nothing says why.
- Two processes racing on the same file (a `watch` loop and a manual `run`) hit
  the UNIQUE constraint and reported the recording as failed. It is a duplicate.
- An encrypted text import produced an orphan vault file nothing pointed at and
  no sweep would expire. Originals are indexed whatever their kind.
- `retention --execute` skipped audit-only plans because it tested `plan.items`.
- Filename search treated `%` and `_` as LIKE wildcards, so `100% done.txt`
  matched everything.
- `export` rendered list fields as raw JSON; it now uses the digest's renderer.
- `export --transcripts` necessarily includes the material `suppress_fields`
  exists to withhold. It now says so, naming the fields, before writing.
- `review` crashed on a timezone-naive audit timestamp.
- Three copies of the same timestamp formatter, now one.

### Testing

128 → 143. `tests/test_audit_regressions.py` reproduces each defect above.

---

## Previously — getting things back out

The pipeline could put recordings in. Little could get them out again.

### Content search

- `run.py search "own occupation" --content` searches what was actually said,
  decrypting the vault where it has to, and prints the timestamp and speaker of
  every hit. `--context N` widens each hit to the surrounding speech.
- Search previously only matched filenames, which for a Plaud export means
  matching `REC0042.wav`.
- **It reports what it could not open and exits non-zero.** Returning fewer
  results because a file would not decrypt is the worst failure a search over
  your own archive can have: you conclude the phrase was never said.

### Verify

- `run.py verify` opens every artifact the index points at. Catches missing
  files, silent corruption, and a wrong passphrase.
- A locked vault reports encrypted artifacts as *unchecked*, not healthy. It
  will not claim a clean bill it could not confirm.
- Lists files on disk the index does not know about. Never deletes anything.

### Forget

- `run.py forget <id>` deletes one recording completely: vault artifacts,
  outbox files, archived original, quarantine folder, index row. Shows the exact
  file list and requires typing `FORGET`.
- The audit entry survives, and is written before anything is removed. An audit
  trail that forgets deletions is not a trail.
- Previously the only way to remove a single recording was hand-editing SQLite.

### Export

- `run.py export` builds a document meant to leave the machine: redaction
  applied, suppressed fields still never included, personal profiles refused
  unless forced. `--transcripts` exports redacted transcripts instead of the
  analysis; `--format html` for something printable.
- The redaction footer prints even when nothing matched, because "no pattern
  fired" is not the same as "nothing sensitive is in here".

### Running it without remembering to

- `run.py watch --interval 300` polls the inbox until you stop it.
- README documents cron scheduling, including the failure mode where a cron job
  without `PLAUD_BRIDGE_PASSPHRASE` transcribes and then refuses to write.
- `make verify`, `make review`, `make week-html`.

### Internal

- `archive.py` is now the single path for reading stored content back. The rule
  about where a recording's words live — payload when unencrypted, vault only
  when encrypted — was about to be duplicated into four readers.

---

## Previously — voice, templates, and the review cadence

### Voice

The digest's wording was hardcoded prose scattered through the renderer.
Changing "Needs You" to something that sounded like you was a source edit.

- Every user-facing string now comes from a voice pack in `config/voice/`.
  Three ship: `plain` (neutral, the default), `brief` (short and scannable, for
  a phone between appointments), and `warm` (written like a person assembled
  it, for the personal profiles).
- `voice.overrides` in `pipeline.yaml` changes individual strings without
  copying a whole pack.
- Profiles carry their own voice: `digest.intro` opens a section,
  `digest.empty` is what it says when the window turned up nothing, and
  `extraction.persona` sets the register for that profile's analysis.
- `analysis.house_style` sets one register across all five profiles so they do
  not drift apart. Prompt layering is house style, then persona, then the
  profile's `system_prompt` — constraints last, nearest the task, where nothing
  configured above can dilute them.
- Structure stays in code. A pack supplies words and cannot reorder or re-emit
  sections, because the renderer is where suppressed fields, personal-profile
  exclusion, and on-demand decryption are enforced. There is a test that an
  override cannot talk the digest into printing a suppressed field.
- Nothing can fail to render: a partial pack is valid, a missing or corrupt one
  falls back with a warning, and an unknown placeholder renders empty.

### Templates

- `config/profiles/_TEMPLATE.yaml`, documenting every key inline, including the
  ones that are easy to get wrong: what sensitivity actually drives, why cloud
  ASR is opt-in per file, and what `requires_human_attention` does.
- `run.py new-profile <id> --name ... --heading ...` scaffolds from it.
- Files starting with an underscore are skipped by the loader, so the template
  never becomes a profile called TEMPLATE.

### The review cadence

COMPLIANCE.md section 9 asks you to read certain things weekly, monthly,
quarterly, and annually. Nothing implemented it.

- `run.py review` assembles all four tiers and reports what is actually due.
- `reaffirm_every_days` now does something. `father.yaml` promised a prompt "on
  first run each month" and the value was parsed and never read; lapsed standing
  consent is now surfaced, and `run.py review --reaffirm <profile>` records the
  reaffirmation to the audit log as a human action.
- Unfiled recordings are harvested for the keywords that would have routed them.
- Expired artifacts are reported. `review` never deletes anything.

### HTML digests

- `run.py digest --format html` writes a self-contained page: no scripts, no
  fonts, no external stylesheet, so opening a digest containing a client's
  health disclosures makes no network request. Light and dark, and it prints.
- Rendered from the same markdown, so the two formats cannot drift into saying
  different things.

### Fixed

- The reaffirmation lookup kept the oldest entry per profile rather than the
  newest, which would have reported a profile as overdue forever.

---

## Previously — unpacking and enforcement

The repository previously held the project as a `.tar.gz` with a few files
unpacked beside it. This release makes it a working repository, then fixes what
auditing the code against its own documentation turned up.

### Privacy guarantees that were documented but not enforced

Four of these. Each one read as reasonable in isolation, and each one broke a
promise the README states in plain language. All four are now pinned by
`tests/test_privacy_guarantees.py`.

- **Analysis ignored the compliance gate's verdict.** `force_local_processing`
  was computed and read by nothing. Each analysis recomputed locality from its
  own profile, so a recording matching both Husband and Sales Trainer kept the
  Husband analysis local and then sent the identical marital transcript to a
  cloud provider for the Sales Trainer one. The governing profile now decides
  for the whole recording, and per-profile policy can only make it stricter.
- **Cloud transcription was the default.** ASR locality came from a filename
  keyword check that defaulted to cloud, so a Plaud export named `REC0042.wav`
  went to a third-party transcription service regardless of what was on it.
  Cloud ASR is now opt-in per file: the filename must name a profile that allows
  it, and no locked profile may match.
- **Routing went to the cloud on a coincidence.** The routing call ships up to
  14,000 characters of transcript and was kept local only when a locked
  profile's keyword happened to appear. It is now local unless every routable
  profile permits a cloud LLM.
- **The index kept a plaintext copy of encrypted content.** `data/bridge.db`
  stored the verbatim transcript and the extracted quotes for recordings whose
  artifacts were encrypted, and retention never cleared it — after the sweep the
  encrypted copy was gone and the plaintext one remained. The index now holds
  metadata only for those recordings; the digest decrypts on demand.

### Consent

- A refusal is no longer read as consent. "I really don't want this being
  recorded" matched the announcement patterns, and a sympathetic reply from the
  next speaker completed it. Objections now veto the window outright.
- The announcement must come from `diarization.owner_label` when that speaker
  can be identified. The other party stating that *they* are recording is not
  you obtaining their consent.

### Spend

- LLM calls are priced from reported token usage at rates in `pipeline.yaml`.
  Previously no provider set `cost_usd`, so `cost.halt_usd_per_run` was an
  ASR-only ceiling and `status` under-reported.
- Routing cost is carried out of the router instead of discarded.
- Quarantined and failed recordings count toward the run total. They still paid
  for the calls that got them there.
- ASR cost survives a provider failover instead of being reset.

### Logging

- `logging.redact_content` did nothing: it keyed off an `extra={"content": True}`
  marker that no caller passed. It now applies `compliance.redact_patterns` to
  every line.
- Tracebacks are redacted. They were not touched at all, which is where it
  mattered most — provider errors fold the raw API response body and the full
  URL into the exception.

### Transcript import and stitching

Quiet failures: nothing raised, the run reported success, words were missing.

- SRT cues no longer lose numeric lines. The filter meant to strip the cue index
  stripped every numeric line, deleting policy numbers, dollar figures, and
  years — including `1035`, which the glossary exists to protect.
- `Well: I told him no.` no longer loses the word "Well" to a speaker called
  Well. A label is accepted when it repeats or reads like a name.
- The synthesised plain-text timeline is monotonic. Segments could start before
  the previous one ended, which rendered out of order and handed the consent
  detector an incoherent window.
- Chunk stitching anchors the duplicate window to the chunk start rather than
  the first surviving segment. With VAD trimming leading silence the window
  extended past the real overlap and deleted genuine speech.
- Non-Latin transcripts survive stitching. The normaliser stripped everything
  outside ASCII, so any two CJK or Cyrillic segments compared as identical and
  the second was dropped.
- Two speakers saying the same word a second apart stay two segments.
- Glossary corrections clean up the trailing stop ("The elimination period. is
  ninety days") and no longer count identity rules, which produced audit lines
  reading "3 corrections across 0 segments".

### Retention

- `execute()` refuses a dry-run plan instead of deleting from it.
- Expiry runs from when the recording was made, not when it was processed.
  Importing an old backlog no longer resets the clock on all of it.
- Original audio is indexed and swept. `raw_audio_days` was read by no code, so
  audio was the one artifact that never expired.

### Added

- `pyproject.toml`, installable, with a `plaud-bridge` console script.
- GitHub Actions CI: tests on Python 3.10–3.13, lint, and a separate
  `compliance guards` job so a red X reads as "a privacy guarantee broke".
- `run.py audit` — COMPLIANCE.md section 8 committed to an audit trail with no
  way to read it.
- 81 tests, up from 44. No network, no API keys.

### Other fixes

- `ffprobe` returning `"duration": null` produces an actionable error instead of
  an uncaught `TypeError`.
- Archived originals are prefixed with the recording id. The inbox is scanned
  recursively and the archive is flat, so two files with the same name silently
  overwrote each other.
- A routing reply that parses but scores nothing falls back to keywords instead
  of collapsing every confidence and filing the recording under `unfiled` — a
  profile with weaker retention and none of the family prompt's constraints.
- Bad `chunk_overlap_seconds` / `max_chunk_mb` combinations fail at startup
  rather than mid-run.
- `urllib` retry loops raise a real error instead of a bare `assert`, which
  vanishes under `python -O`.
