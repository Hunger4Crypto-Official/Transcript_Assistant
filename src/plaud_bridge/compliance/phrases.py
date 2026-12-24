"""
What the words around a recording announcement mean.

`consent.py` decides who said what to whom. This module reads the sentences, and
it is built on two rules that point in opposite directions:

* **Consent is an allowlist.** A reply agrees only when every word of it is one
  this module knows, and what it knows adds up to a plain yes. One leftover word
  and it is not consent. A new way of saying no can therefore never be read as a
  yes, only as something a person has to listen to.
* **A refusal needs grammar, not vocabulary.** The negative has to govern the
  recording of this conversation ("I don't want you recording this"), or answer a
  question that asked to. "I don't think it recorded" has every word of a refusal
  in it and is not one.

What falls between the two is DOUBTFUL when it might be an objection. It is
never dropped: see `gate.py` for who is told.

Everything here works on text that `normalise` has put into one form: lower
case, contractions spelled out whether or not the speech model wrote the
apostrophe. So a pattern says "do not" once and hears don't, dont and do not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---- one form for everything ----------------------------------------------

_BARE = {
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "wont": "will not",
    "cant": "can not", "cannot": "can not", "couldnt": "could not", "wouldnt": "would not",
    "shouldnt": "should not", "isnt": "is not", "arent": "are not", "wasnt": "was not",
    "werent": "were not", "havent": "have not", "hasnt": "has not", "hadnt": "had not",
    "aint": "is not", "mustnt": "must not", "im": "i am", "ive": "i have", "thats": "that is",
    "its": "it is", "whats": "what is", "theres": "there is", "youre": "you are",
    "youve": "you have", "theyre": "they are", "lets": "let us", "gonna": "going to",
    "wanna": "want to", "gotta": "have to", "ok": "okay", "okey": "okay", "k": "okay",
    "alright": "all right", "tho": "though", "cuz": "because", "cause": "because",
    "yea": "yeah", "ya": "yeah", "yah": "yeah", "yup": "yep", "nah": "no", "nope": "no",
    "videotape": "record", "videotaping": "recording", "videotaped": "recorded",
    "film": "record", "filming": "recording", "filmed": "recorded",
    "til": "until", "whatcha": "what are you", "dunno": "do not know",
}
_REWRITES = [(re.compile(p), r) for p, r in [
    (r"[\u2018\u2019\u02bc`]", "'"),
    (r"\u2026|\.{2,}", ", "),
    (r"\s*(?:--+|\u2014|\u2013)\s*", ", "),
    (r"-", " "),
    (r"[\"\u201c\u201d*()\[\]]", " "),
    (r"\bo\.k\.", "okay"),
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"\bi ain't\b", "i am not"),
    (r"\bain't\b", "is not"),
    (r"n't\b", " not"),
    (r"\by'all\b", "you all"),
    (r"\blet's\b", "let us"),
    (r"'m\b", " am"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"\b(that|it|this|what|there|here|he|she|who|where|how|everything|everybody|everyone)'s\b",
     r"\1 is"),
    (r"\bid (?=(?:really |much |honestly |actually )?(?:rather|prefer|like|love|appreciate|say|feel|mind|be)\b)",
     "i would "),
    (r"\bill (?=(?:just |go ahead and )?(?:turn|switch|shut|stop|pass|record|be)\b)", "i will "),
]]
_WORD = re.compile(r"[a-z0-9']+")
_SENTENCE = re.compile(r"[^.?!;]+[.?!;]*")


def normalise(text: str) -> str:
    """Lower case, one spelling per meaning, single spaces."""
    text = text.lower()
    for rx, to in _REWRITES:
        text = rx.sub(to, text)
    text = _WORD.sub(lambda m: _BARE.get(m.group(0), m.group(0)), text)
    text = " ".join(re.sub(r"\s+([,.?!;:])", r"\1", text).split())
    return re.sub(r"\b(?!not\b)([a-z']+)(?: \1\b)+", r"\1", text)  # a stutter: "I I don't"


def sentences(text: str) -> list[str]:
    return [s for m in _SENTENCE.finditer(text) if (s := m.group(0).strip(" ,:"))]


def last_sentence(text: str) -> str:
    return (sentences(text) or [""])[-1]


# ---- vocabulary shared by the patterns --------------------------------------

# Words that change the strength of a sentence and not what it says.
_ADVERB = (
    r"(?:really|honestly|actually|just|personally|definitely|absolutely|certainly|particularly"
    r"|especially|also|still|even|ever|kind of|sort of|at all|truly|quite|exactly|totally"
    r"|completely|very|too|super|entirely|explicitly|clearly|simply|frankly|probably|currently"
    r"|perfectly|always|usually|normally|typically|all that|that|so|much|please|necessarily"
    r"|now|today|again|already|yet)"
)
_ADV = rf"(?:{_ADVERB} )"
# Bounded, like every repeat here that could be fed a page of "really really".
_ADVS = rf"(?:{_ADV}){{0,4}}"
# This conversation, whatever it is being called.
_TALK = (
    r"(?:(?:whole|entire|phone|video|zoom|sales|client|coaching|little|same|next|first|single) )*"
    r"(?:calls?|conversations?|meetings?|chats?|talks?|sessions?|discussions?|appointments?"
    r"|interviews?|consultations?|visits?|reviews?|role ?plays?|things?|stuff|voices?|names?"
    r"|zooms?|lines?)"
)
_PEOPLE = (
    r"(?:kids?|child|children|sons?|daughters?|boys?|girls?|wife|husband|spouse|partner|mom|mother"
    r"|dad|father|parents?|family|baby|face|clients?|customers?|team)"
)
_OF_US = (
    rf"(?:this|that|these|those|the|our|your|my|any|all|every|each|today's|it|me|us|you|anything"
    rf"|everything|something|anyone|anybody|people|them|of|a|{_TALK}|{_PEOPLE})"
)
# What is recorded, when it is this conversation. Used after the verb.
_THIS_TALK = (
    rf"(?:(?:all |any |some |most |every )?(?:of )?(?:this|these|those|the|our|your|my|all|every|each|today's)"
    rf"(?: of)?(?: (?:our|my|the|these))? (?:\w+ )?{_TALK}|this|that|these|those|us|you|me|everything"
    rf"|anything|what (?:i|we|you) (?:say|talk about|discuss)|(?:my |our |all )?(?:\w+ )?(?:calls|conversations|meetings))"
)
_RECORDING = r"(?:recording|taping)\b"
_RECORDED = r"(?:recorded|taped|on tape|on camera|on (?:a|the|your) (?:recording|tape|recorder))\b"
_RECORD = r"(?:record|tape)\b"
_RECORDER = (
    r"(?:recorder|recording|recordings|tape recorder|tape|recording device|recording app|microphone|mic)"
)
_ANY_RECORD = re.compile(
    rf"\b(?:recordings?|tapings?|{_RECORDED}|{_RECORD}|recorder|off the record|on record)\b"
)

_END = r"(?=\s*(?:$|[,.?!;:]))"
# Words that can follow "I'd rather not" without giving it another object.
_OR_TAIL = (
    r"(?=\s*(?:$|[,.?!;:]|\b(?:if|because|so|and|but|or|please|thanks|thank|today|right|at|though"
    r"|actually|honestly|really|sorry|for|on|with|without|when|while|here|now|sir|ma'am|okay|i|you"
    r"|we|my|the|it is|that is)\b))"
)

# Nouns that make it some other recording: the game, a video, my show.
_OTHER_THING = (
    r"(?:games?|shows?|videos?|songs?|music|podcasts?|tv|movies?|films?|football|soccer|baseball"
    r"|basketball|match(?:es)?|recitals?|concerts?|practices?|homework|channels?|episodes?|finale"
    r"|deeds?|births?|payments?|dates?|macros?|screens?|voicemails?|messages?|albums?|tracks?"
    r"|series|race|races|dances?|plays?|guitar|piano|drums?|birthday|numbers?|minutes|temperature"
    r"|address|expenses?|mileage|hours|news|playoffs|parade|wedding|speech|lecture|class|classes|posters?|box|boxes|paper|pictures?|package|hole|ankle|wrist|myself|himself|herself|themselves|itself)"
)
_OBJECT = re.compile(
    r"\s+(?:over\b|(?:(this|that|these|those|the|a|an|my|your|his|her|their|our|some|another|any|every|all)"
    r"\s+)?(\w+)(?:\s+(\w+))?(?:\s+(\w+))?)"
)
_IS_TALK = re.compile(rf"(?:{_TALK}|{_PEOPLE}|of|time|with|while|way)$")
_IS_OTHER = re.compile(rf"{_OTHER_THING}$")


def _something_else(after: str) -> bool:
    """
    Whether the words after "record" or "recording" name something other than
    this conversation: "the game", "of my recital", "a video".
    """
    after = re.sub(r"^\s+of\b", "", after)
    m = _OBJECT.match(after)
    if not m:
        return False
    det, *words = m.groups()
    words = [w for w in words if w]
    if not words:  # "record over ..."
        return True
    if det is None or det in ("this", "that", "these", "those"):
        return any(_IS_OTHER.match(w) for w in (words if det else words[:1]))
    return not any(_IS_TALK.match(w) for w in words) or bool(_IS_OTHER.match(words[0]))


def _finds(patterns: list[re.Pattern], text: str) -> bool:
    """Whether any pattern matches with this conversation as its object."""
    return any(not _something_else(text[m.end():])
               for rx in patterns for m in rx.finditer(text))


# ---- negatives that mean yes, and negatives that mean nothing --------------------

_YOU_RECORDING = (
    rf"(?:(?:you|us|me|this|that|it|the {_TALK}|this {_TALK}|my|our) )?(?:being |getting )?"
    rf"(?:{_RECORDING}|{_RECORDED}|the recording)(?: (?:it|{_THIS_TALK}))?"
)
_WITH_IT = rf"(?: with| to| about)?(?: (?:{_YOU_RECORDING}|that|this|it))?"
_IF_YOU_RECORD = rf"(?: if (?:you|we) {_RECORD}(?: (?:it|{_THIS_TALK}))?)"
# Spelled out: any "-ly" word would let "I hardly consent" through.
_LY = (
    r"(?: (?:really|honestly|actually|certainly|definitely|absolutely|totally|completely|fully|personally"
    r"|truly|gladly|happily|particularly|especially|necessarily))?"
)
_GRANT = re.compile(
    rf"\b(?:(?:it is |that is )?no (?:problems?|issues?|objections?|worries|biggie|big deal|sweat|complaints?|concerns?)"
    rf"(?: at all| here| whatsoever)*{_WITH_IT}"
    rf"|(?:it is |that is )?not (?:a|an) (?:problem|issue|big deal)(?: at all)?{_WITH_IT}"
    rf"|(?:i|we){_LY} (?:do not{_LY} have (?:a |any )|have not got (?:a |any )|have (?:got )?no |see no |do not see (?:a |any ))"
    rf"(?:problems?|issues?|objections?)(?: at all)?{_WITH_IT}"
    rf"|(?:i|we){_LY} (?:do|would|will) not{_LY} (?:mind|object)(?: at all)?(?:{_IF_YOU_RECORD}|{_WITH_IT})"
    rf"|(?:i|we){_LY} do not{_LY} care{_IF_YOU_RECORD}"
    rf"|(?:i am|we are) not (?:against|opposed to|bothered by){_WITH_IT}"
    rf")\b"
)
_GRANTED = "permissiongiven"

# Clauses with a negative and the word "record" that are about whether a
# machine worked, not about whether anybody may.
_THING = rf"(?:it|this|that|he|she|they|we|i|you|the \w+|my \w+|your \w+|the {_TALK})"
_NOTHING_TO_DO_WITH_IT = [re.compile(p) for p in [
    r"\bthere (?:is|was|are|were|has been) (?:no|not (?:a|any)) (?!.*\ballowed)record\w*[^,.?!;]*",
    r"\bnot (?:a|an|the|my|your|his|her)(?: (?!of\b)\w+){0,2} recordings?\b",
    r"\b(?:how|the way) i (?:sound|look|come across)\b[^,.?!;]*",
    r"\bhow (?:do|can|could|would|did|does|to)\b[^,.?!;]*",
    r"\b(?:i|we|they|he|she) (?:am|are|is|was|were) not (?:\w+ )?(?:allowed|permitted|supposed) to record\b",
    r"\bwhy (?:do|did|does|are|would|will) not (?:you|we|i|they|he|she)\b[^,.?!;]*",
    r"\bnot let (?:me|us|him|her|them|you) forget\b[^,.?!;]*",
    r"\bnot (?:worry|forget|hang up|remember|recall|touch|break|drop|lose|move|stop|hear|see|find)\b"
    r"(?: (?:to|about|that|the|my|your|it|if|up|a|any|me|being|i|we|you|he|she)\b)*(?: (?:is|are|was|am|were))?"
    r"(?: (?:being|\w+ly))? ?(?:record\w*|tap(?:e|ed|ing))?",
    r"\bnot (?:know|realize) (?:that )?(?:you|it|we|i) (?:could|can) record\b(?! (?:me|us|this (?:call|conversation)|our)\b)",
    # "I didn't know you were recording" stays in: that one may be an objection.
    rf"\b(?:not|never) (?!know (?:that )?(?:you|we|i|this|this {_TALK}) (?:was|were|are|is|am)\b)(?:know|sure|think|believe|certain|tell|say)(?: if| whether| that)* {_THING}"
    r"(?: (?:is|was|has|have|had|did|does|will|even|really|actually|got|been|being|just|ever|am|are|were))*"
    r" (?:record\w*|taped|taping)\b",
    r"\b(?:not|never) (?:know|remember|figure out|understand)(?: \w+)? (?:how|where|what|when|which|who)"
    r"[^,.?!;]*",
    r"\b(?:not|never)(?: \w+)? (?:have|has|had|got|get|find|see|need|save|listen to|hear|play|open|watch)\b"
    r"(?! (?:you|this|me|us|my (?:permission|consent|okay))\b)[^,.?!;]*",
    r"\b(?:it|they|he|she|we|i|there|the \w+|the \w+ \w+)(?: (?:is|was|did|do|does|has|have|will|are|am|were"
    r"|had|would|can|could|should|may))+ (?:not|never)(?: (?:\w+ly|even|been|being|get|got|just|yet|be|have))*"
    r" (?:record\w*|taped|taping)\b",
    r"\b(?:we|i|they|he|she) never(?: \w+ly)? (?:record|recorded|tape|taped)\b",
    r"\bnot (?:being )?(?:recording|taping|recorded)(?= (?:yet|right now|anything|anymore|any more)\b)",
    r"\b(?:off|for|set|broke|broken|break|beat|breaking|beating) the(?: \w+)? record\b(?= (?:i|we|he|she|they|it|the|my)\b|,)",
]]

# ---- somebody saying do not record this ------------------------------------------

_ME = rf"(?:i|we|my {_PEOPLE}|our {_PEOPLE}|she|he|they|nobody here)"
_NOT = (
    rf"(?:(?:do|does|did|would|will|can|could|have|has|had|am|are|is|was) {_ADVS}(?:not|never)|never|not)"
)
_BE = r"(?:be|being|get|getting|have|having)"
_AGENT = (
    r"(?:you|anyone|anybody|people|them|somebody|someone)(?: guys| all)?"
    r"(?: (?:to|be|are|is|just|ever|keep|start|starting|keeping|go|going|and))*"
)
# From the verb of a sentence to the recording it governs. Only words that can
# stand between the two are allowed, so "I don't want to miss anything, so I'm
# recording this" stops at "miss" and never gets there.
_GOVERNED = (
    rf"(?:(?:{_ADVERB}|to|with|about|for|on|in|of|part|let|{_BE}|{_OF_US}|here|while|her|him) ){{0,8}}?"
)
_RECORDS_US = (
    rf"(?:{_RECORDED}|{_AGENT} (?:{_RECORD}|{_RECORDING})|{_RECORDING}|recorder|recordings)"
)
_WILLING = (
    r"(?:going to (?:let|allow|agree|consent)|let|letting|allowing|want|wanted|like|liked|agree|agreed|agreeing|consent|consented|consenting|allow|allowed|authorize|authorized"
    r"|approve|approved|permit|permitted|accept|accepted|appreciate|wish|sign up|signed up|enjoy"
    r"|okay|comfortable|happy|fine|cool|good|all right|willing|going|ready|prepared|up|down|keen"
    r"|interested|a fan|crazy|thrilled|feel comfortable|feel good|feel okay|feel right|ask|asked|say|said"
    r"|think i want|think we want|think i am okay|think i am comfortable)"
)
_PERMISSION = r"(?:permission|consent|authorization|the okay|my okay|the right|approval)"
_REFUSE = [re.compile(p) for p in [
    # I don't want / like / agree to ... being recorded
    rf"\b{_ME} {_ADVS}{_NOT} {_ADVS}{_WILLING} {_GOVERNED}{_RECORDS_US}\b",
    rf"\b{_ME} {_ADVS}{_NOT} {_ADVS}(?:to )?(?:{_BE} )+{_RECORDED}\b(?<!was not recorded)",
    # I'm not giving you permission to record
    rf"\b{_ME} {_ADVS}{_NOT} {_ADVS}(?:give|giving|given|gave|grant|granting)"
    rf" (?:\w+ ){{0,4}}?{_PERMISSION}(?: \w+)? (?:{_GOVERNED})(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\byou {_ADVS}(?:do|did|will|would) not {_ADVS}(?:have|get|need)(?: my| our| any| the)? {_PERMISSION}"
    rf" (?:to|for) (?:{_GOVERNED})(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\b(?:{_RECORDING}|{_RECORD}|{_RECORDED})\b[^,.?!;]{{0,40}}\bwithout (?:my|our|her|his)(?: \w+)? {_PERMISSION}\b",
    rf"\bwithout (?:my|our) {_PERMISSION}\b[^,.?!;]{{0,20}}\b(?:{_RECORDING}|{_RECORD})\b",
    # I'd rather not be recorded, I'd prefer you didn't record, can this not be recorded
    rf"\b(?:rather|prefer|wish|like|want|ask|asked|asking|appreciate|request|need|told|tell|telling|said|love)"
    rf" (?:it )?(?:if )?{_GOVERNED}(?:{_NOT}|not to|to not) {_ADVS}{_GOVERNED}(?:{_RECORD}|{_RECORDS_US})\b"
    r"(?<!not want you to record)",
    rf"\b(?:withdraw|revoke|retract|take back|withdrawing|revoking|taking back) (?:my|our) (?:{_PERMISSION})\b",
    rf"\bthere (?:will|is to|must|should) (?:not )?be no {_RECORDING}|\bnot on (?:tape|camera|the recording)(?: please|, please){_END}",
    rf"\b{_RECORD} (?:{_THIS_TALK})[,.]? (?:please )?(?:stop (?:it|that)|cut it out|knock it off){_END}",
    r"\b(?:can|could|may) (?:this|that|it|we)(?: \w+)? (?:be|stay|go|remain|keep this) off the record\b",
    rf"\b(?:rather|prefer|appreciate|like|love|better|best|comfortable|happier|easier)(?: it)? if (?:you|we|this|that|it) {_ADVS}"
    rf"(?:did|do|was|were|is|are) not {_ADVS}{_GOVERNED}(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\b(?:can|could|would|will|may) (?:you|we|this|that|it)(?: {_TALK})? (?:{_ADV}|maybe |perhaps |possibly ){{0,4}}not {_ADVS}{_GOVERNED}"
    rf"(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\b(?:would|do) you mind not (?:{_GOVERNED}){_RECORDING}\b",
    rf"\blet us not {_ADVS}{_GOVERNED}(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\b(?:nobody|no one|i did not|i never|we did not|we never) (?:say|tell you|said|says|told you|gave you permission|gave you consent)(?: that)?(?: (?:you|to|it was okay to|you were allowed to))*"
    rf"(?: (?:can|could|may))? {_RECORD}(?=(?: (?:{_THIS_TALK}|my|our)\b)|{_END})",
    rf"\b(?:not|never) {_ADVS}(?:want to |going to )?(?:doing|do|having|have|talking|talk|speaking|speak|continuing|continue|saying|say|answering|answer|meeting|meet)"
    rf" (?:\w+ ){{0,3}}?(?:if|while|when|with) (?:{_GOVERNED}){_RECORDS_US}\b",
    rf"\b(?:my|our) {_PERMISSION} to {_RECORD}\b.*\byou (?:do not have it|did not (?:ask|get it)|never (?:asked|got it))\b",
    rf"\b(?:i|we) {_ADVS}(?:do|will|can) not {_ADVS}(?:do|take|allow|accept) (?:recorded|taped) {_TALK}\b",
    # you can't record me, you're not allowed to
    rf"\byou {_ADVS}(?:can|may|could|should|must|will|better|had better) not {_ADVS}(?:be )?(?:{_RECORD}|{_RECORDING}){_END}",
    rf"\byou {_ADVS}(?:can|may|could|should|must|will|better|had better) not {_ADVS}(?:be )?(?:{_RECORD}|{_RECORDING})"
    rf" (?=(?:{_THIS_TALK}|my|our)\b)",
    rf"\bnot {_ADVS}(?:allowed|permitted|authorized|supposed) (?:\w+ ){{0,2}}?to (?:be )?(?:{_RECORD}|{_RECORDING})"
    rf"(?=(?: (?:{_THIS_TALK}|my|our)\b)|{_END})",
    rf"\b(?:{_RECORDING}|recording (?:me|us|this|my \w+|people)|being recorded)(?: without asking)? is {_ADVS}(?:not {_ADVS}"
    r"(?:okay|allowed|all right|cool|fine|acceptable|permitted|welcome|legal)|illegal|against the law)\b",
    rf"\b(?:is|was) not {_ADVS}(?:okay|all right|fine|cool|right|acceptable|legal|appropriate) (?:for you |with (?:me|us) )?"
    rf"(?:to|that you are|if you) (?:be )?(?:{_RECORD}|{_RECORDING})(?=(?: (?:{_THIS_TALK}|my|our)\b)|{_END})",
    rf"\b(?:this|that|it|we|i|this {_TALK}|our {_TALK}|the {_TALK}) (?:should|must|may|better|had better) not {_ADVS}be"
    rf" (?:{_RECORDED}|{_RECORDING})\b",
    rf"\b(?:this|that|the|our)(?: {_TALK})? is not (?:meant |supposed )?to be {_RECORDED}\b",
    rf"\b(?:promised|swore|agreed|said|told)(?: (?:me|us))?(?: that)? you (?:would|will|did|do) not {_ADVS}{_RECORD} (?:{_THIS_TALK}|my|our)\b",
    rf"\b(?:want|need|like) (?:the|that|this|your) {_RECORDER} (?:to be )?(?:stopped|off|turned off|shut off|switched off|gone|ended|away)\b",
    rf"\byou {_ADVS}(?:have|have got|had) {_ADVS}no (?:right|permission|business|consent|authorization)(?: to)? (?:{_GOVERNED})(?:{_RECORD}|{_RECORDS_US})\b",
    rf"\b(?:want|need|keep|prefer|like) {_GOVERNED}off the record\b",
    rf"\bif (?:this|it|you|we|i|this {_TALK}|the {_TALK}) (?:is|are|am) (?:{_ADV}|being ){{0,4}}(?:{_RECORDING}|{_RECORDED})[^.?!;]{{0,20}}\b(?:i am|we are|i will|we will) (?:\w+ )?(?:hang|hanging|leave|leaving|done|out|stop|stopping|ending|end|go|going)\b",
    # I object, I refuse, I have a problem with you recording
    rf"\b(?:i|we) {_ADVS}(?:object|refuse|decline|refused|declined|oppose|am against|am opposed) (?:to )?{_GOVERNED}{_RECORDS_US}\b",
    rf"\b(?:i|we) {_ADVS}(?:do |would |will )?{_ADVS}mind {_GOVERNED}{_RECORDS_US}\b",
    rf"\b(?:i|we) {_ADVS}(?:do )?(?:have|have got) (?:a |an |some )?(?:\w+ )?(?:problem|issue|objection) (?:with |to ){_GOVERNED}{_RECORDS_US}\b",
    rf"\b(?:i|we) (?:am|are|feel|would be|would feel) {_ADVS}uncomfortable {_GOVERNED}{_RECORDS_US}\b",
    # stop recording, turn the recorder off, do this without it
    rf"(?<!i )(?<!we )(?<!it )(?<!they )(?<!not )(?<!never )(?<!how to )(?<!how do you )(?<!to not )(?<!did you )(?<!forgot to )(?<!i will )(?<!i can )(?<!am going to )(?<!i need to )(?<!i have to )(?<!let me )"
    rf"\b(?:stop|quit|cease|cut out|knock off) (?:the |that |this |your |all |with the )*{_RECORDING}(?: (?:me|us|this|now|please))?\b",
    r"\b(?:stop|kill|end|cut|lose|skip|ditch|drop) (?:the|that|this|your) (?:recorder|recording|tape|tape recorder)\b",
    rf"(?<!not )(?<!i )(?<!i will )(?<!did you )\b(?:turn|switch|shut|put|leave|keep|take|power) (?:the|that|your|this|my|any) {_RECORDER} (?:off|away|down|out)\b",
    rf"(?<!not )(?<!i )(?<!i will )(?<!did you )\b(?:turn|switch|shut|leave|power) off (?:the|that|your|this) {_RECORDER}\b",
    rf"\b(?:can|could|let us|rather|prefer|prefer to|like to|want to|please|just) {_ADVS}(?:we |you |i )?{_ADVS}(?:do|talk|have|speak|go|chat|meet|continue|proceed|keep|discuss)"
    rf" (?:\w+ ){{0,3}}?without (?:the |a |any |you |us |it |me |being |your )*(?:{_RECORDING}|{_RECORDED}|recorder)\b",
    rf"(?:^|[,.?!;] ?|\b(?:absolutely|please|so|and|but|okay|said|want|definitely|then|just|sorry|hey|positively) )no (?:{_RECORDING}|recordings|recorder|recorders|tapes)\b",
    r"\b(?:please |can we |could we |let us |rather |prefer to |want to |like to |just )(?:\w+ ){0,3}?off the record\b|\boff the record,? please\b",
    # off with you: take me off, keep me out of it
    rf"\b(?:take|keep|leave) (?:me|us|this|that|it|my \w+) (?:off|out)(?: of)? (?:the|that|your|this|any) {_RECORDER}\b",
]]
# "Don't record this", said to somebody. Kept apart because the word before it
# decides: "I don't record these calls" is a statement and "why don't you
# record it" is a suggestion.
_IMPERATIVE = re.compile(
    rf"(?:(\S+) )?\b(?:do not|never|not to),? (?:(?:under any circumstances?,? |for any reason,? |{_ADV}|you dare |you ever |be |go |start |try to |try |keep |even think about )*)"
    rf"(?:{_RECORD}|{_RECORDING})\b(?P<after>(?: (?:{_THIS_TALK}|my \w+|our \w+|(?:the|these|those) {_PEOPLE}))|{_END}"
    r"|(?= (?:please|today|here|now|right|at|without|while|unless|until|okay|and|or|thanks|thank|because|i|anymore|any)\b))"
)
_NOT_IMPERATIVE_AFTER = re.compile(
    r"(?:i|we|you|they|he|she|why|people|who|to|that|which|it|phones?|cameras?|would|could|can|will"
    r"|did|or|usually|normally|always|have|has|had|having)$"
)

# Objections that only mean "do not record me" when recording is what is being
# talked about. "Turn it off" is what a parent says about a television, so these
# count in the breath where recording came up and nowhere else.
_REFUSE_ONCE_RAISED = [re.compile(p) for p in [
    rf"\b(?:i|we) {_ADVS}{_NOT} {_ADVS}(?:consent|agree|agreed|consented)(?: to (?:that|this|it|any of this))?{_OR_TAIL}",
    rf"\b(?:i|we) {_ADVS}{_NOT} {_ADVS}(?:give|giving|given|gave) (?:you |anyone |any )*(?:my |our )?{_PERMISSION}\b",
    rf"\byou {_ADVS}(?:do|did) not {_ADVS}have (?:my|our) {_PERMISSION}\b",
    r"^(?!.*\b(?:when|once|after) (?:i|we|you|the|they|it)\b).*(?<!i will )(?<!not )(?<!i )(?<!did you )\b(?:turn|switch|shut) (?:that|it|this|the)(?: \w+)? (?:off|down)\b",
    rf"\byou (?:can|may) not{_END}",
    r"(?<!i will )(?<!not )(?<!i )(?<!did you )\b(?:turn|switch|shut) off (?:that|it|this|the \w+)\b",
    r"(?<!not )(?<!i will )\bput (?:that|it)(?: thing)? away\b",
    rf"(?<!not )\b(?:i|we) {_ADVS}(?:object|refuse|decline)(?: to (?:that|this|it|allow|consent|agree)\b.*)?{_END}",
    rf"\b(?:i|we) {_ADVS}(?:do|would) {_ADVS}mind(?: that| this| it)?{_OR_TAIL}",
]]

# Recording this conversation has come up.
_RAISED = [re.compile(p) for p in [
    rf"\b(?:is|are|am|be|been|being|was|were|you|i|we|keep|start|stop) {_ADVS}(?:being )?(?:{_RECORDING}|{_RECORDED})\b",
    rf"\b(?:{_RECORDING}|{_RECORD}) (?:{_THIS_TALK})\b",
    r"\b(?:recorder|recorded line|on tape|the recording|this recording|that recording|any recording)\b",
    rf"\b(?:i|we|you) (?:(?:can|could|may|would|will|{_ADVERB}) ){{0,4}}{_RECORD}",
    rf"\bis (?:this|that|it)(?: thing)? {_RECORDING}",
]]

# ---- somebody who might be saying it ---------------------------------------------

_AVERSE = re.compile(
    r"\b(?:hate|hates|dislike|uncomfortable|weird|weirds|creepy|creeps|nervous|anxious|worried|worries"
    r"|worry|concern|concerns|concerned|rather|prefer|problem|issue|bothers?|bothered|permission"
    r"|consent|legal|illegal|law|allowed|agreed?|privacy|private|lawyer|attorney|refuse[ds]?|object"
    r"|objection|reluctant|hesitant|unless|without|as long as|only if|delete|erase|destroy|pause"
    r"|stop|mind|upset|angry|mad|unhappy|scares?|scared|awkward|strange|sneaky|secretly|behind my"
    r"|trust|confidential|seriously|off|who told you|how dare|better not|refusing|declined?|sue)\b"
)
# A record, or a recording of the speaker's own: a thing, not this conversation.
_SOME_RECORD = re.compile(
    r"\b(?:(?:a|the|this|that|any|on|of|his|her|their|my|your|our|\w+'s|\w+est)(?: (?!(?:i|you|we|they|he|she|it)\b)\w+)? record|(?:my|his|her|their|\w+'s) recordings?)$"
)
_NEGATIVE = re.compile(r"\b(?:no|not|never|nobody|none|cannot|without|neither|nor)\b")
_CLAUSE = re.compile(
    r"[,.?!;:]+|\b(?:so|but|because|and)\b(?= (?:i|we|you|it|this|that|the|he|she|they|my)\b)"
)
_ABOUT_US = re.compile(
    rf"\b(?:me|us|this|you|we|i|my|our|being|{_TALK})\b"
)
_CHANGED_MIND = re.compile(
    r"\b(?:changed? my mind|on second thought|i take (?:that|it) back|having second thoughts)\b"
)
_CAUGHT_OUT = re.compile(
    rf"{_CHANGED_MIND.pattern}|\b(?:nobody|no one) (?:ever )?(?:told|asked|warned) (?:me|us)\b"
    r"|\byou (?:never|did not|could have|should have) (?:even )?(?:tell|told|ask|asked|say|said|mention|mentioned|warn|warned)\b"
)
# The owner saying they will stop is the sound of somebody having asked.
_STANDING_DOWN = re.compile(
    rf"\b(?:i will|let me|i am going to|i can|i have|i just) {_ADVS}"
    rf"(?:(?:turn|turned|switch|switched|shut|put) (?:it|that|this|the {_RECORDER})(?: thing)? (?:off|away)"
    rf"|(?:turn|turned|switch|switched|shut) off (?:it|that|this|the {_RECORDER})"
    rf"|(?:stop|stopped|pause|paused|delete|deleted)(?: the| this| that)? {_RECORDING}|not record (?:this|it|you))\b"
    r"|\byou (?:do|did) not want (?:to be|me to|me|this|it) (?:being )?(?:record\w*|taped|taping)\b"
)
_LATER = re.compile(r"\b(?:if|when|whenever|once|after|any time|anytime|at the end|unless|until|later)\b")
# Offering a way out is the opposite of taking it.
_OFFER = re.compile(
    r"\b(?:if|in case) (?:you|anyone|anybody|either of you|any of you|not|that is not|this is not|it is not)\b"
    r"|\bunless you\b|\blet me know\b|\bfeel free to\b|\byou (?:can|may) (?:always |just )?(?:say|tell|ask|opt|stop)\b"
    r"|\bsome (?:people|clients|folks)\b|\bno pressure\b|\bjust (?:say so|say the word|tell me)\b"
)

REFUSED, DOUBTFUL, NOTHING = "refused", "doubtful", ""


def raises_recording(text: str) -> bool:
    """Whether recording this conversation is what the speaker is talking about."""
    return _finds(_RAISED, text)


def _imperative(text: str) -> bool:
    for m in _IMPERATIVE.finditer(text):
        before = (m.group(1) or "").strip(",.?!;:")
        cut = bool(m.group(1)) and m.group(1)[-1] in ",.?!;:"
        if (cut or not _NOT_IMPERATIVE_AFTER.match(before)) and not _something_else(text[m.end():]):
            return True
    return False


def objection(text: str, raised: bool, by_owner: bool = False) -> str:
    """
    Whether this turn says, or may say, "do not record this".

    `raised` is whether recording this conversation came up in this turn or just
    before it. `by_owner` narrows what counts: the person holding the recorder
    says "record" all day, announces, and offers people a way out, and none of
    that is an objection to it.
    """
    text = _GRANT.sub(_GRANTED, text)
    maybe = here = False
    for sentence in sentences(text):
        if by_owner and _OFFER.search(sentence):
            continue
        said_not_to = _imperative(sentence) or _finds(_REFUSE, sentence)
        if said_not_to and not re.search(r"\bnot (?:that|saying|because) (?:i|we)\b", sentence):
            return REFUSED
        maybe = maybe or said_not_to
        if by_owner:
            maybe = maybe or bool(
                raised and _STANDING_DOWN.search(sentence) and not _LATER.search(sentence))
        elif raised and any(rx.search(sentence) for rx in _REFUSE_ONCE_RAISED):
            return REFUSED
        elif here and any(rx.search(sentence) for rx in _REPLY_OBJECTS):
            # "Are you recording? I'd rather you didn't."
            return REFUSED
        elif _may_object(sentence) or raised and _CAUGHT_OUT.search(sentence):
            maybe = True
        here = raises_recording(sentence)
    return DOUBTFUL if maybe else NOTHING


def _may_object(sentence: str) -> bool:
    """
    A clause with a negative or an uneasy word next to the recording of this
    conversation, once the ones about a machine or a television are set aside.
    """
    if permission_question(sentence) or announces(sentence):
        return False
    for rx in _NOTHING_TO_DO_WITH_IT:
        sentence = rx.sub(" ", sentence)
    for clause in _CLAUSE.split(sentence):
        if not _ABOUT_US.search(clause) and not re.match(r" ?(?:please )?(?:not|no)\b", clause):
            continue
        mentions = [m for m in _ANY_RECORD.finditer(clause)
                    if not _something_else(clause[m.end():])
                    and not _SOME_RECORD.search(clause[:m.end()])]
        if mentions and (_NEGATIVE.search(clause) or _AVERSE.search(clause)):
            return True
    return False


# ---- the announcement --------------------------------------------------------------

_OKAY = r"(?:okay|all right|fine|cool|acceptable)"
_WITH_YOU = (
    r"(?: (?:with|by|for) (?:you|everyone|everybody|you both|both of you|you all|you guys|you two"
    r"|the two of you|you folks))?"
)
_TAIL = r"(?: (?:today|then|too|sir|ma'am|please|guys|everyone|everybody|folks|at all|right))?"
# Why it is being recorded. Free text, but only as far as the next new subject:
# "so I can focus on you" is a reason and "and I will put you on speaker" is a
# second request that a yes might be answering instead.
_NEW_SUBJECT = re.compile(
    r"\b(?:i|we) (?:will|would|am|are|need|want|may|might|also|should|could|have to|noticed|see|saw|got)\b"
    r"|\b(?:is|are|do|did|can|could|would|will|have|has|was|were|should|may) (?:you|your|it|that|this|the|we|i|there|he|she|they)\b"
    r"|\b(?:who|where|why|how|speaker|on hold|call you|text you|email you|send you|share|sell|link|also|plus|another)\b"
)
_REASON = re.compile(
    r"^(?:so (?:that )?(?:i|we|nothing|nobody|you|my|our|the|there|it)\b|so as\b|for\b|because\b|just\b|only\b|purely\b|to\b|while\b|as\b|instead\b"
    r"|that way\b|(?:it|this|that) (?:just |really )*(?:helps?|lets|saves|makes|keeps|is (?:just|only|for|so|purely|standard|my|our|a|company))"
    r"|(?:they|these|those) (?:stay|are (?:just|only|for))|today\b|here\b|now\b|by the way\b|on (?:my|this|the|our) \w+"
    r"|(?:like i do )?(?:with everyone|every time)|please\b|as usual|company policy|it is (?:policy|standard)|like always"
    r"|and (?:they|it) stays?\b|by law\b|before we\b|if (?:that|you|it)\b|and i do not have to\b|and i can (?:focus|listen)\b)"
)
_FREE_REASON = re.compile(
    r"\b(?:so (?:that )?|and |because )(?:i|we)"
    r" (?:am not|are not|can|do not|does not|will not|have it|am able to|could|do not have to|have a record|have an accurate)\b"
)


def _only_reasons(gap: str) -> bool:
    """Whether what follows the announcement only explains it."""
    for part in re.split(r"[.!;]+", gap):
        part = part.strip(" ,:")
        if not part:
            continue
        if "?" in part or not _REASON.match(part):
            return False
        if _NEW_SUBJECT.search(_FREE_REASON.sub(" ", part)):
            return False
    return True


_ANNOUNCE = [re.compile(p) for p in [
    # I record these calls, I'm recording this, I'd like to record our talk
    rf"(?<!did )(?<!do )(?<!when )(?<!how )(?<!what )(?<!where )(?<!why )(?<!until )(?<!unless )(?<!can )(?<!could )(?<!may )(?<!should )(?<!if )"
    rf"\b(?:i|we)(?: (?:{_ADVERB}|do|like to|tend to|will|would like to|would love to|want to|am|are|be|need to|have to|going to"
    rf"|have started|have been|started|start|go ahead and|hit|press|push|hitting|pressing)){{0,6}} (?:{_RECORD}|{_RECORDING})\b"
    rf"(?P<what> (?:(?:all|every|each|most|any)(?: of)? )?{_THIS_TALK}| it)?"
    r"(?=\s*(?:$|[,.?!;:]|\b(?:for|so|to|because|just|only|on|if|as|while|okay|is|are|do|and|today|now|right|here|with|unless|by|but"
    r"|every|all|instead|like|please|that way|would|in|any|before|purely|sound|sounds|you|it)\b))",
    # this call is being recorded, you're on a recorded line
    rf"\b(?:this|that|the|our|these|your|all|every)(?: (?:of )?(?:our|my|the|these|your))?(?: {_TALK})? (?:is|are|will be|may be|might be|gets|get|is going to be|are going to be)"
    rf" (?:(?:{_ADVERB}|being) ){{0,4}}(?:{_RECORDED}|{_RECORDING})\b",
    rf"\b(?:you|we) (?:are|will be|may be|might be) (?:(?:{_ADVERB}|both|all|being) ){{0,4}}(?:{_RECORDED}|on a recorded line)\b",
    r"(?<!not )(?<!never )\bon (?:a )?recorded line\b|\b(?:this|it) is (?:on )?a recorded (?:line|call)\b",
    # I've got the recorder on
    r"\b(?:i|we) (?:have|have got|am using|use|am running|turned on|started|put on)(?: got)? (?:the|my|a|this) (?:little |voice )?(?:recorder|recording)(?: (?:on|going|running|here))?\b",
    r"\b(?:the|my|this) (?:little |voice )?(?:recorder|recording) is (?:on|running|going|started|rolling)\b",
    rf"^(?:(?:just|hey|okay|so|hi|and|by the way) )*{_RECORDING} {_THIS_TALK}\b(?! is\b)",
]]

# Questions that ask permission and name the recording, so they stand alone.
_IT = rf"(?: {_THIS_TALK})?"
_ASK_FULL_OKAY = (
    rf"(?:(?:is|would|will) (?:it|that)(?: be)? {_ADVS}(?:okay|all right|fine|cool|good){_WITH_YOU}"
    rf" (?:if (?:i|we) {_ADVS}(?:{_RECORD}|{_RECORDED}|am {_RECORDING}|are {_RECORDING})|(?:for (?:me|us) )?to {_RECORD}|that (?:i|we) (?:am|are) {_RECORDING}){_IT}"
    rf"|(?:^|(?<=[,.] )){_OKAY} (?:if (?:i|we) {_RECORD}|to {_RECORD}){_IT}"
    rf"|(?:can|may|could|might|should) (?:i|we)(?: {_ADVERB}| go ahead and| start){{0,4}} (?:{_RECORD}|{_RECORDING}){_IT}"
    rf"|(?:do )?(?:you )?want me to {_RECORD}{_IT}"
    rf"|(?:are you|you are|is everyone|is everybody|you)(?: both| all| guys)? {_ADVS}(?:okay|fine|comfortable|good|cool|all right) (?:with|about) {_YOU_RECORDING}"
    rf"|(?:do|can|could|may) i {_ADVS}(?:have|get) your (?:permission|consent|okay) (?:to {_RECORD}|for (?:the|this) recording){_IT}"
    rf"|do (?:you|i have your|we have your)(?: all| both)? (?:consent|agree|agreement|permission) to {_YOU_RECORDING})"
)
_ASK_FULL_MIND = (
    rf"(?:(?:(?:do|would|will)? ?you(?: do not| guys| all| both)? mind|^mind|(?<=[,.] )mind) (?:if (?:i|we) {_ADVS}(?:{_RECORD}|{_RECORDED}|am {_RECORDING}|are {_RECORDING})"
    rf"|if (?:this|it|the {_TALK}|this {_TALK}|our {_TALK}) is (?:being )?(?:{_RECORDED})|(?:me|us|my) {_RECORDING}|being {_RECORDED}|the recording){_IT}"
    rf"|(?:do you have )?any (?:objections?|problems?|issues?) (?:to|with|if) {_YOU_RECORDING})"
)
# Short ones, which ask permission for whatever was said just before them.
_LEAD = r"(?:(?:so|and|now|if|as long as|assuming|hope|hoping|i hope|provided|you know|well) )*"
_ASK_SHORT_OKAY = (
    rf"{_LEAD}(?:(?:is|would|will|does) (?:that|this|it)(?: be| going to be)? {_ADVS}(?:{_OKAY}{_WITH_YOU}|good with you|work for you|sound (?:okay|good|all right){_WITH_YOU})"
    rf"|(?:that|this|it) is {_ADVS}{_OKAY}{_WITH_YOU}|(?:that )?{_OKAY} with you|(?:that )?okay|(?:does )?(?:that )?sounds? good{_WITH_YOU}|all right"
    r"|(?:are |is )?(?:you|everyone|everybody)(?: are| is| both| all| guys)? (?:okay|fine|comfortable|good|cool|all right) with (?:that|this|it)"
    r"|is (?:that|this) (?:something )?you (?:are|would be) (?:okay|fine|comfortable|good|cool|all right) with"
    r"|do (?:i|we) have your (?:permission|consent|okay)(?: (?:to|for) (?:that|this|do that|do so))?"
    r"|do you (?:both |all )?(?:consent|agree|give (?:me |us )?(?:your )?(?:permission|consent))(?: to (?:that|this|it))?)"
)
_ASK_SHORT_MIND = (
    rf"{_LEAD}(?:(?:do |would )?you (?:guys |all |both |do not )?mind(?: that| this| at all)?(?: do you)?|you (?:do|would) not mind(?: that| do you)?"
    rf"|(?:do you have )?any (?:objections?|problems?|issues?)(?: (?:with|to) (?:that|this))?"
    rf"|(?:is|would) (?:that|this|it)(?: be)? (?:a|an|any) (?:problem|issue){_WITH_YOU}|does (?:that|this) bother you)"
)
_NAME = r"(?:, ?\w+(?: \w+)?)?"
_FULL_ENDS = re.compile(rf"(?:^|\b)(?:(?P<okay>{_ASK_FULL_OKAY})|(?P<mind>{_ASK_FULL_MIND}))(?P<rest>[^?]*)\??\s*$")
_FULL_ANYWHERE = re.compile(rf"\b(?:{_ASK_FULL_OKAY}|{_ASK_FULL_MIND})\b")
_SHORT_ENDS = re.compile(
    rf"(?:^|(?<=[,.?!;:] )|(?<= ))(?:(?P<okay>{_ASK_SHORT_OKAY})|(?P<mind>{_ASK_SHORT_MIND})){_TAIL}{_NAME}\s*[.?!]*\s*$"
)
_ACK_ONLY = re.compile(
    r"^(?:(?:okay|great|good|perfect|thanks|thank you|appreciate it|appreciate that|i appreciate it|i appreciate that|awesome|cool|wonderful|all right"
    r"|excellent|very much|so much|got it|sounds good|yes|yeah|yep|sure|right|oh|well|no problem|understood|for that|of course"
    r"|i am|i do|it is|we are|that is right|hi|hello|hey|both|everyone)[\s,.!]*)+$"
)

_LEADING_ACK = re.compile(r"^(?:(?:oh|well|yes|yeah|sure|right|okay|no|it is|this is|that is|good question|of course)[\s,.!]+)+")


# "I don't think I'm recording this" announces nothing.
_UNDERCUT = re.compile(
    r"\b(?:not|never|if|whether|unless|when|think|thought|wish|forgot|used to|(?<!make )(?<!making )sure|supposed|wonder\w*|hoping to)\b(?! mind\b)"
)
_CLAUSE_START = re.compile(r"[,.?!;:]|\b(?:so|but|because|and)\b")


def _affirmative_announcements(text: str) -> list[re.Match]:
    found = []
    for rx in _ANNOUNCE:
        for m in rx.finditer(text):
            lead_in = _CLAUSE_START.split(text[:m.start()])[-1]
            if not _UNDERCUT.search(lead_in) and not _something_else(text[m.end():]):
                found.append(m)
    return found


def permission_question(text: str) -> bool:
    """Whether the text asks to record this conversation, in so many words."""
    return any(not _something_else(text[m.end():]) for m in _FULL_ANYWHERE.finditer(text))


def announces(text: str) -> bool:
    """Whether the text says this conversation is recorded, or asks to."""
    return bool(_affirmative_announcements(text)) or permission_question(text)


# What a reply to somebody's turn would be answering.
OKAY = "okay"          # "is that okay?"
MIND = "mind"          # "do you mind?", where a bare yes or no says nothing
TOLD = "told"          # a flat statement that it is being recorded
LOOSE = "loose"        # it asks to record, with words this module cannot place
NOTED = "noted"        # an acknowledgement: the subject is still open, the question is not
EXPLAINED = "explained"  # why it is recorded: the question still stands
ELSEWHERE = ""         # they have moved on


@dataclass
class Ask:
    kind: str
    # The recording is named here, rather than pointed at with "that".
    names_it: bool = False
    # Short answers that are a yes to this question and to no other: "I do" to
    # "do you agree?", "you have it" to "do I have your permission?".
    echo: str = ""


_ECHOES = [(re.compile(p), echo) for p, echo in [
    (r"\bdo you (?:\w+ )?(?:consent|agree|give)\b", r"(?:i|we) (?:do|consent|agree)"),
    (r"\b(?:do|can|could|may) (?:i|we) (?:have|get) your\b", r"you (?:do|have it|have got it|can|may)"),
    (r"\b(?:you|everyone|everybody|you both)(?: are| all)? (?:okay|fine|comfortable|good|cool|all right) with\b"
     r"|\bare you\b", r"(?:i|we) (?:am|are)"),
    (r"\b(?:can|may|could) (?:i|we)\b", r"you (?:can|may|sure can)"),
    (r"\b(?:is|would) (?:that|this|it)\b", r"(?:it|that) (?:is|would be|would)"),
]]


def _echo(question: str) -> str:
    return next((echo for rx, echo in _ECHOES if rx.search(question)), "")


def _ends_on_recording(text: str) -> bool:
    ends = [m.end() for m in _affirmative_announcements(text)]
    return any(_only_reasons(text[e:]) for e in ends)


def confirms(question: str, answer: str) -> bool:
    """"Are you recording this?" "Yes." They have been told, if not announced to."""
    return (question.endswith("?") and raises_recording(question)
            and bool(re.match(r"(?:\w+,? ){0,2}?(?:yes|yeah|yep|sure|of course|i am|it is|we are)\b(?! not)", answer)))


def read_ask(text: str, open_subject: bool, strayed: bool = False) -> Ask:
    """
    What a reply to this turn would be a reply to.

    Only the end of the turn counts, because that is what people answer. A short
    "is that okay?" belongs to the sentence before it, so it is about recording
    only when that sentence is, or when nothing else has been said since. When
    something else has (`strayed`), a yes proves nothing and a no is a doubt.
    """
    kept, offered = [], False
    for sentence in sentences(text):
        if kept and _OFFER.search(sentence) and not permission_question(sentence):
            offered = True
            continue
        kept.append(sentence)
    said = " ".join(kept)

    def found(kind: str, names_it: bool, question: str = "") -> Ask:
        # After "if you object, say so", a bare yes or no could mean either.
        return Ask(MIND if offered and kind != OKAY else kind, names_it, _echo(question))

    full = _FULL_ENDS.search(said)
    if full:
        rest = full.group("rest").strip(" ,.!")
        if not _something_else(full.group("rest")):
            if not rest or _only_reasons(rest) or re.fullmatch(r"\w+", rest) and full.group("rest")[0] == ",":
                return found(OKAY if full.group("okay") else MIND, True, full.group("okay") or "")
    short = _SHORT_ENDS.search(said)
    if short:
        before = said[:short.start()].strip()
        if _ends_on_recording(before) or open_subject and (
                not before or _ACK_ONLY.match(before) or _only_reasons(_LEADING_ACK.sub("", before))):
            if strayed and not announces(before):
                return Ask(LOOSE)
            return found(OKAY if short.group("okay") else MIND, bool(before) and announces(before),
                         short.group("okay") or "")
        return Ask(ELSEWHERE)
    if _ends_on_recording(said):
        return found(TOLD, True)
    if permission_question(said):
        return Ask(LOOSE)
    if open_subject and _ACK_ONLY.match(said):
        return Ask(NOTED)
    if open_subject and _only_reasons(_LEADING_ACK.sub("", said)):
        return Ask(EXPLAINED)
    return Ask(ELSEWHERE)


# ---- the reply -----------------------------------------------------------------------

AGREES, DECLINES, UNSURE, UNCLEAR, NO_ANSWER = "agrees", "declines", "unsure", "unclear", ""

_THAT = r"(?:that|this|it)"
_NICE = r"(?:fine|okay|all right|good|cool|great|perfect|no problem|perfectly fine|totally fine|absolutely fine)"
_REPLY_WORDS = [(kind, re.compile(rf"(?:{p})(?![\w'])")) for kind, p in [
    # Permission, whichever way round the question was put.
    ("permission", rf"{_GRANTED}"),
    ("permission", rf"{_THAT} (?:is|would be|will be|sounds|works|all sounds)(?: (?:just|totally|completely|perfectly|absolutely|quite|really|all))* {_NICE}(?: (?:with|by|for) (?:me|us))?"),
    ("permission", rf"(?:{_THAT} )?works for (?:me|us)|all good(?: (?:with|by) (?:me|us)| here)?|sounds (?:good|fine|great)(?: to (?:me|us))?|(?:{_NICE}) (?:with|by) (?:me|us)"),
    ("permission", rf"(?:please )?(?:go (?:right |on )?ahead|go for it|feel free|be my guest|by all means|please do|do it)(?: and {_RECORD}(?: (?:it|{_THIS_TALK}))?)?"),
    ("permission", rf"(?:i|we){_LY} (?:consent|agree)(?: to (?:that|this|it|{_YOU_RECORDING}|you {_RECORDING}(?: {_THIS_TALK})?))?"),
    ("permission", rf"(?:i am|we are|i feel)(?: (?:totally|completely|perfectly|absolutely|quite|all|both|just))* (?:fine|okay|all right|good|cool|comfortable|happy) with (?:{_YOU_RECORDING}|{_THAT})"),
    ("permission", rf"(?:you|we) (?:can|may)(?: (?:certainly|absolutely|definitely|totally|go ahead and))? {_RECORD}(?: (?:it|{_THIS_TALK}))?"),
    ("permission", rf"you (?:do )?have (?:my|our) (?:permission|consent|okay|blessing)(?: to {_RECORD}(?: (?:it|{_THIS_TALK}))?)?|permission granted"),
    ("permission", rf"i (?:do )?give (?:you )?(?:my |you )?(?:permission|consent)(?: to {_RECORD}(?: (?:it|{_THIS_TALK}))?)?"),
    ("permission", r"not at all"),  # only reached when it was "do you mind?"
    ("yes", r"(?:yes|yeah|yep|aye|sure thing|for sure|sure|of course|absolutely|definitely|certainly|totally|you bet)(?!,? not\b)"),
    ("yes", r"(?:yes|yeah|yep),? (?:you do|(?:it|that) is|(?:it|that) would(?: be)?|i do|we do|i am|we are)(?=\s*(?:$|[,.!]))"),
    # Said on the end of a yes, and worth nothing alone.
    ("echo", r"you (?:can|may|sure can|certainly may|certainly can)|me too|same here|same for me|why not|with (?:me|us)|by me|i do (?:the same(?: thing)?|that too|it too)"),
    ("permission", rf"(?:totally|perfectly|completely|absolutely) {_NICE}"),
    ("none", r"none(?: at all| whatsoever| here)?|not any"),
    ("no", r"no"),
    ("heard", r"i understand|we understand|understood|got it|i see|i know|i hear you|noted"),
    ("filler", r"um+|uh+|er+|mm+|hmm+|mhm+|uh huh|mm hmm|ah+|oh|well|okay|all right|so|hey|hi|hello|and|then|now|at all|sir|ma'am|man|buddy|dude|honey|please|today|fine|good|great|cool|perfect|haha|ha"),
    ("filler", r"(?:thanks|thank you)(?: (?:so much|very much|a lot))?(?: for (?:asking|telling me|telling us|letting me know|letting us know|checking|the heads up))?|(?:i )?appreciate (?:it|that|you (?:asking|telling me|letting me know))"),
]]

_ENDS = r"(?=\s*(?:$|[,.?!;:]|\b(?:at all|so|no|because|and|but|please|though|actually|thanks|sorry|honestly|either|really|one bit|today|sir|ma'am|okay|for)\b))"
_TO_THAT = rf"(?: (?:with|to|about|for) (?:{_YOU_RECORDING}|{_THAT}|you doing that|the idea))?{_ENDS}"
# Objections to whatever was just asked. They outrank any politeness in front of
# them: "sure, I mind" is not a yes.
_REPLY_OBJECTS = [re.compile(p) for p in [
    rf"\b(?:i|we)(?: \w+ly)? (?:do not|did not|never|will not|can not|would not|have not|am not going to|are not going to)(?: \w+ly)? (?:agree|agreed|consent|consented|authorize|permit|allow|approve)(?: (?:to|of))?(?: {_THAT})?{_ENDS}",
    rf"\b(?:i|we)(?: \w+ly)? (?:do not|did not|would not|never)(?: \w+ly)? (?:want|wanted|like)(?: (?:{_THAT}|the idea|to do that|to|you to(?: do that| do it)?|you doing that))?(?: (?:to be |being )?{_RECORDED})?{_ENDS}",
    rf"\b(?:i|we)(?: \w+ly)? (?:will |would |have to |must )?(?:decline|disagree|object|refuse|pass)(?: to {_THAT})?{_ENDS}|\bhard pass\b",
    rf"\b(?:rather|prefer)(?: (?:that|if|to))?(?: (?:you|we|i|it|this|that|just))*(?: did| do| was| would| to)? (?:not|skip|pass)(?: (?:to be|to|do|have|be)(?: {_THAT})?| {_THAT})?{_ENDS}",
    rf"\b(?:can|could) (?:we|you) (?:\w+ )?not(?: do {_THAT})?{_ENDS}",
    rf"\b(?:appreciate|like|love|prefer|better)(?: it)? if you (?:did|would|do) not\b(?! mind)(?: do {_THAT})?{_ENDS}|\bwish you would not\b|\blike (?:you|it|this|that) (?:not to|to not)(?: be)?{_ENDS}",
    rf"(?<!\bi )(?<!\bwe )(?<!\byou )(?<!\bthey )\bdo not(?: do {_THAT})?(?: please)?\s*(?:$|[.,!;])|\bplease do not\b",
    r"(?<!\bnot )\bi(?: (?:do|would|really|kind of|actually|sort of|definitely|certainly))* mind\b",
    rf"\b(?:i|we)(?: \w+ly)?(?: do)? (?:have|have got|would have) (?:a |an |some |big |real |serious |major |huge )*(?:problem|issue|objection)s?{_TO_THAT}",
    rf"\b{_THAT} (?:is|would be|will be|might be|could be)(?: (?:really|actually|kind of|going to be|definitely|sort of|just))* (?:a|an)(?: (?:big|real|huge|bit of a|major|little|hard))* (?:problem|issue|no|no go|deal breaker|dealbreaker){_ENDS}",
    rf"\b{_THAT}(?: (?:really|actually|kind of|sort of|does|would|honestly))* (?:bothers?|bugs?|upsets?|offends?) (?:me|us)\b",
    rf"\b{_THAT} (?:is|would|will|does|do|did)(?: \w+ly)? not (?:be |going to |really |even |at all |quite |very |exactly |so )*(?:okay|fine|all right|cool|good|great|acceptable|work|happen|happening|fly|sit well|sit right|allowed){_ENDS[:-1]}| with (?:me|us)| for (?:me|us))",
    rf"\b(?:i am|we are|i feel|i do|i would)? ?not(?: (?:really|very|at all|entirely|too|quite|exactly|totally|so|feeling|feel|super|completely|all that|be|actually))* (?:okay|comfortable|happy|fine|cool|good|all right|on board|up for that|down with that|interested|doing that|having that){_TO_THAT}",
    rf"\buncomfortable{_TO_THAT}",
    rf"\b(?:do|will|am|are) not (?:want to |going to |wanna )?(?:talk|talking|continue|do this|have this conversation)(?: then| anymore| any more| now)?{_ENDS}",
    r"^(?!.*\b(?:when|once|after) (?:i|we|you|the|they|it)\b).*\b(?:turn|shut|switch|leave|keep) (?:it|that|this|the)(?: \w+)? off\b",
    r"\bskip (?:it|that|this|the)\b|\blet us not\b|\bput (?:it|that) away\b",
    r"\bwithout (?:it|that|the recorder|the recording|recording|being recorded)\b",
    r"\b(?:i said no|(?:that|it) is a (?:hard |firm )?no|the answer is no|(?:have|going|got) to say no|i (?:will|would) say no)\b(?! problem)",
]]
_REPLY_FIRM_NO = re.compile(
    r"\b(?:absolutely|of course|certainly|definitely|hell|heck|god|oh god|lord|fuck|obviously|probably|please)(?:,)? (?:no|not)\b(?! (?:problem|issue))"
    r"|\bno (?:way|chance|can do|sir|ma'am|thanks|thank you|absolutely not|not at all)\b|\bnot (?:a chance|happening|on your life|in a million years|gonna happen|going to happen)\b"
    r"|\bunder no circumstances\b|\bover my dead body\b|\bforget it\b|\bnothing doing\b|\bafraid not\b|[.!?] no(?:,? (?:sorry|thanks|sir|ma'am|no))*[.!]?$"
)
_REPLY_FIRM_AFTER_MIND = re.compile(r"\b(?:under no circumstances|over my dead body|forget it|nothing doing)\b")
_REPLY_NO = re.compile(
    r"^(?:(?:um+|uh+|er+|oh|well|actually|hmm+|sorry|wait|but|and|honestly|look|hey|okay|yikes|ooh|ah+|so)[\s,.]+)*"
    r"(?:no\b(?! (?:idea|clue|kidding|doubt|wonder|rush|hurry|comment|matter|pressure|need|offen[cs]e|one)\b)"
    r"|never\b(?! mind)|not (?:really|at all|today|now|right now|this time|for me|with me|if i can help it)\b)"
)
_REPLY_OPEN = re.compile(
    r"\b(?:no|not|never|nobody|without|guess|suppose|maybe|perhaps|depends|if|unless|once|until|only|except|but|though|although|however"
    r"|as long as|provided|condition|sure about|think about|hold on|wait|hang on|have to|rather|prefer|worried|worries|concern\w*|nervous"
    r"|weird|creepy|uncomfortable|private|delete|erase|stop|off|what for|why|permissiongiven what|lawyer|attorney|changed my mind|second thought"
    r"|legal|choice|ask|check with|listen\w*|hear|hesitant|reservations?|hate|bothers?|mind|problem|skip|just|long will|who (?:gets|sees|hears|else))\b"
)
# A sentence of its own that has plainly gone on to business. Anything pointing
# back ("that", "it"), any condition, and anything about recording rules it out.
_BUSINESS = re.compile(
    r"\b(?:premiums?|polic(?:y|ies)|mortgage|coverage|insurance|quotes?|rates?|deductible|beneficiar(?:y|ies)|annuit(?:y|ies)"
    r"|medicare|medicaid|401k|ira|retirement|retire|retiring|claim|budget|pipeline|disability|pension|roth|income|savings|taxes)\b"
)
_NOT_BUSINESS = re.compile(
    rf"\b(?:record\w*|tap(?:e|ed|ing)|that|this|it|if|unless|once|until|when|only|just|but|except|without|off|leave|keep|skip|out|mind|problem"
    rf"|permission|consent|agree|private|privacy|confidential|lawyer|attorney|share|delete|stop|first|before|after|against|wait|allow\w*|never"
    rf"|provided|as long as|however|comfortable|rather|prefer|policy is|requires?|says?|prohibits?|forbids?|{_PEOPLE}|no)\b"
)
_FRESH_START = re.compile(r"(?:[.!;]|\b(?:so|anyway|now))\s*$")
_PLEASANTRY = re.compile(
    r"(?:how are you|how have you been|how is it going|how are things)(?: (?:doing|today|doing today))*"
    r"|good (?:morning|afternoon|evening)|nice to (?:meet|see) you|let us get started|(?:i am )?ready when you are"
    r"|what (?:do you need|do you want|would you like|do you have to)(?: to)?(?: know)?(?: from (?:me|us))?(?=\?)|where do (?:we|i) (?:start|begin)"
)


def _is_business(sentence: str) -> bool:
    return bool(_BUSINESS.search(sentence)) and not _NOT_BUSINESS.search(sentence)


def _words_of(reply: str, names: frozenset[str]) -> tuple[list[str], str]:
    """The kinds of word a reply is made of, in order, and what was not understood."""
    kinds: list[str] = []
    pos = 0
    # Where the latest sentence began, and what had been said by then.
    sentence, before = 0, 0
    while True:
        pos += len(reply[pos:]) - len(reply[pos:].lstrip(" ,.!;:"))
        if pos >= len(reply):
            return kinds, ""
        if _FRESH_START.search(reply[:pos]):
            sentence, before = pos, len(kinds)
        kind, end = "", pos
        for candidate, rx in _REPLY_WORDS:
            m = rx.match(reply, pos)
            if m and m.end() > end:
                kind, end = candidate, m.end()
        word = _WORD.match(reply, pos)
        if not kind and word and word.group(0) in names:
            kind, end = "filler", word.end()
        if not kind:
            # The answer was given, and this is a new sentence about business.
            if {"yes", "permission"} & set(kinds[:before]) and all(
                    map(_is_business, sentences(reply[sentence:]))):
                return kinds[:before], ""
            return kinds, reply[pos:]
        kinds.append(kind)
        pos = end


def names_in(labels: str) -> frozenset[str]:
    """Words of the speaker labels, so "sure, Dana" is a yes. Never one that could mean no."""
    return frozenset(w for w in normalise(labels).split()
                     if not _REPLY_OPEN.search(w) and not _NEGATIVE.search(w))


def _hear_grants(reply: str) -> str:
    text = _PLEASANTRY.sub("hello", _GRANT.sub(_GRANTED, reply))
    return text.replace("hello?", "hello.")


def objects(reply: str) -> bool:
    """Whether a reply objects in words, rather than with a bare no."""
    reply = _hear_grants(reply)
    return any(rx.search(reply) for rx in _REPLY_OBJECTS) or bool(_CHANGED_MIND.search(reply))


def read_reply(reply: str, ask: Ask, names: frozenset[str] = frozenset()) -> str:
    """
    What a reply to that question amounts to.

    AGREES and DECLINES are both earned. UNSURE has a no, a condition or a
    hedge in it and may be an objection. UNCLEAR is simply not an answer.
    """
    if objects(reply):
        return DECLINES
    kind, reply = ask.kind, _hear_grants(reply)
    if kind == MIND:
        if _REPLY_FIRM_AFTER_MIND.search(reply):
            return DECLINES
    elif re.match(r"(?:\w+,? )?not at all\b", reply):
        return DECLINES if kind == OKAY else UNSURE

    if ask.echo:
        if re.search(rf"(?:^|[,.!] ?|\b(?:actually|no|well|um|uh) ){ask.echo} not(?=[,.!]|$)", reply):
            return DECLINES
        reply = re.sub(rf"^((?:\w+, )?){ask.echo}(?=[.!]?$)", r"\1yes", reply)
    kinds, leftover = _words_of(reply, names)
    agreed = bool(set(kinds) & ({"permission", "yes", "none"} if kind == MIND else {"permission", "yes"}))
    if kind != MIND and not agreed:
        if _REPLY_FIRM_NO.search(reply):
            return DECLINES
        if kind == OKAY and _REPLY_NO.search(reply) and "heard" not in kinds:
            return DECLINES
    # A question mark is a leftover too: "yes?" is not a yes.
    if agreed and not leftover and _is_plain_yes(kinds, kind, reply):
        return AGREES
    if kind == MIND and not leftover:
        # A bare no is the polite answer to "do you mind?". A bare yes may not be.
        return UNSURE if agreed else UNCLEAR
    open_question = kind != TOLD and leftover.endswith("?")
    return UNSURE if open_question or "no" in kinds or _REPLY_OPEN.search(leftover) else UNCLEAR


def stays_on_recording(reply: str, names: frozenset[str]) -> bool:
    """
    Whether "is that okay?", asked straight after this reply, would still be
    about recording. "My son is here too" gives it something else to mean.
    """
    return (raises_recording(reply) or bool(re.match(r"(?:\w+,? )?(?:why|what for|how come)\b", reply))
            or not _words_of(_hear_grants(reply), names)[1])


def _is_plain_yes(kinds: list[str], kind: str, reply: str) -> bool:
    if "no" in kinds and "no" in kinds[min(kinds.index(k) for k in kinds if k in ("permission", "yes", "none")):]:
        return False  # the no came last
    if "no" in kinds and kind != MIND:
        # "No, that's fine" is said both ways. "No, I don't mind" is not.
        return _GRANTED in reply and not re.search(r"\b(?:yes|yeah|yep|sure)\b", reply)
    if "permission" in kinds or "none" in kinds and kind == MIND:
        return True
    # "Yes, I understand" after a flat statement is an acknowledgement, and a
    # bare yes to "do you mind?" is said by people who mean opposite things.
    return kind == OKAY or kind == TOLD and not set(kinds) & {"heard", "echo"}
