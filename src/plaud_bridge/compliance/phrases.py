"""
What the words around a recording announcement mean.

`consent.py` decides who said what to whom. This module reads the sentences, and
it is built on two rules that point in opposite directions:

* **Consent is an allowlist.** A reply agrees only when every word of it is one
  this module knows, and what it knows adds up to a plain yes. One leftover word
  and it is not consent. A new way of saying no can therefore never be read as a
  yes, only as something a person has to listen to. The question it answers is
  held to the same standard: made of known words, with nothing else in it that a
  yes could be about.
* **A refusal needs grammar, not vocabulary.** The negative has to govern the
  recording of this conversation ("I don't want you recording this"), or answer a
  question that asked to. "I don't think it recorded" has every word of a refusal
  in it and is not one.

What falls between the two is DOUBTFUL when it might be an objection. That
includes whatever is said to a request to record and cannot be read. It is never
dropped: see `gate.py` for who is told.

Everything here works on text that `normalise` has put into one form: lower
case, contractions spelled out whether or not the speech model wrote the
apostrophe. So a pattern says "do not" once and hears don't, dont and do not.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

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
    "til": "until", "whatcha": "what are you", "kinda": "kind of", "sorta": "sort of", "mister": "mr", "dunno": "do not know",
    "unrecorded": "not recorded", "nonrecorded": "not recorded", "untaped": "not recorded",
    "maam": "ma'am", "mam": "ma'am", "okie": "okay",
}
_REWRITES = [(re.compile(p), r) for p, r in [
    (r"[\u2018\u2019\u02bc`]", "'"),
    (r"\u2026|\.{2,}", ", "),
    (r"\b(?:uh-uh|n?uh[- ]uh-?uh|nuh[- ]uh|unh[- ]unh)\b", "no"),
    (r"\s*(?:--+|\u2014|\u2013)\s*", ", "),
    (r"-", " "),
    (r"[\"\u201c\u201d*()\[\]]", " "),
    (r"\bnon (?=(?:recorded|taped)\b)", "not "),
    (r"\bo\.k\.", "okay"),
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"\bi ain't got no (?=(?:problem|issue|objection)s?\b)", "i have no "),
    (r"\bi ain't\b", "i am not"),
    # "Nooo", "yesss". And "mr." does not end a sentence.
    (r"([a-z])\1{2,}", r"\1"),
    (r"\b(mr|mrs|ms|dr)\.", r"\1"),
    # Tape that measures or sticks, and the recorder a child practises.
    (r"\btape measure\b|\bmeasuring tape\b", "ruler"),
    (r"\b(?:scotch|duct|duck|masking|packing|electrical|sticky|red|ticker) tape\b", "glue"),
    (r"\b(play|plays|playing|practice|practise|practicing|practising) (the|my|your|his|her) recorder\b", r"\1 \2 flute"),
    # "The phone's recording": 's is a verb here, after a thing that records or is recorded.
    (r"\b(phone|recorder|call|line|app|mic|microphone|meeting|machine|laptop|computer|tablet|recording|tape)'s "
     r"(?=(?:being |just |now |still |only )?(?:recorded|recording|taped|taping|running|rolling|going|on|listening)\b)", r"\1 is "),
    (r"\bthis (call|line|meeting|conversation|one)'?s (?=(?:being )?recorded\b)", r"this \1 is "),
    (r"(^|\b(?:so|hey|okay|hi|and) )were (?=being (?:recorded|taped)\b)", r"\1we are "),
    (r"\b(?:tape|voice|audio|video) (?=record(?:ed|ing)?\b)", ""),
    (r"\b(i|we) not (?=(?:want|like|agree|consent)\b)", r"\1 do not "),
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
    # A poor line, or poor English, is not a poor opinion of being recorded.
    (r"\b((?:my|our|the|this|your) (?:\w+ )?(?:english|spanish|language|accent|hearing|ears|line|connection|signal|reception|service|wifi|internet|phone|sound|audio|speaker|headset|battery|memory)) (?:(?:is|was|are|has been) not|isnt|wasnt|arent) "
     r"(?:(?:so|very|too|that|really|all that|been|being|at all) )*(?:good|great|okay|fine|clear|strong|perfect|all right|working|the best)\b(?! (?:(?:with|for|to) (?:me|us|it|that|you)|to (?:be )?(?:record|tape)(?:ed|d)?|for (?:being )?(?:record|tap)(?:ing|ed))\b)", r"\1 is poor"),
    (r"\bill (?=(?:just |go ahead and )?(?:turn|switch|shut|stop|pass|record|be|probably|never|forget)\b)", "i will "),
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
    # A stutter, of one word or of two: "I I don't", "let me let me start".
    text = re.sub(r"\b(?!not?\b)([a-z']+)(?: \1\b)+", r"\1", text)
    return re.sub(r"\b(?!not\b)([a-z']+ (?!not\b)[a-z']+)(?: \1\b)+", r"\1", text)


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
# What people call each other in passing. Never a word that could answer anything.
_DEAR = (
    r"(?:(?:my )?(?:friend|dear|darling|love(?! (?:it|that|this|to)\b))|hon|honey|sweetheart|sweetie|babe|baby|son|dad|daddy|mom|mommy|mum|mama"
    r"|papa|grandma|grandpa|mate|pal|bud|buddy|bro|man|dude|boss|folks|guys|sir|ma'am|(?:mr|mrs|ms|dr|miss) \w+)"
)
# This conversation, whatever it is being called.
_TALK = (
    r"(?:(?:whole|entire|phone|video|zoom|sales|client|coaching|little|same|next|first|single) )*"
    r"(?:calls?|conversations?|meetings?|chats?|talks?|sessions?|discussions?|appointments?"
    r"|interviews?|consultations?|visits?|reviews?|role ?plays?|things?|stuff|voices?|names?"
    r"|fights?|arguments?|arguing|argue"
    r"|lessons?|trainings?|consults?|demos?|check ins?|huddles?|catch ups?|walkthroughs?|stor(?:y|ies)"
    r"|zooms?|lines?|ones?)"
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
_RECORDED = r"(?:recorded|taped|on tape|on camera|on (?:a|the|your|that) (?:little |stupid |silly )?(?:recording|tape|recorder))\b"
# Things that do the recording, when they are named instead of it.
_DEVICE = (
    r"(?:phone|machine|gadget|app|device|thing|box|microphone|mic|computer|laptop|tablet|recorder|note ?taker|yoke|contraption)"
)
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
    r"|address|expenses?|mileage|hours|news|playoffs|parade|wedding|speech|lecture|class|classes|posters?|box|boxes|paper|pictures?|package|hole|ankle|wrist|wires?|cables?|cords?|cardboard|envelopes?|pipes?|hoses?|signs?|banner|wall|floor|frame|seam|myself|himself|herself|themselves|itself)"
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
    if words[1:2] == ["time"]:  # "homework time" is an occasion, and people talk at it
        return False
    if det is None or det in ("this", "that", "these", "those"):
        return any(_IS_OTHER.match(w) for w in (words if det else words[:1]))
    return not any(_IS_TALK.match(w) for w in words) or bool(_IS_OTHER.match(words[0]))


def _finds(patterns: list[re.Pattern], text: str) -> bool:
    """Whether any pattern matches with this conversation as its object."""
    # From the space before the next word, whether or not the pattern took it.
    return any(not _something_else(text[m.end() - m.group(0).endswith(" "):])
               for rx in patterns for m in rx.finditer(text))


# ---- negatives that mean yes, and negatives that mean nothing --------------------

_YOU_RECORDING = (
    rf"(?:(?:you|us|me|this|that|it|the {_TALK}|this {_TALK}|my|our) )?(?:being |getting )?"
    rf"(?:{_RECORDING}|{_RECORDED}|(?:the|a) recording|(?:the|that|a|your) (?:little )?recorder(?: (?:on|going|running))?)(?: (?:it|{_THIS_TALK}))?"
)
_WITH_IT = rf"(?: with| to| about)?(?: (?:{_YOU_RECORDING}|that|this|it))?"
_IF_YOU_RECORD = rf"(?: if (?:you|we) {_RECORD}(?: (?:it|{_THIS_TALK}))?)"
# Spelled out: any "-ly" word would let "I hardly consent" through.
_LY = (
    r"(?: (?:really|honestly|actually|certainly|definitely|absolutely|totally|completely|fully|personally"
    r"|truly|gladly|happily|particularly|especially|necessarily))?"
)
_NOT_A_BIT = r"not (?:at all|in the slightest|in the least|one bit|a bit)"
_ONE_BIT = r"(?: at all| either| one bit| a bit| in the least| in the slightest)?"
_GRANT = re.compile(
    rf"\b(?:(?:(?:for me )?(?:it |that )?is )?no (?:problems?|issues?|objections?|worries|biggie|big deal|sweat|complaints?|concerns?|bother|trouble)"
    rf"(?: at all| here| whatsoever| either| from me| (?:from|on) (?:my|our) (?:side|end|part))*{_WITH_IT}"
    rf"|(?:it is |that is )?not (?:a|an) (?:problem|issue|big deal)(?: at all)?{_WITH_IT}"
    rf"|(?:i|we){_LY} (?:(?:do|would) not{_LY} have (?:a |any )|have not got (?:a |any )|(?:would )?have (?:got )?no |see no |do not see (?:a |any ))"
    rf"(?:problems?|issues?|objections?)(?: at all)?{_WITH_IT}"
    rf"|(?:i|we){_LY} (?:do|would|will) not{_LY} (?:mind|object){_ONE_BIT}(?:{_IF_YOU_RECORD}|{_WITH_IT}{_ONE_BIT})"
    # The same with the "I" or the "it" left out, as it is in speech.
    rf"|(?:(?<=^)|(?<=no )|(?<=no, )|(?<=[.!] ))do not mind{_ONE_BIT}{_WITH_IT}{_ONE_BIT}"
    rf"|(?:(?:it|that|this) )?(?:does|would|will) not{_LY} bother (?:me|us){_ONE_BIT}"
    rf"|(?:i|we) (?:can|do) not see (?:any reason )?why not"
    rf"|(?:i|we){_LY} do not{_LY} care{_IF_YOU_RECORD}"
    rf"|(?:(?:i am|we are) |(?<=^)|(?<=no, )|(?<=no ))not (?:against|opposed(?: to)?|bothered(?: by)?){_WITH_IT}"
    rf")\b"
)
_GRANTED = "permissiongiven"

# Clauses with a negative and the word "record" that are about whether a
# machine worked, not about whether anybody may.
_THING = rf"(?:it|this|that|he|she|they|we|i|you|the \w+|my \w+|your \w+|the {_TALK})"
_NOTHING_TO_DO_WITH_IT = [re.compile(p) for p in [
    r"\bthere (?:is|was|are|were|has been) (?:no|not (?:a|any)) (?!.*\ballowed)record\w*[^,.?!;]*",
    r"\bnot (?:a|an|the|my|your|his|her)(?: (?!of\b)\w+){0,2} recordings?\b",
    r"\b(?:how|the way) i \w+\b[^,.?!;]*",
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
    r"\bnobody (?:can|could|ever) (?:find|play|open|hear|listen)\b[^,.?!;]*",
    r"\b(?:not|never)(?: \w+)? (?:have|has|had|got|get|find|see|need|save|listen to|hear|play|open|watch)\b"
    r"(?! (?:you|this|me|us|my (?:permission|consent|okay))\b)[^,.?!;]*",
    r"\b(?:it|they|he|she|we|i|there|the \w+|the \w+ \w+)(?: (?:is|was|did|do|does|has|have|will|are|am|were"
    r"|had|would|can|could|should|may))+ (?:not|never)(?: (?:\w+ly|even|been|being|get|got|just|yet|be|have))*"
    r" (?:record\w*|taped|taping)\b",
    r"\b(?:we|i|they|he|she) never(?: \w+ly)? (?:record|recorded|tape|taped)\b",
    # Whoever did the recording is not the one objecting to it.
    r"\b(?:i|we)(?: already| just)? (?:recorded|taped) (?:it|that|them)\b",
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
    # my boss won't let me be recorded
    rf"\bnot {_ADVS}(?:let|allow|permit|want) (?:me|us) (?:to )?(?:{_BE} )?{_RECORDED}\b",
    # Not okay with you recording this, with nobody's name to it
    rf"(?:^|[.?!;,] )(?:(?:no|oh|um|uh|well|sorry|honestly|actually|look|and|but|so|really|yeah),? )*not {_ADVS}(?:okay|comfortable|happy|fine|cool|good|all right|thrilled|keen|willing|interested|down|up)"
    rf" {_GOVERNED}(?:(?!on camera\b){_RECORDED}(?! (?:as|at (?!all\b)|every|by (?:a|an|the|my)|all day|wherever|whenever)\b)|(?:you|anyone|anybody)(?: guys| all| just| keep| ever)? (?:{_RECORD}|{_RECORDING})(?! (?:\w+ )?(?:driving|mileage|trips?|speed|deeds?)\b))(?![^.?!;]*\?)",
    rf"(?:^|[.?!;,] )(?:(?:no|oh|um|uh|well|sorry|honestly|actually|look|and|but|so|really|yeah),? )*not {_ADVS}(?:okay|comfortable|happy|fine|cool|all right) (?:with |about )?{_RECORDING}(?=(?: {_THIS_TALK}| it)?{_END})(?![^.?!;]*\?)",
    # I don't think I should be recorded
    rf"\b(?:i|we) {_ADVS}(?:do|would) not {_ADVS}(?:think|believe|feel)(?: that| like)? (?:i|we|this|you) {_ADVS}(?:should|ought to|want to) {_GOVERNED}(?:{_RECORD}|{_RECORDS_US})\b",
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
    rf"(?:to|that you are|if you|for) (?:be |being )?(?:{_RECORD}|{_RECORDING}|{_RECORDED})(?=(?: (?:{_THIS_TALK}|my|our)\b)|{_END})",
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
    r"(?<!let me )(?<!i will )(?<!i can )(?<!going to )(?<!\bi )(?<!did you )(?<!should we )(?<!do we )(?<!did we )(?<!when we )(?<!before we )(?<!if we )(?<!after we )\b(?:stop|kill|end|cut|lose|skip|ditch|drop) (?:the|that|this|your) (?:recorder|recording|tape|tape recorder)\b",
    rf"(?<!not )(?<!i )(?<!i will )(?<!did you )\b(?:turn|switch|shut|put|leave|keep|take|power) (?:the|that|your|this|my|any) {_RECORDER} (?:off|away|down|out)\b",
    rf"(?<!not )(?<!i )(?<!i will )(?<!did you )\b(?:turn|switch|shut|leave|power) off (?:the|that|your|this) {_RECORDER}\b",
    rf"\b(?:can|could|let us|rather|prefer|prefer to|like to|want to|please|just) {_ADVS}(?:we |you |i )?{_ADVS}(?:do|talk|have|speak|go|chat|meet|continue|proceed|keep|discuss)"
    rf" (?:\w+ ){{0,3}}?without (?:the |a |any |you |us |it |me |being |your )*(?:{_RECORDING}|{_RECORDED}|recorder)\b",
    rf"(?:^|[,.?!;] ?|\b(?:absolutely|please|so|and|but|okay|says|said|(?:rule|policy|answer) is|want|definitely|then|just|sorry|hey|positively) )no (?:{_RECORDING}|recordings|recorder|recorders|tapes)\b",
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
    rf"(?<!not )\b(?:i|we) {_ADVS}(?:object|refuse|decline)(?: (?:to )?(?:that|this|it)| to (?:that|this|it|allow|consent|agree)\b.*)?{_END}",
    rf"\b(?:i|we) {_ADVS}(?:do|would) {_ADVS}mind(?: that| this| it)?{_OR_TAIL}",
]]

# Recording this conversation has come up.
_RAISED = [re.compile(p) for p in [
    rf"\b(?:is|are|am|be|been|being|was|were|you|i|we|keep|start|stop) {_ADVS}(?:being )?(?:{_RECORDING}|{_RECORDED})\b",
    rf"\b(?:{_RECORDING}|{_RECORD}) (?:{_THIS_TALK})\b",
    r"\b(?:recorder|recorded line|on tape|the recording|this recording|that recording|any recording)\b",
    rf"\b(?:i|we|you) (?:(?:can|could|may|would|will|want to|like to|going to|have to|need to|{_ADVERB}) ){{0,4}}{_RECORD}",
    rf"\bis (?:this|that|it|somebody|someone|anybody|anyone)(?: thing)? {_RECORDING}|\bwho is {_RECORDING}|\bis there an? (?:recording|recorder)\b",
    # With nobody named: "just recording so I don't forget", "recording is on".
    r"^(?:(?:just|hey|okay|so|hi|and|but|by the way|only|still) )*recording (?:so|now|today|here|because|for|helps?|lets|makes|saves|is on)\b",
    r"\b(?:hit|hitting|press|pressing|pressed|push|pushed) record\b|\bkeeps? (?:a|the) recording\b|\bsays? (?:that )?(?:it is |we are )?recording\b",
]]
# Weaker signs of it. A phone "taking notes", a "red light", and "is that thing
# on?" may be about this conversation and may be about an oven, so they are
# never enough to turn a remark into a refusal, only into a possible one.
_HINTED = re.compile(
    rf"\bis (?:that|this|your|the)(?: \w+){{1,2}} (?:recording|taping|listening)\b|\bis (?:that|this|your|the)(?: {_DEVICE})+ (?:still )?on\b"
    r"|^is (?:that|this|it) (?:still )?on\?|\bred light\b|\b(?:is|just|only) taking notes\b|\b(?:only|just) audio\b|\blistening to (?:me|us|this)\b"
    r"|\b(?:hear|hears|hearing) (?:it|this|us) but me\b"
)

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
    r"|\b(?:that|it) is a (?:hard |firm )?no\b(?! (?:problem|brainer))|\bthe answer is no\b"
    r"|\bwish you (?:would|had|would have) (?:asked|told|said|warned)\b"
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

# An order about the device, or about what it has caught. Said to a child or a
# television all day long, so it counts only just after recording came up, and
# then as a possible objection: "stop it" may still be about the dog.
_IT_THERE = rf"(?:it|that|this|them|(?:that|this|the|your)(?: \w+)? {_DEVICE})"
_PUT_BACK = (
    r"(?:(?:^|[,.?!;]) ?|\b(?:please|just|now|so|and|then|no|well|hey|wait|oh|kindly|(?:can|could|will|would) you|you (?:can|should|need to|have to|better)"
    rf"|{_DEAR}) )"
)
_ORDER = re.compile(
    rf"\b(?:want|like|prefer|need|rather have) {_IT_THERE} (?:off|gone|away|stopped|out)\b"
    rf"|{_PUT_BACK}(?:(?:stop|kill|quit|end|cut|drop|lose|ditch|close|delete|erase|destroy|wipe|trash|scrap|unplug|undo|cancel|pause|hide|un \w+) {_IT_THERE}"
    rf"|make {_IT_THERE} stop|(?:knock|cut) it (?:off|out)|get rid of {_IT_THERE}|take (?:{_IT_THERE}|me) (?:down|off|away|out)"
    rf"|(?:put|throw|stick) {_IT_THERE} (?:away|down|back|in \w+)|(?:turn|switch|shut) {_IT_THERE} off|(?:turn|switch|shut) off {_IT_THERE}"
    r"|(?:leave|keep|count) me out|(?:stop|off|do not)(?=\s*[.!,]|$))\b"
)
# The same thing said so that it needs nobody to have mentioned recording.
_UNPROMPTED = [re.compile(p) for p in [
    rf"\b(?:ask|tell|warn)\b[^,.?!;]{{0,15}} (?:before|if|first)\b[^,.?!;]{{0,10}} you (?:start )?(?:{_RECORD}|{_RECORDING}) (?:people|somebody|someone|me|us|anybody|anyone|this)\b",
    r"\b(?:delete|erase|trash|destroy|get rid of|take down) (?:that|the|this|any|every) (?:recording|(?:video|audio|clip|tape) (?:of|with) (?:me|us)\b)",
    rf"\b(?:nobody|no one) (?:records|tapes|gets to {_RECORD}|is {_RECORDING}) (?:me|us)\b|\b{_RECORDING} (?:me|us) without\b|\b(?:there is |we have )?no {_RECORDING} (?:in|at|allowed in) (?:this|my|our)\b",
    rf"\bif (?:you|we|this|it|that) (?:\w+ ){{0,4}}?(?:{_RECORD}|{_RECORDING}|{_RECORDED})(?! (?:the|a|an|my|his|her|their)\b)[^.?!;]{{0,40}}\b(?:leaving|done|over|gone|hang\w*|walking out)\b",
    rf"\b(?:if|as long as|only|unless)\b[^.?!;]{{0,20}}\b(?:not|no|stop) (?:being |getting )?(?:{_RECORDED}|{_RECORDING})(?! (?:the|a|an|my|his|her|their)\b)",
    r"\b(?:take|taken|taking|leave|left|cut|keep|kept) (?:\w+ ){0,3}?(?:out of|off) (?:the|that|this|your) recording\b",
    r"\b(?:that|the|this|your) recording (?:to be )?(?:destroyed|deleted|erased|wiped|gone)\b",
    # "I want you to erase this conversation." Nobody has to say it was recorded.
    r"\b(?:delete|erase|destroy|wipe|trash|scrap) (?:(?:everything|anything|all) (?:from|in|of|about) )?(?:this|our) (?:whole |entire )?"
    r"(?:conversation|call|talk|discussion)\b(?! (?:with|from|on|off|thread|history|log)\b)",
    r"\b(?:this|our) (?:whole |entire )?(?:conversation|call|talk|discussion) (?:to be )?(?:deleted|erased|destroyed|wiped|gone)\b",
    r"\bnot everything\b[^,.?!;]{0,25}\brecorded\b|\bdoes everything\b[^,.?!;]{0,25}\brecorded\b",
    r"\b(?:want|like|prefer|need) (?:the|that|your) (?:little )?recorder (?:off|gone|away)\b",
    r"\b(?:get|keep) (?:that|the|your|this) (?:microphone|mic|recorder) (?:out|away|off)\b",
    r"\b(?:delete|erase|destroy|wipe|trash) (?:everything |all )?(?:what|whatever|that|everything|anything) you (?:have )?(?:got|recorded|taped|caught)\b",
    rf"\b(?:not|never|hate|stop) (?:want |like |need |let |letting |having )?[^,.?!;]{{0,20}}\b{_DEVICE} (?:to )?(?:hear|hearing|listen|listening)\b",
    rf"\bif [^,.?!;]{{0,20}}\b{_DEVICE} is (?:\w+ )?(?:listening|recording|on(?! (?:hold|speaker|the)\b))\b[^.?!;]{{0,40}}\b(?:over|done|leaving|going|hanging up|not)\b",
    rf"\bif (?:you|we|this|it|that) (?:is|are) {_ADVS}(?:{_RECORDING}|{_RECORDED})(?: (?:this|me|us|it))?,? [^.?!;]{{0,30}}\b(?:not|nothing|over|done)\b",
    r"\bnot (?:want|need|like) (?:my|our) (?:voice|words) (?:on|in)\b",
    rf"\bnot (?:going to )?(?:talk|talking|speak|speaking|say|saying|do|doing|discuss|discussing|have|having)\b[^,.?!;]{{0,25}}\b(?:with|while) {_IT_THERE} (?:is )?(?:on|here|running|going|there)\b",
    r"\b(?:not|never|without|nobody)\b[^,.?!;]{0,20}\bmy (?:\w+ )?\w+ (?:on|in) (?:your|that) (?:little |stupid )?(?:tape|recorder|machine|recording)\b",
]]
# Discomfort, in answer to being told.
_UNEASY = re.compile(
    r"^(?:(?:oh|well|okay|um|uh|hmm),? )*(?:then|in that case|if so|if (?:it|that) is(?: so)?)\b|\b(?:another|some other) time\b|\bcall (?:me|you) back\b|\buneasy\b"
    r"|\b(?:opt|want) out\b|\bsay no\b|\bdid i (?:say|agree|tell|sign)\b|\bwho (?:said|says|told)\b|\bdo not (?:have|recall|remember) (?:my|agreeing|saying)\b"
    r"|\b(?:creepy|creeps?|creeped|weird|nervous|uncomfortable|not cool|illegal|legal|against the law|not allowed|privacy|invasive|intrusive|sneaky|spying|spy|wiretap\w*|bugged|surveillance"
    r"|not a fan|hate|not love|not trust|(?:kidding|joking) me|be (?:kidding|joking)|let you do (?:that|this|it)|not sign up|seriously|unbelievable|(?:we|i) (?:are|am) (?:done(?: here| talking)?|out(?: of here)?)|between (?:us|you and me|ourselves)|pen and paper"
    r"|(?:i am|i will|going to|like to|want to|have to) (?:hang|hanging|end|leave|leaving))\b"
)
# "You always record me and I hate it."
_YOU_RECORD_US = re.compile(rf"\byou\b[^.?!;]{{0,30}} (?:{_RECORD}|{_RECORDING}|{_RECORDED}) (?:me|us|this|everything)\b")
# "Wait, what?" on being told. A clear yes from the same person settles it.
_SURPRISED = re.compile(
    r"^(?:(?:oh|well|okay|um|uh|hmm|sorry),? )*(?:wait|whoa|hold on|excuse me|pardon|what|since when|why|you are|it is|huh|we are|am i|are we|really|seriously)\b[^.?]{0,25}\?"
)
_ALARM = re.compile(r"^oh,? (?:my )?(?:god,? )?no\b")
# A recording that is listened to is an old one, and nobody is objecting to it now.
_PLAYED_BACK = re.compile(
    r"\b(?:listen|listened|listening|over|hear|heard|play|played|watch|watched|review|reviewed|through)(?: back)?(?: to)? (?:the|that|this|your|my|our) recording\b"
)
# Somebody else's recording, or somebody else's words, told as a story.
_BACK_THEN = r"(?:last (?:week|month|year|time|night|summer|winter)|yesterday|the other day|(?:years|months|weeks|days|\w+ (?:years|months|weeks|days)) ago|one time|used to|back (?:when|in|then))"
_NOT_YOU = rf"(?!(?:you|your|the|this|that|him|her|them)\b)(?!(?:\w+ )?{_DEVICE}\b)"
# As far as the speaker's own part in it: "..., but I don't want to be recorded."
_UNTIL_ME = r"(?:(?!,? (?:and|but|so) (?:i|we|please)\b)[^.?!;])*"
_STORY = [re.compile(p) for p in [
    rf"\b(?:the|a|this|that|some|one) (?:\w+ )?\w+ (?:goes|went|was like|is like|is all),? (?:i|we|no|do not|you)\b{_UNTIL_ME}",
    rf"\b(?:my|his|her|their|the|this|some|one) {_NOT_YOU}(?:\w+ ){{1,2}}(?:used to (?:secretly )?(?:record|tape)|(?:secretly |once |always )?(?:recorded|taped)) (?:me|us|him|her|them)\b[^,.?!;]*",
    rf"\b{_BACK_THEN},? (?:\w+ )?i (?:told|asked|warned|begged|said to) {_NOT_YOU}(?:\w+ ){{1,3}}(?:that )?(?:i did not|i would not|i was not|not to|to not|to stop)\b{_UNTIL_ME}",
    rf"\bi (?:told|asked|warned|begged|said to) {_NOT_YOU}(?:\w+ ){{1,3}}(?:that )?(?:i did not|i would not|i was not|not to|to not|to stop)\b[^.?!;]*\b{_BACK_THEN}\b{_UNTIL_ME}",
]]
# "It's not that I mind being recorded." Said about an objection, and not to make one.
# Only as far as the clause goes: "it's not that I don't trust you, I just don't want to
# be recorded" is a refusal, and so is the same thing said the other way round.
_NOT_AS_SUCH = re.compile(
    r"\bnot (?:that|saying|because) (?:i|we)\b.*?"
    r"(?=[,.?!;:]|\b(?:but|and|so|just|because|please|only|it is)\b|\b(?:i|we) (?:do|would|will|am|are|can|have|really|honestly|prefer|refuse)\b|$)"
)

# Talk about what to do when a client objects is the subject of a coaching session,
# and has every word of an objection in it. Nobody in it is objecting to this
# recording, but nobody can be certain of that either, so it is only ever a doubt.
_A_CLIENT = (
    r"(?:(?:clients|customers|prospects|callers|buyers|people|folks|somebody|someone|anybody|anyone)"
    r"|(?:(?:a|an|the|one|another|some|any|every|each|that|this|most|many|your|our|my|his|her|last|next|first|new|old|other) )+"
    r"(?:\w+ )?(?:clients?|customers?|prospects?|callers?|buyers?|person|people|folks|guys?|lady|ladies|woman|man|gentleman|couple|lead))"
)
_SAYS = r"(?:say|says|said|saying|tell|tells|told|ask|asks|asked|goes|went|go|is like|was like|is all)"
_THEM = rf"(?:he|she|they|{_A_CLIENT})"
_THIRD_PARTY = re.compile(rf"\b(?:them|they|their|he|she|{_A_CLIENT})\b")
_HYPOTHETICAL = re.compile(rf"\b(?:if|when|whenever|once|suppose|imagine|pretend|let us say) {_THEM}\b")
_ONE_OF_US = re.compile(r"\b(?:i|we|me|us|my|our|this|here)\b")
_IN_GENERAL = re.compile(
    rf"\b(?:if|when|whenever|unless|once|always|suppose|imagine|pretend|never {_RECORD})\b|^(?:(?:so|and|just|but|you) )*do not {_RECORD}"
)
_SECOND_HAND = [re.compile(p) for p in [
    # "Some clients will say, please don't record this." "A woman I called last week said no recording."
    rf"\b{_A_CLIENT} (?:\w+ ){{0,5}}?{_SAYS}\b",
    r"\bif the answer is\b|\b(?:the|an|every|common|usual) (?:objection|pushback|line) (?:\w+ )?(?:is|was)\b|\bthe (?:\w+ )?rule (?:\w+ )?(?:is|was)\b",
    # "If they say don't record me", "let's say he says turn that off"
    rf"\b(?:if|when|where|whenever|once|suppose|imagine|pretend|let us say|say) {_THEM} (?:\w+ ){{0,2}}?{_SAYS}\b",
    r"\b(?:he|she|they) (?:\w+ )?(?:go|goes|went|is like|was like|is all|says is|said is)\b",
    # "He asked me not to record the call, so I didn't." Not "record this", which is now.
    rf"\b(?:he|she|they) (?:\w+ )?(?:asked|told|begged) (?:me|us|him|her|them|his|the \w+)\b(?!.*\b(?:{_RECORD}|{_RECORDING}) (?:this|us|me)\b)",
    r"\b(?:he|she|they) (?:\w+ )?(?:said|told (?:me|us)|mentioned)(?: that)? (?:he|she|they) (?:did|would|was|were|had|could|never)\b",
    # "Mrs. Alvarez asked me not to record", "my manager told us never to record": whoever is told that has the recorder.
    rf"\b(?!(?:i|we|you)\b)\w+ (?:asked|told|begged|warned|asks|tells) (?:me|us|him|her|them)(?: please)? (?:not|never) to {_RECORD}(?! (?:this|us|me)\b)",
    # "He didn't want the call recorded so I turned it off": over, and dealt with.
    r"\b(?!(?:i|we|you)\b)\w+ did not want\b(?!.*\b(?:this|us|me)\b).*\b(?:so|and|then) (?:i|we) (?:\w+ed|wrote|took|shut|put|cut|did|never)\b",
    r"^(?:(?:so|and|just|then|always) )*(?:tell|let|remind|warn) (?:them|clients|customers|people|callers|prospects)\b",
]]
# "Legal told us never to record without consent." Somebody the speaker answers to:
# second hand when it is about the calls they make, and their own no when it is not.
_BY_THE_BOOK = re.compile(
    r"\b(?:manual|handbook|policy|law|rules?|book|script|training|compliance|legal|manager|boss|company|trainer|coach|teacher) (?:\w+ )?"
    rf"{_SAYS}\b(?!.*\b(?:{_RECORD}|{_RECORDING}) (?:this|us|me)\b)(?=.*\b(?:calls|clients|customers|prospects|callers|them|without)\b)"
)
# An example of what somebody might say, in their words: "they say, I don't want to be
# recorded". Only what one person cannot say about another. "My boss says I'm not
# allowed to be recorded" has the same shape and is the speaker's own refusal.
_NOT_THE_SPEAKER = r"(?:(?!(?:i|we|my|our|me|us)\b)\w+ )"
_QUOTED = re.compile(
    rf"(?:\b{_THEM} {_NOT_THE_SPEAKER}{{0,3}}?{_SAYS}(?: (?:to )?(?:me|us|you|him|her|them))?(?: (?:that|like|things like|something like|is))?"
    r"|\b(?:objection|pushback|line)(?: \w+)? (?:is|was)(?: \w+)?|\bif the answer is),? (?:(?:oh|hey|no|well|look|wait|actually|honestly|please|sorry),? )*"
    r"(?:(?:i|we) (?:(?:really |just |would |do |did |will |honestly )*(?:not (?:want|like|consent|agree|feel)|rather|prefer|refuse|object)|never (?:agreed|consented|said)|am not (?:comfortable|okay|happy))"
    r"|do not|stop|turn|no recording)\b(?:(?!,? (?:and|but|so|because) (?:i|we|please)\b)[^,.?!;])*"
)
# A refusal in the first person. Whatever else is in the sentence, and whoever it
# gives as the reason, the person who does not want to be recorded is the one speaking.
_MY_OWN = [re.compile(p) for p in [
    rf"\b(?:i|we) {_ADVS}(?:{_NOT}|(?:should|may|must|might|shall|need|dare) {_ADVS}not) (?:\w+ ){{0,6}}?(?:{_RECORDED}|{_AGENT} (?:{_RECORD}|{_RECORDING}))",
    rf"\b(?:i|we) {_ADVS}(?:(?:do|will|would|must|have to) )?{_ADVS}(?:refuse|decline|object|oppose|mind|forbid)\b[^.?!;]{{0,40}}\b(?:{_RECORDED}|{_RECORDING}|{_RECORD})",
    rf"\b(?:i|we) (?:would )?{_ADVS}(?:rather|prefer)\b[^.?!;]{{0,40}}\bnot\b[^.?!;]{{0,30}}\b(?:{_RECORDED}|{_RECORDING}|{_RECORD})",
    rf"\bnot {_ADVS}(?:let|allow|permit|want) (?:me|us) (?:to )?(?:{_BE} )?{_RECORDED}\b",
    rf"\b(?:stop|quit) {_RECORDING} (?:me|us)\b|\b(?:do not|never) {_RECORD} (?:me|us)\b",
    rf"\b(?:my|our) {_PERMISSION}\b",
]]
# "She told me you record, please stop recording." An order of the speaker's own.
_AND_STOP = re.compile(
    rf"(?:^|, |\b(?:so|and|but|please) )(?:(?:please|just|can you|could you|will you|would you),? )*(?:(?:do not|never) {_RECORD}|(?:stop|quit) {_RECORDING}|(?:turn|switch|shut) (?:the|that|your) {_RECORDER} off)\b"
)
# What the speaker adds in their own name: "... and I don't want to be recorded either."
_IN_MY_OWN_NAME = re.compile(r"\b(?:so|and|but)\b,? (?=(?:please|(?:i|we) (?:\w+ )?(?:do|will|would|am|are|can|object|refuse))\b)")
_SO_STOP = re.compile(r"\bso,? (?=(?:please |just |can you |could you )*(?:turn|stop|switch|shut|do not)\b)")
# "Did the doorbell stop recording?" It is a question about a machine.
_DID_IT_STOP = re.compile(rf"\b(?:did|does|when|why) (?!(?:you|we|i)\b)(?:\w+ ){{1,3}}stop {_RECORDING}[^.!]*\?")
# A register, not a recorder: "I won't be recorded as absent, will I?" Named one by
# one, because "recorded as my job forbids it" is a reason and not an entry.
_FILED_AS = re.compile(
    r"\brecorded as (?:(?:a|an|being|having|either) )*(?:absent|absence|present|late|tardy|sick|missing|excused|unexcused|no show|paid|unpaid|sold|single|married|divorced"
    r"|income|expenses?|loss|profit|sale|gift|resident|deceased|male|female)\b"
)


# Somebody else's rule, given as the answer to "is it okay if I record this?". Nothing
# about the recording has to be in it: "my lawyer won't let me" is the whole of a no.
_IT_OR_ME = (
    rf"(?:{_THIS_TALK}|it|{_IT_THERE}|me|us|(?:any |the |your |my |our )?(?:{_RECORDING}|recordings?|recorders?)|(?:me |us |you |anyone |anybody |people |calls |{_THIS_TALK} )?(?:to )?(?:be |being |get |getting )?"
    rf"(?:{_RECORDED}|{_RECORD}|{_RECORDING}))"
)
_TO_BE = (
    rf"(?:(?:to|from) (?:let (?:you|anyone|anybody|people) |allow |agree to |consent to |do |have |permit |accept )*(?:be |being |get |getting |having )?"
    rf"(?:any |a |{_THIS_TALK} )?(?:{_RECORDED}|{_RECORD}|{_RECORDING}|it|that|this|so)\b|(?:to|from)(?: (?:do|doing) (?:it|that|this|so))?{_END}|{_END})"
)
_A_RULE = [re.compile(p) for p in [
    # I'm not supposed to be recorded, we aren't allowed, I'm forbidden from it
    rf"\bnot {_ADVS}(?:supposed|allowed|permitted|meant|authorized|cleared|able|free)(?: {_TO_BE}|{_END})",
    rf"\b(?:forbidden|prohibited|banned|barred|prevented|stopped)(?: me| us)?(?: {_TO_BE}|{_END})",
    # my boss won't let me, our policy doesn't allow it, none of us want this recorded
    rf"\b(?:not|never|nobody|none of (?:us|them)|no one)\b(?: \w+){{0,4}}? (?:let|lets|allow|allows|allowed|permit|permits|want|wants|like|likes|approve of|authorize|consent to|consents to|agree to|agrees to|agreed to)"
    rf" {_IT_OR_ME}(?:{_END}| (?:be |being )?(?:{_RECORDED}|{_RECORD}|{_RECORDING}))",
    rf"\b(?:none|neither|nobody|no one)(?: of us| here)?(?: \w+){{0,3}}? (?:let|allow|want|wants|like|likes|agree to|agrees to|agreed to|consent to|okay with|comfortable with|happy with|happy about|fine with)"
    rf" {_IT_OR_ME}(?:{_END}| (?:be |being )?(?:{_RECORDED}|{_RECORD}|{_RECORDING}))",
    rf"\b(?:prohibits?|forbids?|bans?|disallows?|bars?|prevents?) (?:(?:us|me|you|anyone|staff|employees) (?:from )?)?{_IT_OR_ME}",
    rf"\b(?:{_IT_THERE}|{_RECORDING}|recordings) is (?:{_ADV}){{0,2}}(?:against|not in line with) (?:(?:the|our|my|company|their|office|firm) )*(?:rules?|polic(?:y|ies)|law|contract|orders)\b|\bagainst (?:our|my|company) (?:\w+ )?(?:rules?|polic(?:y|ies)|contract)\b",
    # my attorney advised me not to, we are under orders not to
    r"\b(?:advised|told|asked|instructed|warned|ordered|advises|tells|says|said|orders|instructions|policy|is|was)(?: (?:me|us))? (?:not|never) to (?:let (?:you|anyone|anybody|people) |allow |agree to |consent to |have |permit |accept |do )*"
    rf"(?:(?:be |being |get )?(?:{_RECORDED}|{_RECORD}|{_RECORDING})|(?:it|that|this){_END}|{_THIS_TALK} (?:be |being )?{_RECORDED})|\badvised(?: (?:me|us))? against (?:{_IT_THERE}|being {_RECORDED}|{_RECORDING}|{_THIS_TALK} being {_RECORDED})",
    rf"\b(?:advised|told|asked|instructed|warned|ordered)(?: (?:me|us))? (?:(?:not|never) to{_END}|to (?:say no|refuse|decline|object)\b)",
    rf"\b(?:so|then),? (?:it is )?(?:a )?no{_END}",
]]
# "I don't see why my boss wouldn't allow it." The one shape that turns it round.
_NO_RULE = re.compile(r"\b(?:see|know|think of) (?:any reason )?why\b|\bno reason\b|\bnot like\b|\b(?:nobody|no one|not|never) (?:has )?(?:ever )?(?:say|said|says|told)\b")


def _forbids(sentence: str) -> bool:
    """Whether a reply says that something or somebody does not allow the speaker to be recorded."""
    sentence = _NOT_AS_SUCH.sub(" ", _FILED_AS.sub(" ", _QUOTED.sub(" ", sentence)))
    return not (_HYPOTHETICAL.search(sentence) or _NO_RULE.search(sentence)) and any(rx.search(sentence) for rx in _A_RULE)


def _still_refuses(text: str) -> bool:
    return _imperative(text) or _finds(_REFUSE, text)


def _own_refusal(sentence: str) -> bool:
    """Whether the speaker says in the first person that they are not to be recorded."""
    return any(rx.search(_QUOTED.sub(" ", sentence)) for rx in _MY_OWN)


def _second_hand(sentence: str, direct: bool = False) -> bool:
    """
    Whether an objection in this sentence is somebody else's, or only an example of one.

    Never when any part of it is the speaker's own: a doubt can be released in the app
    and a refusal cannot. `direct` is a sentence said straight back to the owner's
    question or announcement. "My manager said no recording" is an answer there, so
    only a plain example ("if they say no, I turn it off") is second hand.
    """
    if _FILED_AS.search(sentence):
        return not _still_refuses(_FILED_AS.sub(" ", sentence))
    if _own_refusal(sentence):
        return False
    general = bool(_IN_GENERAL.search(sentence))
    if direct and not _QUOTED.search(sentence) and not _HYPOTHETICAL.search(sentence):
        return False
    told = _BY_THE_BOOK.search(sentence) or any(rx.search(sentence) for rx in _SECOND_HAND)
    if not told and not (general and _THIRD_PARTY.search(sentence) and not _ONE_OF_US.search(sentence)):
        return False
    if not general and _AND_STOP.search(_QUOTED.sub(" ", sentence)):
        return False
    rest = _IN_MY_OWN_NAME.split(sentence)[1:] + ([] if general else _SO_STOP.split(sentence)[1:])
    return not any(_still_refuses(r) or any(rx.search(r) for rx in _REFUSE_ONCE_RAISED) for r in rest)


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


def objection(text: str, raised: bool, by_owner: bool = False, direct: bool = False) -> str:
    """
    Whether this turn says, or may say, "do not record this".

    `raised` is whether recording this conversation came up in this turn or just
    before it. `direct` is whether it is said straight back to the owner's question or
    announcement: see `_second_hand`. `by_owner` narrows what counts: the person holding the recorder
    says "record" all day, announces, and offers people a way out, and none of
    that is an objection to it.
    """
    text = _GRANT.sub(_GRANTED, text)
    for rx in _STORY:
        text = rx.sub(" ", text)
    maybe = here = False
    for sentence in sentences(text):
        if by_owner and _OFFER.search(sentence) or _only_offers(sentence, raised, by_owner):
            here = raises_recording(sentence)
            continue
        said_not_to = _imperative(sentence) or _finds(_REFUSE, _DID_IT_STOP.sub(" ", sentence))
        second_hand = _second_hand(sentence, direct)
        if said_not_to and not second_hand and _still_refuses(_NOT_AS_SUCH.sub(" ", _DID_IT_STOP.sub(" ", sentence))):
            return REFUSED
        if direct and _forbids(sentence):
            return REFUSED
        maybe = maybe or said_not_to
        if by_owner:
            maybe = maybe or bool(
                raised and _STANDING_DOWN.search(sentence) and not _LATER.search(sentence))
        elif raised and any(rx.search(sentence) for rx in _REFUSE_ONCE_RAISED) or here and any(
                rx.search(sentence) for rx in _REPLY_OBJECTS):
            # "Are you recording? I'd rather you didn't."
            if not second_hand:
                return REFUSED
            maybe = True
        elif (_may_object(sentence) or raised and _CAUGHT_OUT.search(sentence)
              or any(rx.search(sentence) for rx in _UNPROMPTED)):
            maybe = True
        here = raises_recording(sentence)
    return DOUBTFUL if maybe else NOTHING


# "Turn that off" as the whole of what somebody says, with nothing said that "that" could be. On a recording, the
# recorder is the thing in the room nobody has to name.
_SWITCH_IT_OFF = re.compile(
    rf"(?:(?:hey|please|okay|no|wait|now|just|{_DEAR})[,.!]? )*(?:(?:can|could|will|would) you (?:please |just )?)?"
    r"(?:(?:turn|switch|shut) (?:that|this)(?: (?:stupid |damn |little )?(?:thing|device|gadget|app|machine|phone))? off"
    r"|put (?:that|this) (?:stupid |damn |little )?(?:thing|gadget|machine) (?:away|down)"
    rf"|(?:turn|switch|shut) off (?:that|this)(?: (?:thing|device|gadget|machine))?)(?:,? (?:please|now|for a \w+|while we \w+|{_DEAR}))*\s*[.!?]*"
)
_APPLIANCE = re.compile(
    r"\b(?:tv|television|telly|lights?|lamp|oven|stove|burner|fan|heat\w*|music|radio|games?|gaming|ipad|xbox|playstation|nintendo|switch"
    r"|cartoons?|shows?|movies?|videos?|youtube|netflix|alarm|water|faucet|tap|hose|shower|dryer|washer|dishwasher|blender|microwave|vacuum|mower|kettle|toaster|stereo|boiler|grill|hob|car"
    r"|engine|truck|siren|noise|noisy|loud|louder|volume|speakers?|song|computer|air conditioner|screen|notifications?|ringer)\b"
)


def pushes_back(text: str, before: str, after: str = "") -> bool:
    """
    Whether this turn may be objecting to a recording that has just come up,
    in words that only mean that because it has. `before` is what the last
    speaker said.

    This is the net under everything else: it does not matter whether the
    sentence before was understood as a question, only that recording is what it
    ended on. `after` is what is said next, which can give "that" a
    name: "the oven?" "That makes me nervous" and "leave me out of it" are said to be
    heard, and silence is the wrong thing to do with them.
    """
    text = _GRANT.sub(_GRANTED, text)
    before = _PLAYED_BACK.sub(" ", before)
    told = raises_recording(last_sentence(before))
    if told and any(rx.search(text) for rx in _REPLY_OBJECTS):
        return True
    if told and not before.endswith("?") and re.search(r"\bnot me\b", text):
        return True
    mentioned = raises_recording(before) or raises_recording(text) or bool(_HINTED.search(before))
    if _SWITCH_IT_OFF.fullmatch(text) and not _APPLIANCE.search(f"{before} {after}"):
        return True
    hinted = False  # by this speaker: "Is your phone listening to us? I don't like that."
    asked = False  # by this speaker, a sentence ago: "This is being recorded? Oh no."
    for sentence in sentences(text):
        order = _ORDER.search(sentence)
        if (told or hinted or _YOU_RECORD_US.search(sentence)) and _UNEASY.search(sentence) or hinted and any(
                rx.search(sentence) for rx in _REPLY_OBJECTS) or order and (mentioned or "record" in order.group(0)):
            return True
        if asked and _ALARM.search(sentence):
            return True
        asked = sentence.endswith("?") and raises_recording(sentence)
        told = told or raises_recording(_PLAYED_BACK.sub(" ", sentence))
        hinted = hinted or bool(_HINTED.search(sentence)) and not _APPLIANCE.search(_HINTED.sub(" ", text))
        mentioned = mentioned or told or hinted
    return False


# ---- offering to stop ---------------------------------------------------------------
#
# "Do you want me to turn it off?" "Yes please." The one question about recording
# whose yes is an objection, and it is a natural thing for a considerate person to
# ask. It is matched to the end of the sentence, so "stop recording the game" and
# "turn it off at eight" are not it.
_WOULD_YOU_LIKE = (
    rf"(?:(?:do|would|did|will) (?:you|everyone|everybody|anyone|anybody)(?: all| guys| both)? {_ADVS}(?:want|like|prefer|need|rather)(?: it)?(?! to\b)|(?:^|(?<=[,.] ))want(?= me| us| it| the)"
    r"|(?:should|shall) (?:i|we)|(?:is (?:it|that)|(?:would|will) (?:it|that) (?:be|feel)) (?:better|easier|nicer|more comfortable)(?: for you)?"
    r"|(?:would|will|do) you (?:be |feel )?(?:more comfortable|better|happier|easier)|(?:i|we) (?:can|could|will|would)|(?:i|we) (?:would|will) be (?:happy|glad) to"
    r"|(?:i|we) (?:am|are) (?:happy|glad|willing|fine|okay) to|(?:i|we) do not mind)"
    r"(?: (?:if|that|me|us|i|we|to|did|do|just|always|also|certainly|definitely|gladly|easily|go ahead and))*"
)
_STOPS = r"(?:stop|quit|pause|end|cut|skip|kill|delete|erase|cancel)(?:p?ed|d|ping|ing)?"
_SWITCHES = r"(?:turn|switch|shut)(?:ed|ing)?"
_STOP_RECORDING = (
    rf"(?:{_STOPS} (?:(?:the|this|that|my) )?(?:{_RECORDING}|{_RECORDER})(?: {_THIS_TALK})?|{_SWITCHES} off (?:the|this|that|my) {_RECORDER}"
    rf"|(?:{_SWITCHES}|put|leave|keep|take) (?:the|this|that|my) {_RECORDER} (?:off|away|down|out)"
    rf"|not (?:be )?(?:{_RECORD}|{_RECORDING})(?: {_THIS_TALK})?"
    rf"|(?:the|this|that|my) {_RECORDER} (?:to be )?(?:off|stopped|turned off|gone|away|deleted)"
    rf"|(?:(?:do|did|have|had|talk|go|continue|meet|chat)(?: (?:this|it|that))?|this|it|that) without (?:the |a |this |any )?(?:{_RECORDING}|{_RECORDER}|{_RECORD}))"
)
_STOP_THAT = (
    rf"(?:{_STOPS}(?: {_IT_THERE})?|{_SWITCHES} {_IT_THERE} (?:off|down)|{_SWITCHES} off {_IT_THERE}|(?:put|leave|keep|take) {_IT_THERE} (?:off|away|down|out)"
    rf"|not(?: do (?:that|this|it|so))?|{_IT_THERE} (?:to be )?(?:off|stopped|turned off|gone|away))"
)
_IF_YOU_LIKE = (
    rf"(?:,? (?:now|then|for you|please|instead|right now|any ?time|for (?:this|today|now)|{_DEAR}|at any (?:time|point)"
    r"|if (?:(?:you|that|it|this)\b[^,.?!;]{0,45}|not)|(?:or not|okay|all right)))*\s*[.?!]*\s*$"
)
_OFFERS_NAMED = re.compile(rf"(?:^|[ ,]){_WOULD_YOU_LIKE} {_STOP_RECORDING}{_IF_YOU_LIKE}")
_OFFERS_THAT = re.compile(
    rf"(?:^|[ ,]){_WOULD_YOU_LIKE} {_STOP_THAT}{_IF_YOU_LIKE}"
    rf"|\b(?:do|would) (?:you|anyone|anybody|either of you) {_ADVS}object(?: to (?:that|this|it))?\s*\?\s*$"
)
# "I can stop recording. Would you like that?"
_LIKE_THAT = re.compile(
    r"^(?:(?:so|and),? )?(?:(?:do|would|should) (?:you|i|we)(?: (?:like|prefer|want|rather))?(?: (?:that|this|it|me to))?|would that (?:be better|help))\s*\?$"
)


def _offer_in(sentence: str) -> str:
    """REFUSED when a yes to this sentence objects to the recording, DOUBTFUL when it may."""
    if _OFFERS_NAMED.search(sentence):
        return REFUSED
    return DOUBTFUL if _OFFERS_THAT.search(sentence) else NOTHING


def _only_offers(sentence: str, raised: bool, by_owner: bool) -> bool:
    """Whether a sentence offers to stop, rather than asking for it or giving in to it."""
    if not _offer_in(sentence):
        return False
    if by_owner:
        return not (raised and _STANDING_DOWN.search(sentence) and not _LATER.search(sentence))
    # "We can talk without the recorder" is an offer from the person who has one.
    return "if you" in sentence or not re.search(r"\b(?:i|we) (?:can|could|will|would|do|am|are)\b", sentence)


def offers_to_stop(text: str, before: str = "") -> str:
    """
    What a yes to this turn would be, if the turn ends by offering not to record.

    REFUSED when the offer names the recording. DOUBTFUL when it says "turn it
    off" and recording has just come up, here or in `before`, and nothing else
    that is switched off has.
    """
    said = sentences(text)
    at = next((i for i in range(len(said) - 1, -1, -1) if _offer_in(said[i])), None)
    if at is None:
        return NOTHING
    offer, after = _offer_in(said[at]), said[at + 1:]
    if any(s.endswith("?") and not _LIKE_THAT.search(s) for s in after):
        return NOTHING  # they went on to ask something else
    if offer == REFUSED:
        return DOUBTFUL if any(not _LIKE_THAT.search(s) for s in after) else REFUSED
    around = [*sentences(before), *said]
    # Without the verb, which is also the name of a games console.
    other = " ".join(re.sub(r"\bswitch (?=it|that|this|off)", "turn ", s) for s in around if not raises_recording(s))
    return offer if any(map(raises_recording, around)) and not _APPLIANCE.search(other) else NOTHING


_PLEASE_DO = re.compile(
    r"\bif (?:you (?:do|would) not mind|it is not (?:a problem|too much(?: trouble)?)|(?:that|it) is (?:okay|all right|fine)|you (?:could|would|can))\b"
)
_YES_STOP = (
    r"(?:yes|yeah|yep|sure|please do(?: (?:that|it|so))?|please|definitely|absolutely|of course|certainly|i (?:would|do)(?: (?:really )?(?:like|prefer|appreciate|love|want) (?:that|it|you to))?"
    r"|(?:it|that) would(?: be (?:better|great|good|nice|easier|best|lovely|perfect|wonderful|helpful))?|do (?:that|it)|stop(?: (?:it|that))?|(?:turn|switch|shut) (?:it|that) off"
    r"|i think (?:so|you should|that would be (?:best|better))|you should)"
)
_PLAIN_STOP = re.compile(
    rf"(?:(?:{_YES_STOP}|{_DEAR}|oh|um|uh|well|actually|honestly|thanks|thank you|very much|for now|right now|now|then|okay|go ahead)[\s,.!]+)*"
    rf"{_YES_STOP}(?:[\s,.!]+(?:{_YES_STOP}|{_DEAR}|actually|honestly|thanks|thank you|very much|for now|right now|now|then|okay|go ahead))*[\s.!]*"
)
# "Please do" is a yes to an offer. "Yes, that's fine" may be one, or may mean carry on.
_KEEP_GOING = re.compile(rf"\b(?:you are|i am|we are|all|everything is) {_ADVS}(?:fine|okay|all right|good|cool)\b|{_GRANTED}")
_SAID_YES = re.compile(r"(?:(?:oh|um|uh|well|okay|actually),? )*(?:yes|yeah|yep|sure|please|definitely|absolutely|of course|certainly)\b")
_CARRY_ON = re.compile(
    rf"\b(?:leave|keep) (?:(?:it|that|the {_RECORDER}) )?(?:on|going|running|rolling|{_RECORDING})\b|\bcarry on\b"
    rf"|\bleave (?:it|that|the {_RECORDER})(?: be| alone)?(?=\s*(?:$|[,.!]))|\b(?:go ahead and|you can|you may|happy to) (?:keep )?(?:{_RECORD}|{_RECORDING})\b|\b(?:record|recording) is (?:fine|okay|good)\b"
)
_LEAVE_IT = re.compile(rf"\b(?:no|not|nope|never)\b|{_CARRY_ON.pattern}")
_ONLY_NOISE = re.compile(rf"(?:(?:oh|um+|uh+|hmm+|well|so|{_DEAR}|thanks|thank you|hi|hello|hey|what|sorry|pardon)[\s,.!?]*)+")


def yes_or_no(reply: str) -> bool:
    """Whether a reply opens with a yes or with a no."""
    return bool(_SAID_YES.match(reply) or _REPLY_NO.match(reply))


def says_no(reply: str) -> bool:
    """Whether a reply opens with a no."""
    return bool(_REPLY_NO.match(reply))


def says_yes(reply: str) -> bool:
    """Whether a reply opens with a yes."""
    return bool(_SAID_YES.match(reply))


def accepts_stopping(reply: str, offer: str) -> str:
    """What a reply to `offers_to_stop` amounts to: REFUSED, DOUBTFUL, or nothing."""
    reply = _PLEASE_DO.sub("please", reply)
    if objects(reply):
        return DOUBTFUL
    reply = _hear_grants(reply)
    if re.match(r"(?:(?:yes|yeah|yep),? (?:please )*|(?:\w+,? )?(?:maybe|probably|perhaps|best|better) )(?:maybe |probably )?not\s*(?:$|[.!])", reply):
        return DOUBTFUL  # "Should I not?" "Yeah, maybe not."
    if _ONLY_NOISE.fullmatch(reply):
        return NOTHING
    if _PLAIN_STOP.fullmatch(reply):
        return offer
    if _KEEP_GOING.search(reply) or _LEAVE_IT.search(reply):
        # "Yes, I'm okay with that": the yes came first, and it was asked about stopping.
        return DOUBTFUL if _SAID_YES.match(reply) and not _LEAVE_IT.search(reply) else NOTHING
    return NOTHING if all(map(_is_business, sentences(reply))) else DOUBTFUL


_CONSENTS = re.compile(
    rf"(?:(?:no|yes|yeah|sure|okay)[, ]+)?(?:please )?go (?:right )?ahead and {_RECORD}(?: (?:it|{_THIS_TALK}))?[ .!]*|"
    rf"(?:(?:yes|yeah|sure|okay)[, ]+)?(?:i|we)(?: do)?{_LY} (?:consent|agree) to {_YOU_RECORDING}[ .!]*"
)


def _may_object(sentence: str) -> bool:
    """
    A clause with a negative or an uneasy word next to the recording of this
    conversation, once the ones about a machine or a television are set aside.
    """
    if _CONSENTS.fullmatch(sentence) or permission_question(sentence) or _affirmative_announcements(sentence, _ANNOUNCE):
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
    r"(?: (?:with|by|for|to) (?:you all|you guys|you both|you two|you folks|you|everyone|everybody|both of you|either of you"
    r"|any of you|anyone|anybody|the two of you))?"
)
_TAIL = rf"(?:,? (?:today|then|too|please|guys|everyone|everybody|at all|right|{_DEAR}))?"
# Why it is being recorded. Free text, but only as far as the next new subject:
# "so I can focus on you" is a reason and "and I will put you on speaker" is a
# second request that a yes might be answering instead.
_NEW_SUBJECT = re.compile(
    r"\b(?:i|we) (?:will|would|am|are|need|want|may|might|also|should|could|have to|noticed|see|saw|got)\b"
    r"|(?<!\bi )(?<!\bwe )(?<!\byou )(?<!\bit )(?<!\bthis )(?<!\bthat )\b(?:is|are|do|did|can|could|would|will|have|has|was|were|should|may) (?:you|your|it|that|this|the|we|i|there|he|she|they)\b"
    r"|\b(?:deal|terms|contract)\b"
    r"|\b(?:who|where|why|how|speaker|on hold|call you|text you|email you|send you|link|also|plus|another)\b"
    r"|\b(?:shar(?:e|es|ing)|sell\w*|post(?:s|ing)?|publish\w*|upload\w*|broadcast\w*|stream\w*|online|website|youtube|social media|ads?|advert\w*|commercial|testimonial|partners?|employer)\b"
    r"|\b(?:sign|signing|owe|pay(?:ing)?(?! attention)|fees?|price|costs?|deposit|penalty|cancel|buy|charged?|bill)\b"
)
_REASON = re.compile(
    r"^(?:so (?:that )?(?:i|we|nothing|nobody|you|my|our|the|there|it)\b|so as\b|for\b|because\b|just\b|only\b|purely\b|to\b|while\b|as\b|instead\b"
    r"|that way\b|(?:it|this|that) (?:just |really )*(?:helps?|lets|saves|makes|keeps|is (?:just|only|for|so|purely|standard|my|our|a|the|company))"
    r"|(?:they|these|those) (?:stay|are (?:just|only|for))|today\b|(?:right )?(?:here|now)\b|(?:real )?quick(?:ly)?\b|first\b|by the way\b|on (?:my|this|the|our) \w+"
    r"|(?:like i do )?(?:with everyone|every time)|please\b|as usual|company policy|it is (?:policy|standard)|like always"
    r"|and (?:they|it) stays?\b|by law\b|before we\b|if (?:that|you|it)\b|and i do not have to\b|and i can (?:focus|listen)\b"
    # What it is a recording of, and why: "us talking about the move", "like last time".
    r"|about (?:the|our|your|my|this|that)\b|like (?:last time|before|always|usual|we did|the \w+ (?:said|suggested|asked))\b"
    r"|(?:talking|going over|discussing|telling|reading|practicing|walking through|working on)\b|(?:too|also|as well)$|(?:just )?(?:this|our) \w+$"
    r"|i (?:always |never |usually |keep )?(?:forget|forgetting|lose track|remember (?:anything|numbers))\b|i do not want to (?:miss|forget|lose|mess)\b"
    r"|and (?:it )?(?:takes|writes|does) (?:the |my )?notes\b)"
)
_FREE_REASON = re.compile(
    r"\bwho said what\b|\bso (?:that )?(?:i|we) can share (?:it|them|the \w+|my \w+) with you\b|"
    r"\bso (?:that )?(?:i|we) can (?:send|email|get|give) (?:you|everyone|everybody|us both) (?:an?|the|my|some) (?:\w+ )?(?:summary|recap|notes|write up|highlights|transcript|copy|minutes|details|follow up)\b|"
    r"\b(?:so (?:that )?|and |because )(?:i|we)"
    r" (?:am not|are not|can|do not|does not|will not|have it|am able to|could|do not have to|have a record|have an accurate)\b"
)


# A reason that is a sentence of its own has to say what a recording is for. "So
# I remember it" does. "So we can close Friday" is the next thing on the agenda,
# and the "okay?" after it is about Friday.
_PURPOSE = re.compile(
    r"\b(?:notes?|records?|recording|remember\w*|forget\w*|miss|memory|accura\w+|quality|training|compliance|focus|listen\w*|transcri\w+"
    r"|write|writing|typing|scribbl\w+|details?|straight|right|both have|go back|review|later|afterwards|summary|recap|files?|law|required|standard"
    r"|usual|always|everyone|everybody|every (?:time|call|client)|attention|catch|keep track|lose track|mess|mistakes?|company|helps?|yes or no)\b|^(?:please|today|now|here|by the way)$"
)


# After "what for?" the next sentence keeps the question open only when it is certainly
# about the recording: what one is for, or which conversation. "So the plan is thirty a
# month" starts like a reason and is the plan.
_WHAT_FOR = re.compile(
    r"\b(?:notes?|records?|recording|remember\w*|forget\w*|memory|accura\w+|quality|training|compliance|transcri\w+|write|writing|typing|scribbl\w+|summary|recap"
    r"|listen(?:ing)? back|go back over|keep track|lose track|mistakes?|(?:just|only|purely) for (?:me|us|you|myself|ourselves))\b"
    r"|^[ ,.]*(?:(?:oh|just|only|well|um|uh),? )*(?:(?:about|of) )?(?:this|our|the) (?:\w+ )?(?:calls?|conversations?|meetings?|chats?|talks?|sessions?|discussions?|appointments?|interviews?|visits?)\s*[.,]?(?: (?:here|now|today))?\s*[.!]*$"
)


_EVERY_ONE_OF_THEM = re.compile(rf"^(?:all|every|each|most|any)(?: of)?(?: (?:my|our|the|these))?(?: \w+)? {_TALK}\b ?")
# "Can I record you telling me how you make the sauce?" Whatever it is they are
# doing is what is recorded, unless it is putting a name to something or "and".
_DOING_SOMETHING = re.compile(
    r"(?:tell|read|practic|practis|sing|talk|explain|go|walk|play|do|describ|say|mak|teach|show|runn|work|pitch)ing (?:me|us|him|her|them|your|the|this|that|our|my|a|about|on)\b"
    r"(?!.*\b(?:and|or|sign\w*|shar\w+|sell\w*|post\w*|pay\w*|then|is that|okay|if)\b)[^?]*$"
)


# "So your doctor writes the note." What a recording is for is the owner's own business.
_OF_THEIRS = re.compile(r"\byour (?!(?:own|names?|words?|answers?|numbers?|details?|information|story|questions?)\b)\w+")


# Words of `_PURPOSE` that say as much about a policy, unless there is an "I" or a "we" in it.
_OF_ANYTHING = re.compile(r"\b(?:details?|straight|right|later|afterwards|review|files?|company(?! policy)|helps?|catch|mess|miss|attention|focus)\b")


def _says_why(sentence: str) -> bool:
    """Whether a sentence of its own can only be why this is recorded, and not the next thing on the agenda."""
    ours = re.sub(r"\b(?:company|office|firm|it is) policy\b", "", sentence)
    if _OF_THEIRS.search(sentence) or _BUSINESS.search(ours) and not _SAYS_RECORD.search(sentence) or (
            _is_business(sentence) and not _WHAT_FOR.search(sentence)):
        return False
    # "The company pays the rest later" has the words, and nobody in it who is recording.
    return bool(_WHAT_FOR.search(sentence) or _PURPOSE.search(
        sentence if re.search(r"\b(?:i|we|me|us|my|our)\b", sentence) else _OF_ANYTHING.sub(" ", sentence)))


def _only_reasons(gap: str) -> bool:
    """Whether what follows the announcement only explains it."""
    for i, part in enumerate(re.split(r"[.!;]+", gap)):
        part = re.sub(rf"^(?:(?:um|uh)\b,? ?)*(?:{_DEAR}(?:,|$))?", "", part.strip(" ,:")).strip()
        if not part:
            continue
        part = _EVERY_ONE_OF_THEM.sub("", part) if not i else part
        if not part:
            continue
        if not i and not gap.lstrip().startswith(",") and _DOING_SOMETHING.match(part):
            continue
        if "?" in part or not _REASON.match(part) or i and not _says_why(part):
            return False
        if _NEW_SUBJECT.search(_FREE_REASON.sub(" ", part)):
            return False
    return True


_ANNOUNCE = [re.compile(p) for p in [
    # I record these calls, I'm recording this, I'd like to record our talk
    rf"(?<!did )(?<!do )(?<!when )(?<!how )(?<!what )(?<!where )(?<!why )(?<!until )(?<!unless )(?<!can )(?<!could )(?<!may )(?<!should )(?<!if )(?<!am )(?<!are )"
    rf"\b(?:i|we)(?: (?:{_ADVERB}|do|like to|tend to|will|would like to|would love to|(?:would )?prefer to|want to|am|are|be|need to|have to|going to"
    rf"|have started|have been|started|start|go ahead and|hit|press|push|hitting|pressing)){{0,6}} (?:{_RECORD}|{_RECORDING})\b"
    rf"(?P<what> (?:(?:all|every|each|most|any)(?: of)? )?{_THIS_TALK}| it)?"
    r"(?=\s*(?:$|[,.?!;:]|\b(?:for|so|to|because|just|only|on|if|as|while|okay|is|are|do|and|today|now|right|here|with|unless|by|but"
    r"|every|all|instead|like|please|that way|would|in|any|before|purely|sound|sounds|you|it|um|uh)\b))",
    # this call is being recorded, you're on a recorded line
    rf"\b(?:this|that|the|our|these|your|all|every)(?: (?:of )?(?:our|my|the|these|your))?(?: {_TALK})? (?:is|are|will be|may be|might be|gets|get|is going to be|are going to be)"
    rf" (?:(?:{_ADVERB}|being) ){{0,4}}(?:{_RECORDED}|{_RECORDING})\b",
    rf"\b(?:you|we) (?:are|will be|may be|might be) (?:(?:{_ADVERB}|both|all|being) ){{0,4}}(?:{_RECORDED}|on a recorded line)\b",
    r"(?<!not )(?<!never )\bon (?:a )?recorded line\b|\b(?:this|it) is (?:on )?a recorded (?:line|call)\b",
    # I've got the recorder on
    r"\b(?:i|we) (?:have|have got|am using|use|am running|turned on|started|put on)(?: got)? (?:the|my|a|this) (?:little |voice )?(?:recorder|recording)(?: (?:on|going|running|here))?\b",
    r"(?:\b(?:the|my|this) (?:little |voice )?|^)(?:recorder|recording) is (?:on|running|going|started|rolling)\b",
    rf"^(?:(?:just|hey|okay|so|hi|and|by the way) )*{_RECORDING} {_THIS_TALK}\b(?! is\b)",
]]

_NOW_ON = r"(?:on|going|running|rolling|started)"
# The recorder or the tape as a thing that is used, rather than the verb.
_USES_IT = (
    rf"(?:(?:(?:mak|tak|keep|gett|hav|start|runn)(?:e|es|ing|s)?|get|run) (?:a (?:little |quick |voice )*recording|(?:a|the|my|this) (?:little |quick |voice )*recorder)(?: {_NOW_ON}(?! the\b))?(?: of (?:{_THIS_TALK}))?"
    rf"|(?:keep|make|take|have|having|want|get|getting)(?:s|ing)? a (?:tape|recording) (?:of (?:(?:all|every|each)(?: of)? (?:my |our |the )?{_TALK}|{_THIS_TALK})|to (?:look|listen|go) back (?:on|to|over))"
    r"|roll(?:ing)? (?:the|my|this) (?:recorder|tape)"
    rf"|(?:keep|make|take|have)(?:s|ing)? recordings(?: of (?:{_THIS_TALK}))?"
    rf"|(?:start|run|keep)(?:s|ing|ning)? (?:the|this|these|my) recordings?(?: {_NOW_ON}(?! the\b))?"
    rf"|us(?:e|ing) (?:a|the|my|this) (?:little |voice )*recorder(?: of (?:{_THIS_TALK}))?"
    rf"|(?:put|get|have|putt?ing|getting|having) (?:{_THIS_TALK}|it)(?: all)? (?:down )?{_RECORDED}"
    rf"|(?:have|having|keep|keeping|leave|leaving|put|putting|turn|turning|switch|switching) (?:the|my|this) (?:little |voice )*recorder {_NOW_ON}(?! the\b)|(?:turn|switch)(?:ing)? on (?:the|my|this) (?:little |voice )*recorder)"
)

# The same thing said more loosely. Good enough to ask "is that okay?" about. Kept
# apart because in somebody else's mouth these are as likely to be a complaint.
_ANNOUNCE_LOOSELY = [re.compile(p) for p in [
    rf"(?<!did )(?<!do )(?<!when )(?<!can )(?<!could )(?<!should )(?<!if )\b(?:i|we|let me|let us)(?: (?:{_ADVERB}|do|am|are|will|be|was|were|have|like|love|need|want|try|trying|tend|plan|planning|going|hoping|would|to)){{0,6}} {_USES_IT}(?! (?:from|that|which|you|about)\b)",
    rf"\b(?:i|we) (?:was|were|am|are|have been) (?:going to|planning to|hoping to|planning on|thinking of) (?:{_RECORD}|{_RECORDING})(?: {_THIS_TALK})?(?=\s*(?:$|[,.?!;]|\b(?:so|for|if|is|okay|and|because)\b))",
    # my phone is recording us, it's recording, it records the conversation
    rf"\b(?:the|my|this|our)(?: \w+)? {_DEVICE}(?: (?:right )?(?:here|on the (?:table|desk|counter)))? is (?:{_ADV}){{0,2}}{_RECORDING}(?: {_THIS_TALK})?",
    rf"(?<!is )(?<!was )(?<!think )\bit is (?:{_ADV}){{0,2}}{_RECORDING}(?: {_THIS_TALK})?",
    rf"\b(?:it|that|which|{_DEVICE}) (?:just )?records (?:{_THIS_TALK})\b",
    rf"\bi have (?:an|this|the|my) (?:little )?{_DEVICE} that records\b(?: and (?:writes|takes) (?:the |my )?notes)?(?: for me)?",
    rf"\bi have (?:got )?(?:this|the phone|my phone|it) {_RECORDING}\b",
    # let me start the recording, I'm turning the recorder on, the recorder going here
    r"\b(?:let me|i will|i am going to|i am|i have) (?:just )?(?:start|starting|started|turn on|turning on|turned on|hit|get|run|running) (?:the|my|this) (?:little )?(?:recorder|recording)\b",
    rf"\bi (?:am|will|have) (?:just )?(?:turning|turn|turned|leaving|leave|putting|put|keeping|keep) (?:the|my|this) (?:little )?recorder {_NOW_ON}\b",
    rf"\bi (?:have|have got|got) (?:the|my|a|this) (?:little |voice )?recorder(?: {_NOW_ON}(?! the\b))?(?: (?:here|on the (?:table|desk|counter)(?: here)?))?\b",
    r"\bi (?:always |usually )?(?:like to |try to )?keep a recording\b",
    rf"\b(?:let me|i will|i am going to) (?:just )?(?:hit|press|push|start) {_RECORD}(?: here)?\b",
    rf"\blet (?:me|us) (?:just )?{_RECORD}(?: {_THIS_TALK})?",
    rf"^(?:(?:hey|hi|okay|so|and|just|\w+),? ){{0,3}}?(?:got|have) (?:the|my|this) (?:little )?recorder {_NOW_ON}\b",
    rf"\beverything (?:i|we) (?:do|say)(?: here)? is {_RECORDED}",
    # and with nobody named
    rf"^(?:(?:just|hey|okay|so|hi|and|by the way|still) )*{_RECORDING}(?: {_THIS_TALK})?(?: (?:now|today|here))?(?=\s*(?:$|[,.?!;]|\b(?:so|for|if|um|uh|any|okay|is|for)\b))",
    rf"\b(?:want to|going to|like to|need to) (?:start |just )?{_RECORD} (?:us|this one|while)\b",
]]

# Questions that ask permission and name the recording, so they stand alone.
_IT = rf"(?: {_THIS_TALK})?"
_OKAY_OR_GOOD = r"(?:okay|all right|fine|cool|good|acceptable)"
_AT_EASE = r"(?:okay|all right|fine|cool|good|comfortable|happy|agreeable|content|on board|open|willing|good to go)"
_YOU_ARE = rf"(?:you|we|everyone|everybody|anyone)(?: (?:are|is|both|all|guys|folks|two)){{0,3}} (?:be |feel )?{_ADVS}"
_SOME_RECORDER = rf"(?:the|my|a|this) (?:little |voice )?{_RECORDER}"
_WE_DO = (
    rf"(?:{_RECORD}|{_RECORDED}|am {_RECORDING}|are {_RECORDING}|do {_RECORD}|(?:hit|press) {_RECORD}"
    rf"|{_USES_IT}|(?:made|kept|took|did) a (?:quick |little )?recording(?: of (?:{_THIS_TALK}))?|(?:turn|switch) on {_SOME_RECORDER}|(?:leave|keep|have|turn|put|start|run|use) {_SOME_RECORDER}(?: {_NOW_ON})?)"
)
# What is being asked about, in every shape it comes: "if I record this", "to
# record", "me recording", "being recorded", "if this is recorded". Any way of
# asking below goes with any of these.
_DOING_IT = (
    rf"(?:if (?:i|we) (?:can |could |may )?{_ADVS}(?:go ahead and |start )?{_WE_DO}{_IT}"
    rf"|to (?:let (?:me|us)|allow (?:me|us) to) {_RECORD}{_IT}"
    rf"|if (?:this|it|that|the {_TALK}|this {_TALK}|our {_TALK}|{_TALK}) (?:is|are|gets|was|were) {_ADVS}(?:being )?{_RECORDED}"
    rf"|that (?:this|it|that|the {_TALK}|this {_TALK}|our {_TALK}) (?:is|are|will be|gets) {_ADVS}(?:being )?{_RECORDED}"
    rf"|(?:for (?:me|us) )?to (?:be )?(?:{_RECORD}|{_RECORDED}){_IT}|to (?:have|get|having|getting) (?:{_THIS_TALK}|it) {_RECORDED}"
    rf"|that (?:i|we) (?:(?:am|are) {_RECORDING}|{_RECORD}){_IT}"
    rf"|(?:(?:with|about|to) )?{_YOU_RECORDING})"
)
_ASK_FULL_OKAY = (
    rf"(?:(?:(?:is|would|will) (?:it|that)(?: be)? {_ADVS}{_OKAY_OR_GOOD}{_WITH_YOU}|(?:^|(?<=[,.] )|(?<=^so ))(?:{_OKAY}|happy){_WITH_YOU}"
    rf"|(?:are |is |would |will )?{_YOU_ARE}{_AT_EASE}"
    r"|(?:i|we) would (?:really )?(?:appreciate|love|like) it|it would (?:really )?(?:help|be (?:great|helpful|good|easier))(?: (?:me|us)(?: out)?)?"
    r"|(?:i|we) (?:am|are|was|were) (?:just )?wondering"
    rf"|am i {_ADVS}(?:{_OKAY_OR_GOOD}|allowed|free)|(?:^|(?<=[,.] ))permission"
    rf"|(?:do|would|will) (?:you|everyone|everybody)(?: all| both)? {_ADVS}(?:consent|agree)) {_DOING_IT}"
    rf"|(?:do|will|would|can|could) you {_ADVS}give (?:me |us )?(?:your )?(?:permission|consent|the okay) to {_RECORD}{_IT}"
    rf"|(?:^|(?<=[,.] )|(?<=is )){_RECORDING} {_OKAY}{_WITH_YOU}"
    rf"|(?:can|may|could|might|should|shall) (?:i|we)(?: {_ADVERB}| go ahead and| start){{0,4}} (?:{_RECORDING}|{_WE_DO}){_IT}"
    rf"|(?:will|would|can|could) you (?:let (?:me|us)|allow (?:me|us) to) {_RECORD}{_IT}"
    rf"|(?:i|we)(?: just)? (?:need|want|would like)(?: to (?:get|have|ask for|ask))? your (?:\w+ )?(?:permission|consent|okay|approval) (?:to {_RECORD}{_IT}|(?:for|to) {_YOU_RECORDING})"
    rf"|(?:do )?(?:you )?want me to {_RECORD}{_IT}"
    rf"|(?:do|can|could|may) (?:i|we) {_ADVS}(?:have|get) (?:your |the )?(?:permission|consent|agreement|okay) (?:to {_RECORD}{_IT}|(?:for|to) {_YOU_RECORDING}))"
)
_ANY_BAD = r"(?:objections?|problems?|issues?|concerns?|trouble)"
_ASK_FULL_MIND = (
    rf"(?:(?:(?:do|would|will)? ?you(?: do not| would not| guys| all| both)? (?:mind|care)(?: terribly| awfully| very much| at all)?|^mind|(?<=[,.] )mind"
    rf"|(?:would|does|will) (?:it|that) bother (?:you|anyone|anybody|either of you)(?: all| both| guys)?"
    rf"|(?:would|do|does) (?:you|anyone|anybody)(?: guys| all| both)? (?:object|have (?:a |any )?{_ANY_BAD})"
    rf"|(?:is|will|would) there (?:be )?(?:a|any) {_ANY_BAD}|(?:is|would|will) (?:it|that)(?: be)? (?:a|any) (?:problem|issue)|any {_ANY_BAD}|how (?:do|would) you (?:all )?feel(?= about)) {_DOING_IT}"
    rf"|(?:is there |do you have )?any reason (?:not to|(?:i|we) (?:should|can) not) {_WE_DO}{_IT})"
)
# Short ones, which ask permission for whatever was said just before them.
_LEAD = (
    r"(?:(?:so|and|now|if|as long as|assuming|hope|hoping|i hope|provided|you know|well|um|uh|still|first"
    r"|(?:(?:i|we) (?:would |just )?)?(?:just )?(?:want|wanted|like|need|have) to (?:make sure|be sure|check|ask|confirm)(?: that| if)?|let me (?:just )?(?:ask|check)|tell me)[, ]+)*"
)
_ASK_SHORT_OKAY = (
    rf"{_LEAD}(?:(?:is|would|will|does) (?:that|this|it)(?: be| going to be)? {_ADVS}(?:{_OKAY}{_WITH_YOU}|good with you|sound (?:okay|good|all right|fair){_WITH_YOU})"
    rf"|(?:would|will|does) (?:that|this|it) work(?: for (?:you|everyone|everybody))?"
    rf"|(?:that )?works? for (?:you|everyone|everybody)|(?:(?:that|this|it) )?(?:{_OKAY}|sound (?:okay|good|fair)|fair enough|make sense)"
    rf"|(?:that|this|it) is {_ADVS}{_OKAY}{_WITH_YOU}|(?:that )?(?:{_OKAY}|good) (?:with|by) you|all good(?: with you)?|(?:that )?okay|(?:does )?(?:that )?sounds? good{_WITH_YOU}|all right"
    rf"|{_OKAY} (?:with|by) (?:you all|everyone|everybody|you both|you two|you folks)"
    rf"|(?:(?:are |is )?{_YOU_ARE})?{_AT_EASE} (?:with|to)(?: (?:that|this|it)|(?=\s*$))"
    r"|you said (?:that )?you (?:are|were) (?:okay|fine|comfortable|good|cool|all right) with (?:that|this|it)"
    rf"|if (?:you are|that is|it is) {_AT_EASE}(?: with (?:that|this|it))?,? (?:please |just |can you |could you |would you )*say (?:yes|okay)"
    rf"|(?:please |just |can you |could you )*say (?:yes|okay) if (?:you (?:are|agree)|that is|it is)(?: {_AT_EASE})?(?: (?:with|to) (?:that|this|it))?"
    # "You good?" straight after the announcement. Never "are you okay?", which
    # is what people ask when somebody coughs.
    r"|(?:are |is )?(?:everyone|everybody)(?: still)? (?:okay|fine|good|cool|all right)|you(?: both| all| guys)?(?: still)? (?:good|cool)"
    # "This is recorded. Are you okay to continue?" On those terms, it means.
    rf"|(?:(?:are you|is it|is that)(?: both| all| still)* {_AT_EASE}(?: with (?:that|this|it))?(?: for (?:me|us))?|do you (?:consent|agree)|do (?:i|we) have your (?:permission|consent|okay)) to (?:continue|proceed|go ahead|keep going|carry on)"
    r"|are you(?: both| all)? comfortable|are we(?: still| all)? (?:good|okay)|(?:still|that) good|good(?=\s*\?)"
    r"|is (?:that|this) (?:something )?you (?:are|would be) (?:okay|fine|comfortable|good|cool|all right) with"
    r"|do (?:i|we) have (?:it|that)(?! right)|do (?:i|we) have (?:your )?(?:permission|consent|okay)(?: (?:to|for) (?:that|this|do that|do so))?"
    r"|do you (?:both |all )?(?:understand and )?(?:consent|agree|approve|accept|give (?:me |us )?(?:your )?(?:permission|consent))(?: (?:to )?(?:that|this|it))?)"
)
_ASK_SHORT_MIND = (
    rf"{_LEAD}(?:(?:do |would )?you (?:guys |all |both |do not )?mind(?: that| this| at all)?(?: do you)?|you (?:do|would) not mind(?: that| do you)?"
    rf"|(?:(?:(?:do|does) (?:you|anyone|anybody) have )?(?:any|no)|(?:do|does) (?:you|anyone|anybody) have an?) {_ANY_BAD}(?: (?:with|to|about) (?:that|this|it))?"
    rf"|(?:is|would|will) there (?:be )?(?:an?|any) {_ANY_BAD}(?: (?:with|to|about) (?:that|this|it))?"
    rf"|(?:is|would) (?:that|this|it)(?: be)? (?:a|an|any) (?:problem|issue){_WITH_YOU}|(?:does|would|will) (?:that|this|it) bother (?:you|anyone|anybody|either of you))"
)
# "Okay, any objections?" is no "okay?" said to somebody called Any.
_NAME = r"(?:, ?(?!(?:any|anyone|anybody|no|do|does|did|would|will|is|are)\b)\w+(?: \w+)?)?"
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


def _affirmative_announcements(text: str, patterns: list[re.Pattern] | None = None) -> list[re.Match]:
    found = []
    for rx in patterns or [*_ANNOUNCE, *_ANNOUNCE_LOOSELY]:
        for m in rx.finditer(text):
            lead_in = _CLAUSE_START.split(text[:m.start()])[-1]
            if not _UNDERCUT.search(lead_in) and not _something_else(text[m.end():]):
                found.append(m)
    return found


# ---- a question nobody wrote a pattern for ------------------------------------------
#
# The same allowlist as for a yes, one word at a time and in any order. A
# question made only of these words, with a word for recording and a word for
# being all right with it among them, has nothing else in it to be about. "Is
# anybody opposed to me recording?" needs no pattern of its own, and "is it okay
# if I put you on tape and on the website" fails on "website".
_KNOWN = frozenset(
    "i we me us my our am you your yours everyone everybody anyone anybody everything all any both guys folks two of the a an this that"
    " these those it is are be being been do does would will could can may might shall should to for from with about by if on in at so"
    " just really actually also still only even quite totally completely perfectly here now today then too please and well um uh hey hi"
    " hello sir ma'am have has get got give let allow want like love go ahead start going hoping hope wondering checking check ask asking"
    " make sure know tell need as long always again quick quickly first something anything someone one time call calls line conversation conversations"
    " meeting meetings chat talk session sessions discussion appointment interview consultation visit review phone video zoom voice audio button press hit"
    " turn keep run use little recorder sound sounds work works seem feel own notes note records"
    " say yes how chance lately possibly prefer every each properly today's having"
    " say yes how chance stay stays staying supposed required habit policy practice usual usually normally typically".split()
)
_EASE = re.compile(
    r"\b(?:okay|all right|fine|cool|good|great|acceptable|comfortable|happy|agreeable|content|on board|open|willing|agree\w*|consent\w*|accept|approve"
    r"|approval|permission|permitted|allowed|allow|let|okayed|game|welcome|free)\b|\b(?:can|may|could|shall|might) (?:i|we)\b|\bif (?:i|we) (?:can|may|could)\b|\b(?:how about|what if|any chance) (?:i|we)\b"
)
_UNEASE = re.compile(
    rf"\b(?:minds?|care|{_ANY_BAD}|object|opposed|against|bothers?|bothered|troubles?|troubled|uncomfortable|weird|awkward|rude)\b"
)
_THE_ACT = re.compile(
    rf"(?<!\byou )(?<!\byou all )(?<!\bthe )(?<!\bthat )(?<!\ba )(?<!\byour )\b(?:{_RECORD}|{_RECORDING})|\bif (?:i|we) {_RECORDED}|\b(?:be|being|is|get|gets|are|am) {_RECORDED}"
    rf"|\bthe record button\b|\bon (?:the|my) recorder\b|\b(?:the|my|this) recorder (?:stay(?:s|ing)?|is|being|going|running|on)\b|\bwith a {_RECORDING}"
)


def _made_of_known_words(text: str) -> bool:
    text = _UNEASE.sub(" ", _EASE.sub(" ", _THE_ACT.sub(" ", text)))
    return all(w in _KNOWN for w in _WORD.findall(text))


# "Hey Walt, ..." It does not matter what the name is.
_SPOKEN_TO = re.compile(r"^(?:(?:hey|hi|hello|okay|so|and|now) )?(?:(?:mr|mrs|ms|miss|dr) )?\w+, (?=\w)")


def _own_words(sentence: str, fits: Callable[[str], bool]) -> str:
    """The part of a sentence about recording this that `fits`, if the rest only gives a reason."""
    sentence = _SPOKEN_TO.sub("", sentence)
    act = _THE_ACT.search(sentence)
    if not act or _something_else(sentence[act.end():]):
        return ""
    after = sentence[act.end():]
    for end in [len(after), *(m.start() for m in re.finditer(r"(?=[ ,?.!])", after))][:_WORDS_READ]:
        asked = sentence[:act.end() + end]
        if _made_of_known_words(asked) and fits(asked) and _only_reasons(after[end:].rstrip("?")):
            return asked
    return ""


# Longer than any question people ask in one breath, and short enough that a page
# without a full stop costs nothing.
_WORDS_READ = 40
# "You don't want me to record, do you?" has a permission question inside it and asks the
# opposite. A question that puts its own verb first ("can I", "is it okay if") is only
# turned round by a word right in front of it; any other by a negative before it.
_TURNS_ROUND = re.compile(
    r"\b(?:not|never|no|nobody|none|neither|nor|hardly|barely|scarcely|rarely|seldom|against|refuse[sd]?|hates?|stop(?:ped)?|instead of|rather than|without)\b")
_VERB_FIRST = re.compile(r"(?:is|would|will|are|am|do|does|can|may|could|might|should|shall|any|how|mind|permission)\b")
_BY_NEED = re.compile(r"\b(?:do|did|would|will|should|if|think|say|said|says|not)(?: \w+)? (?:i|we)(?: just| really| still| even)? (?:need|want)\b")


_ONE_BREATH = 240  # characters: longer than any lead-in to a question


def _in_the_negative(text: str, m: re.Match) -> bool:
    """Whether a match for one of the permission questions is governed by a negative in front of it."""
    before = re.split(r"[.?!;]", text[max(0, m.start() - _ONE_BREATH):m.start()])[-1]
    asked = m.group(0).strip()
    if re.match(r"(?:i|we)(?: just)? need", asked) and _BY_NEED.search(before + asked):
        return True  # "Do I need your permission to record?" "Yes." It gives none.
    if _VERB_FIRST.match(asked):
        return bool(re.search(rf"{_TURNS_ROUND.pattern}(?: \w+)?\s*$", re.split(r",|\bso\b|\bbut\b|\band\b", before)[-1]))
    before = re.sub(r"^\s*(?:(?:so|and|but|well|oh|okay|no),? )*no, ", " ", before)
    return bool(_TURNS_ROUND.search(re.split(r"\bbut\b|\bso (?=(?:do |can |is |are |would )?(?:i|we|you|it)\b)", before)[-1]))


def _full_questions(text: str) -> list[re.Match]:
    """Every permission question in the text that names the recording and is not put in the negative."""
    return [m for m in _FULL_ANYWHERE.finditer(text) if not _in_the_negative(text, m)]


# "I hope it's okay that I record" asks without a question mark.
_ASKED_AS_A_STATEMENT = re.compile(
    r"\b(?:hop(?:e|ing)|ask|asking|check|checking|make sure|wondering|need|want|like|if)\b.*?"
    r"\b(?:okay|all right|fine|cool|comfortable|permission|consent|approval|(?:can|may|could) (?:i|we)|(?:i|we) (?:can|may|could))\b"
)


# "Are you okay to record?" asks them to do it, and "am I recording okay?" asks
# whether it works. Neither asks to be allowed to.
_SOMEBODY_ELSE_RECORDS = re.compile(
    rf"\b(?:you|everyone|everybody|anyone|anybody|one)\b(?:(?! (?:me|us|my|our|i|we|with|about|(?:being|be) (?:recorded|taped))\b) \w+){{0,6}}? (?<!on )(?:{_RECORD}|{_RECORDING})"
    rf"|\b(?:am i|are we|is it|is this|is that|my|our) (?:{_ADV}){{0,2}}{_RECORDING} (?:sound|work|go|seem|okay|all right|fine|good|cool)"
    rf"|\b(?:the|that|your|my|a|our) (?:(?!(?:i|we|am|are|is|it|this)\b)\w+ ){{1,2}}{_RECORDING}[\s?]*$"
    r"|\byou know if\b|\b(?:if|do|did) you (?:\w+ )?know\b"
)


def _asks_in_its_own_words(sentence: str) -> str:
    """OKAY or MIND when the sentence can only be asking to record this, else nothing."""
    asked = _own_words(sentence, lambda t: bool(_EASE.search(t) or _UNEASE.search(t)))
    if not asked or _SOMEBODY_ELSE_RECORDS.search(asked) or _BY_NEED.search(asked) or not sentence.endswith("?") and not _ASKED_AS_A_STATEMENT.search(asked):
        return ""
    return MIND if _UNEASE.search(asked) else OKAY


# "Everything all right with that?" after the announcement.
_KNOWN_POINTING = frozenset(
    "everything that this it is be are am you your we us me i everyone everybody anyone anybody all both guys folks two of the still with by for to does"
    " will would a any have so and well um uh now then today just really quite completely totally perfectly sound sounds".split()
)


def _points_back_at_it(sentence: str) -> str:
    """OKAY or MIND for a short question about whatever was just said."""
    if not sentence.endswith("?") or not re.search(r"\b(?:that|this|it)\b", sentence):
        return ""
    ease = re.search(r"\b(?:okay|all right|fine|cool|acceptable|comfortable|good (?:with|by|for))\b", sentence)
    unease = _UNEASE.search(sentence)
    rest = _UNEASE.sub(" ", re.sub(r"\b(?:okay|all right|fine|cool|acceptable|comfortable|good)\b", " ", sentence))
    if not (ease or unease) or any(w not in _KNOWN_POINTING for w in _WORD.findall(rest)):
        return ""
    return MIND if unease else OKAY


_NOT_YET = re.compile(r"\b(?:if|would|could|can|may|might|should|shall|or|want|like|let|need|hope|hoping|ask|asking|tell|you|used|possibly)\b")


def _tells_in_its_own_words(sentence: str) -> bool:
    """"I'm in the habit of recording my calls." """
    return bool(_own_words(sentence, lambda t: bool(re.search(r"\b(?:i|we|this|our|my|everything)\b", t))
                           and not _NOT_YET.search(t))) and not sentence.endswith("?")


def permission_question(text: str) -> bool:
    """Whether the text asks to record this conversation, in so many words."""
    return any(not _something_else(text[m.end():]) for m in _full_questions(text)) or any(
        map(_asks_in_its_own_words, sentences(text)))


def announces(text: str) -> bool:
    """Whether the text says this conversation is recorded, or asks to."""
    return (bool(_affirmative_announcements(text)) or permission_question(text)
            or any(map(_tells_in_its_own_words, sentences(text))))


# What a reply to somebody's turn would be answering.
OKAY = "okay"          # "is that okay?"
MIND = "mind"          # "do you mind?", where a bare yes or no says nothing
TOLD = "told"          # a flat statement that it is being recorded
WARY = "wary"          # it asks something else about the recording: a yes may be an objection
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
    # Short answers that are a no to this question: "it would" to "would it
    # bother you?", "I do" to "do you mind?".
    against: str = ""
    # "Any objections?" "No." There a bare no can only be a yes. After "do you
    # mind?" it is said by people who mean opposite things.
    none_is_yes: bool = False
    # Nothing here knows how it was asked, only that it was. Neither a yes nor a
    # no to it can be relied on.
    guessed: bool = False
    # A plain no to this one has nothing against the recording: "are you upset?" "No."
    no_is_fine: bool = False
    # It offered not to record. Only `accepts_stopping` can read what is said to that.
    offer: str = ""


_ECHOES = [(re.compile(p), echo) for p, echo in [
    (r"\bdo (?:i|we) have (?:it|that)\b|\b(?:do|can|could|may) (?:i|we) (?:have|get) (?:permission|consent|the okay)\b", r"you (?:do|have it|have permission)"),
    (r"\b(?:do|does|will|would) (?:you|everyone|everybody|anyone)(?: \w+){0,3}? (?:consent|agree|approve|accept|give|let|allow)\b",
     r"(?:i|we) (?:do|will|would)(?: (?:consent|agree|approve|accept)| (?:allow|let you do) (?:it|that))?|(?:i|we) (?:consent|agree|approve|accept)"),
    (r"\bam i\b", r"you are"),
    (r"\bare we\b|\bwe (?:good|okay|cool)\b", r"(?:we are(?: good| okay| fine)?|i am)"),
    (r"\byour (?:\w+ )?(?:permission|consent|okay|agreement|approval)\b", r"you (?:do|have it|have got it|can|may)"),
    (r"\bwant me to\b", r"i do"),
    (r"\byou would\b", rf"(?:i|we) would(?: be)?(?: {_AT_EASE})?"),
    (r"\b(?:would|will) (?:you|everyone|everybody|anyone)\b", rf"(?:i|we) (?:would|will)(?: be)?(?: {_AT_EASE})?"),
    (r"\b(?:you|everyone|everybody|you both)(?: are| all)? (?:okay|fine|comfortable|good|cool|all right)\b"
     r"|\bare you\b", r"(?:i|we) (?:am|are)"),
    (r"\b(?:can|may|could) (?:i|we)\b", rf"(?:you|we){_LY} (?:can|may|could|sure can)"),
    (r"\bdoes (?:that|this|it)\b|\bworks? for\b", r"(?:it|that) (?:does|works)"),
    (r"\bis (?:that|this|it)\b|\b(?:that|this|it) is\b", r"(?:it|that) is"),
    (r"\b(?:would|will) (?:that|this|it)\b", r"(?:it|that) (?:would be|would|will be|will)"),
]]


_AGAINST = [(re.compile(p), echo) for p, echo in [
    (r"\bthere (?:be )?any\b", r"there (?:is|are|would be|might be)"),
    (rf"\b(?:you|not|^) ?(?:mind|care)\b|\bwould you\b|\b(?:do|does) (?:you|anyone|anybody)\b|\bany {_ANY_BAD}",
     r"(?:i|we) (?:do|would|have (?:one|some|a few|several))"),
    (r"\b(?:is|would|does|will) (?:that|this|it)\b", r"(?:it|that) (?:is|would|does|will)"),
]]


def _echo(question: str, echoes: list[tuple[re.Pattern, str]] = _ECHOES) -> str:
    return next((f"(?:{echo})" for rx, echo in echoes if rx.search(question)), "")


# "..., right?" and "..., would you?" on the end of a question that is already one.
_TAG = re.compile(r"(?<=\w)(?:(?<!\ball)(?<!\bhave it)(?<!\bhave that),? right|, (?:do|would|will) you)\s*\?\s*$")


def _ends_on_recording(text: str) -> bool:
    ends = [m.end() for m in [*_affirmative_announcements(text), *_full_questions(text)]]
    return _tells_in_its_own_words(last_sentence(text)) or any(_only_reasons(re.sub(r"^\s*\?", ".", text[e:])) for e in ends)


_SORRY = re.compile(r"\b(?:sorry|apologies|apologize)\b")


def _requests(sentence: str) -> bool:
    """Whether it asks for something, or for forgiveness, so that a yes may be to that."""
    return not announces(sentence) and (sentence.endswith("?") or bool(re.search(
        r"\b(?:need|want|like) (?:you|your)\b|\byou (?:want|need|agree)\b|\bsay yes\b|\byour (?:\w+ )?(?:okay|permission|consent|approval)\b"
        r"|\b(?:okay (?:that|if)|all right (?:that|if)|if (?:that|this|it) is|if you|mind)\b", sentence)))


def confirms(question: str, answer: str) -> bool:
    """"Are you recording this?" "Yes." They have been told, if not announced to."""
    return (question.endswith("?") and raises_recording(question)
            and bool(re.match(r"(?:\w+,? ){0,2}?(?:yes|yeah|yep|sure|of course|i am|it is|we are)\b(?! not)", answer)))


# The owner's own recording, now or next, in a sentence none of the questions fit.
_WANTS_TO = re.compile(
    rf"\b(?:(?:if|can|could|may|let|will|would) (?:i|we|me|us)|i am|we are|i will|we will) (?:{_ADV}|start |to ){{0,3}}(?:{_RECORD}|{_RECORDING})"
    rf"|\b(?:you|we|everyone|everybody)\b[^.?!]{{0,30}}\bbeing {_RECORDED}[^.!]*\?"
)


# ---- a question about the recording that does not ask to make it ----------------------
#
# "Is it a problem that I'm recording?" "Do you want to be recorded?" "Are you upset?"
# There is no end to these, so none of them is listed as safe. A question that touches
# the recording and is not one of the permission questions above is never an
# announcement, a yes to it is never consent, and whatever is said to it is reported
# unless it is plainly a no or plainly about something else.
_QUESTION_START = re.compile(
    rf"^(?:(?:so|and|but|now|well|okay|um|uh|oh|hey|hi|wait|sorry|honestly|actually|{_DEAR}),? )*"
    r"(?:(?:is|are|am|do|does|did|would|will|can|could|should|shall|has|have|had|was|were)(?: not)? (?:i|we|you|it|that|this|they|he|she|there|anyone|anybody|everyone|everybody|the|my|me)\b"
    r"|(?:what|why|how|who|when|where)\b)"
)
# How somebody might feel about it. In a question these only pick what a plain no
# means; the question is held whether or not its word is here.
_FEELING = re.compile(
    r"\b(?:hates?|dislikes?|uncomfortable|weird|weirds|weirded|creepy|creeps?|creeped|nervous|anxious|worr(?:y|ied|ies|ying)|concern(?:s|ed|ing)?|bother(?:s|ed|ing)?"
    r"|upset(?:s|ting)?|angry|mad|unhappy|scare[sd]?|scary|awkward|strange|sneaky|annoy(?:s|ed|ing)?|offen(?:d|ds|ded|sive)|afraid|uneasy|irritat\w+|disturb\w*|stress\w*"
    r"|embarrass\w*|self conscious|odd|awful|bad|terrible|horrible|funny|regret|spied|problems?|issues?|trouble[sd]?|wrong|rude|silly|unfair|resent|freak\w*|bug(?:s|ged)?|suspicious|hurts?|put off|too much|intrusive|invasive|objections?)\b"
)
# "My wife hates that I'm recording this." A yes to that may be about her.
_FEELS_THAT = re.compile(rf"{_FEELING.pattern} (?:that|when|if|about) (?:i|we|me|us|this|you)\b")
_ADDRESSED = re.compile(r"\b(?:you|your|anyone|anybody|everyone|everybody|either of you|any of you)\b")
_TO_STOP = re.compile(
    rf"\b(?:{_STOPS}|off|away|without)\b|\bnot (?:{_ADV}){{0,2}}(?:be |being )?(?:{_RECORDED}|{_RECORDING}|{_RECORD})"
)
# "Is it still recording?" "How long have we been recording?" Whether the machine works,
# and not whether anybody minds. The only questions about it that are let go by.
_LOGISTICS = re.compile(
    rf"^(?:(?:so|and|but|now|well|okay|um|uh|oh|hey|hi|wait|sorry),? )*(?:(?:(?:is|was|did|does|has|are|were|do) (?:it|this|that|they|we|the (?:\w+ )?\w+|my (?:\w+ )?\w+)|am i|did i|do i)"
    rf" (?:(?:{_ADVERB}|been|being|get|to|have|need to|press|hit|start|stop) ){{0,4}}(?:{_RECORD}|{_RECORDING}|{_RECORDED}|{_NOW_ON}|working)(?: (?:it|this|that|us|everything|anything|okay|all right|now|properly|yet|today|here|{_THIS_TALK})){{0,3}}\s*[?.]*$"
    r"|(?:where|when|which|who|how (?:long|much|many|far|do i|do we|did i|did we)|what (?:time|app|button|day)|why (?:am i|are we|is it|is this))\b)"
)
_IDEA = re.compile(r"\b(?:how about|what if|what about|help|helps|better|easier|happier|nicer|prefer|rather)\b")
# "Do you not want to be recorded?" Either answer can mean no.
_NOT_YOU_ASKED = re.compile(r"\b(?:do|would|are|did|will|can) not (?:you|anyone|anybody)\b|\b(?:you|anyone|anybody)(?: all| guys| both)? (?:do |would |are )?(?:\w+ly )?not\b")
# "Are you recording this?" and "did you record it?" are about somebody else's recorder.
_YOURS = re.compile(rf"\b(?:are|were|do|did|have|if|can|could|will|would|why are|when) (?:not )?you (?:{_ADV}|still |even |going to |able to ){{0,3}}(?:{_RECORD}|{_RECORDING}|recorded)\b")
# A recording that was made, sent or kept: a thing, and nobody is being recorded by it.
_A_RECORDING = re.compile(r"\b(?:a|an|the|that|your|my|his|her|their|our|any|some|last) (?:\w+ )?recordings?\b|\bcounty recorder\b|\b(?:your|my|his|her|their|a|the) recorded calls?\b")
_AN_OLD_ONE = re.compile(rf"\brecordings? (?:of (?:\S+ ){{0,3}}{_OTHER_THING}|from|(?:that )?(?:i|we|you|he|she|they) (?:sent|made|have|had|did|took|saved))\b|\b(?:{_RECORDED}).*\b{_BACK_THEN}\b")
_WE_RECORD = re.compile(rf"\b(?:i|we|me|us|my|our|this|you|everyone|everybody|anyone|anybody)\b[^.?!;]{{0,200}}?\b(?:{_RECORDED}|{_RECORDING}|(?<!a )(?<!the )(?<!on ){_RECORD})")
# Straight after the announcement: "does that make you uncomfortable?", "are you upset?"
_THEN_POINTS = re.compile(
    r"^(?:(?:so|and|but|well|okay|um|uh|now),? )*(?:does|would|will|did) (?:not )?(?:that|this|it)\b"
)


# "So you don't have to worry about notes."
_DENIED = re.compile(r"\b(?:not|no|never) (?:have to |need to |want you to )?(?:be |get )?\w+")


def _is_question(sentence: str) -> bool:
    """Speech models drop the question mark, so how it starts counts as well."""
    return sentence.endswith("?") or bool(_QUESTION_START.match(sentence))


def _touches_it(sentence: str) -> bool:
    """Whether a question is about this conversation being recorded, now or next."""
    if raises_recording(sentence) and (_FEELING.search(sentence) or _TO_STOP.search(sentence)):
        return True
    if _LOGISTICS.search(sentence):
        return False
    act = _A_RECORDING.sub(" ", sentence)
    we_record = any(not _something_else(act[m.end():]) and not _SOME_RECORD.search(m.group(0)) for m in _WE_RECORD.finditer(act))
    return raises_recording(act) or we_record


def _unplaced(sentence: str) -> bool:
    """Whether a sentence raises how somebody feels about the recording, without asking to make it."""
    announced = _affirmative_announcements(sentence)
    if _YOURS.search(sentence) or _AN_OLD_ONE.search(sentence):
        return False
    if not _is_question(sentence):
        # "I know you hate that I'm recording this." A yes agrees with that.
        feels = _FEELING.search(_DENIED.sub(" ", sentence))
        return bool(feels and _ADDRESSED.search(sentence) and (announced or raises_recording(sentence)))
    return bool(announced) or _touches_it(sentence)


def _asks_how_that_feels(sentence: str) -> bool:
    """The same with the recording only pointed at, just after it was announced."""
    if _is_business(sentence) or _APPLIANCE.search(sentence):
        return False
    feels = _FEELING.search(sentence if _is_question(sentence) else _DENIED.sub(" ", sentence))
    if not _is_question(sentence):
        return bool(feels and _ADDRESSED.search(sentence))
    return bool(_THEN_POINTS.match(sentence) or feels and (
        re.search(r"\b(?:that|this|it|me)\b", sentence) or not sentence[feels.end():].strip(" ?.!")))


def _wary(sentence: str, names_it: bool) -> Ask:
    feels, stops = bool(_FEELING.search(sentence)), bool(_TO_STOP.search(sentence))
    return Ask(WARY, names_it, guessed=stops,
               no_is_fine=(feels or stops or bool(_IDEA.search(sentence))) and not _NOT_YOU_ASKED.search(sentence))


# "Is it the recording?" A yes says what is wrong, whatever they had said before.
_IS_IT_THAT = re.compile(
    rf"(?:(?:{_DEAR}|oh|okay|so|and|well|um|uh|wait|hmm+|sorry),? )*(?:(?:is|was) (?:it|that|this|something|anything)(?: (?:just|really|all|only|more|still|maybe|something|anything|wrong|with|to do|kind of))* |(?:do|did) you mean |you mean |is )?"
    rf"(?:because of |about |over |due to |because (?:of )?)?(?:(?:the|my|this|that|me|us|you|being|i am|we are|the fact that i am) )+(?:{_RECORDING}|{_RECORDED}|recorder)(?: (?:this|it|you|us|{_THIS_TALK}))?"
    r"(?: that (?:is|was) \w+(?: you)?| (?:bothering|worrying|upsetting|scaring) you)?(?:,? (?:then|maybe|right|is it|that))?\s*\?"
)


def read_ask(text: str, open_subject: bool, strayed: bool = False,
             names: frozenset[str] = frozenset()) -> Ask:
    """What a reply to this turn would be a reply to, and whether the turn offered not to record."""
    ask = Ask(WARY, True, no_is_fine=True) if _IS_IT_THAT.fullmatch(last_sentence(text)) else _read_ask(text, open_subject, strayed, names)
    if offer := offers_to_stop(text):
        ask.offer = offer
        if ask.kind in (ELSEWHERE, NOTED, EXPLAINED):
            ask.kind, ask.names_it = WARY, raises_recording(text)
    return ask


def _read_ask(text: str, open_subject: bool, strayed: bool, names: frozenset[str]) -> Ask:
    """
    What a reply to this turn would be a reply to.

    Only the end of the turn counts, because that is what people answer. A short
    "is that okay?" belongs to the sentence before it, so it is about recording
    only when that sentence is, or when nothing else has been said since. When
    something else has (`strayed`), a yes proves nothing and a no is a doubt.
    """
    kept, offered = [], False
    for sentence in sentences(text):
        if kept and _OFFER.search(sentence) and "say yes" not in sentence and not permission_question(sentence):
            offered = True
            continue
        if kept and not sentence.endswith("?") and (permission_question(kept[-1]) or _unplaced(kept[-1])) and _only_reasons(f". {sentence}"):
            continue  # "Can I record this? I always forget the numbers."
        kept.append(sentence)
    said = _TAG.sub("", " ".join(kept))

    def found(kind: str, names_it: bool, question: str = "") -> Ask:
        if kind == MIND and re.search(r"\bif (?:you|nobody|no one) (?:(?:do|would) not )?minds?\b", said):
            # "I'll record, if you don't mind." Said as a statement: yes is yes.
            return Ask(TOLD, names_it, against=_echo(question, _AGAINST))
        if kind == MIND and question.startswith("how"):
            return Ask(TOLD, names_it, against=r"(?:bad|awful|terrible|not great)")
        if kind == MIND:
            return Ask(MIND, names_it, against=_echo(question, _AGAINST),
                       none_is_yes=bool(re.search(rf"\b(?:any|no|an?) {_ANY_BAD}|\b(?:any reason|bother|trouble|opposed|against|object)\b", question)))
        # After "if you object, say so", a bare yes or no could mean either.
        return Ask(MIND if offered and kind != OKAY else kind, names_it, _echo(question))

    full = _FULL_ENDS.search(said)
    if any(any(_in_the_negative(q, m) for m in _FULL_ANYWHERE.finditer(q)) and not permission_question(q)
           for q in sentences(said)):
        # "So you don't want me to record?" Whatever they say to that, a person has to read it.
        return Ask(WARY, True)
    if full and not _SOMEBODY_ELSE_RECORDS.search(full.group(0)):
        rest = full.group("rest").strip(" ,.!")
        if not _something_else(full.group("rest")):
            named = re.fullmatch(_DEAR, rest) or all(w in names for w in rest.split())
            if not rest or named or _only_reasons(full.group("rest")) or re.fullmatch(r"\w+", rest) and full.group("rest")[0] == ",":
                return found(OKAY if full.group("okay") else MIND, True, full.group("okay") or full.group("mind"))
    last = last_sentence(said)
    if own_words := _asks_in_its_own_words(last):
        return found(own_words, True, last)
    short = _SHORT_ENDS.search(said)
    ways = [(OKAY if short.group("okay") else MIND, short.group(0), said[:short.start()].strip())] if short else []
    if pointing := _points_back_at_it(last):
        ways.append((pointing, last, said[:-len(last)].strip()))
    # "Lee, any problem with that?"
    ways = [(kind, question, "" if re.fullmatch(r"(?:(?:and|so|okay|great|good|thanks|well),? )*(\w+),", b) and (b.rstrip(",").split()[-1] in names) else b)
            for kind, question, b in ways]
    for kind, question, before in ways:
        if kind == OKAY and re.search(r"\bnot$", before):
            return Ask(WARY)  # "Is everyone not okay with that?"
        # "Are you upset that I'm recording? Is that okay?" The yes may be to the first.
        for opening in sentences(before):
            if _unplaced(opening) and _FEELING.search(opening) and not permission_question(opening):
                return _wary(opening, True)
        if _ends_on_recording(before) or open_subject and (
                not before or _ACK_ONLY.match(before) or _only_reasons(f". {_LEADING_ACK.sub('', before)}")):
            if strayed and not announces(before):
                return Ask(LOOSE)
            # "Do you mind if I record? Is that okay?" A no could be to either.
            return found(MIND if re.search(_ASK_FULL_MIND, before) else kind, bool(before) and announces(before), question)
    if ways:
        # They were told, and then asked something this cannot place. A yes is
        # worth nothing, and whatever else they say may well be about that.
        return Ask(LOOSE, guessed=True) if announces(ways[-1][2]) else Ask(ELSEWHERE)
    if _unplaced(kept[-1] if kept else ""):
        return _wary(kept[-1], True)  # with its "do you?", which `last` has lost
    if _asks_how_that_feels(last) and (open_subject or announces(said)):
        return _wary(last, announces(said))
    if _affirmative_announcements(said) and _ends_on_recording(said) or _tells_in_its_own_words(last):
        # "Shall we do Tuesday? I'm recording this, by the way." A yes is to Tuesday.
        return Ask(LOOSE, True) if any(_requests(s) or _unplaced(s) or _FEELS_THAT.search(s) for s in kept) or _SORRY.search(said) else found(
            TOLD, True, last if re.search(r"\byour (?:permission|consent|okay)\b", last) else "")
    if permission_question(said):
        return Ask(LOOSE)
    if _WANTS_TO.search(last_sentence(said)) and raises_recording(last_sentence(said)):
        return Ask(LOOSE, guessed=True)
    if open_subject and _ACK_ONLY.match(said):
        return Ask(NOTED)
    why = _LEADING_ACK.sub("", said)
    if open_subject and _only_reasons(why):
        # "So the plan is thirty a month" starts like a reason. A yes to it is to the plan.
        return Ask(EXPLAINED if _WHAT_FOR.search(why) and _says_why(why) and not _BUSINESS.search(why) else NOTED)
    return Ask(ELSEWHERE)


def about_this(text: str) -> bool:
    """Whether what is said next is said to an announcement, or to a question about it."""
    return read_ask(text, False).kind not in (ELSEWHERE, NOTED, EXPLAINED)


# ---- the reply -----------------------------------------------------------------------

AGREES, DECLINES, UNSURE, UNCLEAR, NO_ANSWER = "agrees", "declines", "unsure", "unclear", ""

_THAT = r"(?:that|this|it)"
_NICE = r"(?:fine|okay|all right|good|cool|great|perfect|nice|lovely|wonderful|acceptable|no problem|perfectly fine|totally fine|absolutely fine)"
# "No, you're fine" is a yes to "do you mind?" and to nothing else.
_YOU_ARE_FINE = re.compile(r"^(?:oh,? )?(no,? |nope,? )?you are (?:fine|good|okay|all right|right|grand)(?=\s*(?:$|[.,!]))")
_REPLY_WORDS = [(kind, re.compile(rf"(?:{p})(?![\w'])")) for kind, p in [
    # Permission, whichever way round the question was put.
    ("permission", rf"{_GRANTED}"),
    ("permission", rf"{_THAT} can(?: (?:stay|be|keep) {_NOW_ON})?"),
    ("permission", rf"(?:{_THAT} is )?something (?:i am|we are|(?:i|we) would be) {_AT_EASE} with"),
    ("permission", rf"{_THAT} (?:is|would be|will be|should be|sounds|works|all sounds)(?: (?:just|totally|completely|perfectly|absolutely|quite|really|all|still|actually))* {_NICE}(?: (?:with|by|for) (?:me|us))?(?: too)?"),
    ("permission", rf"is {_NICE} (?:with|by|for) (?:me|us)|for (?:me|us),? {_THAT} is {_NICE}"),
    ("permission", r"(?:you )?please do the recording"),
    ("permission", rf"(?:{_THAT} )?(?:works|will work|would work)(?: (?:just |perfectly )?(?:fine|great|well))? for (?:me|us)|{_THAT} (?:works|will work)|all (?:good|fine|okay)(?: (?:with|by) (?:me|us)| here)?|sounds (?:good|fine|great)(?: to (?:me|us))?|(?:still )?(?:{_NICE}) (?:with|by) (?:me|us)|sounds like a (?:plan|good idea)"),
    ("permission", rf"still (?:good|fine|okay|all right)(?! with\b)|(?:i am |we are )?(?:{_OKAY}|good) to (?:go|be {_RECORDED}|{_RECORD}(?: {_THIS_TALK})?)|(?:hit|press) {_RECORD}|(?:(?:still|very|super|perfectly|totally|quite|completely|absolutely|really) )?(?:fine|okay|all right|good|cool|happy|comfortable) with (?:{_YOU_RECORDING}|{_THAT})"),
    ("permission", rf"(?:i|we) would(?: actually| really)? (?:love|like|appreciate) {_THAT}|(?:i am |i would be )?happy to(?: {_THAT})?"),
    ("permission", rf"(?:turn|switch|leave|keep|put|have) (?:it|that|this|the {_RECORDER}) {_NOW_ON}|(?:turn|switch) on (?:it|the {_RECORDER})|(?:start|roll|run) (?:it|the {_RECORDER})|start {_RECORDING}"),
    # "Go ahead", in the words of wherever they are from.
    ("permission", r"(?:tape|record|crack|carry|work|fire) (?:on|away)|(?:that is )?affirmative|very well|hit it|roll it|knock (?:yourself|yourselves) out|have at it|(?:please )?do the needful"),
    ("permission", rf"(?:please |you |kindly )?(?:go (?:right |on )?ahead|go for it|feel free|be my guest|by all means|please do(?: (?:that|it|so))?|do it)(?: and (?:{_RECORD}(?: (?:it|{_THIS_TALK}))?|(?:turn|switch) (?:it|that) on|do (?:it|that)|start(?: {_RECORDING})?))?"),
    ("permission", r"agreed|granted|approved|(?:i )?(?:confirm|confirmed)(?: that)?"),
    ("permission", rf"you are (?:okay|good|fine|free|welcome) to (?:do (?:it|that|so)|{_RECORD}(?: (?:it|{_THIS_TALK}))?)"),
    ("permission", rf"(?:i|we)(?: do)?{_LY} (?:understand and )?(?:consent|agree|approve|accept)(?: to (?:{_YOU_RECORDING}|(?:that|this|it)|you {_RECORDING}(?: {_THIS_TALK})?))?"),
    ("permission", rf"(?:i am|we are|i feel|(?:i|we) would be)(?: (?:totally|completely|perfectly|absolutely|quite|all|both|just|still|very))* (?:fine|okay|all right|good|cool|comfortable|happy) (?:with |about )?(?:{_YOU_RECORDING}|(?<=with ){_THAT}|(?<=about ){_THAT})"),
    ("permission", r"i am (?:comfortable|fine|okay) only(?=\s*(?:$|[.!]))"),  # "only" for stress, in Indian English
    ("permission", rf"(?:you|we) (?:can|may)(?: (?:certainly|absolutely|definitely|totally|go ahead and))? {_RECORD}(?: (?:it|{_THIS_TALK}))?"),
    ("permission", rf"you (?:do )?have (?:got )?(?:(?:my|our) )?(?:permission|consent|okay|blessing)(?: to {_RECORD}(?: (?:it|{_THIS_TALK}))?)?|permission granted"),
    ("permission", rf"i (?:do )?give (?:you )?(?:my |you )?(?:permission|consent)(?: to {_RECORD}(?: (?:it|{_THIS_TALK}))?)?"),
    ("permission", _NOT_A_BIT),  # only reached when it was "do you mind?"
    ("yes", r"(?:yes|yeah|yep|aye|indeed|okay dokey|sure thing|for sure|sure|of course|absolutely|definitely|certainly|totally|you bet)(?!,? not\b)"),
    ("yes", r"(?:yes|yeah|yep|sure),? you are (?:fine|good|okay|all right|grand)(?=\s*(?:$|[,.!]))"),
    ("yes", r"of course (?:i am|we are|i do|we do|you can|you may|i would)"),
    ("yes", r"you(?: have)? got it|sure (?:is|it is|does|can|you can|we can)"),
    ("yes", r"(?:yes|yeah|yep),? (?:you do|(?:it|that) is|i do|we do|i am|we are)(?=\s*(?:$|[,.!]))"),
    # Said on the end of a yes, and worth nothing alone.
    ("echo", r"you (?:can|may|sure can|certainly may|certainly can)|me too|same here|same for me|why not|with (?:me|us)|by me|(?:i|we) (?:all )?do (?:the same(?: thing)?|(?:that|it|this) (?:too|myself|ourselves|as well))(?: (?:at|for) (?:my )?(?:job|work|office))?"
     r"|whatever you need|do what(?:ever)? you (?:need|have)(?: to)?(?: do)?|(?:(?:quite|very|totally|perfectly) )?(?:happy|comfortable)|(?:i am|we are) (?:(?:very|perfectly|quite|totally|completely|absolutely|really) )?(?:comfortable|fine|okay|all right|happy|good)|(?:i|we) (?:already )?(?:told you|said)(?: (?:already|before|this morning|earlier|last time))?"),
    # A reason to be glad of it. It agrees with nothing by itself.
    ("filler", r"(?:(?:i think )?(?:that|it) (?:is|would be|will be) )?(?:(?:really|very|so|actually|pretty) )?(?:a )?(?:(?:really|very) )?(?:smart|helpful|useful|wise|handy|good idea|great idea|good thinking)(?: actually)?"),
    ("filler", r"i (?:would|will) (?:probably |only |just )?(?:never remember|forget (?:half|most|all|everything))(?: of)?(?: (?:it|this))?(?: (?:otherwise|myself|anyway))*"),
    ("shrug", r"i do not care"),
    ("shrug", r"right(?=,? (?:yes|yeah|yep|sure|that is|it is)\b)"),
    ("yes", r"can(?=\s*[.!]?$)"),
    ("permission", rf"(?:totally|perfectly|completely|absolutely) (?:{_NICE}|comfortable|happy)"),
    ("permission", rf"(?:i am|we are) (?:(?:very|quite|totally|completely) )?(?:open|agreeable) to (?:{_YOU_RECORDING}|{_THAT})"),
    ("filler", r"(?:that is )?fair(?: enough)?"),
    ("none", r"none(?: at all| whatsoever| here| from (?:me|us|(?:my|our) (?:side|end))| that i can think of)?|not any"),
    ("no", r"no"),
    ("heard", r"i understand|we understand|understood|got it|i see|i know|i hear you|noted"),
    ("filler", r"um+|uh+|er+|mm+|hmm+|mhm+|ah+|oh|well|okay|all right|so|hey|hi|hello|pleasantry|and|then|now|at all|please|today|fine|good|great|grand|cool|perfect|haha|ha|too|also|as well|goodness|gosh|heavens|shoot"),
    ("permission", r"(?:that|it) (?:would|will) (?:really )?help(?: me| us)?(?: a lot| out| later)*"),
    ("permission", rf"happy for you to (?:do (?:it|that|so)|{_RECORD}(?: (?:it|{_THIS_TALK}))?)|go(?=\s*[.!]?$)"),
    ("filler", r"very much so|(?:i|we) have (?:got )?nothing to hide"),
    ("filler", r"(?:i|we) (?:want to|would like to|would love to|can not wait to) (?:hear it|see it|(?:hear|see|listen to|watch) (?:that|this)|listen)(?: (?:after|afterwards|later|back|too|again))*"),
    ("filler", r"actually|honestly|really(?!\?)|(?:that )?makes sense|let us (?:do (?:it|this|that)|go|start|begin|get started)|do not worry(?: about (?:it|that))?|as always|always|everything is (?:fine|okay|good|all right)|(?:i am )?(?:all )?ready(?: to go)?|i appreciate you"),
    ("filler", _DEAR),
    ("filler", r"(?:i am )?back(?: now| again)?"),
    ("filler", r"uh huh|mm hmm|s[i\u00ed]|lah"),
    ("filler", r"(?:thanks|thank you)(?: (?:so much|very much|a lot))?(?: for (?:being (?:\w+ )?(?:upfront|up front|honest|open|clear|transparent)|asking|telling me|telling us|letting me know|letting us know|checking|the heads up))?|(?:i )?appreciate (?:it|that|you (?:asking|telling me|letting me know))"),
]]

_ENDS = r"(?=\s*(?:$|[,.?!;:]|\b(?:at all|so|no|because|and|but|please|though|actually|thanks|sorry|honestly|either|really|one bit|today|sir|ma'am|okay|for)\b))"
_TO_THAT = rf"(?: (?:with|to|about|for) (?:{_YOU_RECORDING}|{_THAT}|you doing that|the idea))?{_ENDS}"
# Objections to whatever was just asked. They outrank any politeness in front of
# them: "sure, I mind" is not a yes.
_REPLY_OBJECTS = [re.compile(p) for p in [
    rf"\byou (?:do|will) not have (?:it|that|my {_PERMISSION})\b|\b(?:i|we) (?:can|will|do|could) not give (?:you )?(?:it|that|my {_PERMISSION})\b",
    rf"\b(?:i|we)(?: \w+ly)? (?:do not|did not|never|will not|can not|would not|have not|am not going to|are not going to)(?: \w+ly)? (?:agree|agreed|consent|consented|authorize|permit|allow|approve)(?: (?:to|of))?(?: {_THAT})?{_ENDS}",
    rf"\b(?:i|we)(?: \w+ly)? (?:do not|did not|would not|never)(?: \w+ly)? (?:want|wanted|like)(?: (?:{_IT_THERE}|(?:my|our) \w+ (?:on|in) (?:there|{_IT_THERE}|the \w+)|the idea|to do that|to|you to(?: do that| do it)?|you doing that))?(?: (?:to be |being )?{_RECORDED})?{_ENDS}",
    rf"\b(?:i|we)(?: \w+ly)? (?:will |would |have to |must |do )?(?:decline|disagree|object|refuse|pass)(?:(?: to)? {_THAT})?{_ENDS}|\bhard pass\b",
    rf"\b(?:rather|prefer)(?: (?:that|if|to))?(?: (?:you|we|i|it|this|that|just))*(?: did| do| was| would| to)? (?:not|skip|pass)(?: (?:to be|to|do|have|be)(?: {_THAT})?| {_THAT})?{_ENDS}",
    rf"\b(?:can|could) (?:we|you) (?:\w+ )?not(?: do {_THAT})?{_ENDS}|\bhow about (?:you|we) (?:do )?not\b",
    rf"\b(?:appreciate|like|love|prefer|better)(?: it)? if you (?:did|would|do) not\b(?! mind)(?: do {_THAT})?{_ENDS}|\bwish you would not\b|\blike (?:you|it|this|that) (?:not to|to not)(?: be)?{_ENDS}",
    rf"(?<!\bi )(?<!\bwe )(?<!\byou )(?<!\bthey )\bdo not(?: do {_THAT})?(?: please)?\s*(?:$|[.,!;])|\bplease do not\b",
    r"(?<!\bnot )\bi(?: (?:do|would|really|kind of|actually|sort of|definitely|certainly))* mind\b",
    rf"\b(?:i|we)(?: \w+ly)?(?: do)? (?:have|have got|would have) (?:a |an |some |big |real |serious |major |huge )*(?:problem|issue|objection)s?{_TO_THAT}",
    rf"\b{_THAT} (?:is|would be|will be|might be|could be)(?: (?:really|actually|kind of|going to be|definitely|sort of|just))* (?:a|an)(?: (?:big|real|huge|bit of a|major|little|hard))* (?:problem|issue|no|no go|deal breaker|dealbreaker){_ENDS}",
    rf"\b{_THAT}(?: (?:really|actually|kind of|sort of|does|would|honestly))* (?:bothers?|bugs?|upsets?|offends?) (?:me|us)\b",
    rf"\b{_THAT} (?:is|would|will|does|do|did)(?: \w+ly)? not (?:be |going to |really |even |at all |quite |very |exactly |so )*(?:okay|fine|all right|cool|good|great|acceptable|work|happen|happening|fly|sit well|sit right|allowed){_ENDS[:-1]}| with (?:me|us)| for (?:me|us))",
    rf"\b(?:i am|we are|i feel|i do|i would)? ?not(?: (?:really|very|at all|entirely|too|quite|exactly|totally|so|feeling|feel|super|completely|all that|be|actually))* (?:okay|comfortable|happy|fine|cool|good|all right|on board|up for that|down with that|interested|(?:doing|having) (?:that|this)){_TO_THAT}",
    rf"\b(?:i|we)(?: \w+ly)? (?:do not|never)(?: \w+ly)? do (?:(?:any|phone|call) )?(?:recordings?|recorded (?:calls?|lines?|conversations?)|taping){_ENDS}",
    rf"\buncomfortable{_TO_THAT}",
    r"\b(?:i am|we are) not (?:willing|open to (?:that|this|it)|prepared|agreeing|agreeable)\b",
    rf"\b{_THAT} (?:will|would|is) not (?:be )?(?:necessary|needed)\b",
    rf"\b(?:do|will|am|are) not (?:want to |going to |wanna )?(?:talk|talking|continue|do this|have this conversation)(?: then| anymore| any more| now)?{_ENDS}",
    r"^(?!.*\b(?:when|once|after) (?:i|we|you|the|they|it)\b).*\b(?:turn|shut|switch|leave|keep) (?:it|that|this|the)(?: \w+)? off\b",
    r"\bskip (?:it|that|this|the)\b|\blet us not\b|\bput (?:it|that) away\b",
    rf"\bwithout (?:it|that|{_IT_THERE}|the recorder|the recording|recording|being recorded)\b",
    r"\b(?:i said no|(?:that|it) is a (?:hard |firm )?no|the answer is no|(?:have|going|got) to say no|i (?:will|would) say no)\b(?! problem)",
]]
_REPLY_FIRM_NO = re.compile(
    r"\b(?:absolutely|of course|certainly|definitely|hell|heck|god|oh god|lord|heavens|goodness|gosh|fuck|obviously|probably|please)(?:,)? (?:no|not)\b(?! (?:problem|issue))"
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
    r"\b(?:no|not|never|nobody|without|guess|suppose|maybe|perhaps|depends|kind of|sort of|between us|if|unless|once|until|only|except|but|though|although|however"
    r"|as long as|provided|condition|sure about|think about|hold on|wait|hang on|have to|rather|prefer|worried|worries|concern\w*|nervous"
    r"|weird|creepy|uncomfortable|private|let you|delete|erase|stop|off|what for|why|permissiongiven what|lawyer|attorney|changed my mind|second thought"
    r"|legal|choice|ask|check with|listen\w*|hear|hesitant|reservations?|hate|bothers?|mind|problem|skip|just|long will|who (?:gets|sees|hears|else))\b"
)
# A sentence of its own that has plainly gone on to what they came to talk about. Anything pointing
# back ("that", "it"), any condition, and anything about recording rules it out.
_BUSINESS = re.compile(
    r"\b(?:premiums?|polic(?:y|ies)|mortgage|coverage|insurance|quotes?|rates?|deductible|beneficiar(?:y|ies)|annuit(?:y|ies)"
    r"|medicare|medicaid|401k|ira|retirement|retire|retiring|claim|budget|pipeline|disability|pension|roth|income|savings|taxes)\b"
)
# The rest of life. These words are looser, so the sentence has to be a whole one
# about somebody's own affairs, with nothing uneasy or negative anywhere in it.
_DAILY_LIFE = re.compile(
    r"\b(?:loans?|lender|bank|bills?|debts?|payments?|payoff|refinance|equity|closing|escrow|inspection|realtor|application|paperwork|documents?|forms?"
    r"|accounts?|jobs?|office|business|sales|leads?|prospects?|scripts?|pitch|opener|numbers?|goals?|quarter|project|deadline|schedule"
    r"|knee|hip|shoulder|surgery|hospital|medications?|prescription|test results|appointment|statement|therapy|blood pressure"
    r"|house|home|roof|kitchen|garden|yard|car|truck|apartment|rent|trip|vacation|flight|recipe|dinner|lunch|breakfast|groceries"
    r"|school|homework|math|science|teacher|coach|college|weekend|weather|traffic|letter)\b"
)
_ITS_OWN_SUBJECT = re.compile(r"\b(?:i|my|we|our|your|what|how|did|does)\b")
_NOT_DAILY_LIFE = re.compile(
    r"\b(?:dreams?|joking|kidding|funny|hope|sue|court|police|report|careful|regret|sorry|supposed|people|nothing|see you|rules?|ask|what a|what an"
    r"|you (?:are|will|better|had|can|may|must|should|need|people))\b"
)
_NOT_BUSINESS = re.compile(
    rf"\b(?:record\w*|tap(?:e|ed|ing)|that|this|it|if|unless|once|until|when|only|just|but|except|without|off|leave|keep|skip|out|mind|problem"
    rf"|permission|consent|agree|private|privacy|confidential|lawyer|attorney|share|delete|stop|first|before|after|against|wait|allow\w*|never"
    rf"|provided|as long as|however|comfortable|rather|prefer|policy is|requires?|says?|prohibits?|forbids?|{_PEOPLE}|no)\b"
)
_FRESH_START = re.compile(r"(?:[.!;]|\b(?:so|anyway|now))\s*$")
_PLEASANTRY = re.compile(
    r"(?:how are you|how have you been|how is it going|how are things)(?: (?:doing|today|doing today))*"
    r"|good (?:morning|afternoon|evening)|nice to (?:meet|see) you|let us get started|you (?:start|go first)(?=\s*(?:$|[.!]))|(?:i am )?ready when you are"
    r"|what (?:do you need|do you want|would you like|do you have to)(?: to)?(?: know)?(?: from (?:me|us))?(?=\?)|where (?:do|should|shall) (?:we|i) (?:start|begin)"
)


_GREETED = "pleasantry"


# "I'm sixty four, by the way." A plain fact about themselves, in one of the few
# shapes that cannot be an answer to anything.
_NUMBER = (
    r"(?:\d+|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)(?: \w+)?)"
)
_FACT = re.compile(
    rf"(?:(?:so|and|anyway|now|well|okay|um|uh),? )*(?:(?:i|we) (?:am|are|will be|just turned|turned) {_NUMBER}"
    r"|(?:i|we) (?:am|are) (?:calling|looking|trying|retiring|retired|married|divorced|widowed|from|moving)"
    rf"|(?:i|we) (?:have|have got|got) (?:about |around |only )?(?:{_NUMBER}|a|an|my|our|some) \w+"
    r"|(?:i|we) (?:live|work|worked|retired|bought|sold|moved|paid|called|was born|were born)"
    r"|my (?:\w+ )?(?:name|birthday|number|address|email|job|doctor|agent|daughter|sister|brother|neighbor|premium|rate)(?:'s)? (?:is|was|went|has|just|said|told))\b"
)
_NOT_A_FACT = re.compile(
    r"\b(?:rights?|reasons?|doubts?|questions?|conditions?|reservations?|request|feeling|favor|say|said|hear\w*|leaving|going|done|out|end|quit|hang\w*"
    r"|minute|second|moment|bad|sick|tired|enough|offended|furious|choice|too|see|know|guess|think|figured|assume|believe|better|different|ideas?|plan|suggestion|proposal|yesterday|soul)\b"
)


def _is_business(sentence: str) -> bool:
    # "Now, about that annuity": the "that" is the annuity's.
    sentence = re.sub(rf"\babout that (?={_BUSINESS.pattern[2:]})", "about the ", sentence)
    if _NOT_BUSINESS.search(sentence):
        return False
    return bool(_BUSINESS.search(sentence)) or bool(
        (_DAILY_LIFE.search(sentence) and _ITS_OWN_SUBJECT.search(sentence)
         or _FACT.match(sentence) and not _NOT_A_FACT.search(sentence))
        and not any(rx.search(sentence) for rx in (_NOT_DAILY_LIFE, _NEGATIVE, _AVERSE)))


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
    return re.sub(rf"{_GREETED}\\?", f"{_GREETED}.", _PLEASANTRY.sub(_GREETED, _GRANT.sub(_GRANTED, reply)))


def objects(reply: str) -> bool:
    """Whether a reply objects in words, rather than with a bare no."""
    reply = _hear_grants(reply)
    return any(rx.search(reply) for rx in _REPLY_OBJECTS) or bool(_CHANGED_MIND.search(reply))


def only_examples(reply: str) -> bool:
    """Whether every objection in a reply is an example of one, and not the speaker's own."""
    return objects(reply) and not objects(" ".join(s for s in sentences(reply) if not _second_hand(s, direct=True)))


_PLAIN_NO = re.compile(rf"(?:(?:oh|um|uh|well|goodness|gosh|heavens),? )*no(?:,? {_DEAR})?\s*[.!]?")
# Straight after "this is being recorded", with nothing else on the table yet,
# this is what "that feels wrong" and "are you allowed to?" are about.
_POINTS_AT_IT = re.compile(
    r"^(?:[^.?!]{0,40}\b(?:that|this|it|those|them|then)\b|do (?:i|we|you) have to\b|(?:are|do|did|must|should|could|can|would|will|why|who|since when|how come)(?: do| are)? you\b(?! (?:hear|see)\b)|did (?:i|we)\b|[^.?!]{0,40}\b(?:(?:un ?)?record\w*|prefer\w*|not|never|nobody)\b)"
)


def read_reply(reply: str, ask: Ask, names: frozenset[str] = frozenset()) -> str:
    """
    What a reply to that question amounts to.

    AGREES and DECLINES are both earned. UNSURE has a no, a condition or a
    hedge in it and may be an objection. UNCLEAR is simply not an answer.
    """
    if ask.kind == WARY:
        return _read_wary(reply, ask, names)
    if objects(reply):
        return DECLINES
    if ask.offer and not _LEAVE_IT.search(reply):
        # "I can stop if you want." "Yes, that's fine." It may be fine to stop.
        answer = read_reply(reply, replace(ask, offer=""), names)
        return UNSURE if answer == AGREES else answer
    kind, reply = ask.kind, _hear_grants(reply)
    if ask.against:
        if re.match(rf"(?:(?:yes|yeah|yep|well|actually|um|uh|oh),? )*{ask.against}(?:,? (?:yes|yeah|actually|sorry))*\s*(?:$|[.!,])", reply):
            return DECLINES
        reply = re.sub(rf"^((?:no,? |oh,? )*){ask.against} not(?=,? ?(?:no)?\s*(?:$|[.!]))", rf"\1{_GRANTED}", reply)
    if kind == MIND:
        if _REPLY_FIRM_AFTER_MIND.search(reply):
            return DECLINES
        reply = re.sub(r"^((?:no,? |oh,? )*)(?:of course|certainly) not\b", rf"\1{_GRANTED}", reply)
        reply = re.sub(r"^((?:no,? )*)not me(?=\s*(?:$|[.!,]))", rf"\1{_GRANTED}", reply)
        reply = re.sub(r"^((?:no,? |oh,? )*)(?:i|we) (?:do|would) not care(?: at all)?(?=\s*(?:$|[.!,]))", rf"\1{_GRANTED}", reply)
        reply = _YOU_ARE_FINE.sub(rf"\1{_GRANTED}", reply)
    elif re.match(rf"(?:\w+,? )?{_NOT_A_BIT}\b", reply):
        return DECLINES if kind == OKAY else UNSURE

    if ask.echo:
        if re.search(rf"(?:^|[,.!] ?|\b(?:actually|no|well|um|uh) ){ask.echo} not(?=[,.!]|$)", reply):
            return DECLINES
        reply = re.sub(rf"(^(?:\w+, )?|[,.!] |\b(?:yes|yeah|yep|sir|ma'am) ){ask.echo}(?: indeed)?(?=\s*(?:$|[,.!]|yes\b|yeah\b))", r"\1yes", reply)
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
    if ask.none_is_yes and _PLAIN_NO.fullmatch(reply):
        return AGREES
    if kind == MIND and not leftover:
        # A bare no is the polite answer to "do you mind?". A bare yes may not be.
        # With a "please" or a "sorry" on it, neither is polite any more.
        return UNSURE if agreed or "no" in kinds and re.search(r"\b(?:please|sorry|thanks?)\b", reply) else UNCLEAR
    if (kind in (OKAY, MIND, LOOSE) or ask.against) and (kind == MIND or not agreed) and leftover and not all(map(_is_business, sentences(leftover))):
        # They were asked, and what they said is not a yes this module knows.
        # "That makes me uneasy" and "maybe next time" end up here, with every
        # way of putting it that nobody has thought of.
        return UNSURE
    if kind == TOLD and not agreed and _POINTS_AT_IT.search(leftover) and not _is_business(sentences(leftover)[0]):
        return UNSURE
    open_question = leftover.endswith("?") and (kind != TOLD or bool(_SURPRISED.search(reply)))
    return UNSURE if open_question or "no" in kinds or _REPLY_OPEN.search(leftover) else UNCLEAR


def allows_it(reply: str, names: frozenset[str] = frozenset()) -> bool:
    """"Yes, you can record." It names what it agrees to, so it need not follow the question."""
    return bool(_ANY_RECORD.search(reply)) and read_reply(reply, Ask(OKAY), names) == AGREES


def _read_wary(reply: str, ask: Ask, names: frozenset[str]) -> str:
    """
    What is said to a question about the recording that did not ask to make it.

    Never AGREES. A plain no to "are you upset?" and a sentence that is plainly about
    something else claim nothing, and all the rest is for a person to hear.
    """
    if ask.offer:
        return UNSURE if accepts_stopping(reply, ask.offer) else UNCLEAR
    if objects(reply):
        return DECLINES
    heard = _hear_grants(reply)
    if _ONLY_NOISE.fullmatch(heard) or all(map(_is_business, sentences(heard))):
        return UNCLEAR
    kinds, leftover = _words_of(heard, names)
    plain_no = "no" in kinds or "none" in kinds or bool(re.match(rf"(?:\w+,? )?{_NOT_A_BIT}\b", heard)) or _GRANTED in heard
    if ask.no_is_fine and plain_no and "yes" not in kinds and (
            not leftover or not _REPLY_OPEN.search(re.sub(_NOT_A_BIT, " ", leftover))):
        return UNCLEAR
    return UNSURE


# "Should I not be recording this?" A no to that can mean no, you should not.
_ASKED_BACKWARDS = re.compile(r"\b(?:should|shall|can|could|may|would|do|am|are|did) (?:i|we) not\b|\bme not to\b")
_LOOKED_FOR = re.compile(r"\b(?:see|seen|saw|find|found|lost) (?:the|that|my|our) recording\b")
_ITS_NAME = re.compile(
    rf"\b(?:the|this|that|my|our) (?:whole )?(?:{_RECORDING}|recorder)\b|\b(?:to|about|with|against) (?:any |being )?recording\b(?! (?:the|a|an|your|his|her|their|studio|artist)\b)")


def brings_it_up(text: str) -> bool:
    """
    Whether a turn mentions that this conversation is recorded, however it is put.

    Questions about whether the machine works are let go by, and so is a recording
    somebody made some other time.
    """
    text = _LOOKED_FOR.sub(" ", _PLAYED_BACK.sub(" ", text.replace("county recorder", "county")))
    return any((raises_recording(s) or bool(_ITS_NAME.search(s)) or _touches_it(s) or permission_question(s))
               and not (_LOGISTICS.search(s) or _YOURS.search(s) or _AN_OLD_ONE.search(s))
               for s in sentences(text))


def settles_it(reply: str, asked: str, names: frozenset[str] = frozenset()) -> bool:
    """
    Whether the reply to a turn that brings the recording up is one this module knows
    to have nothing against it: a clear yes, a plain no to "does it bother you?", or a
    sentence that is plainly about something else.
    """
    heard = _hear_grants(reply)
    if all(map(_is_business, sentences(heard))):
        return True
    ask = read_ask(asked, False)
    if ask.kind == ELSEWHERE or _ONLY_NOISE.fullmatch(heard):
        return False
    if _ASKED_BACKWARDS.search(asked) and not (_KEEP_GOING.search(heard) or _CARRY_ON.search(heard)):
        return False
    answer = read_reply(reply, ask, names)
    return answer == AGREES or ask.kind == WARY and answer == UNCLEAR


def seconds(reply: str) -> bool:
    """"Same." It says nothing alone, and yes straight after somebody else's yes."""
    return bool(re.fullmatch(r"(?:(?:oh|and|yeah|yes),? )*(?:same|same here|same for me|me too|likewise|ditto)[.!]?", reply))


# What people ask before they say yes to it.
_ABOUT_THE_RECORDING = re.compile(
    r"^(?:\w+,? ){0,2}?(?:is (?:it|that|this) (?:just |only )?for (?:you|me|us|your \w+)|record what|who (?:gets|sees|hears|listens|else)|where does (?:it|that) go"
    r"|what (?:do|will) you do with (?:it|that)|what happens (?:to|with) (?:it|that))\b[^.?!]*\?\s*$"
)


_WONDERS = re.compile(
    r"(?:(?:oh|um+|uh+|hmm+|well|okay|sorry|so|and|wait|but|i am not sure),? )*(?:what|huh|pardon|sorry|record(?:ing)?(?: what)?|(?:for )?what(?: for)?|why|how come"
    r"|(?:what|why) (?:do|did|would|are|will|is|was)\b(?!.*\b(?:if|only|unless)\b)[^.!?;]*|(?:is|are) (?:it|that|this|they) (?:just |only )?for [^.!?;]*|who (?:gets|will|sees|hears|listens|else)\b[^.!?;]*"
    r"|where (?:does|will|do) [^.!?;]*|how long (?:do|will) [^.!?;]*)\s*[?.!]*"
)


def asks_about_it(text: str) -> bool:
    """"What for?" and nothing beside it: no condition, no "maybe", and no other question."""
    return bool(_WONDERS.fullmatch(text))


def stays_on_recording(reply: str, names: frozenset[str]) -> bool:
    """
    Whether "is that okay?", asked straight after this reply, would still be
    about recording. "My son is here too" gives it something else to mean.
    """
    return (raises_recording(reply) or bool(re.match(r"(?:\w+,? )?(?:why|what for|how come)\b", reply))
            or bool(_ABOUT_THE_RECORDING.search(reply)) or not _words_of(_hear_grants(reply), names)[1])


def _is_plain_yes(kinds: list[str], kind: str, reply: str) -> bool:
    if "shrug" in kinds and "permission" not in kinds:
        return False  # "Right, yeah, sure" and "yeah, I don't care" are not a plain yes
    if re.search(rf"{_GRANTED},? no[.!]?$", reply):
        return True  # "I don't mind, no."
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


# ---- taking it back, later on -------------------------------------------------------
#
# Once the recording has come up it stays up. Whoever said yes may change their mind
# after a sentence of small talk or of business, and does not say "the recording" again
# when they do: "actually, can you turn it off?"
_IT_THEN = rf"(?:{_IT_THERE}|the (?:\w+ )?(?:{_RECORDER}|{_DEVICE}))"
_TURNS_OFF = r"(?:turn|switch|shut|power|flip|click)(?:ing|ed)?"
# "I'll turn it off" and "did you turn it off?" ask nobody to, and "don't turn it off" asks not to.
_NOBODY_ASKED = re.compile(
    r"(?:\b(?:i|we|they|he|she) (?:(?:just|already|have|had|will|did|can|always|never|usually|am|are|was|were|going to|should|could|forgot to|need to|have to)(?: not)? ){0,4}"
    r"|\b(?:did|have|had) (?:you|i|we|he|she|they|somebody|someone|anybody|anyone) (?:\w+ )?|\b(?:not|never)(?: (?:have|need|want|like|going|got))?(?: you| me| us)?(?: to)? |\bno need to |\b(?:forgets?|forgot) to )$"
)
_SHALL_WE = re.compile(r"\b(?:can|could|may|might|should|shall|would) we (?:\w+ )?$")
_SWITCHED_OFF = re.compile(rf"\b{_TURNS_OFF} (?:(?:{_IT_THEN}|yours)(?: \w+)? (?:off|down)|off (?:{_IT_THEN}|yours))\b|\b(?:it|that|this) (?:be )?(?:turned|switched|shut) off\b")
_IF_LATER = re.compile(r"\b(?:when|once|after) (?:i|we|you|the|they|it)\b")
_WITHDRAWN = [re.compile(p) for p in [
    rf"\b(?:i|we) {_ADVS}(?:(?:do|did|will|can|could|would|have) not|never|am not|are not) {_ADVS}(?:consent|consented|consenting)\b(?! to (?:the|a|any|surgery)\b)",
    rf"\b(?:i|we) {_ADVS}(?:(?:do|did|will|can) not|never) {_ADVS}(?:give|gave|given) (?:you |anyone |any )*(?:my |our )?{_PERMISSION}\b",
    rf"\byou {_ADVS}(?:do|did) not {_ADVS}have (?:my|our) {_PERMISSION}\b",
    r"\bnot (?:want|like|need) (?:any|a|there to be a) record of (?:this|it|us|that|me)\b",
    rf"\b(?:i|we) (?:withdraw|revoke|take back) (?:my|our) {_PERMISSION}\b",
    rf"(?<!not )\b(?:i|we) {_ADVS}(?:object|refuse)(?: (?:that|this|it|all of (?:this|that|it)|any of (?:this|that|it))| to (?:that|this|it|allow|consent|agree)\b.*)?{_END}",
]]
# "Put that on the record" and "keep this off it", said of this conversation.
_ON_THE_RECORD = re.compile(r"\b(?:not|never)\b[^,.?!;]{0,12}\b(?:put|have|get|want|keep|leave) (?:this|that|it|me|us|any of (?:this|that|it)|anything|my \w+) (?:on|in) (?:the )?record(?:ing)?\b(?! (?:player|sleeve))")
_STOPS_IT = r"(?:stop|quit|pause|kill|delete|erase|destroy|wipe|scrap|trash|ditch)(?:p?ed|d|ping|ing)?"
_PUTS_IT_OFF = [re.compile(p) for p in [
    # can we pause it, would you mind stopping that, I would like you to stop, let us stop it
    rf"\b(?:can|could|shall|may|might|should|would|will|let|like|want|need|mind|possible to|better to|time to|you can|you could|rather|prefer)\b[^,.?!;]{{0,30}}?\b{_STOPS_IT}(?: {_IT_THEN}| now| there| here)*(?: now| there| here| for \w+(?: \w+)?| please|, please)*{_END}",
    rf"(?:^|[,.?!;] ?|\b(?:please|just|now|so|and|then|no|wait|hold on|actually) )(?:{_STOPS_IT}|end) {_IT_THEN}\b",
    rf"\b(?:can|could|shall|may|might|should|would|let|like|want|need|mind|you can|you could|rather|prefer)\b[^,.?!;]{{0,30}}?\bend(?:ing)? {_IT_THEN}\b",
    # I'd feel better if it was off, I want it off, can this be off, maybe leave it off
    rf"\b(?:it|that|this|{_IT_THEN}) (?:(?:to|was|were|is|be|being|stays?|stayed|got|gets|could|can|completely|all|just) ){{0,3}}(?:off|stopped|paused|gone|away|deleted|erased|not on|not running)\b(?! (?:the|my|your|his|her|to|from|with|by) (?!table|room|desk)\w+)",
    rf"\bnot (?:while|with|when|until) {_IT_THEN}(?: (?:is|on|off|running|going|here|there|still))*{_END}",
    rf"\b(?:break|rest) from {_IT_THEN}{_END}",
    rf"\b(?:off|away|down)\b(?=[^,.?!;]{{0,12}}{_END}).*\bplease\b|\b(?:put|take|leave|keep|get|have) {_IT_THEN} (?:off|away|down|out)\b",
    rf"\b(?:not|without) (?:(?:think|i|we|have|having|keep|keeping|leave|leaving|want|wanting|need|like|run|running) )*{_IT_THEN}(?: (?:on|running|going|here|there|after all|any ?more))?{_END}",
    rf"\b(?:does|must|should|has) {_IT_THEN} (?:(?:have|need|got|really|still) )*(?:to )?(?:be |stay |keep )?(?:on|running|going)\b",
]]
_REVERSED = re.compile(
    r"^(?:(?:oh|um+|uh+|er+|well|okay|hey|sorry|so|but|and|hmm+|yeah|look|listen|you know(?: what)?|just|honestly),? ){0,4}"
    r"(?:(?:no|sorry)[,.]? ){0,2}(?:(?:actually|wait|hold on|hang on|one (?:second|minute|moment)|scratch that|never ?mind|excuse me|on reflection|come to think of it|thinking about it)[,.]? ?){1,3}"
    r"(?:(?:no|not|never|do not|better not|maybe not|please no|please do not)\b(?! (?:problem|worries|idea|rush|doubt|kidding|wonder|matter|only|just|to mention|bad|yet)\b)|stop\b|$|[.!]$)"
)
_SECOND_THOUGHTS = re.compile(
    rf"{_CHANGED_MIND.pattern}|\bon (?:second|further|reflection)\b(?: thoughts?)?|\b(?:second thoughts|thought better of|scratch that|i take (?:that|it|this) back|take back (?:what i|my)|better not|maybe not|rather not|rather you did not"
    rf"|not (?:so |too |really |that |entirely |quite )?(?:sure|comfortable|happy|okay|easy|keen) (?:about|with|on) (?:it|that|this){_ENDS}|no to (?:it|that|this|the {_RECORDER})|off the record|(?:is|be|stays?|keep (?:it|this|that)) private|between (?:us|you and me|ourselves)|regret (?:saying|agreeing)|should not have (?:said|agreed)|said yes too"
    rf"|(?:never|did not) (?:really |actually |even )?(?:say|said|agree|agreed) (?:yes|okay|so|to (?:it|that|this|any of this)){_ENDS}|(?:get|opt|way|back) out of (?:it|that|this|being|the {_RECORDING}))"
    rf"|{_CAUGHT_OUT.pattern}"
)
# "Hold on." Not "hold on, my son is at the door."
_HOLDS_ON = re.compile(
    r"^(?:(?:oh|um+|uh+|well|okay|hey|sorry|so|but|and|no|actually),? )*(?:wait|hold on|hang on|hold it)\b(?:$|[ ,.!?]*$|.*\b(?:that|this|it|not|no|you|we|before|what|why)\b)")
# "I'd rather drop it", said of the policy they were asked about.
_ENDS_BUSINESS = re.compile(rf"\b(?:cancel|drop|lose|end|close|cut) {_IT_THERE}\b")
# "Is your premium still two hundred?" "Actually, no." That no has something else to be about.
_ASKED_A_FACT = re.compile(r"^(?:(?:so|and|okay|now|great|thanks|good),? )*(?:is|are|was|were|do|did|does|have|has|had) (?:you|your|the|there|they|he|she|it|that|this)\b(?!.*\b(?:record\w*|okay|ready|sure|start|begin|happy|comfortable|want|like|mind)\b)")
# Its name is also a verb, and "switch it off" names no games console.
_AS_A_VERB = re.compile(rf"\bswitch(?:ing|ed)? (?=off\b|{_IT_THERE}\b)")
# Talked about on client calls all day, and hardly ever what is to be switched off.
_ALSO_INSURED = re.compile(r"\b(?:car|truck|engine|computer|screen|speakers?)\b")


# "How's the back?" "Not good."
_HOW_IT_IS = re.compile(r"(?:(?:oh|well|um|uh|honestly),? )*(?:(?:i am|it is|we are) )?not (?:so |too |very |all that |really |that )*(?:good|great|okay|fine)\b(?! with\b)")


def names_something_else(text: str, before: str = "", after: str = "") -> bool:
    """Whether a television, an oven, or the like is what "it" is, here or in the turns beside this one."""
    near = [_ALSO_INSURED.sub(" ", s) for turn in (before, after) for s in sentences(turn)
            if not (_is_business(s) or raises_recording(s))]
    return any(_APPLIANCE.search(_AS_A_VERB.sub("turn ", s)) for s in [text, *near])


def _says_to_switch_off(sentence: str) -> bool:
    return any(_SHALL_WE.search(before) or not _NOBODY_ASKED.search(before)
               for before in (sentence[:m.start()] for m in _SWITCHED_OFF.finditer(sentence)))


def wants_it_off(text: str, before: str = "", after: str = "", consent_needed: bool = False) -> str:
    """
    What "turn it off", "I refuse" or "I don't consent" amounts to when the recording has
    already come up in this window: REFUSED, DOUBTFUL when it is for later on, or nothing.

    A television beside it can only be what is to be switched off. Nobody refuses one, and
    where consent is needed a person is shown "turn that off" even then.
    """
    aside = names_something_else("", " ".join(sentences(before)[:-1])) and not names_something_else("", last_sentence(before))
    elsewhere = names_something_else(text, "" if aside else before, after)
    text = _GRANT.sub(_GRANTED, text)
    said = [s for s in sentences(text) if not _second_hand(s)
            and (re.search(r"\b(?:can|could|may) we\b", s) or not _only_offers(s, False, False))]
    if any(rx.search(s) for rx in (*_WITHDRAWN, _ON_THE_RECORD) for s in said
           if not (elsewhere and any(told.search(s) for told in _STORY))):  # what a witness says on it
        return REFUSED
    off = [s for s in said if _says_to_switch_off(s)]
    if elsewhere:
        return DOUBTFUL if off and consent_needed else NOTHING
    if off and aside:
        return DOUBTFUL  # "The TV's on, sorry. So, your premium." "Turn it off."
    return REFUSED if any(not _IF_LATER.search(s) for s in off) else DOUBTFUL if off else NOTHING


_NOT_ON_RECORD = re.compile(
    r"\b(?:do|would|will|did) not (?!(?:\w+ )?(?:have|find|know|think|see|remember|recall|need|keep|forget|believe)\b)[^.?!;]{0,40}\brecord(?:ed|ing)?\b(?! (?:player|high|low|number|store|label)\b)")


def objects_unprompted(text: str, before: str = "", after: str = "", consent_needed: bool = False) -> str:
    """
    The same words in a window where the recording has not come up at all.

    "Don't put this on the record" and "turn it off, I don't consent" can hardly be about
    anything else. "Turn it off" by itself is what people say about a television, so it is
    a possible objection only where a recording is not processed without consent: whoever
    releases that one is shown the words.
    """
    if wants_it_off(text, before, after) == NOTHING:
        said = sentences(_GRANT.sub(_GRANTED, text))  # "I don't care if you record."
        return DOUBTFUL if consent_needed and any(map(_NOT_ON_RECORD.search, said)) else NOTHING
    said = sentences(text)
    off = any(map(_says_to_switch_off, said))
    if off and any(rx.search(s) for rx in _WITHDRAWN for s in said):
        return REFUSED
    return DOUBTFUL if consent_needed or any(_ON_THE_RECORD.search(s) or "record of" in s for s in said) else NOTHING


def takes_it_back(text: str, before: str = "", after: str = "", whatever_else: bool = False) -> bool:
    """
    Whether a turn said after the recording came up may be somebody changing their mind
    about it, in words that never mention it. `before` and `after` are what is said on
    either side, which can show that it is about something else, unless `whatever_else`.
    """
    if not whatever_else and names_something_else(text, before, after):
        return False
    text = _GRANT.sub(_GRANTED, text)
    asked = last_sentence(before)
    for sentence in sentences(re.sub(rf"\b(?:that|this) (?=(?:\w+ )?{_BUSINESS.pattern[2:]})", "the ", text)):  # "end that policy"
        if _is_business(sentence) or _ENDS_BUSINESS.search(sentence) and _BUSINESS.search(before):
            continue
        if any(rx.search(sentence) and not re.search(r"\bnot (?:have to |need to |want you to )?(?:stop|pause|turn|delete)\b", sentence) for rx in _PUTS_IT_OFF):
            return True
        if _ORDER.search(sentence) or _SECOND_THOUGHTS.search(sentence):
            return True
    if _REVERSED.search(text) and not (_ASKED_A_FACT.search(asked) and asked.endswith("?")):
        return True
    if _HOLDS_ON.search(text) and not any(_is_business(s) for s in sentences(text)):
        return True
    if asked.startswith("how ") and _HOW_IT_IS.match(text):
        return False
    # "Any kids?" "I don't like that." Whatever they were asked, that is no answer to it.
    return any(rx.search(text) for rx in _REPLY_OBJECTS) and (
        whatever_else or not (asked.endswith("?") and _ASKED_A_FACT.search(asked)))


# ---- the recorder, by whatever name -------------------------------------------------
#
# "Is it okay if I use my Plaud?" "The mic is live." "Mind if an AI notetaker joins?" The
# recording comes up in all of them and the word does not. They are put into the words
# everything above knows, for hearing what is said back. They never make an announcement:
# somebody who agreed to "my Plaud" may not know what one does, so a yes to that is held.
_A_ = r"(?:(?:my|the|this|that|a|an|our|your) )?(?:(?:little|small|smart|voice|digital|automatic|ai|otter|new|trusty) )*"
_GADGET = r"(?:gadget|device|app|machine|thing|widget|gizmo|pen|pin|pendant)"
_NOT_PLACED = r"(?! (?:the|a|my|your|that|silent|vibrate|mute|hold|speaker|top|sale|charge|order)\b)"
_CAUGHT = rf"(?:{_THIS_TALK}|it|what|(?:(?:the|your|our|some|all the) )?(?:audio|sound|video|voices?))"
# "I need to transcribe grandma's letter."
_NOT_A_PAPER = rf"(?! (?:\w+'s|a|an|the|that|my|your|his|her|our|some|old) (?!(?:{_TALK}|{_PEOPLE}|audio|sound|video)\b)\w+)"
_BY_OTHER_NAMES = [(re.compile(p), to) for p, to in [
    (rf"\b{_A_}(?:plaud|plod)(?: (?:note|pin|pen|device|recorder|thing|app|gadget))*(?: (?:pro|s))?\b", "the recorder"),
    (rf"\b{_A_}(?:(?:ai )?note ?takers?|note taking (?:app|tool|thing|device|assistant|software|bot)|transcri(?:ption|bing|ber) (?:app|tool|service|software|thing|device|bot)|transcribers?"
     r"|dictaphone|dictation app|meeting (?:assistant|bot)|otter ai|fireflies ai|voice memos?(?: app)?)\b", "the recorder"),
    (rf"\b(?:my|the|this|our) (?:little )?(?:mics?|microphones?) (?:is|are) (?:{_ADV})?(?:on|live|hot|open|running){_NOT_PLACED}", "the recorder is on"),
    (rf"\b(?:my|the|this|a|our) (?:little )?(?:mics?|microphones?) (on|live|running|open)\b{_NOT_PLACED}", "the recorder on"),
    (r"\b(?:the |my |this |live )*transcription is (?:on|running|going)\b|\b(?:turned|switched) on (?:the |live )*transcription\b", "the recorder is on"),
    (rf"\b(i|we|me|us|to|just) video(?= (?:{_THIS_TALK}|it)\b|\s*\?)", r"\1 record"), (r"\bvideoing\b", "recording"),
    (r"\btak(?:e|es|ing) (?:the |my |some )?notes (?:with|using) (?:an?|my|the|this) (?:\w+ )?(?:app|ai|device|gadget|tool|bot|assistant)\b", "recording this"),
    (r"\b(?:my |an |the |a |our )?(?:ai|otter|note bot|bot)(?: (?:assistant|agent|helper|app|bot))? (?:(?:has |is |will |can |could |may |might |to )?(?:join(?:s|ed|ing)?|sit(?:s|ting)? in|on|listens?|be here|dial(?:s|ed)? in))\b", "the recorder is on"),
    (r"\b(?:run|do|start|get|make|have|keep|running|doing|making|keeping) (?:a|an|the|some) (?:live |full )*transcription\b", "make a recording"),
    (r"\bdo(?:ing)? an? (?:quick |little )?recording\b", "make a recording"),
    (rf"\bis (?:a|an) recording (?={_NICE}\b)", "is recording "),
    (rf"\b(?:tak|mak|shoot|gett|grabb)(?:e|es|ing)? (?:a|an|some) (?:quick |short |little )?(?:video|film|audio)(?: clip)? of {_THIS_TALK}\b|\b(?:get|grab) (?:a|an|some) (?:video|film|audio) of {_THIS_TALK}\b", "recording this"),
    (rf"\btranscribing\b{_NOT_A_PAPER}", "recording"), (r"\btranscribed\b", "recorded"), (rf"\btranscribes\b{_NOT_A_PAPER}", "records"),
    (rf"\btranscribe\b{_NOT_A_PAPER}", "record"),
    (rf"\b(?:mak|tak|keep|gett|hav|produc|creat)(?:e|es|ing) a transcript(?: of (?:{_THIS_TALK}))?|\bget a transcript(?: of (?:{_THIS_TALK}))?", "recording this"),
    (rf"\bcaptur(?:e|es)(?= {_CAUGHT}\b)", "record"), (rf"\bcapturing(?= {_CAUGHT}\b)|\bcapturing$", "recording"),
    (r"\b((?:call|line|conversation|meeting) (?:is|may be|will be|might be) (?:being )?)monitored\b", r"\1recorded"),
    (r"\b(us(?:e|es|ing)|have|having|got|run|running) otter\b", r"\1 the recorder"),
    (rf"\bcaptured(?= (?:on|by|for|so)\b|{_END})", "recorded"),
    # my phone is listening, this is taking notes, an app that writes down what we say
    (rf"\b(?:{_DEVICE}|{_GADGET}|ai)(?: here| there)? (?:will|is going to) (?:take (?:the |my |our )?notes|write (?:it |this |everything |it all )?down|listen(?: in)?)\b", "recorder is on"),
    (rf"\b{_A_}(?:{_DEVICE}|{_GADGET}) (?:that|which) (?:(?:takes|writes|types|gets) (?:down |up )?(?:(?:the |my |our )?notes|{_THIS_TALK})(?: down)?|listens)\b", "the recorder"),
    (rf"\b({_DEVICE}|{_GADGET}|ai|it|this|that) is (?:{_ADV})?(?:listening|taking (?:the |my |our )?notes|writing (?:it |this |everything )?down)\b", r"\1 is recording"),
    (rf"\b({_DEVICE}|{_GADGET}|ai|it|this|that) (?:{_ADV})?(?:takes|take|does|writes) (?:down )?(?:(?:the |my |our )?notes|{_THIS_TALK})(?: down)?\b", r"\1 is recording this"),
    (rf"\b({_DEVICE}|{_GADGET}|ai) (?:listens?|listen in|listens in)(?: in)?\b", r"\1 is recording this"),
    (r"\blisten(?:ing)?(?: in)? for (?:my |the )?notes\b", "recording this"),
    (rf"\b((?:have|got|leave|keep|put|had)(?: got)?) (?:my|the|this|a) (?:little )?(?:{_GADGET}) (?:running|going|on|listening)\b{_NOT_PLACED}", r"\1 the recorder on"),
    (r"\b(?:my|the|this) (?:little )?(?:gadget|gizmo|pendant|device|app) is (?:running|going|on|live)\b(?=\s*(?:$|[,.?!;]|\b(?:so|for|to|now|here|because|while)\b))", "the recorder is on"),
    (r"\b(?:switched|turned|put|switching|turning) this on (?=so (?:that )?(?:i|we|nothing)\b|for (?:my|the) notes)", "started the recorder "),
    (rf"\b(get|got|getting|have|having|put|putting|catch|want) ({_THIS_TALK}|it) (?:all )?on (?:video|film|audio)\b", r"\1 \2 on tape"),
]]
# "Can I record the video?" is said about this call at least as often as about any other. Of the
# picture or the sound of it, unless what comes next says whose it is.
_FOOTAGE = re.compile(
    r"\b(record(?:s|ed|ing)?) (?:(?:the|this|our|your|some|both|just|only|any|whole|full|entire) )*(?:(?:visuals?|video|audio|sound|screen|picture|image|voice|camera|webcam)s?(?: (?:and|or|and the|or the|as well as the) )?)+"
    r"(?! ?(?:calls?|chats?|meetings?|conferences?|sessions?|conversations?|interviews?|messages?|memos?|games?|clips?|from|that|which)\b)(?! of (?!(?:this|us|you|me|our|the (?:call|meeting|conversation))\b))"
)

# "Hold on, let me turn the TV down." What is switched off has a name, and it is no recorder.
_A_TV = (
    r"(?:the|that|this|my|our) (?:\w+ )?(?:tv|television|telly|radio|stereo|music|oven|stove|kettle|dishwasher|washer|dryer|microwave|vacuum|blender"
    r"|fan|heater|lights?|lamp|air conditioner|shower|tap|hose|faucet|alarm|xbox|playstation|nintendo)"
)
_SWITCHES_A_TV = re.compile(rf"\b(?:turn|switch|shut|power)(?:ing|ed)? (?:({_A_TV}) (?:off|down)|(?:off|down) ({_A_TV}))\b")


def in_other_words(text: str, footage: bool = True) -> str:
    """The text with whatever it calls the recorder, or the recording, put as "the recorder" and "this"."""
    text = _SWITCHES_A_TV.sub(lambda m: f"see to {m.group(1) or m.group(2)}", text)
    for rx, to in _BY_OTHER_NAMES:
        text = rx.sub(to, text)
    return " ".join((_FOOTAGE.sub(r"\1 this ", text) if footage else text).replace(" ?", "?").split()).replace(" .", ".").replace(" ,", ",").replace(" ?", "?")


# "I'll just take some notes." Usually on paper, so it raises nothing by itself. Said back to
# it, "turn it off" shows that it was not. A mic or a camera on a call is the same.
_TAKES_NOTES = re.compile(r"\btak(?:e|es|ing) (?:some |a few |down |my |the |quick )*notes\b")
_ON_A_CALL = re.compile(r"\b(?:mics?|microphones?|camera|webcam|transcript|transcription|ai)\b")


# "May I record this class?" It is what is going on in the room, so from there on it is this
# recording, and "don't record this class" is a no to it. "The" only with what is taught.
_IN_THE_ROOM = (
    r"(?:(?:this|our|today's|tonight's) (?:\w+ )?(?:class|lecture|speech|match|game|recital|concert|practice|rehearsal|wedding|race|dance|play|show|service|sermon|ceremony|funeral|performance|course|seminar|workshop|webinar)"
    r"|(?:the|my|your) (?:\w+ )?(?:class|lecture|speech|match|course|seminar|workshop|webinar))\b"
)
_ASKED_TO_RECORD = re.compile(
    rf"\b(?:i|we|me|us|my|okay to|all right to|fine to|permission to|mind)(?: (?!not\b|never\b)\w+){{0,3}} (?:{_RECORD}|{_RECORDING}) (?P<it>{_IN_THE_ROOM})"
    rf"|(?P<told>{_IN_THE_ROOM}) (?:is|will be|gets|may be) (?:{_ADV})?(?:being )?{_RECORDED}"
)


# "The recital" may be last year's, so the question itself is not read as one about this
# recording. A no to it afterwards is a no to this. What is also on television counts only
# where consent is needed.
_AN_OCCASION = re.compile(
    rf"\b(?:i|we|me|us)(?: (?!not\b|never\b)\w+){{0,3}} (?:{_RECORD}|{_RECORDING}) (?:the|your|our|his|her|their) (?:\w+ )?"
    r"(?P<it>recital|concert|practice|rehearsal|wedding|dance|service|sermon|ceremony|funeral|performance|(?P<tv>game|race|play|show))\b"
)


def recorded_here(text: str) -> list[str]:
    """What a turn says is being recorded, or asks to record, when it is a class or a match they are at."""
    return [(m.group("it") or m.group("told")).split()[-1] for m in _ASKED_TO_RECORD.finditer(text)]


def asked_to_record(text: str, television: bool = False) -> list[str]:
    """What is meant by "the recital" once somebody has asked to record it."""
    return [m.group("it") for m in _AN_OCCASION.finditer(text) if television or not m.group("tv")]


def as_this(text: str, things: set[str]) -> str:
    """The text with those things put as "this". Not "don't record over my show"."""
    if not things:
        return text
    return re.sub(rf"(?<!\bover )\b(?:this|that|the|our|my|your|today's|tonight's) (?:\w+ )?(?:{'|'.join(sorted(things))})\b", "this", text)


def may_mean_recording(text: str) -> bool:
    """Whether a turn names something that records, or that is only switched on."""
    return bool(_TAKES_NOTES.search(text) or _ON_A_CALL.search(text) or _HINTED.search(text))


def objects_to_notes(text: str, before: str) -> bool:
    """"I'm just taking notes." "I'd rather you didn't." Nobody minds a pen that much."""
    if not _TAKES_NOTES.search(last_sentence(before)) or names_something_else(text):
        return False
    return objects(text) or bool(_REPLY_NO.search(text)) and not _UNEASE.search(before)


# ---- asking again, or asking the next person ---------------------------------------------
#
# "Is it okay if I record this?" "Yes." "And you, Lee?" The question is the same one.
_AGAIN = frozenset(
    "and you yourself yourselves too also as well both all everyone everybody anyone anybody else sure really positive certain about what how same do are is does"
    " everything with that this it the recording recorded being for on your side end part here still so then now have i we your permission consent agree agreed right guys folks"
    " fine good cool okay comfortable happy just to be make be definitely absolutely completely totally other rest of group oh great thanks thank perfect him her them there"
    " mr mrs ms miss dr my friend sir ma'am hon honey dear next one more last up go goes".split()
)
# The same question, in words that may also belong to another one.
_AGAIN_MAYBE = _AGAIN | frozenset(
    "confirm yes no question thoughts percent hundred real serious seriously saying say said answer clear not she he they wife husband partner spouse a or"
    " may might shall second double check tell me let please one more want change changing mind decide decided think thinking feel feeling opinion can could would will does did if ask asking vote turn".split())
_ASKS_SURE = re.compile(r"\b(?:sure|positive|certain|really|definitely)\b")
# What is asked about in one word on every call, and is nobody.
_NO_NAME = re.compile(
    r"dental|vision|health|life|auto|medical|smoker|smoke|kids?|children|coffee|water|tea|today|tomorrow|been|doing|working|married|retired|allergies|drugs|alcohol|when|where|who|why|which"
    r"|else|anything|nothing|something|again|see|hear|see|ready|there|january|february|march|april|june|july|august|september|october|november|december"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|geico|allstate|progressive|aetna|cigna|humana|\w+ing|\d+")
# Asked for by who they are to somebody: "and your wife?", "the others too?"
_SOMEBODY_ELSE = re.compile(
    rf"(?:(?:and|so|okay|great|good|thanks|thank you|what about|how about|(?:is|are|does|do) (?:that|this|it) (?:\w+ )?(?:with|for)|(?:is|are|does|do))[, ]+)*(?:your|the|his|her|my) (?:\w+ )?"
    r"(?:(?:\w+ )?(?:with|beside|next to|behind) you|wife|husband|spouse|partner|fianc\w+|(?:better |other )?half|girlfriend|boyfriend|roommate|friend|sons?|daughters?|brothers?|sisters?|mom|mother|dad|father|parents|family|mrs|others?|other (?:one|two|person|people|guys?)"
    r"|rest(?: of (?:you|them|the \w+))?|two of (?:you|them)|lady|gentleman)"
    r"(?:,? (?:too|also|as well|there|here|okay|fine|good|agree|agrees|both|with (?:it|that|this)|(?:is|are|does|do) (?:he|she|they|that|it)|he|she|they|all right|comfortable|consent|mind))*\s*[?.]*"
    # "Is Dad okay with that?" Whoever that is.
    rf"|(?!(?:are|do|would) you\b)[^,.?!;]{{1,40}} {_AT_EASE} with (?:it|that|this)\s*[?.]*"
)
SAME, MAYBE = "same", "maybe"
# "Do you object?" "Having doubts?" "You don't sound sure." A yes to these is no yes.
_DOUBTS = re.compile(
    r"\b(?:disagree|object|refus(?:e|ing)|doubts?|regrets?|uneasy|hesita\w+|reluctant|unsure|not (?:sound|seem|look|feel|really|so|too|very|entirely|quite)|rather (?:not|i)|chang(?:e|ed|ing) (?:your|that) (?:mind|answer)|thinking twice|that back)\b"
    r"|^(?:(?:so|okay|then|and|oh|wait),? )*(?:it is |that is )?(?:a )?no(?: then)?\s*[?.]*$"
)


# "Are you happy with them?" "Is anyone else with you?" "Is it just you?" "Are you okay?" Words
# for asking again, and as likely about their insurer, the room, or a cough.
_ABOUT_THE_PERSON = re.compile(
    r"\bwith (?:them|him|her)\b|\b(?:any|some)(?:one|body)(?: else)?(?: there| here)? with you\b"
    r"|^(?:and |so |okay,? |great,? )*are you (?:still |both |all )?(?:okay|happy|good|fine|all right)(?: there| here)?\s*\?$"
)
_WHO_IS_THERE = re.compile(r"^(?:and |so |okay,? |great,? )*(?:(?:is|was) (?:(?:that|this) you|(?:it|this|that) (?:just|only) you)\b|are you (?:still )?(?:there|here)\s*\?$)")


def asks_again(text: str, names: frozenset[str], wavered: bool = False) -> str:
    """
    Whether a turn straight after the question about recording puts it again, or to somebody else.

    SAME when every word of it says so. MAYBE when one word is not known and may be a
    name: "and Marcus?" is, and "and dental?" is not. "All good?" does once they have `wavered`.
    """
    asked = last_sentence(text)
    words = _WORD.findall(asked)
    if not asked.endswith("?") and not names & set(words) and not re.match(r"(?:and|what about|how about|are|do) (?:you|\w+)[.,]? ?\w*\.?$", asked):
        return ""
    if not words or len(words) > 12 or _DOUBTS.search(asked) or _IS_IT_THAT.fullmatch(asked) or re.search(r"\bwhat (?:(?:can|could|may) i|(?:do|would) you (?:want|like) to)\b|^(?:is|was) (?:this|that|it) (?:just )?for you\b", asked):
        return ""
    if not all(w in _AGAIN or w in names for w in words) and _SOMEBODY_ELSE.fullmatch(asked) and not _BUSINESS.search(asked):
        return MAYBE  # "And your wife?" is about her answer or about her policy.
    if not all(w in _AGAIN or w in names for w in words) and all(
            w in _AGAIN_MAYBE or w in names or w.isdigit() for w in words) and re.search(
            r"\b(?:okay|fine|good|comfortable|agree|sure|confirm|yes|no|question|thoughts|percent|say|check|(?:may|can|could|might) i|real|serious(?:ly)?|saying|clear|change|changing|decided?|vote)\b", asked):
        return MAYBE
    left = [w for w in words if w not in _AGAIN and w not in names]
    if not left:
        if _WHO_IS_THERE.search(asked) or not wavered and _ABOUT_THE_PERSON.search(asked) and not re.search(r"\b(?:that|this|it|record\w*)\b", asked):
            return MAYBE
        return SAME if wavered or names & set(words) or re.search(r"\b(?:you|your|yourself|everyone|everybody|anyone|anybody|sure|both|record\w*|we|really)\b", asked) else ""
    if len(left) > 1 or _BUSINESS.search(left[0]) or _DAILY_LIFE.search(left[0]) or _NO_NAME.fullmatch(left[0]):
        return ""
    name = left[0]
    if re.search(r"\byou\b|\byour\b", asked) and re.search(rf"^(?:(?:and|so|okay|great|thanks) )*{name}, |, {name}\s*\?$|\b(?:and|about|for|with) you,? {name}\s*\?$", asked):
        return SAME  # "Lee, are you okay with it?" Whoever that is, they are being asked.
    return MAYBE if re.fullmatch(rf"(?:(?:and|so|okay|great|thanks|thank you|what about|how about|mr|mrs|ms|miss|dr)[, ]+)*{name}\s*[?.]*", asked) else ""


# How a question asks for a yes to something, and how it asks for what is against it. Neither is
# needed to be read as asking again: they only say what a yes to it means.
_ASKS_FOR_A_YES = re.compile(
    rf"\b(?:(?<!\ba ){_AT_EASE}|agree\w*|consent\w*|approve\w*|accept|allow|let|permission|go ahead|green light|blessing|too|as well|also|same|(?:what|how) about|yes|say|said|know|knows|told|tell|aware|record\w*"
    r"|(?:that|this|it) (?:work|works|suit|suits|sit|sits)|live with|asked|ask|check(?:ed)? with|clear(?:ed)? (?:it|that|this)|r[ua]n (?:it|that|this) (?:by|past))\b")
_ASKS_WHO_MINDS = re.compile(
    rf"\b(?:minds?|minded|objects?|objected|objecti\w+|against|oppos\w+|disagrees?|hesitant|reluctant|reservations?|qualms|fuss|complaints?|balk|rather (?:not|i|we)|not)\b|{_FEELING.pattern}|{_DOUBTS.pattern}")
_OPENER = re.compile(
    rf"^(?:(?:(?:okay|all right|good|cool)(?! (?:with|for|by|too)\b)|great|perfect|thanks|thank you|wonderful|awesome|sure|right|oh|um+|uh+|er+|well|so|and|but|also|now|then|actually|sorry|wait|hold on|hang on|one (?:second|moment|sec)|{_DEAR}"
    r"|(?:(?:just|and|the|a|an|one|two|another|last|final|other|more|quick|small|little) )+(?:things?|questions?|more|one|quick)|real quick|by the way|you know what|just (?:checking|to check|curious|wondering))[,: ]+)+")
# Whatever else is said before the question itself: "before I forget,", "while I think of it,".
_ASKS_FROM_HERE = re.compile(
    r"[,:] *(?=(?:and your\b|(?:and |but |so |then |or )?(?:is|are|am|was|were|does|do|did|has|have|had|would|will|can|could|may|should|shall|(?:(?:your|his|her|the) )?\w+ (?:do|does|did|would|will) not (?:mind|object)|any|anyone|anybody|everyone|everybody|nobody|how|what|same)\b))")
# "Before we go over your coverage," and "since she's on the policy too," say when or why it is
# asked. "Thirty a month," is what a "that" after it stands for, and so is "if I send it Friday,".
# "After the accident, is everyone okay?" is about the accident.
_ONLY_LEADS_UP = re.compile(
    r"^(?:(?:and|but|so|just|only) )*(?:before|after|since|because|while|when|as|if|until|once|now|though|although|whenever|to|just so|so that)\b"
    r"|(?:\b(?:is|are|will be|being|goes?|going)|\w's)(?: \w+ly| also| both| all)? (?:on|in|under|part of) (?:the|this|that|your|our|his|her|their) (?:\w+ )?(?:polic(?:y|ies)|plans?|cover\w*|application|quote|account|insurance)\b"
)
# The same without the comma, which a transcript often drops.
_ASKS_WITHOUT_A_COMMA = re.compile(
    r"(?<!\bhow)(?<!\bwhat)(?<!\bwhy)(?<!\bwhen)(?<!\bwhere)(?<!\bwho) (?=(?:(?:is|are|does|do|did|would|will|has|have|can|should|shall|may) (?:i|he|she|they|you|we|(?:your|his|her|the) \w+|anyone|anybody|everyone|everybody|that|this|it|there)|any(?:one|body)? (?:\w+ )?(?:objections?|minds?|objects?)"
    rf"|(?:is|are|does|do|did|would|will) \w+ (?:minds?|object|agree|{_AT_EASE})|(?:(?:your|his|her|the) )?\w+ (?:do|does|did|would|will) not (?:mind|object))\b)")
# What a question is about when it is not about that. The first are enough by themselves. The
# second also turn up in "does Lee have a problem with it?", so there they are not.
_ASKS_ABOUT_LIFE = re.compile(
    r"\b(?:dental|vision|health\w*|medical|auto|life|smok\w+|tobacco|cigar\w*|drink\w*|alcohol|drugs?|vap\w+|coffee|water|tea|lunch|cpap|cholesterol|diabet\w+|cancer|heart|asthma|allerg\w+|surger\w+|meds"
    r"|diagnos\w+|treat\w+|conditions?|pets?|dogs?|cats?|pool|trampoline|boat|motorcycle|garage|brick|basement|vehicles?|driv\w+|tickets?|accidents?|married|divorced|widowed|single|retired|veteran|military|employe\w+"
    r"|dependents?|born|birthday|age|height|weight|address|zip|email|emails|e mail|phone number|cards?|credit|costs?|prices?|pric\w+|plans?|cover\w*|riders?|options?|month\w*|years?|yearly|weeks?|afford|cheap\w*|expensive|lower|higher|savings"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|tonight|yesterday|morning|afternoon|evening|noon|a time|times|january|february|march|april|june|july|august|september|october|november|december"
    r"|geico|allstate|progressive|aetna|cigna|humana|medicare|in front of you|you (?:are|were) (?:(?:in|from|at) (?!on\b|too\b|as\b|with\b)\w+|calling|asking|looking)|go over|went over|questions?|names?|initials?|numbers?|dates?|hobbies|travel|(?:good|best|bad|right) time|(?:no|any) (?:kids?|children|grandkids)"
    r"|(?:add|include|remove|drop|bundle|change) (?!(?:your|that) (?:mind|answer)\b)\w+|hear me|see me|your mind|mind (?!being\b)\w+ing|explain\w*|rain\w*|snow\w*|version|decision|send)\b"
)
# "Is that your cell?" "Were you hurt?" Let go only when the question has nothing in it that
# asks for a yes, and never used to read an answer: "I don't want this to hurt me later."
_ASKS_PLAINLY = re.compile(
    r"\b(?:on hold|text you|hurt|injured|fault|fly|scuba|a (?:will|trust))\b|^(?:is|was) (?:that|this|it) (?:spelled|still (?:on|at)|your|an?)\b"
)
_ASKS_FOR_A_SIGN = re.compile(
    rf"\b(?:{_AT_EASE}|a go|green|thumbs|nod|approval|answers?|choice|wish|feelings?|opinion|agree\w*|problem|issue|no|yes|deal\w*|record\w*|concern|worry|bother|joke|test)\b")
_ASKS_ABOUT_THEM = re.compile(
    r"\b(?:doctors?|agent|broker|company|have|has|had|got|own|owns|use|uses|take|takes|live|lives|living|works?|working|home|around|there|here|available|hear|see|find|found|get|gets|receive\w*|call\w*|send|sent|mail|start\w*|begin|go|going|look\w*|heard|talked|spoke|speak"
    r"|remember|need|needs|ready|busy|sitting|driving|moved?|bring|brought|read|write|pen|pencil|handy|front|minute|moment|second|done|been|were|was|did|have you|excited|big|any|anything|sound|make sense|makes sense|follow|with (?:me so far|you|us)|join\w*|coming|still"
    r"|policy ?holder|home ?owner|owner|renter|citizen|resident|smoker|insured|uninsured|covered|enrolled|eligible|disabled|pregnant|diabetic|asthmatic|allergic|left handed|colou?r ?blind|local|outside|alone|sick|tired|hungry|thirsty|cold|hot"
    r"|oldest|youngest|only child|current|currently|up to date|behind|familiar|related|adopted|deployed|licensed|certified|registered|self employed|unemployed)\b"
)
_ASKS_A_FACT_OF = re.compile(r"\b(?:what|when|where|who|whose|which|why|how)\b(?! (?:about|if)\b)(?!.*\b(?:feel|feels|say|says|think|thinks|minds?|objects?|okay|all right)\b)")
_ANYTHING_TO_KNOW = re.compile(r"(?:(?:is|was) there |do you have )?anything (?:else )?(?:that )?(?:i|we) (?:should|need to|ought to) know(?: about)?\s*[?.]*")
_NOTHING_MORE = re.compile(
    rf"(?:(?:oh|um+|uh+|well|hmm+|honestly|{_DEAR})[\s,.]+)*(?:no|nope|nah|nothing|not really|none|not that i (?:know|can think) of)\b(?:[\s,.]*(?:no|nothing|not really|(?:i (?:think|believe|guess|do not think so)|really|else|more|sir|ma'am|thanks|thank you|right now)|(?:that is|you have got) (?:it|all|everything|about it|it all)|not that i (?:know|can think) of|i can think of|that i (?:know|can think) of))*[\s.!]*")
_WITH_THAT = re.compile(r"\b(?:that|this|it)\b")
_WHO_MINDS = re.compile(r"\b(?:minds?|objects?|objections?|against (?:it|that|this))\b")


_BEFORE_WE_DO = re.compile(r"(?:(?:and|but|so) )*before\b")
_WHAT_IF = re.compile(r"(?:(?:and|but|so) )*(?:if|when)\b")
_IS_THAT = re.compile(r"(?:is|was|would|will|does|did) (?:that|this|it)\b")


def _only_leads_up(first: str, rest: str) -> bool:
    if _BEFORE_WE_DO.match(first):
        return True
    return bool(_ONLY_LEADS_UP.search(first)) and not (_WHAT_IF.match(first) and _IS_THAT.match(rest)) and bool(
        _WITH_THAT.search(rest) or _SAYS_RECORD.search(rest) and not re.search(r"\b(?:deed|lien|title|claim|mortgage)\b", rest))


def _names_business(words: str) -> bool:
    return bool(_ASKS_ABOUT_LIFE.search(words)) or _has_a_subject(words)


def _where_it_asks(asked: str) -> list[re.Match[str]]:
    """
    Where a clause of a question may start asking. Without a comma that is told only behind
    words of business, because nothing else hides the question.
    """
    starts = list(_ASKS_FROM_HERE.finditer(asked))
    if _ONLY_LEADS_UP.search(asked) and (bare := _ASKS_WITHOUT_A_COMMA.search(asked)) and _names_business(asked[:bare.start()]):
        starts = [bare, *(m for m in starts if m.start() > bare.start())] if not starts or bare.start() < starts[0].start() else starts
    return starts


def _asked(text: str) -> list[str]:
    """
    What the questions of a turn may ask, without the "okay, great" in front: the last one as
    it stands and from each clause on, and any earlier one that names the recording as "that".

    They are kept side by side. "Is Lee okay with that, shall we start?" asks both, and a no
    may be to either, so no way of reading it takes the other's place.
    """
    said = sentences(text)
    at = [i for i, s in enumerate(said) if _is_question(s)]
    if not at or any(map(_has_a_subject, said[at[-1] + 1:])):
        return []
    readings = []
    for i in reversed(at):
        whole = _OPENER.sub("", re.sub(r"\b(?:two|three|four) of (?=you|them)", "all of ", said[i]))
        before = ""
        clauses = []
        for start in _where_it_asks(whole):
            clauses.append((before, whole[len(before):start.start()]))
            before = whole[:start.end()]
        clauses.append((before, whole[len(before):]))
        lead, last = clauses[-1]
        clauses = [c for c in clauses if len(clauses) == 1 or not _MANNERS.match(_OPENER.sub("", c[1]))]
        # As it stands, unless the words in front are only "before we get into it," or manners.
        if i == at[-1] and (not lead or clauses[0][0] == "" and _ASKS_AT_ONCE.match(whole) or _names_business(lead) and not _only_leads_up(lead, last)
                            or any(rx.search(c) for _, c in clauses[:-1] for rx in (_WHO_MINDS, _FEELING, _DOUBTS))):
            readings.append(whole)
        for before, clause in clauses:
            # "Thirty a month, is that okay?" "She's twelve, does she mind?" names what it asks.
            free = not _names_business(before) or _only_leads_up(before, clause)
            if (free or _WHO_MINDS.search(clause)) and i == at[-1] and before:
                readings.append(_OPENER.sub("", whole[len(before):]))
            if free and not _TELLS.match(clause) and re.search(rf"{_ASKS_FOR_A_YES.pattern}|\brather (?:i|we)\b", clause) and _WITH_THAT.search(clause) or _WHO_MINDS.search(clause):
                readings.append(_OPENER.sub("", clause.strip(" ,:")))
        if _names_business(said[i]):
            break  # "Is Lee okay with that? Do you smoke?" A no is to the last.
    return [asked for asked in dict.fromkeys(readings) if _may_be_it(asked)]


# "If you don't mind me asking," and "can I ask," are manners, and no question of their own.
_MANNERS = re.compile(
    r"(?:(?:if|i hope|hope|and|so) )*(?:(?:do|would) )?(?:you (?:do|would|will) not mind|(?:you )?mind if (?:i|we) ask|if (?:that|it) is (?:okay|all right|fine|cool)|(?:can|may|could) i (?:just )?ask|let me (?:just )?ask)"
    r"(?: (?:me|my|us|our|i|we|to|if|ask|asking|saying|with|you|this))*[\s,:?]*$")
_TELLS = re.compile(r"(?:(?:and|but|so|just) )*(?:while|before|after|since|because|as|when|once|until|i|they|let|got)\b")  # "While I get this open,"
_ASKS_AT_ONCE = re.compile(r"(?:is|are|was|were|does|do|did|has|have|would|will|can|could|may|should|shall)\b")


def _may_be_it(asked: str) -> bool:
    """Whether a short question does not say that it is about something else."""
    if not asked or len(_WORD.findall(asked)) > 14 or _has_a_subject(asked) or any(
            rx.search(asked) for rx in (_ASKS_ABOUT_LIFE, _ASKS_A_FACT_OF, _PLEASANTRY)):
        return False
    return not _ASKS_PLAINLY.search(asked) or any(rx.search(asked) for rx in (_ASKS_FOR_A_YES, _ASKS_WHO_MINDS, _ASKS_FOR_A_SIGN))


def may_ask_again(text: str, consent_needed: bool) -> bool:
    """
    Whether a short question put while the yes is all there is on the table may be the same
    one, put to somebody else: "Hold on, is Lee good with that?", "Does anybody mind?"

    There is no end to the ways of asking, so this goes by what the question is not about. At
    home, where "want some cake?" comes next, it has to sound like it as well.
    """
    return sounds_like_it(text) or consent_needed and any(
        _WITH_THAT.search(asked) or not _ASKS_ABOUT_THEM.search(asked) for asked in _asked(text))


def sounds_like_it(text: str) -> bool:
    """Whether a question is put in words for asking permission, or for asking who minds."""
    return any(_ASKS_FOR_A_YES.search(asked) or _ASKS_WHO_MINDS.search(asked) for asked in _asked(text))


def asks_who_minds(text: str) -> bool:
    """"Does your wife mind?" With nothing named, not even a price said just before explains it."""
    return any(map(_WHO_MINDS.search, _asked(text)))


def nothing_to_add(asked: str, reply: str) -> bool:
    """"Anything else I should know?" "No, that's it." A plain no to that, when it is all they were asked."""
    *others, last = [_OPENER.sub("", s) for s in sentences(asked)] or [""]
    if any(_is_question(s) or _ASKS_WHO_MINDS.search(s) or _ASKS_FOR_A_YES.search(s) and _WITH_THAT.search(s) for s in others):
        return False
    return bool(_ANYTHING_TO_KNOW.fullmatch(last) and _NOTHING_MORE.fullmatch(reply))


def nobody_minds(reply: str) -> bool:
    """"No, she's fine with it." It starts on a no to "does she mind?" and takes none of it back."""
    m = re.match(r"(?:(?:oh|um+|uh+|well|goodness|gosh),? )*no\b[ ,.!]*", reply)
    return bool(m) and not _THEY_SAY_NO.search(reply) and (not reply[m.end():] or leaves_it_be(reply[m.end():]))


# "I don't think so." "She's not." "Not so much." A no all the same.
_NO_IN_OTHER_WORDS = re.compile(
    rf"(?:(?:oh|um+|uh+|er+|well|hmm+|honestly|actually|probably|sorry|{_DEAR})[\s,.]+)*"
    r"(?:(?:i|we) (?:do|would) not (?:think|believe|say) (?:\w+ ){1,3}?(?:is|does|will|would|are|do|wants?|agrees?)\s*(?:$|[,.!])|(?:definitely|certainly|absolutely|probably|apparently|(?:i am )?afraid|i think|i would say|of course|surely) not\b|not\b(?! (?:that i|yet|sure)\b)(?: \w+){0,3}\s*(?:$|[,.!])|\w+(?: \w+ly)? (?:is|are|am|was|were|does|do|did|has|have|had|would|will|can|could|might|may) not(?: (?:really|think so|quite|exactly|at all|actually|be|yet))*\s*(?:$|[,.!])"
    r"|(?:i )?(?:highly |really |kind of )?doubt\b|(?:unlikely|hardly|negative)\b|(?:he|she|they|it|\w+) (?:is|are|am) not\b|(?:\w+ ){1,2}(?:would |will |really |just )*(?:hates?|minds?|refuses?)\b)"
)


def turns_it_down(reply: str) -> bool:
    """A no, of theirs or of somebody else's, or words against it."""
    return bool(_REPLY_NO.match(reply) or _NO_IN_OTHER_WORDS.match(reply) or _THEY_SAY_NO.search(reply)) or objects(reply)


def ask_again(text: str) -> Ask:
    """What a reply to such a turn answers."""
    asked = last_sentence(text)
    if re.search(r"\bnot (?!mind|object)", asked):
        return Ask(WARY)  # "Is Lee not okay with it?" Either answer can mean that he is not.
    minds = [bool(_ASKS_WHO_MINDS.search(q)) for q in _asked(text) or [asked]]
    if any(minds) and not all(minds):
        return Ask(WARY)  # "Does Lee mind, or is he okay with it?"
    if any(minds):  # "Does Lee mind?" "I do."
        return Ask(MIND, against=r"(?:(?:i|we|he|she|they|it|that|there) (?:do|does|did|would|might|will|am|are|is)|(?:a )?(?:little|bit|lot)|some)")
    echo = _echo(asked) or r"(?:i am|we are|i do|it is)"
    if _ASKS_SURE.search(asked):
        echo = rf"(?:(?:i am|we are|yes)(?: (?:very |quite |absolutely )?(?:sure|positive|certain))?|{echo}|positive|certain)"
    return Ask(OKAY, echo=echo)


def points(text: str) -> bool:
    """Whether a question says what it is about, if only with "that". "All good?" does not."""
    return bool(re.search(r"\b(?:that|this|it)\b", last_sentence(text)))


_ONLY_A_PART = re.compile(
    r"\b(?:only|just)\b[^.?!;]{0,40}\b(?:parts?|bits?|sections?|half|beginning|start|end|intro|summary|minutes?|seconds?)\b"
    r"|\b(?:parts?|bits?|sections?|half|beginning|start|intro) (?:only|of (?:it|this|the (?:call|conversation|meeting)))\b")


def asks_for_a_part(text: str) -> bool:
    """"Is it okay if I record only the first part?" A yes to that is no yes to the rest, which is recorded too."""
    return any(_ONLY_A_PART.search(s) and (raises_recording(s) or permission_question(s)) for s in sentences(text))


# What somebody says who has not made up their mind.
_HESITATES = re.compile(
    r"\b(?:hmm+|um+|er+|uneasy|wary|leery|cold feet|too late now|unsure|not (?:so |too |really |entirely |quite |completely )?(?:sure|certain|comfortable|easy)|maybe|perhaps|i guess|i suppose|(?:let me|i (?:will |would )?(?:have to|need to|want to|must)) (?:just )?think"
    r"|i do not know|not know about|second thoughts?|hesita\w+|nervous|worried|funny feeling|torn|on the fence|depends)\b|\b(?:well|uh)\s*(?:[,.]|$)"
)


def hesitates(reply: str) -> bool:
    """Whether a reply has not made up its mind. "I don't mind" has."""
    return bool(_HESITATES.search(_GRANT.sub(_GRANTED, reply)))


def stands_by_it(reply: str) -> bool:
    """
    Whether what somebody says after their yes adds nothing to it but thanks or business.
    Only then does "are you sure?" ask about the yes, and not about what they have just said.
    """
    heard = _hear_grants(reply)
    return not hesitates(reply) and (all(map(_is_business, sentences(heard))) or not _words_of(heard, frozenset())[1])


def leaves_it_be(reply: str, names: frozenset[str] = frozenset()) -> bool:
    """
    Whether somebody who has already agreed adds nothing that could be second thoughts,
    when the owner mentions the recording again without asking.
    """
    heard = _hear_grants(reply)
    kinds, leftover = _words_of(heard, names)
    return "no" not in kinds and not (_REPLY_OPEN.search(leftover) or _NEGATIVE.search(leftover) or _AVERSE.search(leftover))


# ---- the net behind the lists, once somebody has said yes --------------------------------
#
# A yes lets a client call through, so what is said after one is not only looked up. From
# there to the end of the window, whoever has not got the recorder is held to rules that
# need no list of objections. A person reads what mentions recording at all, the device or
# what it makes; what asks for something unnamed to stop, or whether it is still on; what
# talks about the answer they gave, or shows that they never heard the question; and a no
# that nothing they were asked explains. A held call costs a look at it, and a yes that was
# not one cannot be undone.
_SAYS_RECORD = re.compile(r"\b(?:\w*record(?:s|ed|er|ers|ing|ings)?|(?:un)?tap(?:e|es|ed|ing)|transcri\w+)\b")
# Papers, and not this call: "my medical records", "a clean driving record".
_PAPERS = re.compile(
    r"\b(?:(?:driving|medical|health|hospital|criminal|police|court|public|tax|school|bank|credit|work|employment|military|dental|vaccination|payment|clean|good|perfect|spotless) )+records?\b"
)
_A_PART = re.compile(
    r"\b(?:this|that|next|last|first|money|health|medical|private) (?:\w+ )?(?:part|bit|section|piece)\b.*\b(?:not|no|never|out|off|without|just|private|privately|skip|leave|keep|kept|save|share|between)\b"
    r"|\b(?:not|no|never|skip|leave|keep|without)\b.*\b(?:this|that|next|last|first|money|health|medical|private) (?:\w+ )?(?:part|bit|section|piece)\b"
)
_THE_ANSWER = re.compile(
    r"\b(?:a|my|that|the|first|earlier|your|as|for|say|said|saying|answer|answered|answering|(?:press|push|hit|click|tap|punch|pick|choose|check)(?:ed|es|ing)?) (?:(?:first|earlier|last|firm|hard|big|real|actual) )?(?:yes|no|yeah|nope)\b(?! (?:problems?|worries|idea|rush|one|matter|longer|big|kidding|doubt|wonder|more|reason)\b)"
    r"|\b(?:my|first|earlier|last|that|the|real) answer\b|\b(?:not|never|had not) (?:\w+ )?(?:answer|answered|finished|done talking|mean it|mean that|mean to)\b|\bmean (?:yes|no)\b"
    r"|\b(?:meant|misspoke|misheard|mishear|misunderstood|misunderstand|heard (?:me|that|it) wrong|sarcastic|joking|kidding|cut me off|cutting me off|interrupted)\b"
    r"|\b(?:going|about|trying|wanted|started) to (?:say|answer|finish)\b|\bnot what i\b|\b(?:is|was) what i (?:said|was saying)\b|\bi was saying\b|\b(?:i|we) (?:was|were) (?:just )?(?:talking|speaking) to\b"
    r"|\b(?:i|we|people|to) (?!(?:think|guess|believe|do|am|are|have|would|will|can)\b)(?:\w+ ){1,3}yes\b|\bthought you (?:asked|said|meant|wanted)\b|\bsupposed to (?:do|be doing) (?:that|this|it)\b|\b(?:have|had|got|given?) (?:a|any|no|much|much of a) (?:choice|say)\b"
    r"|\b(?:spoke|said (?:it|that|so)|answered|agreed) too\b|\bagree(?:d)? to\b|\b(?:that|it) was (?:for|to) my\b|\b(?:what|when|before) (?:did )?(?:i|we) (?:(?:have|just|already) ){0,2}(?:said|say|agree|agreed)\b|\b(?:asked|said) (?:me )?(?:before|earlier|a (?:minute|moment|second) ago)\b"
)
# "What were you asking me?" "This is she. Who's this?" The yes was to something else.
_NEVER_HEARD_IT = re.compile(
    r"\bwhat (?:(?:is|was|were|are|did|do|have|had|am) )?(?:(?:it|that|this) (?:is|was) )?(?:you|i|we)(?: (?:just|again|even|actually|only|first))* (?:ask|asked|asking|agree|agreed|agreeing|consent|say (?:yes|okay)|said (?:yes|okay)|saying (?:yes|okay))\b"
    r"|\bwhat did you (?:just )?(?:say|want)(?: to me)?\s*[?.]*$|\bwhat (?:is|was) (?:this|that|it) (?:all )?(?:about|for|regarding|again)\b(?! \w)"
    r"|\b(?:what (?:was|is|were)|hear|heard|catch|caught|get|got|understand|understood|follow|miss|missed|know|repeat|forget|forgot|answer|answering|answered) (?:the|your|that|which)(?: \w+)? questions?\b"
    # They took you for a machine, or for somebody else.
    r"|\brobo ?(?:calls?|dialers?)\b|\brobots?\b|\breal (?:person|human)\b|\bautomated\b|\bwrong (?:button|number|line|key)\b|\bother (?:phone|line|call)\b|\bthought (?:you|this|that|it) (?:were|was) (?:just |only )?(?:a|an|the|my|some|somebody|someone|one of|another|part)\b"
    r"|\bare you (?:a |an )?(?:real|human|recording|machine|bot)\b|\bam i (?:talking|speaking) (?:to|with) (?:a|an)\b|\b(?:do|did|should|shall|must) i (?:press|push|hit|dial)\b"
    r"|\bthis is (?:she|he|her|him|speaking|(?:mr|mrs|ms|miss|dr) \w+)\b|^(?:(?:yes|yeah|hi|hello|oh|okay),? )*(?:speaking|hello)\s*[?.!]*$"
    r"|\bwho (?:is|am i|are) (?:this|you|that calling|calling|speaking|talking|(?:speaking|talking) (?:to|with))\s*(?:$|[,.?!]|\bagain\b|\bplease\b)"
)
# "The okay I gave you", "I should have refused", "let me walk that back".
_ABOUT_THE_YES = re.compile(
    rf"\b(?:okay|yes|go ahead|blessing|green light|{_PERMISSION}) (?:that )?(?:i|we) (?:\w+ )?(?:gave|give|said)\b|\b(?:gave|given|giving) (?:you )?(?:\w+ )?(?:okay|yes|go ahead|blessing|green light|{_PERMISSION})\b"
    rf"|\bregret\w*|\b(?:reconsider|rethink|retract|rescind|revok|backtrack|back ?pedal)\w*|\b(?:i|we) (?!(?:was|were|got|been)\b)(?:\w+ ){{0,3}}?refus\w+|\b{_PERMISSION}\b"
    r"|\b(?:walk|walking|roll|take|taking|pull|draw|reel|row|dial|go|going) (?:(?:it|that|this|them|what|my|the|all|of|i|we|a|bit|little|told|said|words?|answer|okay) ){0,6}back\b(?= *(?:$|[,.?!;]|\bon (?:it|that|this|what|my)\b|\bwhat\b|\bplease\b|\bif\b))"
    r"|\b(?:back|opt|opting|backing) out\b|\bshould (?:not |never )?have (?:\w+ )?(?:said|agreed|asked|told|let|refused|thought|answered|objected)\b|\bpressured?\b|\bpolite\b|\bto be nice\b|\b(?:uneasy|wary|leery|cold feet|on the fence|funny feeling)\b|\banswered (?:wrong|wrongly|too|before|the wrong)\b|\bwhat (?:did|do) you (?:want|need|ask|say) (?:earlier|before|just now)\b|\bchange of heart\b|\bbefore i (?:thought|knew|understood|heard)\b|\byes what\b"
    r"|\b(?:not|never) (?:\w+ )?(?:listening|paying attention|following|hearing)\b(?! (?!(?:you|to you)\b)\w)|\bwhen (?:you|he|she|they) (?:just )?asked\b|(?<=\w )(?:just|only) (?:us|you and me|the two of us|between)\b(?! (?:and|now)\b)|\b(?:think|sleep) (?:about|on|over) (?:it|that|this)\b|\bthink (?:it|that|this) over\b"
)
# The machine, whatever they call it, and what comes out of it. Not a sewing machine.
_NO_RECORDER = re.compile(
    r"\b(?:washing|sewing|slot|cpap|sleep|sleeping|breathing|vending|answering|fax|copy|oxygen|dialysis|coffee|ice|ray|mri|heart|exercise|rowing|farm|medical|hearing|assistive|implanted|gym|office|kitchen|restaurant|mobility|security|doorbell|surveillance|dash|digital)"
    r" (?:machines?|devices?|cameras?|things?|equipment)\b|\bthe machines? (?:that|at)\b|\bthe thing (?:is|about|that|with|i|was)\b|\bthat thing (?:you (?:sent|mailed|emailed|gave)|from|in the mail)\b|\byour (?:cell |mobile )?phone (?:number|line)\b"
    r"|\b(?:audio|phone|mic|microphone|camera|line) (?:is |was |keeps |just |sounds |got |went )*(?:\w+ )?(?:cut\w*|break\w*|bad|choppy|terrible|lagg\w+|static|fading|faded|low|quiet|muffled|garbled|robotic|echo\w*|clear|fine|good)\b"
)
_THE_MACHINE = re.compile(
    r"\b(?:that|this|the|those|these|them|both|all|your|no|any|another|without|with|a hidden|some)(?: (?:a|the|that|your|little|small|damn|darn|stupid|silly|black|white|silver|weird|whole|blinking|other|any))* (?:machines?|gadgets?|devices?|gizmos?|contraptions?|microphones?|mics?|cameras?|webcam|bot|robot|computers?|laptops?|tablets?)\b"
    r"|\b(?:machines|gadgets|devices|gizmos|contraptions|recorders|microphones|mics|cameras|robots|bots)\b|\b(?:those|these|your|both|all)(?: (?:two|little|damn|darn|stupid|other))* phones\b|\b(?:that|this) phone\b"
    r"|\b(?:that|this|your|those|these)(?: (?:little|small|damn|darn|stupid|silly|black|white|silver|weird|blinking))* things?\b|\bthe(?: (?:little|small|damn|darn|stupid|silly|black|white|silver|weird|blinking))* thing\b"
    r"|\byour (?:cell ?phone|phone|cell|mobile|pocket|desk drawer|drawer|bag)\b|\b(?:that|this|your) app\b|\baudio\b|\bsound (?:file|clip)\b|\b(?:just|only|use|stick to|stick with|back to) (?:\w+ )?(?:pen|paper|pencil|notebook)\b|\bpen and paper\b(?=.*\b(?:please|instead|only|enough)\b)|\bmy (?:own )?(?:voice|words)\b|\bbeing listened to\b|\blistens? to (?:it|this|that|me|us)\b|\bwhere (?:does|will|do|would) (?:it|that|this|these|those|all (?:of )?(?:this|that)) (?:go|end|live|sit|get|stay)\b|\bfrom memory\b|\b(?:just|simply) remember (?:it|this|that|what)\b|\bnotepad\b|\b(?:listening in|eavesdrop\w*)\b|\b(?:is|are|not|being|get|gets|getting) (?:being )?(?:saved|kept|stored|uploaded)\b|\bsaved (?:any|some)where\b|\bpull the plug\b|\bnot (?:on|over|in) here\b|\b(?:equipment|doodad|doohickey|hardware|electronics)\b"
    # Who gets to hear it, and where it goes.
    r"|\b(?:boss|office|anyone|anybody|somebody|someone|nobody|no one|people|who)(?: else)? (?:(?!(?:i|we)\b)\w+ ){0,3}?(?:hear|hears|heard|hearing|listens?|gets? a copy|get to)\b|\bnone of this\b|\b(?:being|be|is|gets?|getting|go|goes) (?:out there|public|leaked|out)\b(?! (?:of|in|to|on)\b)|\bbugged\b"
    r"|\b(?:that|your|red|blinking|flashing|green|blue)(?: little)? light\b|\b(?:just|only) (?:listen|listened|listening)\b"
)
# "Can you shut that?" "Forget all of it." Whatever is to stop, end or go, and is not named.
# "Could you switch to notes?" "Just you listening." Another way to go on than this one.
_PEN = r"(?:notes?|note taking|paper|pen|pencil|pad|handwrit\w+|hand|writing|memory|listening|ears)"
_ANOTHER_WAY = re.compile(
    rf"\b(?:to|just|only|simply|with|use|using|prefer|rather|instead of|do|doing|try|and|by)(?: (?:just|only|some|a|an|the|your|you|taking|take|plain|old|good|simple|regular|ordinary|written|using|with|\w+ fashioned))* {_PEN}\b(?! (?:from|that|about|on)\b)"
    r"|\b(?:tak(?:e|ing)|writ(?:e|ing)|jot(?:ting)?|scribbl(?:e|ing)|put(?:ting)?)(?: (?:it|this|that|things|everything|all|of|some|a|few|your|down|on|paper|by|hand|notes?))+\b(?=.*\b(?:instead|rather|only|just|nothing else|no more)\b)"
    r"|\b(?:instead|rather|just|only|simply)\b.*\b(?:tak(?:e|ing)|writ(?:e|ing)|jot(?:ting)?|scribbl(?:e|ing))(?: (?:it|this|that|things|everything|all|of|some|a|few|your))* (?:down|notes?)\b(?! (?:the|my|a|our) )"
    r"|\b(?:just|only) (?:you|with you|your (?:ears|pen))\b(?! (?:and (?:me|i)|guys|said|asked|told|have|need|want|can)\b)|\bold fashioned way\b|\b(?:notes|paper|pen|listening) only\b|\bnotes (?:would|will|are|is) (?:be )?(?:\w+ )?(?:fine|enough|better|okay|good|plenty)\b|\b(?:just|only) (?:write|listen)\b(?! (?:my|the|a|your|to)\b)"
)
# "I'd be happier if you wrote it down." Better how, and not better than what.
_BETTER_IF = re.compile(r"\b(?:happier|better|easier|nicer|calmer|freer|more (?:comfortable|relaxed|at ease)|rather|prefer it|like it|love it|appreciate it) if\b|\boff the (?:books|grid)\b|\b(?:stay|stays|keep|kept|just|only|this is) (?:\w+ )?(?:in this room|in here|here|between|with you|at this table)\b")
_LET_IT_GO = r"(?:get rid of|getting rid of|throw (?:out|away)|scrub|bin|toss|dump|chuck|nix|purge|nuke|burn|shred|void|strike|shut|stop|stopping|quit|quitting|end|ending|erase|erasing|delete|deleting|wipe|wiping|destroy|scrap|scrapping|trash|ditch|kill|killing|pause|pausing|close|closing|cut|cutting|forget|lose|losing|drop|dropping|remove|removing|undo|unplug|hide|clear)"
_BIDS = re.compile(
    rf"(?:^(?:(?:oh|um+|uh+|er+|well|okay|hey|sorry|so|but|and|then|no|yes|yeah|now|wait|actually|honestly|look|listen|hang on|hold on|you know what|you know|please|just|also|maybe|{_DEAR})[, ]+)*"
    rf"|\b(?:please|kindly|just|and|then|now|also),? |\b(?:can|could|will|would|should|must|might|may) (?:you|we|i|somebody|someone)(?: (?!not\b)\w+){{0,3}} |\b(?:want|like|need|ask|asking|asked|love|prefer) (?:you|us|this|that|it|to)(?: to)? |\blet us (?:just )?"
    rf"|\byou (?:can|should|have to|need to|had better|better|may) (?:\w+ )?|\bmind (?:if (?:you|we) )?|\b(?:time|better|best|possible) (?:to|if you) ){_LET_IT_GO}\b(?! (?:by|up|over|in|at|worrying|smoking|drinking|paying|working|taking|to (?:the|chase))\b)(?P<what>[^,.?!;]*)"
)
_UNNAMED = re.compile(rf" (?:{_IT_THERE}|everything|anything|all(?: of (?:it|that|this|them|those|these))?|any of (?:it|that|this)|those|these|what(?:ever)? (?:you|we|i))\b(?! (?:\w+ )?{_BUSINESS.pattern[2:]})")
_A_HOUSEHOLD_THING = re.compile(rf"\b(?:doors?|windows?|curtains?|blinds|gate|garage|dogs?|cats?|puppy|kitchen|bark\w*|cry\w*|yell\w*|fight\w*|smok\w*|drink\w*|payments?|account|cards?|subscription|email|letter|{_PEOPLE})\b|{_APPLIANCE.pattern}")
_STILL_ON = re.compile(
    r"\b(?<!how )(?:is|are) (?:it|that|this|these|those|they|we|you)(?: things?)? (?:(?:still|even|always|just|actually|already|all|supposed to be|going to be|meant to be|also) ){0,3}(?:on|going|running|rolling|live|listening|working|blinking|active)(?=\s*(?:$|[,.?!;]|\b(?:now|right|because|still|though|or|and|the|this|all|while|during|for|over|with|there|here|too)\b))"
    r"|\bmake (?:it|that|this) (?:stop|go away)\b|\b(?:enough|no more)(?: (?:with|of))? (?:it|that|this|these|those)\b|\bno more,? please\b"
    r"|\b(?:it|that|this|thing) (?:is )?still (?:on|going|running|rolling|live|listening|blinking)\b|^(?:\w+,? ){0,2}still (?:on|going|running|rolling|listening)\b"
)
# The same in words that may be about anything, so only where nothing else is named.
_GOES_ON = re.compile(
    r"\b(?:it|that|this|these) (?:(?!(?:is|was|will|would)\b)\w+ ){0,3}?(?:run|running|stay|staying|stays|sitting|sit|be) (?:on|the|for|all|there|here|this|long|in front)\b"
    r"|\b(?:wip|eras|delet|destroy|scrapp|trash|shredd?)(?:e|es|ed|ing)\b|\bkeep(?:ing)? (?:any|all|some|a copy|copies|everything)\b"
    r"|\bi (?:thought|figured|assumed|understood) (?:it|that|this|you) (?:\w+ ){1,3}?(?:just|only|done|over|off|stop|stopped|end|ended|finished|asking|asked)\b"
    r"|\b(?:not|never|thought|only|just)\b[^.?!;]{0,60}\b(?:whole|entire) (?:time|call|conversation|meeting|thing|way)\b"
)
# What has been said until now. Whatever they want done with it, only a recording still has it.
_SAID_SO_FAR = re.compile(
    r"\b(?:what(?:ever)?|everything|anything|all|any|some|the (?:things?|stuff|part|parts|bit)|things|stuff)(?: that)? (?:we|i|you)(?: (?:have|had|just|already|all))* (?:said|say|told|talked|talk|discussed|covered|got|gotten|mentioned|saved|caught|captured|picked up)\b"
    r"|\b(?:what(?:ever)?|everything|anything|all|any)(?: that)? you (?:already )?have\b|\b(?:everything|anything|all(?: of (?:it|this|that))?|it all|said|talk(?:ed)?|have|got) (?:so far|(?:up )?(?:to|until|till) (?:now|this point|here|then))\b"
)
# What people ask each other for on any call. Somebody who asks for anything else and does
# not say what it is about may be asking for this, whatever the word.
_EVERYDAY_ASKS = (
    r"(?:hear|repeat|say|tell|explain|describe|show|see|send|email|mail|text|call|ring|phone|reach|contact|get|give|walk|run|speak|talk|slow|wait|hold on|hold|hang on|help|lower|raise|cut (?:it|that|the|my|this) (?:down|by|to|in)|beat|match|check|look|find|compare|read|spell|start|begin|do|meet|come|stop (?:by|in|over)|let|bring|add|change|make|set"
    r"|sign|schedule|book|quote|pull|confirm|clarify|remind|know|believe|understand|imagine|think|have|be|try|excuse|forgive|pardon|bear|answer|ask|tell|transfer|connect|follow|figure|work|break|finish|recommend|suggest|include|cover|afford|qualify|apply|pay|buy|save (?:me|us|money|some)|go (?!off\b|without\b|back to\b)|move on|get back|sort|fix|update|correct|decide|discuss|stay on|wish|note|write down (?:my|the|our)|take (?:your|my|a|the|care)|put (?:me|us|my|him|her) (?:down|on|through|in)|keep (?:me|us|my|him|her|going)|leave (?:me|a|my|us|him|her)|turn to|use my|still|not|need|want|like|love|also|always|even|either)\b"
)
_ASKS_YOU_TO = re.compile(
    rf"(?:\b(?:can|could|will|would|should|must|might) (?:you|somebody|someone|we)(?: (?:just|please|maybe|perhaps|possibly|kindly|at least|actually|really|also|all|go ahead and|all just|for now|now|then|quickly|both|try to|please just))* "
    r"|\bmind(?: (?:if (?:you|we)|terribly|awfully|very much|just|please|maybe|possibly))* |\b(?:want|like|need|prefer|love|rather|ask|asking|tell|told|telling|get|got|appreciate it if)(?: for)? (?:you|us)(?: (?:to|just|please|could|would))* |\blet us (?:just |maybe |please )*"
    rf"|\b(?:please|kindly)(?: (?:just|also|now|then))* |\byou (?:have to|need to|had better|better|must)(?: (?:just|please))* )(?!{_EVERYDAY_ASKS}|(?:to|just|please|maybe|perhaps|possibly|at|actually|really|all|for|now|then|quickly|both|terribly|awfully|very|if|could|would|will|it|that|this|yes|no|thank|and|but|so|i|we|you|my|the|a)\b)\w+"
    rf"|\byou (?:can|could|may|should) (?!{_EVERYDAY_ASKS})\w+(?: \w+)? (?:it|that|this|those|these|them)\b(?: (?:off|out|up|down|away|back|now|please))*{_END}"
)
# "Scrub that." "Don't save this." The same with nobody asked, so it takes an "it" as well.
_ORDERS = re.compile(
    rf"^(?:(?:oh|um+|uh+|er+|well|okay|hey|sorry|so|but|and|then|no|yes|yeah|now|wait|actually|honestly|look|listen|you know what|please|just|also|maybe|{_DEAR})[, ]+)*"
    rf"(?:do not (?!(?:worry|know|think|have|want|need|mind|remember|get|understand|believe|like|love|see|recall|quote|forget|tell|say|ask)\b)\w+(?: \w+){{0,4}}?|(?!{_EVERYDAY_ASKS}|(?:none|nothing|nobody|is|are|am|was|were|does|did|has|had|can|could|will|would|should|may|might|if|when|while|because|since|as|than|before|after|until|like|about|for|with|of|to|in|on|at|by|from|not|or|nor|is not"
    r"|that|this|it|these|those|them|everything|anything|all|i|we|he|she|they|you|who|what|where|how|why|which|whatever|the|a|an|my|your|our|his|her|their|there|here|got|gotten|heard|saw|seen|took|made|said|told|gave|found|bought|sold|lost|kept|paid|sent|thought|knew|guess|hope|bet|sounds?|looks?|seems?|means?|feels?|hate|only|even|still|maybe|sometimes"
    r"|thanks?|appreciate|sure|yes|no|good|great|nice|fine|right|one|two|both|some|any|every|each|then|now|again|too|also|either|neither|whether|though|unless|except|regarding|glad|sorry|happy|understood|left|yep|once)\b|\w+(?:ed|ly|ing)\b)\w+)"
    r"(?: (?:off|out|up|down|away|back|rid of))? (?:it|that|this|these|those|them|everything|anything|all of (?:it|that|this)|what(?:ever)? (?:we|you|i)|(?:anyone|anybody) (?:\w+ ){1,3}?(?:it|that|this))\b"
)
# What somebody else has against it, told by whoever is on the line: "my husband says no",
# "she won't have it". A no from another room is about what they were asked there.
_SOMEBODY = r"\b(?!(?:i|you|we|it|that|this|there|these|those|who|what|which|where|when|how|and|but|so|or|if|do|did|does|just|to|of|not)\b)\w+"
_THEY_SAY_NO = re.compile(
    rf"{_SOMEBODY} (?:\w+ly |just |also |still )?(?:(?:says?|said|saying|goes|thinks?|answered|votes?|voted)(?: (?:that|it is|it was|a|an|hell|absolutely|definitely|flat))*|(?:told|tells|telling) (?:me|you|us)) (?:no|never|stop|not to|do not|we (?:should|can|must) not|(?:i|you) (?:should|can|must) not)\b(?! (?:one|longer|matter|later|more|two|reason|idea)\b| (?:buy(?! into)|pay(?! (?:any )?attention)|spend(?! another)|switch(?! (?:it|that|this|(?:the|my|your) \w+)(?: back)? on)|rush|worry|sign (?:any|the)\w*(?! (?:\w+ )?(?:releases?|consents?|forms?|waivers?)\b)|sign up(?! (?:to be|for (?:it|that|this|any of))\b))\b(?![^.?!;]*(?:,| or | and )))"
    rf"|{_SOMEBODY} (?:\w+ly |just )?(?:will|would|does|do|is|are|can|could|did) not (?!(?:need|have|know|remember|see|get|take|make|work|live|drive|smoke|drink|do|use|find|understand|hear|believe|mind|care|home|here|there|sure|covered|insured|eligible|on|in|qualify|cover|pay|offer|include)\b)(?:\w+ ){{1,4}}?(?:it|that|this|any of (?:it|that|this))(?: (?:either|at all|one bit))?{_END}"
    rf"|{_SOMEBODY} (?:\w+ly |just )?(?:will|would) not (?:have|do|allow|hear of) (?:it|that|this)\b"
    rf"|{_SOMEBODY} (?:\w+ly |just |also )?(?:(?:would |will )?(?:\w+ly |much )?(?:rather|prefers?|likes?|love|wants?|asks?|asked)(?: it)?(?: if)? (?:you|we|i|us|me|this|that|it)(?: \w+ly)? (?:(?:do|did|would|was|were|be|is|to) )?not\b(?: to)?(?! (?:to )?(?:sell|cancel|sign|drop|drive|buy|pay|move|eat|lift|spend|switch|change)\b)(?={_END}| (?:\w+ ){{0,3}}?(?:it|this|that|us|me|anything)\b))"
    rf"|{_SOMEBODY} (?:\w+ly |just )?(?:does |do )?(?:hates?|minds?|objects?|objected|refuses?|refused|forbids?|(?:is|are|was) (?:dead set |totally |really )?(?:against|opposed to|shaking (?:his|her|their) heads?))(?: (?:to )?(?:it|that|this|the idea|all (?:of )?(?:this|that)))?(?: no)?{_END}|\w's (?:(?:dead set |totally |really )?against (?:it|that|this)|shaking (?:his|her) head)\b"
)
# "You can't use this." "I don't want this kept." "Could you not save that?" What is not to be
# done goes by its shape. What people say of a price or a deal that way is left out.
_CAN_BE_SAID_OF_A_PRICE = r"(?:be(?! \w+ing (?:it|this|that|any)\b)|beat|believe|imagine|miss|find|get|help|blame|go|see|tell|win|lose|buy|know|have|think|argue|afford|complain|worry|count|rely|expect|ask|guess|getting|missing|going|kidding|wrong|alone|sure|the|a|bad|late)"
_NOT_ALLOWED = re.compile(
    rf"\byou (?:\w+ly |just )?(?:can|may|must|should|could|will|shall|are|do) not (?:(?:ever|just|even|really|legally|allowed|permitted|supposed|going|free|welcome|get|have|the|right|any|permission|my) )*(?:to )?(?!{_CAN_BE_SAID_OF_A_PRICE}\b|to\b)\w+(?: \w+)? (?:it|this|that|these|those|any\w*|what|me|my|us)\b"
    rf"|\b(?:i|we) (?:\w+ly )?(?:do|would|did|will) not (?:\w+ly )?(?:want|like|need|love|have|care for|appreciate) (?:it|this|that|these|any\w*|somebody|someone|people|them|strangers|others|my \w+)(?: (?:of|it|this|that|else|to|be|get|have|been|being|getting|all|over|voice|words|ever|just|then))* (?!(?:chang|rais|hang|cancel|need|happen|laps|stuck)\w*\b)(?:\w+(?:ed|ing)|kept|put|held|heard|shown|sent|sold|written|given|seen|hear|know|see|have|keep|save|use|listen|share|around|anywhere|out there)\b"
    rf"|\b(?:can|could|will|would) (?:you|we) (?:(?:please|just|maybe|perhaps|possibly|also|kindly|try|to) )*not (?!{_CAN_BE_SAID_OF_A_PRICE}\b)\w+"
    r"|\b(?:make sure|be sure|see to it)(?: that)? (?:it|this|that|none|nobody|no one|nothing|you do not)\b|\b(?:can|could|will|should|must) (?:it|this|that|these|those|all \w+|everything)(?: \w+)? (?:be|get) (?:\w+ )?(?:thrown|binned|burned|burnt|scrubbed|dumped|tossed|gone|cut)\b"
)
# "Delete the part about my mother." It is cut out of something, and only a recording has it.
_CUTS_A_PART = re.compile(
    rf"\b(?:{_LET_IT_GO}|take|taking|leave|leaving|edit|bleep|blank|rewind|redact|mute|skip|not (?:use|keep|save|share|play|put|include))\b(?: \w+){{0,3}}? (?:parts?|bits?|sections?|piece|stuff|things?|sentence|words?) (?:about|on|with|where|when|i|we)\b"
    rf"|\b(?:{_LET_IT_GO}|take|taking|edit|bleep|blank|rewind|redact|mute)\b(?: \w+){{0,2}}? (?:last|first|past|previous) (?:\w+ ){{0,3}}(?:minutes?|seconds?|moments?|half|bits?|parts?|sentence|thing i said)\b"
    r"|\b(?:leave|leaving|keep|keeping) (?:\w+ ){1,3}out of (?:it|this|that)\b"
)
# The rest of what people say who do not want this, by topic. The first are enough by
# themselves. The second are said of plans, jobs and family as well, so they count only in
# a sentence that names none of those.
_IT_ENDS = rf"(?:it|this|that)(?: (?:now|any ?more|any longer|at all|here|though|today|either))*{_END}"
_COMPANY = r"(?:guys |all |folks |people )?"
_AGAINST_THIS = [re.compile(p) for p in [
    # "I'm no longer okay with that." "I don't think I'm comfortable with this." "I hate this."
    rf"\b(?:not (?:think|believe|sure|certain|feel)|no longer)(?: \w+){{0,4}}? (?:okay|comfortable|fine|happy|good|all right|cool|on board) (?:with|about|on|for) (?:this|that|it){_END}"
    rf"|\bnot (?:think|believe|sure|certain) (?:this|that) is (?:okay|fine|good|all right|cool|a good idea)(?: (?:with|for) (?:me|us))?{_END}"
    rf"|\bnot (?:think|believe) (?:i|we) (?:should|want|like|agree)(?: \w+)? (?:this|that|it){_END}|\b(?:i|we) (?:\w+ly )?hate this{_END}",
    r"\bnot (?:to )?sign (?:\w+ ){0,3}(?:consents?|releases?|waivers?)\b",
    # The button they want pressed.
    r"\b(?:hit|press|push|click|tap|punch)(?:ing|ed|es|s)? (?:(?:on|the|that|your|a|big|little|red|kill) )*(?:stop|pause|mute|off|end|cancel|delete|button|switch)\b(?! signs?\b)",
    # Who may have it.
    rf"\bnot (?:\w+ly )?(?:want|like|need) (?:you|him|her|them|people|your \w+|the \w+) {_COMPANY}(?:to )?(?:have|having|keep|keeping|get|getting|hold|holding|own|save|saving|store|storing|use|using|share|sharing) (?:\w+ ){{0,3}}?(?:it|this|that|those|these|copy|copies)\b",
    r"\b(?:no|not (?:(?:want|have|keep|make|need|like|take|allowed) (?:\w+ ){0,5}?)?|never (?:\w+ ){0,4}?|without (?:\w+ ){0,3}?|only) ?cop(?:y|ies)\b(?! of (?:the|my) )",
    # Who may know.
    r"\bconfidential\w*|\bin (?:strict )?confidence\b|\bhush hush\b|\b(?:is|as|our|a) (?:\w+ )?secret\b",
    rf"\b(?:my|our|some|more|any|no|want|need|respect|value) privacy\b(?! (?:policy|glass|fence|screen)\b)|\bprivate (?:matter|conversation|call|talk|chat|discussion|information|info|stuff|person|people|thing|life|affair)s?\b|\b(?:is|this|it|that|be|stay|stays|keep|kept|are|so|very|pretty|too|all|am) private{_END}",
    r"\b(?:leaves?|leaving|left|out of|beyond|past) (?:this|the|that|our|these|my) (?:room|call|conversation|table|building|(?:four )?walls)\b|\b(?:no|any) (?:further|farther)(?: than \w+(?: \w+)?)?" + _END + r"|\b(?:this|that|it) (?:\w+ ){0,3}(?:getting|gets?|got) (?:out|around)" + _END,
    r"\b(?:tell|telling|told|repeat|repeating|mention|mentioning|know|knows|learns?|finds? out)\b[^.?!;]{0,20}\b(?:a soul|anyone|anybody)\b|\b(?:nobody|no one|not a soul)\b[^.?!;]{0,30}\b(?:know|knows|learns?|finds? out)\b|\bnot (?:hear|get) (?:it|this|that) from (?:me|us)\b"
    r"|\bfor your (?:ears|eyes)\b|\bjust for you\b|\b(?:it|this|that) (?:\w+ )?to yourself\b|\bnot repeat (?:it|that|this|any)\b|\baccess to (?:it|this|that)\b|\bhold of (?:it|this|that)\b|\b(?:trust you|you be trusted) (?:with|to) \w+\b",
    r"\b(?:be|been|being|get|gets|getting) (?:shared|published|broadcast|streamed|posted|leaked)\b|\b(?:this|it|that|be|be put) (?:(?:going|go|goes|ending up|end up) )?(?:online|on the (?:internet|web)|on (?:facebook|youtube))\b",
    # The rules.
    r"\b(?:against|break|breaks|breaking|violat\w+) (?:(?:the|my|our|a|any|company|work|house|some|state|federal) )*(?:laws?|rules?|polic(?:y|ies)|regulations?|wishes|will|religion|principles|beliefs)\b|\billegal\w*|\bunlawful\w*|\bwiretap\w*|\b(?:two|both|one|all) party (?:state|consent)\b"
    r"|\b(?:is|are|not|even) (?:this|that|it|these) (?:\w+ ){0,2}(?:legal|allowed|lawful|permitted)\b(?! to (?:have|own|get|drive|cover|insure)\b)|\bnot (?:even )?legal\b",
    # The yes, talked about as a thing.
    r"\byes (?:was|did not|does not|is not|came|slipped|popped|meant|should|is off|is over|is gone|no longer)\b(?! (?:it|that|this|there|he|she|they)\b)|\bmy (?:first )?(?:okay|yes)\b"
    r"|\b(?:i|we) (?:did not|never)(?: \w+ly)? (?:say|said|tell you|told you|give you|gave you)(?: that| you)? (?:yes|okay|(?:an?|the|my|any) (?:okay|yes|permission)|(?:it|this|that) (?:is|was|would be) (?:okay|fine|all right|good|cool)|(?:you|we) (?:can|could|may|might))\b(?! to (?!do|record|tape|keep|use|listen|save|share|have|go on|continue)\w)"
    r"|\bi (?:\w+ )?agreed\b|\bagreeing to\b|\bwithout thinking\b|\bsaid (?:it|that|yes) because\b"
    r"|\bmistake (?:to|saying|agreeing|letting|on my part)\b|\b(?:it|that|this|which) was (?:(?:a|my|all|big|bad|stupid) )*mistake\b|\bby mistake\b",
    # Hands, heads and faces, told by whoever sees them.
    r"\b(?:shak(?:es?|ing)|shook|wav(?:es?|ing)|wagg?(?:s|ing)) (?:his|her|their) (?:heads?|hands?|arms?|fingers?)\b|\bthumbs? down\b|\b(?:frown|glar|scowl|cring|winc)(?:s|es|ing|ed)\b|\b(?:making|made|makes) (?:a|that) face\b|\bg(?:iving|ave|ives) (?:me|you|us) (?:a|the|that) (?:\w+ )?look\b",
    # What somebody else has against it, and what this one feels about it.
    rf"{_SOMEBODY} (?:is going to|would|will) (?:\w+ly |just )?(?:kill|murder|strangle|shoot|divorce) (?:me|us|you)\b|{_SOMEBODY} (?:(?:did|does|do|has|have|would|will) not|never)(?: \w+ly| even| actually)? (?:agree|agreed|consent|consented|approve|approved|okay it|sign off|say yes|said yes)(?: (?:to|of|on))?(?: (?:it|this|that|any of this))?{_END}",
    r"\b(?:nobody|no one) (?:\w+ )?(?:asked|told|warned|checked with|cleared)\b|\byou (?:never|did not|have not|should have|should not have) (?:\w+ )?(?:ask|asked|tell|told|warn|warned|check|checked)\b|\bi should have (?:asked|checked)\b",
    # Who else is there, what is being kept, and a line they do not trust.
    r"\bare you (?:\w+ly |just |all )?(?:saving|storing|typing|writing|getting|keeping|taking|noting|filing|logging) (?:all (?:of )?)?(?:this|it|that|everything)\b|\b(?:are|is) (?:we|there|it|anyone|somebody|someone|anybody) (?:else )?(?:alone|on the line)\b|\bi on speaker\b|\bme (?:on|off) speaker\b|\bmute (?:yourself|me|us)\b|\bbeep\w*\b|\b(?:line|call|phone) (?:\w+ )?(?:tapped|bugged)\b"
    r"|\b(?:will|does|do|can|could|would|gets? to|going to) (?:\w+ ){1,4}(?:hears?|listens? to|plays?|replays?) (?:it|this|that)\b(?! from\b)|\bnot (?:play|replay) (?:it|this|that)\b|\bgoing (?:in|into|on) (?:a|my|the|your) (?:file|record)\b"
    r"|\b(?:rather|instead|prefer)\b[^.?!;]{0,40}\b(?:in person|face to face)\b|\b(?:in person|face to face|over coffee)\b[^.?!;]{0,40}\binstead\b|\bnot (?:\w+ ){0,5}(?:over|on) (?:the|a|this) (?:phone|line)\b|\bon another (?:phone|line)\b|\bfrom another phone\b",
    # Whether it goes on, and who allowed it.
    rf"\bstill (?:doing (?:it|this|that)|happening)\b|\bkeep (?:it|this|that) (?:going|on|running)\b|\b(?:(?:have|got|left|why is|why's) (?:it|that|this)|(?:it|that) is) (?:still )?on{_END}|\b(?:need|want) (?:it|that|this) for\b|\bneed for (?:it|that|this)\b|\bunnecessary\b|\b(?:with|while) (?:it|that|this)(?: thing)?(?: is)? on{_END}|\b(?:it|that|this) be (?:shut|stopped)\b|\bwill (?:\w+ )?(?:get rid|dispose) of\b|\bfor your notes\b|\byou are (?:doing )?what\b|\b(?:pause|hold off) on (?:it|that|this)\b|\b(?:are|were|is|was|be) (?:we|you|it|this|that)? ?(?:still )?off{_END}|\b(?:did|have|had|will|when will) you (?:ever )?stop(?:ped)?(?: (?:it|this|that))?{_END}|\b(?:asks?|asking|wants?|begging|telling|tells|told|like|needs?) you to stop{_END}"
    r"|\bwithdraw(?:ing|n|s)?\b(?! (?:money|from|funds|cash|some|any|the)\b)|\b(?:not|never) (?:\w+ )?(?:okayed|(?:remember|recall) (?:agreeing|saying (?:yes|okay)))\b|\bwho (?:said|says|told you) (?:you|that|it|this) (?:could|can|was|is)\b|^says who\b|\bwhose (?:say|permission)\b|\bnot (?:show|use|put|say|give) (?:my name|anyone|anybody)\b|\bhang up\b",
    # A no that says no more than that, or puts it off.
    rf"\b(?:still|correction,?|rephrase that,?) no{_END}|\b(?:mind|minds) (?:is|has|have|are)(?: been)? changed\b|\byou said you would not\b|\bnot my kind of thing\b|\bthis sort of thing\b",
    r"\b(?:told|telling) you no\b|\bi (?:said|say|am saying) no\b(?! (?:problem|worries)\b)|\b(?:i|we) no longer (?:agree|want|like|consent|feel)\b|\b(?:no|not)\b[^.?!;]{0,20}\bafter all\b|\b(?:no|any) part of (?:it|this|that)\b|\bnothing to do with (?:it|this|that)\b|\bthought about it,? and no\b|\bhow (?:do|can|would) i (?:stop|undo|end|cancel|get out of) (?:it|this|that)\b"
    rf"|\bnot (?:say|saying|answer|answering) (?:another|any ?more|one more|anything else)\b|\bnothing (?:more|else) to say\b|\bkeep(?:ing)? (?:quiet|my mouth shut)\b|\b(?:should|better|will|to) stop talking\b(?! about\b)|\benough is enough\b|\b(?:this|that|it) (?:has|needs|have|got|has got) to (?:stop|end|go|go off|go away|be off){_END}"
    rf"|\b(?:ask|talk to|speak to|check with|want|need|call|get) (?:to (?:talk|speak) to )?(?:my|a|our) (?:lawyer|attorney)\b|^(?:(?:oh|sorry|well|um|uh|maybe|just),? )*(?:not this time|(?:maybe )?(?:another|some other|next) (?:time|day)|ask me (?:again|next time|later)[^.?!;]*|(?:i|we) (?:just )?(?:will|can) not|(?:i|we) do not want to(?: any ?more)?)(?: maybe| please)?{_END}",
    # Trouble it could bring, and how they were got to say yes.
    r"\b(?:used?|using|hold|held) (?:it|this|that|anything|any of (?:it|this|that)) against (?:me|us|him|her)\b|\b(?:come|comes|coming) back to (?:bite|haunt) (?:me|us)\b|\b(?:get|gets|getting|be|got) (?:me |us )?(?:in|into) trouble\b|\b(?:lose|cost me) my job (?:over|for|because of)\b|\bfire me (?:over|for|if)\b"
    r"|\b(?:my|have|got) rights\b|\bviolat\w+\b|\b(?:tricked|ambushed|cornered|trapped|sneaky|pushed into|talked into|roped into|rushed me|rushed into|on the spot)\b|\b(?:gave|give|given) (?:me|us) (?:a |any |no )?(?:time|chance) to (?:think|answer)\b",
    rf"{_SOMEBODY} (?:is|was|will be|would be|is going to be) (?:\w+ly )?(?:furious|livid|fuming|not (?:\w+ )?(?:pleased|having (?:it|this|that|any of (?:it|this|that))))\b|\b(?:have a fit|hit the roof|lose it)\b|\b(?:is|was) a (?:bad|terrible|stupid) idea\b|\bbugging me\b|\b(?:back|backing|pull|pulling) out\b|{_SOMEBODY} (?:would |will )(?:never|not) go for (?:it|this|that)\b"
    r"|\b(?:he|she|they|husband|wife|mother|father|boss|partner) (?:can not|must not|does not|do not|should not) (?:know|find out|hear)(?: (?:i am|we are|about (?:it|this|that)))?(?: \w+){0,4}" + _END + r"|\bnot want to be (?:on|in|part of|any part of) (?:there|here|it|this|that)\b",
    r"\b(?:neither|none|both|all|some|one) of us (?:\w+ )?(?:agreed?|wants?|likes?|minds?|objects?|consent\w*)\b|\b(?:some|any) ?(?:one|body)(?: else)?(?: \w+){0,2} (?:who|that) (?:minds?|objects?|did not agree|has not agreed|does not (?:agree|like|want))\b|\b(?:and|but|who) (?:did not|has not|never) agreed?\b|\byou heard (?:him|her|them|me|my \w+)\b",
    # The question it answered.
    r"\b(?:first|earlier|other|last) (?:question|thing you (?:asked|said))\b|\b(?:about|regarding|as for) (?:earlier|before)\b|\bwhat you asked (?:me )?(?:first|before|earlier)\b|\b(?:hard|big|firm|flat|clear) no\b|\bclear,? no\b|\bunsay\b|\bno go\b|^(?:(?:oh|sorry|well|uh|um),? )*(?:(?:request|permission|consent) )?(?:denied|declined)\b|^(?:not allowed|not happening|not a fan|absolutely not)" + _END,
    rf"\bnothing (?:\w+ )?(?:saved|stored|kept|taped)\b|\bnobody (?:\w+ ){{0,2}}cop(?:y|ies)\b|\b(?:mak(?:e|ing)|how many|who has|any|keep(?:ing)?) (?:a |the )?cop(?:y|ies){_END}|\bhappens to (?:it|this|that) (?:after\w*|later|then|when)\b|\bhold(?:ing)? on ?to (?:it|this|that){_END}|\bunder (?:wraps|your hat)\b|\bmum(?:'s| is) the word\b",
    r"\b(?:do it|do this|carry on|go on|continue|keep going) without" + _END + r"|\bgive (?:it|that) a rest\b|\bflip (?:the|that) switch\b",
]]
# "You mentioned a letter." "Yes, I'm worried about it."
_UNEASY_ABOUT = re.compile(
    rf"(?<!was )(?<!were )\b(?:upset|mad|angry|furious|unhappy|nervous|uneasy|worried|uncomfortable|weird|funny|bad|scared|annoyed|sick|not (?:(?:so|too|really|very|quite|entirely|totally|all that) )*(?:sure|happy|thrilled|crazy|wild|certain|big|keen)|not trust|doubts?|qualms|reservations|concerns?) (?:(?:about|over|at|with|by|of|on|all|any|having|doing|being) )*{_IT_ENDS}"
)
_THEY_SPOKE_OF = re.compile(r"\byou (?:mentioned|said|wrote|told me)\b|\btell me about\b")
_FEELS_WRONG = r"(?:wrong|weird|creepy|strange|odd|sneaky|shady|fishy|nervous|uneasy|uncomfortable|anxious|unhappy|unfair|awkward|sick|scared|intrusive|invasive|worried|mad|angry|upset)"
_AGAINST_SOMETHING = [re.compile(p) for p in [
    rf"\b(?:(?:this|that|it)(?: \w+ly)? (?:(?:feels?|seems?|sounds?)|makes? (?:me|us|him|her|them)(?: feel)?)|this is)(?: (?:just|so|a|bit|little|kind of|very|all|too|really))* {_FEELS_WRONG}\b"
    r"|\b(?:this|that|it) (?:\w+ly )?(?:is|does|do)(?: \w+ly)? not(?: (?:feel|sit|really|very|at all|quite|entirely|so))* (?:(?<!that is not )(?<!it is not )right|okay|proper|cool|fair|appropriate)\b(?! (?:up|down|back|there|here)\b)",
    # I'm not doing this, I didn't sign up for it, I'm not allowed
    rf"\bnot (?:doing|allowed to do|supposed to (?:do|be doing)|(?<!can not )do) (?:it|this|that)(?: now| here| today)?{_END}|\bcan not do this\b|\b(?:not|never) (?:\w+ )?sign(?:ed|ing)? (?:up|on|off)(?: (?:for|on|to))?(?: (?:it|this|that|any of this))?{_END}|\b(?:am|are|is|be) not (?:\w+ )?(?:allowed|permitted|supposed to)(?: {_IT_ENDS})?{_END}|\bnot trust\b",
    rf"\b(?:both|all|each) (?:\w+ ){{0,3}}(?:have to|has to|must|need to|needs to|should|to) (?:agree|consent|approve|say yes|be asked)\b|\b(?:have to|has to|must|need to|needs to|want to|should|to) (?:approve|review|hear|check|see|clear) (?:it|this|that)(?: first| before \w+ \w+)?{_END}",
    r"\b(?:want|give|send|hand|gets?|need|have|hear|own) (?:me |us )?(?:the|that|this|your) (?:audio )?(?:file|files|footage|only one)\b",
    rf"\b(?:this|that|it) (?:\w+ )?(?:necessary|required|mandatory)\b|\b(?:(?:have|need|must|got) to(?: do (?:this|that|it))?|need (?:this|that|it)){_END}",
    rf"\b(?:doubts?|qualms|second thoughts?|cold feet|bad feeling|funny feeling)\b|\bnot (?:(?:so|too|really|very|quite|as) )*(?:sure|certain|comfortable|happy|keen|okay) (?:any ?more|any longer|now){_END}",
    rf"\bhanging up\b|\b(?:i am|we are|count me|count us|leave me|i want|i would like|we want|let me|get me|i would rather be) out{_END}|\b(?:i am|we are|he is|she is) (?:all )?done(?: (?:with|talking|here|being|doing)(?: \w+)?)?{_END}|\bthat is a wrap\b|\b(?:be|go|goes|going) (?:dark|silent|off (?:the air|camera|mic))\b",
    rf"\b(?:another|a different|some other|any other|a better) way\b(?! \w+ (?:pay|cover|save|lower)\w*)|\bway around (?:it|this|that)\b|\bnot (?:this way|like (?:this|that)){_END}|\bstart(?:ing)? (?:over|again)\b",
    r"\b(?:some|any|no) ?(?:one|body)(?: else)? (?:\w+ )?(?:listening|there with you|on with you)\b|\bnot (?:be )?my (?:voice|face|name)\b|\bwithout (?:my|our|her|his|their|asking|telling)\b",
]]
# And in no words anybody listed: a no about "this", or a stronger word about "that" or "it",
# where nothing says what that is. What is said that way of a price or a form is left out.
_NOT_THIS = re.compile(
    r"\b(?:no|not|never|nobody|no one|none|neither|nothing|without)\b(?! (?:doubt|problem|question|kidding|wonder|idea|sure (?:if|what|how))\b)[^,.?!;]*\bthis\b(?! (?:way|time|year|month|week|one|age|much|morning|afternoon|evening|summer|winter|spring|fall|coming|high|low|old|before|earlier)\b)"
    r"|\b(?:against|opposed to|den(?:y|ied)|refus\w+|forbids?|dislikes?|despise|not (?:in )?(?:to|into)|not in favor of|not a (?:big |huge )?fan of|no fan of|no to|no thanks to|off with|away with|out with|nobody (?:else )?(?:gets?|sees?|hears?|has)|not (?:let|have|allow) you|in trouble (?:for|over)|a (?:problem|issue|violation) (?:with|of)|pass on|over with) (?:it|that|this)\b(?! (?:one|to me|some|over|away|a (?:try|shot|go))\b)"
    r"|\bthis (?:is|was|does|should|must|can|could|will|would|has|ought) not\b(?! (?:(?:so|too|very|all|that|as|really|even|the|a|an|my) )*(?:bad|much|many|far|long|hard|easy|cheap|expensive|cover\w*|include\w*|first|best|only|great|good|worth|my \w+)\b)"
)
_THIS_OF_ANYTHING = re.compile(r"\bnot (?:\w+ly )?(?:know|remember|recall|realize|think|heard|hear|seen|see|understand|understood|follow|get|believe|afford|expect\w*|need|aware|familiar|good at|looked|worried|like this one)\b")
_JUST_US = re.compile(
    r"\b(?:can|could|may|might|let|want|like|prefer|rather|need|please|should|would)\b[^.?!;]{0,40}\b(?:in private|privately|alone|(?:just|only)(?: be)?(?: between)? (?:us|you and me|you and i|the (?:two|three) of us)|one on one)\b"
    r"|^(?:just|only) (?:us|you and me|the two of us),? please\b"
)
_AN_APP = re.compile(rf"\b(?:{_LET_IT_GO}|put (?:away|down)|turn(?:ing)? off|switch(?:ing)? off|leave) (?:the|that|this|your) (?:\w+ )?(?:{_DEVICE}|phones|apps)\b(?! (?:payment|bill|plan|insurance|coverage)\b)")
# "Not anymore." A yes can be over too, unless they were asked for something that was.
_NO_LONGER = re.compile(
    rf"(?:(?:oh|um+|uh+|er+|well|hmm+|sorry|wait|but|and|so|okay|look|hey|please|{_DEAR})[\s,.!]+)*(?:actually,? (?:no|not)|no,? actually|not (?:any ?more|any longer|now)|no (?:more|longer)|enough|that is enough|enough (?:now|already)|(?:i|we) have had enough)(?:[\s,.!]+(?:please|thanks|thank you|sorry|no|now|{_DEAR}))*[\s.!]*"
)
_COVER = re.compile(r"\b(?:insur\w+|cover\w*|polic(?:y|ies)|plans?)\b")
_THEIR_VIEW = re.compile(rf"\b(?<!do you have )(?<!any )(?:{_PEOPLE}|he|she|they|him|her|them|everyone|everybody|both|doctor|boss|lawyer|agent)\b")
# "No problem." "Not bad." Each has a no in it and says none.
_NO_HARM = re.compile(
    rf"{_GRANTED}|\bno (?:problem|worries|rush|hurry|kidding|doubt|wonder|pressure|trouble|big deal|biggie|complaints)\b|\bnot (?:bad|too bad|a problem|to worry)\b|\bdo not worry\b"
    r"|\bcan not (?:complain|wait)\b|\bwhy not\b|\bif not\b|\bor not\b"
)
# "Thank you." "No, thank you." It is only that when they were thanked.
_THANKED = re.compile(r"\b(?:no,? thank you|no,? thanks|not at all)\b")
_GOES_BACK = re.compile(rf"{_NEGATIVE.pattern}|\b(?:none|nothing|actually|sorry|wait|hang on|hold on|hardly|except|instead|rather|on reflection|let me finish)\b")
# A no and nothing with it that could say what it is a no to.
_ONLY_NO = re.compile(
    r"(?:(?:oh|um+|uh+|er+|well|hmm+|actually|honestly|really|sorry|wait|but|and|so|yeah|okay|look|hey|hell|god|please|absolutely|certainly|definitely|of course|obviously|just|then|i said|i am afraid|afraid"
    rf"|no|not|never|not (?:really|at all|a chance|happening|in a million years|on your life|today|now|yet|so fast|quite|exactly)|no (?:way|chance|sir|ma'am|thanks|thank you)|{_DEAR})[\s,.!]*)+"
)
_WANTS_A_FACT = re.compile(
    r"\b(?:what|when|where|who|which|how (?:old|many|much|long|tall|far|often|do you (?:spell|pronounce|say))) (?!about\b|if\b|else\b|like\b)")
_PROMPTS = re.compile(
    r"\b(?:tell|walk|give|show|remind|fill) me\b|\blet me (?:know|ask)\b|\b(?:any|and|or) (?:\w+ ){0,3}\w+[.?]?$|\b(?:what|how) about\b|\bdescribe\b|\bgo ahead\b|\bask you\b")


_A_WORD_OF_THANKS = 4  # "Awesome, appreciate it." No longer than that, and in any words.


def _asks_something(text: str) -> bool:
    """Whether a turn asks for anything, so that a no in the next one can be the answer."""
    return any(_is_question(s) or _PROMPTS.search(s) for s in sentences(text))


def is_about_cover(reply: str) -> bool:
    """"He's not on the policy." It has a no in it, and says what the no is about."""
    if re.fullmatch(r"no (?:kids|children|pets|dogs|cats|dependents)[ .!]*", reply):
        return True
    return bool(_BUSINESS.search(reply)) and not (_REPLY_NO.match(reply) or objects(reply))


def _has_a_subject(sentence: str) -> bool:
    """Whether a sentence is about something of its own: a policy, a house, a number."""
    return bool(_BUSINESS.search(sentence) or _DAILY_LIFE.search(sentence) or re.search(rf"\b{_NUMBER}\b", sentence))


# How somebody gets on to what they came for.
_ON_TO_IT = re.compile(
    rf"\b(?:start|started|begin|questions?|help|helps|calling|called|looking (?:at|for)|hoping|wondering|wanted to (?:ask|talk|know)|need(?:ed)? to|want to (?:talk|know|ask|understand)|minutes?|busy|time|here (?:too|with me)|welcome|how (?:are|is|have|was) \w+|weather|{_PEOPLE})\b"
)


def _opens_the_talk(sentence: str) -> bool:
    """
    Whether a sentence said straight after "wonderful" is plainly on to something else, or
    says nothing at all. The yes is all there is on the table, so the rest is about that.
    """
    if _THANKED.search(sentence) or _NO_HARM.search(sentence) or _has_a_subject(sentence) or _A_HOUSEHOLD_THING.search(sentence) or _ON_TO_IT.search(sentence):
        return True
    return not hesitates(sentence) and not _words_of(sentence.rstrip(" ?"), frozenset())[1]


def _asked_about_the_answer(text: str, before: str) -> bool:
    """
    "Was that a no?" "Yes." Whether somebody asked about the yes itself, and what came
    back does not plainly stand by it.
    """
    asked = _OPENER.sub("", last_sentence(before))  # "Okay, does Lee object?" asks for no okay
    if _has_a_subject(asked) or not any(rx.search(_NO_HARM.sub(" ", asked)) for rx in (_THE_ANSWER, _SECOND_THOUGHTS, _DOUBTS)):
        return False
    if re.match(r"what (?:are|were|do|did|would) (?:you|he|she|they) (?:\w+ ){0,2}?(?:hop\w+|want\w*|look\w*|expect\w*|like|need) to get out of\b", asked):
        return bool(re.search(r"\bout\b", text) or _NEGATIVE.search(text) or _THEY_SAY_NO.search(text))  # "What are you hoping to get out of this?" is about the talk.
    if re.search(r"\b(?:yes|yeah|okay|agree)\b", asked) and not _NEGATIVE.search(asked):
        return not says_yes(text)
    return not _REPLY_NO.match(text)


def _is_over(text: str, before: str) -> bool:
    """
    "Not anymore." The answer to "do you have a mortgage?" and to "how much is that?", and
    to nothing else. The call is about cover, so asked about that, it may be about the call.
    """
    said = sentences(text)
    if not any(map(_NO_LONGER.fullmatch, said)) or any(map(_has_a_subject, said)):
        return False
    asked = last_sentence(before)
    if "enough" in text:
        return not re.search(r"\bhow (?:much|many)\b|\benough\b", asked)
    return not _is_question(asked) or bool(_COVER.search(asked)) or not _ASKED_A_FACT.search(asked)


def _tells_you_not_to(sentence: str, before: str) -> bool:
    """
    A no of somebody else's, a use of this that is not allowed, or a wish to be alone. By
    shape, and only where a recording is not processed without consent.
    """
    heard = _NO_HARM.sub(" ", sentence)
    if any(rx.search(heard) for rx in _AGAINST_THIS) or _UNEASY_ABOUT.search(heard) and not _THEY_SPOKE_OF.search(before):
        return True
    if _JUST_US.search(sentence) and not re.search(r"\bfor just\b", sentence) and not _COVER.search(sentence) or _AN_APP.search(sentence):
        return True
    if _has_a_subject(sentence):
        return False
    if _NOT_ALLOWED.search(heard) or not _A_HOUSEHOLD_THING.search(sentence) and any(
            rx.search(heard) for rx in _AGAINST_SOMETHING):
        return True
    if not _ASKS_ABOUT_LIFE.search(sentence) and _NOT_THIS.search(heard) and not _THIS_OF_ANYTHING.search(heard):
        return True
    # "Does your husband want the rider?" "He says no."
    return bool(_THEY_SAY_NO.search(heard)) and not (
        _asks_something(before) and (_has_a_subject(before) or _ASKS_ABOUT_LIFE.search(before)) and _THEIR_VIEW.search(before))


def _may_mean_the_recorder(sentence: str, before: str, consent_needed: bool = False) -> bool:
    """
    The recorder, or an order or a question about something that is not named. "Put it on the
    list" is said at home all day, so there only the verbs that end something count.
    """
    if _THE_MACHINE.search(_NO_RECORDER.sub(" ", sentence)):
        return True
    if _STILL_ON.search(sentence):
        return True
    if _ANOTHER_WAY.search(sentence) or _SAID_SO_FAR.search(sentence):
        return True
    if _CUTS_A_PART.search(sentence) and not _BUSINESS.search(sentence):
        return True
    if consent_needed and _tells_you_not_to(sentence, before):
        return True
    named = _has_a_subject(sentence) or bool(_A_HOUSEHOLD_THING.search(sentence))
    if consent_needed and not named and (_BETTER_IF.search(sentence) or _ASKS_YOU_TO.search(sentence) or _ORDERS.search(sentence)):
        return True
    bids = _BIDS.search(sentence)
    if not bids or named and not _UNNAMED.match(bids.group("what")):
        return not named and bool(_GOES_ON.search(sentence))
    # "Do you want to keep the old policy?" "I want to drop it."
    return not (_ENDS_BUSINESS.search(re.sub(r"\bend\b", " ", sentence)) and _asks_something(before) and _BUSINESS.search(before))


# "I'm not okay with that anymore." "I don't want this, to be honest." What people add at the
# end is no part of it, and most of the lists above look for the end. Only of what they feel
# about it: "I don't do that anymore" is said of smoking.
_ADDED_AT_THE_END = re.compile(
    r"(?<!\bnot)(?<!\bno)(?<!\buntil)(?<!\bby)(?<!\bfor)(?<!\bis)(?<!\bare)(?:,? (?:right now|now|today|here|any ?more|any longer|at all|at the moment|at this point|after all|actually|really|though|either|anyway|sorry|honestly"
    r"|to be (?:honest|fair|frank)|if i am honest|i am afraid|please|you know|i think|i guess|this time|in the end))+(?=\s*(?:[.!?;,]|$))"
)


_SAYS_HOW_THEY_FEEL = re.compile(rf"\b(?:{_AT_EASE}|want|wants|like|agree|mind|minds|feel|trust|sure|consent|hate|hates|allow|think)\b")


def unsettles(text: str, before: str = "", consent_needed: bool = False) -> bool:
    """
    Whether a turn said after somebody's yes has to be read before that yes counts.

    `before` is the turn it follows. Nothing here says that it is an objection, only
    that nothing here can say it is not.
    """
    if consent_needed and takes_it_back(text, before, whatever_else=True):
        return True  # "I changed my mind. Sorry, the TV is loud."
    if consent_needed and _SAYS_HOW_THEY_FEEL.search(text) and (shorter := _ADDED_AT_THE_END.sub("", text)) != text and unsettles(shorter, before, True):
        return True
    if consent_needed and _is_over(text, before):
        return True
    # By the clause as well: "my premium is fine but what were you asking me" names something
    # in one half, and it is not what the other half is about.
    said = [*sentences(text), *(c for s in sentences(text) for c in map(str.strip, _CLAUSE_START.split(s)) if c)]
    if any(_may_mean_the_recorder(s, before, consent_needed) for s in said) or any(
            _NEVER_HEARD_IT.search(s) or _ABOUT_THE_YES.search(s) and not _has_a_subject(s) for s in said):
        return True
    mentions = _PAPERS.sub(" ", text)
    if any(not _another_show(mentions[m.end():]) for m in _SAYS_RECORD.finditer(mentions)):
        return True
    if _A_PART.search(text) or _ABOUT_THE_RECORDING.search(text) or _THE_ANSWER.search(_NO_HARM.sub(" ", text)):
        return True
    if _asked_about_the_answer(text, before):
        return True
    if consent_needed and (len(_WORD.findall(before)) <= _A_WORD_OF_THANKS or _ACK_ONLY.match(before)) and not (
            _asks_something(before) or _has_a_subject(before) or _A_HOUSEHOLD_THING.search(before)) and not all(
            map(_opens_the_talk, sentences(_hear_grants(text)))):
        return True  # "Great." "Though I'm a bit wary of it."
    heard = _NO_HARM.sub(" ", _GRANT.sub(_GRANTED, text)).strip(" ,.!")
    if re.search(r"\b(?:thanks?|appreciate)\b", before):
        heard = _THANKED.sub(" ", heard)
    if not _GOES_BACK.search(heard):
        return False
    only_no = bool(_ONLY_NO.fullmatch(heard))
    if _asks_something(before):
        # "What's your date of birth?" "No." It is not a date of birth.
        return only_no and "never" not in heard and bool(_WANTS_A_FACT.search(last_sentence(before)))
    if len(_WORD.findall(before)) > _A_WORD_OF_THANKS and not _ACK_ONLY.match(before):
        return only_no
    # "Yes." "Wonderful." "No, I was only being polite." All that was said is the yes.
    return any(_GOES_BACK.search(s) and not _has_a_subject(s) for s in sentences(heard))


# What is recorded, when it is something else after all. The rest of what `_OTHER_THING`
# lists are facts, and "don't record my address" is said to somebody who is about to.
_A_SHOW = re.compile(
    r"(?:games?|shows?|songs?|music|podcasts?|tv|movies?|films?|football|soccer|baseball|basketball|match(?:es)?|recitals?|concerts?|practices?|homework|channels?|episodes?|finale"
    r"|deeds?|macros?|voicemails?|albums?|tracks?|series|races?|dances?|plays?|guitar|piano|drums?|playoffs|parade|wedding|speech|lecture|class|classes"
    r"|posters?|box|boxes|paper|package|hole|ankle|wrist|wires?|cables?|cords?|cardboard|envelopes?|pipes?|hoses?|signs?|banner|wall|floor|frame|seam)$"
)
_OBJECT_OF_IT = re.compile(rf"\b({_RECORD}|{_RECORDING}) (?!(?:{_THIS_TALK})\s*(?:$|[,.?!;]))(?:the|any|any of|my|our|that|this|these|those|them|all|his|her|their|what|when|its?)\b[^,.?!;]*")

# "I don't want my social security number recorded." The part comes first here. It has to be
# something people say or are, and what follows has to add no more than "please": "recorded on
# the deed", "I don't want the claim recorded" and "my driving" are about papers and apps, and
# "the calls I recorded" about a recording there is already. A person reads those.
_PART_OF_IT = (
    r"((?:the|any|anything|my|our|that|this|these|those|all|his|her|their|what|myself|details|a (?:single )?word)\b(?:(?! (?:so|and|but|because|to (?!you|her|him|them|that|this|it)\w+)\b)[^,.?!;]){0,60}?)"
    + "".join(rf"(?<!\b{w})" for w in ("i", "we", "you", "he", "she", "they", "is", "are", "was", "were", "have", "has", "had", "already", "just", "never", "got")))
_GOT_RECORDED = r"(?:recorded|taped|on tape|on camera|on record|on (?:a |the |that |this |your |any )?(?:recordings?|recorder))"
_SAID_OR_PRIVATE = re.compile(
    rf"^(?:this|that|these|those)$|\b(?:say|says|said|saying|tell|told|talk\w*|earn\w*|make|voice|words?|answers?|conversations?|calls?|meetings?|part(?! time)|bit|section|piece|half|anything|of (?:this|that|it)|{_PEOPLE}|brother|sister|name|names"
    r"|health|medical|medicines?|medications?|meds|history|diagnos\w+|illness\w*|conditions?|treatments?|therapy|surger(?:y|ies)|pregnan\w+|disabilit\w+|social|security|numbers?|address\w*|date of birth|birthday|age"
    r"|prescriptions?|cancer|weight|drinking|smoking|job|employer|immigration|citizenship|medicare|medicaid|cards?|owe|opinions?|reasons?|myself|private|personal|life|lives|marriage|divorce|money|income|salary|financ\w+|debts?|taxes|bank\w*|account|credit|passwords?|details?|information|info|stuff|business|affairs|situation|problems?|religion|criminal|record)\b"
)
_PART_FIRST = re.compile(
    rf"\b(?:(want|wanted|wish|need|rather|prefer|refuse|refused|refusing|(?:agree|consent|agreeing|consenting) to|allow|allowing|let|letting)(?: to)?(?: (?:have|get))? {_PART_OF_IT} ((?:(?:not|to|be|being|get|getting) )*{_GOT_RECORDED})"
    rf"|(?:okay|comfortable|happy|fine|cool|good|all right) (?:with )?(having|getting) {_PART_OF_IT} ({_GOT_RECORDED})"
    rf"|(like|appreciate|(?:okay|comfortable|happy|fine|cool|good|all right) (?:with|about)) {_PART_OF_IT} ((?:being|getting) {_GOT_RECORDED}))"
    r"(?=\s*(?:$|[,.?!;:])| (?:please|at all|here|now|right now|today|anywhere|ever|period|honestly|obviously|whatsoever|either|any ?more|though|thanks|thank you|by (?:you|any\w+)|because|without|and|or|but|okay|unless|while"
    r"|in any way|under any|like (?:this|that)|as (?:well|we|i|you|part of)|if (?:that is|it is|possible|you do not mind|we can)|for (?:this|now|any reason|privacy|security)"
    r"|(?:in|on|during|for) (?:this|the|our|your|that) (?:call|talk|chat|conversation|meeting|phone|computer|thing|end)|when (?:we|i) (?:talk|give|say))\b)"
)
# "The video my brother recorded", and "I didn't want her weight recorded", years ago.
_RECORDED_BY_THEM = re.compile(rf"\w(?<! about)(?<! of)(?<! from)(?<! with)(?<! for)(?<! to) (?:my|his|her|their|your|our|the) (?:\w+ )?(?:{_PEOPLE}|brother|sister|uncle|aunt|cousin|nephew|niece|grand\w+|friend|neighbou?r|teacher|nurse|doctor|officer|police|clinic|hospital|dealer|agent|adjuster|insurer|company|office|lab)$")
_WISHED_THEN = re.compile(
    r"\b(?:did not (?:\w+ly )?want|never wanted|\w+ (?:was|were) not (?:\w+ )?(?:okay|comfortable|happy|fine))\b|\bif (?:he|she|they|somebody|someone|people|(?:a|the|your|my) (?:client|customer|caller)s?)\b")


def _part_as_this(m: re.Match[str]) -> str:
    verb, part, recorded = (g for g in m.groups() if g is not None)
    # A part is what its last word says: a recital, and not "my wedding story".
    if _A_SHOW.match(part.split()[-1]) and " about " not in part or not _SAID_OR_PRIVATE.search(part) or (
            recorded in ("recorded", "taped") and _RECORDED_BY_THEM.search(part)):
        return m.group(0)
    return f"{'like' if verb in ('having', 'getting') else verb} this {'being ' if verb in ('having', 'getting') else ''}{recorded}"


_LETS_NOTHING = re.compile(rf"(?:^|[,.] ?|\b(?:but|and|so|please|just) )(?:do not|never) (?:let (?:\w+ ){{1,6}}|(?:have|get) (?:\w+ ){{1,3}})(?:be |get )?{_RECORDED}")


def _another_show(after: str) -> bool:
    """Whether the words after "record" name a game, a song, or a box to be taped up."""
    return any(_A_SHOW.match(w) for w in _WORD.findall(after)[:4])


def bars_a_part(text: str, came_up: bool) -> bool:
    """
    "Don't record the part about my health." Whatever part of it is named, they have said
    not to record it, and the rest of the call was recorded with it.
    """
    for sentence in sentences(_GRANT.sub(_GRANTED, text)):
        whole = _OBJECT_OF_IT.sub(lambda m: m.group(0) if _another_show(m.group(0)[len(m.group(1)):]) else f"{m.group(1)} this", sentence)
        if came_up and not _WISHED_THEN.search(sentence):  # "She doesn't want the birth on tape."
            whole = _PART_FIRST.sub(_part_as_this, whole)
        if (whole != sentence and _still_refuses(whole) or _LETS_NOTHING.search(sentence)) and not (
                _second_hand(whole) or any(rx.search(sentence) for rx in _STORY)):
            return True
    return False
