"""Surface rules for person names, used by the people pass: titles, suffixes and particles, aliases and nicknames, role
and relation nouns, words that are not names, sentence openers and garbled forms, capitalised runs, and the English
word lists that decide when a name is matched case-insensitively."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from monologos import rules_reader

ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")


LOOKALIKE = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "А": "A",
        "В": "B",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Т": "T",
        "Х": "X",
        "І": "I",
        "ο": "o",
        "α": "a",
        "ν": "v",
        "Ο": "O",
        "Α": "A",
        "Β": "B",
        "Ε": "E",
        "Ι": "I",
        "Κ": "K",
        "Μ": "M",
        "Ν": "N",
        "Τ": "T",
    }
)


TITLE_WORDS = [
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Mx",
    "Prof",
    "Professor",
    "Officer",
    "Detective",
    "Judge",
    "Sergeant",
    "Inspector",
    "Agent",
    "Captain",
    "Father",
    "Sister",
    "Nurse",
    "Lieutenant",
    "Constable",
    "Sir",
    "Dame",
    "Lady",
    "Lord",
    "Reverend",
    "Rev",
    "Doctor",
    "Miss",
    "Madam",
    "Mister",
    "Chief",
    "Deputy",
    "Sheriff",
    "Corporal",
    "Private",
    "Major",
    "Colonel",
    "General",
    "Brother",
    "Mother",
    "Sgt",
    "Lt",
    "Capt",
    "Det",
    "Insp",
    "Supt",
    "Cpl",
    "Col",
    "Gen",
    "Fr",
    "Sr",
    "Hon",
    "Atty",
    "Br",
    "Cmdr",
    "Cdr",
    "Maj",
    "Adm",
    "Pvt",
    "Gov",
    "Msgr",
    "Brig",
    "Mme",
    "Mlle",
    "Commander",
    "Admiral",
    "Governor",
    "Senator",
    "Monsignor",
    "Brigadier",
    "Pastor",
    "Rabbi",
    "Imam",
    "Sheikh",
    "Foreperson",
    "Magistrate",
    "Bailiff",
    "Coroner",
    "Courtman",
]  # (not Bishop: a name); role titles of the template writers


TITLE_RE = re.compile(rf"^(?:{'|'.join(TITLE_WORDS)})\.?$")


ABBR_TITLES = {
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Mx",
    "Prof",
    "Rev",
    "Sgt",
    "Lt",
    "Capt",
    "Det",
    "Insp",
    "Supt",
    "Cpl",
    "Col",
    "Gen",
    "Fr",
    "Sr",
    "Hon",
    "Atty",
    "Br",
    "Cmdr",
    "Cdr",
    "Maj",
    "Adm",
    "Pvt",
    "Gov",
    "Msgr",
    "Brig",
    "Mme",
    "Mlle",
}  # titles that take a dot ("Dr. Hale"); "by Judge. Jaxon" ends a sentence


DETERMINER = re.compile(
    r"(?i)\b(?:the|a|an|his|her|their|its|our|my|your|this|one|each|every|white|red|black|blue)\s+$"
)


def bare_slot(line: str, a: int, b: int) -> bool:
    """A bare particle or title at line[a:b] used as a name: not after an article or a possessive ("the van"), not
    before a capitalised word ("van Dijk", "Major Liam")."""
    return not DETERMINER.search(line[max(0, a - 12) : a]) and not re.match(r" [A-Z]", line[b : b + 2])


def bare_uses(form: str, text: str) -> bool:
    return any(
        bare_slot(text, m.start(), m.end())
        for m in re.finditer(rf"(?<![\w'’\u2010\u2011-]){re.escape(form)}(?![\w'’\u2010\u2011-])", text)
    )


_ROMAN = r"(?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX)"  # up to XX


_DEGREES = r"(?:PhD|Ph\.D\.?|MD|M\.D\.?|Esq\.?|QC|KC|CPA|RN|DDS|DVM|JD|MBA|OBE|MBE|CBE)"  # QC, CPA, ...


SUFFIX_RE = re.compile(r",?\s+(?:" + _DEGREES + r"|Jr\.?|Sr\.?|" + _ROMAN + r")$")


PARTICLES = rules_reader.PARTICLES


MARKS = (
    "\u0300-\u036f\u0483-\u0489\u0591-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0900-\u0903"
    "\u093a-\u094f\u0951-\u0957\u0962\u0963\u0981-\u0983\u09bc-\u09d7\u0a01-\u0a03\u0a3c-\u0a51\u0a81-\u0a83"
    "\u0abc-\u0acd\u0b01-\u0b03\u0b3c-\u0b57\u0b82\u0bbe-\u0bcd\u0c00-\u0c04\u0c3e-\u0c56\u0c81-\u0c83"
    "\u0cbc-\u0cd6\u0d00-\u0d03\u0d3b-\u0d57\u0e31\u0e34-\u0e3a\u0e47-\u0e4e\u1ab0-\u1aff\u1dc0-\u1dff"
    "\u20d0-\u20ff\ufe20-\ufe2f"
)  # combining marks (Devanagari vowel signs, viramas) inside a word


WORD = rf"[^\W\d_][\w{MARKS}'’\u2010\u2011-]*"


ROLE_NOUNS = (
    "witness|informant|observer|source|speaker|testifier|deponent|declarant|affiant|narrator|bystander|"
    "eyewitness|passerby|attendee|participant|reporter|complainant|whistleblower|spokesperson"
)


GENERIC_NOUNS = (
    "person|individual|man|woman|gentleman|lady"  # "The person with the umbrella crossed the street" is no reference
)


REPORT_VERB = (
    r"(?:said|says|told|tells|swore|swears|went on|(?:stat|repli|repl|recount|testifi|testif|claim|not|add|"
    r"insist|maintain|declar|assert|report|explain|answer|respond|continu|alleg|argu|contend|remark|observ|"
    r"confirm|suggest|admit|acknowledg|accus|describ|call|denounc|dismiss|question|doubt|wonder|record|"
    r"indicat|mention|emphasi[sz]|stress)(?:e[sd]|ed|es|s|y|ies|d)?)"
)


TAG_VERB = (
    rf"(?!not\b)(?:{REPORT_VERB}|told|tells?|wrote|writes|agree\w*|attest\w*|submit\w*|deni\w*|deny|"
    r"disput\w*|puts?\s+it|highlight\w*|underlin\w*|caution\w*|confess\w*|conced\w*|demand\w*|wonder\w*|warn\w*|"
    r"recall\w*|reckon\w*|press\w*|counter\w*|profess\w*|ask(?:ed|s)?|point(?:ed|s)?\s+out)"
)


_NO_NAME = r"(?!\s+(?-i:[A-Z])[\w'’.\u2010\u2011-]*(?:\s+(?-i:[A-Z])[\w'’.\u2010\u2011-]*)*\s+(?-i:[a-z]))"  # "The witness Collins said"


REF = re.compile(  # "That informant accuses ...", "The man stated ...": the speaker of the line before
    r"^(?:(He|She|They)|(?:The|This|That)\s+same\s+(?:" + ROLE_NOUNS + "|" + GENERIC_NOUNS + r")"
    r"|(?:This|That)\s+(?:"
    + ROLE_NOUNS
    + "|"
    + GENERIC_NOUNS
    + r")"
    + _NO_NAME
    + r"|The\s+(?:"
    + ROLE_NOUNS
    + r")"
    + _NO_NAME
    + r"|The\s+(?:"
    + GENERIC_NOUNS
    + r")(?=\s+(?:(?:then|also|later|again|further|\w+ly)\s+)?"
    + REPORT_VERB
    + r"\b)"
    r"|(The\s+latter)|(The\s+former))\b(?=\s+[^\W\d_]|\s*:\s*\S|\s*,\s*(?:who|whom|whose|however|"
    r"in turn|too|also|for (?:her|his|their) part)\b)",
    re.I,
)  # "She, who had worked there, said that ..."


# any case ("SHE IN TURN SAYS"); "The witness Collins said" names its speaker: not a reference; "She: X is lying" is one
NICK = [
    re.compile(
        r"(?P<n>.+?),? (?:is )?(?:also )?(?:known|referred to|called|nicknamed) (?:as |simply )?"
        r"['\"“‘]?(?P<k>[^\W\d_][\w'’\u2010\u2011-]*)['\"”’]?\s*[.,]?\s*$"
    ),
    re.compile(
        r"(?P<n>.+?) \((?:also known as |known as |aka |a\.k\.a\. |called )?['\"“]?(?P<k>[^\W\d_][\w'’\u2010\u2011-]*)"
        r"['\"”]?\)"
    ),
]


# An alias line in other words (222 phrasings in the open models' NICK lists: "N goes by K", "K is another name for N",
# "The name K refers to N", "N answers to K"): two names, an alias cue, no speech verb and no credibility word
ALIAS_CUE = re.compile(
    r"\b(?:also known|known (?:as|by)|referred to|refers? to|called|nicknamed?|alias|moniker|goes by|"
    r"go by|answers to|another name|other name|same (?:person|individual|witness) as|a\.?k\.?a\.?|"
    r"designated|identified as|alternatively named|uses the name|by the name|also named|"
    r"also spelled|spelled|sobriquet|known to (?:\w+ ){1,3}as|"
    r"(?:a |the )?name by which|(?:second|middle|other|alternative|alternate) name)\b",
    re.I,
)  # "known to some as"; "K is a name by which N is known", "N has a second name, K"


ALIAS_NOT = re.compile(
    r"\b(?:says?|said|stat(?:es|ed)|claim(?:s|ed)?|testif\w*|told|tells|insist\w*|swor?e|accus\w*|"
    r"lie[sd]?|liar|lying|honest\w*|trust\w*|credib\w*|reliab\w*|bias\w*|false\w*|true|truth\w*|"
    r"deceiv\w*|fraud\w*|fabricat\w*|believ\w*|doubt\w*|denie[sd]|deny)\b",
    re.I,
)


REVERSED_ALIAS = re.compile(
    r"\b(?:another name for|other name for|refers? to|a nickname for|nickname of|"
    r"name by which)\b",
    re.I,
)


# Alias lines in further words of the open models' NICK lists ("The name K belongs to N", "People call N K",
# "N is dubbed K", "N carries the alternate appellation K"); the cue may stand before both names ("People know N as K")
_NAMEWORD = r"(?:name|alias|nickname|moniker|appellation|designation|sobriquet|epithet|byname|pseudonym)"


ALIAS_CUE2 = re.compile(  # precise forms only: "identified by Alistair" or "a cat named Whiskers" name no alias
    rf"\b(?:(?:{_NAMEWORD}\b.{{0,40}}?\b)(?:belongs? to|(?:is|are)\s+(?:also\s+)?used for)|call(?:s|ed)?|dubbed|styled|"
    rf"addressed as|christened|goes under|go under|nickname|appellation|designation|"
    rf"identified by (?:the |a |an )?(?:\w+ )?{_NAMEWORD}|"
    rf"(?:is|was|are|were|be|been|sometimes|also|often|commonly|formally|informally|affectionately)\s+named|"
    rf"recogni[sz]ed as|recogni[sz]ed by (?:the |a |an )?(?:\w+ )?{_NAMEWORD}|bears? the (?:\w+ )?name|"
    rf"carries the (?:\w+ )?{_NAMEWORD}|way to address|is what|knows? .{{1,60}}? as|refer(?:s|red)? to .{{1,60}}? as)\b",
    re.I,
)


REVERSED_ALIAS2 = re.compile(r"\b(?:belongs? to|used for|is what|alias (?:of|for)|way to address)\b", re.I)


# A line that gives a person a role ("Eleni is employed as the victim's spouse", "The role of the arresting
# officer is occupied by Brooklyn", the open models' ROLE_LINE lists) makes the role phrase a name of that person where
# a later line uses it in a person's slot ("The victim's spouse testified", "the arresting officer's statement")
ROLE_FRAME = re.compile(
    r"(?i)^(?:(?:according to the \w+|within this context|in the witness statement)\s*,\s*|"
    r"the (?:panel|court|jury|tribunal|inquest|hearing) (?:heard|was told|learned|learnt) that\s+|"
    r"it (?:has been|was|is) (?:confirmed|recorded|established|noted|stated for the record|"
    r"documented|known) that\s+)"
)


ROLE_HEAD = re.compile(r"(?i)(?:the (?:person|expert|witness|defendant|plaintiff|individual)|as for)?")


ROLE_GAP = re.compile(  # what stands between the name and its role ("serves as", "holds the position of", "is")
    r"(?i)\s*,?\s*(?:they are\s+)?(?:(?:is|was|are|has been)\s+)?(?:also\s+|currently\s+|now\s+)?"
    r"(?:(?:employed|appointed|identified|designated|recognized)\s+as|known to be|described as occupying the role of|"
    r"serv(?:es|ed|ing)\s+(?:in the role of|as)|works?\s+as|worked\s+as|acts?\s+(?:in the capacity of|as)|"
    r"functions?\s+in the capacity of|stands?\s+as|holds?\s+the\s+(?:position|post|role)\s+of|"
    r"(?:performs?|carries out)\s+the\s+duties\s+of)?\s*(?=the\b)"
)


ROLE_REV = re.compile(r"(?i)^(?:the (?:role|position|post) of\s+)?(?P<r>the\s+[^\W\d_][\w'’ -]*?)(?=\s+is\b)")


ROLE_NOT = {
    "the witness",
    "the witnesses",
    "the court",
    "the record",
    "the testimony",
    "the case",
    "the matter",
    "the docket",
    "the incident",
    "the time",
    "the family",
    "the company",
    "the investigation",
    "the stand",
    "the statement",
    "the organization",
    "the workshop",
    "the corner",
    "the date",
    "the role",
    "the position",
    "the post",
    "the capacity",
    "the duties",
    "the context",
}


ROLE_HEAD_NOT = {
    "night",
    "day",
    "time",
    "case",
    "matter",
    "record",
    "renovation",
    "incident",
    "building",
    "office",
    "station",
    "shift",
    "meeting",
    "hearing",
    "trial",
    "scene",
    "room",
    "site",
    "lot",
    "house",
    "store",
    "shop",
    "bank",
    "school",
    "hospital",
    "company",
    "firm",
    "team",
    "board",
    "committee",
    "election",
    "drive",
    "event",
    "party",
    "project",
    "inquiry",
    "investigation",
    "audit",
    "count",
    "vote",
    "ballot",
}


RELATION = re.compile(
    r"^(?P<c>[A-Z][\w'’.\u2010\u2011-]*(?: [A-Z][\w'’.\u2010\u2011-]*){0,2}) (?:is|was) (?:also )?"
    r"(?P<a>[A-Z][\w'’.\u2010\u2011-]*(?: [A-Z][\w'’.\u2010\u2011-]*){0,2})['’]s (?P<r>[a-z][a-z-]*(?: [a-z][a-z-]*){0,2}?)"
    r"(?:(?:,? (?:at|for|in|on|of|from|with|during|since|and|who|whom|whose) [^.;!?]*)?\.?$)"
)


RELATION_NOUNS = {
    "partner",
    "sister",
    "brother",
    "mother",
    "father",
    "son",
    "daughter",
    "wife",
    "husband",
    "friend",
    "cousin",
    "landlord",
    "manager",
    "boss",
    "employer",
    "assistant",
    "neighbour",
    "neighbor",
    "uncle",
    "aunt",
    "nephew",
    "niece",
    "colleague",
    "relative",
    "tenant",
    "lawyer",
    "doctor",
    "spouse",
    "fiancé",
    "fiancée",
    "girlfriend",
    "boyfriend",
    "roommate",
    "flatmate",
    "secretary",
    "deputy",
    "driver",
    "supervisor",
    "accountant",
    "associate",
    "employee",
    "coworker",
    "co-worker",
    "mentor",
    "client",
    "caretaker",
    "nanny",
    "housekeeper",
    "bodyguard",
    "agent",
    "advisor",
    "adviser",
    "attorney",
    "solicitor",
    "banker",
    "foreman",
    "apprentice",
    "stepson",
    "stepdaughter",
    "stepfather",
    "stepmother",
    "grandson",
    "granddaughter",
    "grandfather",
    "grandmother",
    "brother-in-law",
    "sister-in-law",
    "son-in-law",
    "daughter-in-law",
    "ex-wife",
    "ex-husband",
    "landlady",
    "lodger",
    "classmate",
    "teammate",
    "bookkeeper",
    "chauffeur",
    "aide",
    "intern",
}


def role_slot(line: str, a: int, b: int) -> bool:
    """A role phrase in a person's slot: before a possessive, a speech verb or a copula ("The victim's spouse
    testified", "the arresting officer's statement", "that the police informant is a con artist")."""
    return bool(
        re.match(
            rf"(?:['’]s\b|\s+(?:\w+ly\s+)?(?:{REPORT_VERB}|{rules_reader.SPEECH})\b|\s+(?:also\s+)?(?:is|was)\b|"
            r"\s+(?:could|can|cannot|can't|couldn't|should|would|will|had|has|have|did|does|were|are|"
            r"must|might|may|of (?:being|having|lying))\b)",  # not "lied": claim content  # "that the loss assessor could not be believed"
            line[b : b + 80],
            re.I,
        )
    )  # a window: megabyte lines stay linear


ALIAS_SUBJECTS = {
    "People",
    "They",
    "Everyone",
    "Everybody",
    "Friends",
    "Others",
    "Some",
    "Many",
    "Folks",
    "Colleagues",
    "Neighbours",
    "Neighbors",
    "Locals",
}  # the subject of "People call N K", never a name


ALIAS_TAIL2 = {
    "whenever",
    "everywhere",
    "informally",
    "now",
    "nowadays",
    "locally",
    "today",
    "usually",
    "often",
    "mostly",
    "sometimes",
    "always",
}


# after the last name an alias line ends, or goes on with a phrase of where or by whom ("as well", "in some circles",
# "by friends"); "Anthony called Caitlyn insincere" goes on with a predicate and is an accusation (226 of 266 NICK
# templates end at the name, 37 more go on with these words)
ALIAS_TAIL = {
    "",
    "as",
    "in",
    "to",
    "by",
    "for",
    "among",
    "too",
    "during",
    "though",
    "which",
    "at",
    "on",
    "within",
    "from",
    "with",
    "since",
    "when",
    "while",
    "back",
    "around",
    "throughout",
}


SENT_START = {
    "Listed",
    "Please",
    "Below",
    "Here",
    "Consider",
    "Note",
    "Presented",
    "Shown",
    "Attached",
    "Let",
    "Take",
    "Read",
    "Assume",
    "Suppose",
    "Recall",
    "Remember",
    "Given",
    "Providing",
    "Testifying",
    "Appearing",
    "Present",
    "Called",
    "Summoned",
    "Named",
    "Witnesses",
    "Participants",
}


_COMMON: set[str] | None = None


def common() -> set[str]:
    global _COMMON
    if _COMMON is None:
        p = Path(__file__).with_name("lexicon") / "en-common.txt"
        _COMMON = {w.strip() for w in p.open(encoding="utf-8") if w.strip() and not w.startswith("#")}
    return _COMMON


_WORDS: set[str] | None = None


def words() -> set[str]:
    """English dictionary words (lower-case WordNet lemmas, lexicon/en-words.txt)."""
    global _WORDS
    if _WORDS is None:
        p = Path(__file__).with_name("lexicon") / "en-words.txt"
        _WORDS = {w.strip() for w in p.open(encoding="utf-8") if w.strip() and not w.startswith("#")}
    return _WORDS


english_words = words  # mentions() has a local "words"


_DELS: set[str] | None = None


def dict_word(w: str) -> bool:
    """A dictionary word, an inflection of one (-s, -es, -ed, -d, -ing, -ly), or one typo away from one (a letter
    added, dropped or two swapped), for words of five letters or more."""
    global _DELS
    w = w.lower()
    ws = words()
    stems = {w} | {w[: -len(x)] for x in ("s", "es", "ed", "d", "ing", "ly") if w.endswith(x) and len(w) - len(x) >= 3}
    stems |= {x + "e" for x in stems if w.endswith(("ed", "ing"))}
    if stems & ws:
        return True
    if len(w) < 5:
        return False
    if _DELS is None:
        _DELS = {x[:i] + x[i + 1 :] for x in ws if len(x) >= 5 for i in range(len(x))}
    for x in stems:
        dels = {x[:i] + x[i + 1 :] for i in range(len(x))}
        swaps = {x[:i] + x[i + 1] + x[i] + x[i + 2 :] for i in range(len(x) - 1)}
        if (dels | swaps) & ws or x in _DELS:
            return True
    return False


DATE_BEFORE = re.compile(
    r"(?i)(?:\b(?:in|on|of|since|until|till|by|during|last|next|this|early|late|mid|from|through|"
    r"every|each)|\d)\s*$"
)  # "born in May", "on 3 May": a date's place


FRAME_BEFORE = re.compile(
    rf"(?:\b(?i:witness|according\s+to(?:\s+witness)?)|\b(?:{'|'.join(TITLE_WORDS)})|\b(?:{'|'.join(ABBR_TITLES)})\.)\s+$",
    re.I,
)


FRAME_AFTER = re.compile(
    rf"(?:\s+(?:\w+ly\s+)?(?:{REPORT_VERB}|{rules_reader.SPEECH}|spoke|speaks|testified|testifies|"
    r"(?:took|takes)\s+the\s+(?:stand|floor))\b|['’]s\s+(?:testimony|statement|claim|account|view|"
    r"position|story|words)\b)",
    re.I,
)  # a turn ("X spoke first", part.TURN) frames its speaker too


NOT_NAME = re.compile(
    rf"(?i)(?:{ROLE_NOUNS}|{GENERIC_NOUNS}|he|she|they|we|you|it|i|one|nobody|somebody|anybody|"
    r"everybody|everyone|someone|anyone|people)"
)


def space_fold(s: str) -> str:
    """Every run of Unicode white space (no-break space, thin space, line breaks) as one plain space: a name answered
    "Katherine 'Kate' Daniel" is in a prompt that writes it with no-break spaces (the format check of the submitted
    run 1 refused it from the fallback reader)."""
    return " ".join(s.split())


def text_key(text: str) -> str:
    """A text as answer_key reads a name inside it, edges kept: NFC, invisible characters dropped, white space one
    space, lower case. A name is in a prompt when text_key(name) is a substring of prompt_text(prompt)."""
    f = unicodedata.normalize("NFC", "".join(c for c in text if not invisible(c)))
    return lower(" ".join("".join(" " if unicodedata.category(c) == "Zs" else c for c in f).split()))


JSON_STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"')


def loose_key(form: str) -> str:
    """The fold the format check of the submitted run 1 used: invisible characters dropped, NFC, look-alike letters
    of another script read in Latin (LOOKALIKE), case folded, white space one space. Only for mapping a name of the
    submitted run 1 to the prompt's own spelling (prompt_spelling), never for identity."""
    f = unicodedata.normalize("NFC", "".join(c for c in form if not invisible(c)))
    return " ".join(f.translate(LOOKALIKE).casefold().split())


PROMPT_WORD = re.compile(r"[^\W\d_][\w'’.\u2010\u2011-]*")


def name_in_prompt(name: str, text: str) -> bool:
    """name (an answer) occurs in text (prompt_text of its prompt) as whole words: no cased letter or digit right
    before or after it ("Ann" is not in a prompt that only writes "Anna"; "Ann's" and
    "Anne-Marie" still hold "Ann" and "Anne")."""
    k = text_key(name)
    if not k or k not in text:
        return False

    def inner(c: str) -> bool:  # a letter of a cased script or a digit continues the word; caseless scripts do not
        return c.isdigit() or (c.isalpha() and (c.islower() or c.isupper()))

    i = text.find(k)
    while i >= 0:
        if not (i and inner(k[0]) and inner(text[i - 1])) and not (
            i + len(k) < len(text) and inner(k[-1]) and inner(text[i + len(k)])
        ):
            return True
        i = text.find(k, i + 1)
    return False


def _mixed(w: str) -> bool:
    scripts = {unicodedata.name(c, "?").split()[0] for c in w if c.isalpha()}
    return "LATIN" in scripts and len(scripts) > 1


SENT_BEFORE = re.compile(r"(?:^|[.!?:;]|(?:^|[\s,.:;!?(\[—–-])[\"“‘'(])\s*$")  # a sentence or a quotation starts here


NAME_NEXT = re.compile(
    rf"\s*(?:$|[^\s\w]|(?:{rules_reader.SPEECH}|told|wrote|added|spoke|[a-z]{{3,}}(?:ed|s))\b|[A-Z])"
)  # "spoke" too


STAMP = re.compile(r"^\s*\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?\s*[,–—-]\s*([^:]{1,40}):", re.I)


def is_cap(w: str) -> bool:
    c = w[:1]
    return c.isupper() or (c.isalpha() and not c.islower())  # caseless scripts (李明) count as capitalised


WEEKDAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}


MENTION_RE = re.compile(
    r"(?:\b(?:the\s+)?(?:words?|terms?|slurs?|insults?|phrases?|expressions?)|\b(?:wrote|written|"
    r"scrawled|painted|carved|shouted|yelled|screamed|chanted|spelled))\s+[\"“'‘]?$",
    re.I,
)


def mentioned_only(t: str, lines: list[str]) -> bool:
    """Every occurrence of t follows "the word", "written", "shouted" and the like: the word is mentioned, not used
    as a name."""
    occ = [
        ln[: m.start()]
        for ln in lines
        for m in re.finditer(rf"(?<![\w\u2010\u2011-]){re.escape(t)}(?![\w\u2010\u2011-])", ln)
    ]
    return bool(occ) and all(MENTION_RE.search(b) for b in occ)


def near_witness(w: str) -> bool:
    """ "Witness" or a one-typo spelling of it ("Wtness", "Witneess", "witnes"): a role word, never part of a name."""
    w = w.lower()
    if w in (
        "witness",
        "affiant",
        "deponent",
        "declarant",
    ):  # L6: the sworn-statement role words ("Affiant Tori declares")
        return True
    if abs(len(w) - 7) > 1 or not w[:1] == "w":
        return False
    t = "witness"
    if len(w) == 7:
        d = [k for k in range(7) if w[k] != t[k]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and w[d[0]] == t[d[1]] and w[d[1]] == t[d[0]])
    a, b = (w, t) if len(w) < 7 else (t, w)
    return any(b[:k] + b[k + 1 :] == a for k in range(len(b)))


def core(form: str) -> str:
    """The name without titles, suffixes and a possessive: "Dr. Hale" / "Hale, PhD" / "Professor Hale" -> "Hale"."""
    f = SUFFIX_RE.sub("", form.strip())
    f = re.sub(r"['’]s$", "", f)
    f = re.sub(r"^([A-Z][a-z]+) the [A-Z][a-z]+$", r"\1", f)  # "Barnaby the Bard" is Barnaby
    toks = f.split()
    while len(toks) > 1 and (TITLE_RE.match(toks[0]) or (toks[0].isupper() and TITLE_RE.match(toks[0].capitalize()))):
        toks = toks[1:]  # "MS. IVANOV" too (a title in a line in capitals)
    return " ".join(toks)


TITLE_SAME = {
    "det": "detective",
    "gen": "general",
    "sgt": "sergeant",
    "insp": "inspector",
    "prof": "professor",
    "professor": "professor",
    "dr": "doctor",
    "fr": "father",
    "br": "brother",
    "sr": "sister",
    "lt": "lieutenant",
    "col": "colonel",
    "capt": "captain",
    "cmdr": "commander",
    "cdr": "commander",
    "rev": "reverend",
    "mr": "mister",
    "maj": "major",
    "adm": "admiral",
    "cpl": "corporal",
    "pvt": "private",
    "gov": "governor",
    "supt": "superintendent",
    "atty": "attorney",
    "hon": "honourable",
    "msgr": "monsignor",
    "brig": "brigadier",
    "mme": "madam",
    "mlle": "miss",
}


ROSTER_APART = os.environ.get("PART_ROSTER_APART") == "1"  # forms a roster lists separately are never one person


TESTIFIERS_APART = os.environ.get("PART_SPEAKERS_APART") == "1"  # two forms that each testify are two people


ID_STRICT = os.environ.get("PART_ID_STRICT") == "1"  # identity.py joins only one name written differently


def invisible(ch: str) -> bool:
    """A character no reader sees: a format control (Cf), a variation selector, the combining grapheme joiner."""
    o = ord(ch)
    return unicodedata.category(ch) == "Cf" or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF or o == 0x034F


def surface(form: str) -> str:
    """STRICT_SURFACE: the key of one visible spelling: NFC, invisible characters dropped, every white-space kind one
    space, edge quotes and punctuation stripped. Case, script and diacritics stay."""
    f = unicodedata.normalize("NFC", "".join(c for c in form if not invisible(c)))
    f = " ".join("".join(" " if unicodedata.category(c) == "Zs" else c for c in f).split())
    return f.strip("\"'“”‘’«»„‚`.,;:!?()[]{}*_ ")


def lower(s: str) -> str:
    """Lower case without compatibility folding ("ﬁ" stays), Greek final sigma as sigma ("ΝΙΚΟΣ" is "Νίκος")."""
    return s.lower().replace("ς", "σ")


TESTIFIERS_APART_ALL = (
    TESTIFIERS_APART  # the same switch where the alias and spelling rules read it (tests set each alone)
)


def untitled(form: str) -> str:
    """The form without its leading titles ("Judge Holly", "Det. Sgt. Ray Hale": "Holly", "Ray Hale"); a form
    that is only a title and one word keeps that word, a lone title stays."""
    toks = form.strip().split()
    while (
        len(toks) > 1
        and (TITLE_RE.match(toks[0]) or (toks[0].isupper() and TITLE_RE.match(toks[0].capitalize())))
        and not toks[1][:1].isdigit()
    ):  # "Agent 47" keeps its title
        toks = toks[1:]
    return " ".join(toks)


def title_of(form: str) -> str | None:
    """The form's leading title, one spelling per rank ("Det." and "Detective": "detective"), or None; Mr, Mrs,
    Ms, Mx and Miss count as one (a courtesy title says nothing of rank)."""
    toks = form.strip().split()
    if len(toks) < 2 or not TITLE_RE.match(toks[0].capitalize() if toks[0].isupper() else toks[0]):
        return None
    t = toks[0].rstrip(".").lower()
    if t in ("mr", "mrs", "ms", "mx", "miss", "mister", "madam", "sir", "dame", "lady", "lord"):
        return "courtesy"
    return TITLE_SAME.get(t, t)


def titled_apart(title: str, e) -> bool:
    """Entity e carries a rank title other than title (courtesy titles never part two forms)."""
    if title == "courtesy":
        return False
    ts = {title_of(f) for f in e.forms} - {None, "courtesy"}
    return bool(ts) and title not in ts


MALE_COURTESY = {"mr", "mister"}  # the gendered courtesy titles: a male and a female one never name one person


FEMALE_COURTESY = {"mrs", "miss", "ms", "madam"}  # ("Mr Smith / Mrs Smith"); rank titles vary per person


def courtesy_gender(form: str) -> str | None:
    """The gender a leading courtesy title marks; a rank title, a bare name or any other courtesy title marks none."""
    toks = form.strip().split()
    if len(toks) < 2:
        return None
    t = toks[0].rstrip(".").lower()
    if t in MALE_COURTESY:
        return "m"
    return "f" if t in FEMALE_COURTESY else None


def gendered_apart(form: str, e) -> bool:
    """The form and one of the entity's forms carry opposite gendered courtesy titles: two people."""
    g = courtesy_gender(form)
    if g is None:
        return False
    return any(courtesy_gender(f) == ("f" if g == "m" else "m") for f in e.forms)


POSSESSIVE = re.compile(r"['’][Ss]$")


def unpossessed(w: str) -> str:
    """A capitalised word without its possessive ending: "RHIANNON'S" -> "Rhiannon"."""
    return POSSESSIVE.sub("", w).capitalize()


AL_PREFIX = re.compile(r"(?:al|el|ad|ar|as|ash|at|az|an|ul|ud)-[A-Z]")


def letter_slot(line: str, a: int, text: str) -> bool:
    """A single capital letter is a name in a person's slot: after the role word ("Witness Q says"), or after a
    line start, "that", a comma or a colon and before a speech verb, a copula or a possessive ("that Z is lying",
    "Z's account"); never "A" or "I" outside "Witness A"."""
    before = line[max(0, a - 30) : a]
    if re.search(r"(?i)\bwitness(?:es)?\s*,?\s*$", before):
        return True
    if text in ("A", "I"):
        return False
    b = a + len(text)
    if re.search(r"(?:^|[,;:]\s*)(?:[A-Z],\s*){2,}$", before) or re.match(r"(?:,\s*[A-Z]\b){2,}", line[b : b + 12]):
        return True  # a list of letters ("recorded as M, Z, X and C")
    return bool(re.search(r"(?:^|[^\w\s]\s*|\bthat\s+|\band\s+|\bwhat\s+)$", before)) and bool(
        SLOT_VERB.match(line, b)
        or re.match(
            r"['’]s\b|\s+(?:also\s+)?(?:" + REPORT_VERB + r"|affirm(?:s|ed)|"
            r"[a-z]{3,}ed)\b",
            line[b : b + 40],
        )
    )


def caps_name(w: str, pool: frozenset[str] | set[str] = frozenset()) -> bool:
    """An upper-case word that is a name: a known name in capitals ("MELINA"; the pool holds the puzzle's own slot
    names, so "JO" too), or a long word that is not English."""
    if not (len(w) >= 2 and w.isupper()):
        return False
    t = w.capitalize()
    return t in pool or (
        len(w) >= 4 and w.lower() not in common() and not rules_reader.stopword(t) and bool(re.search(r"[AEIOUY]", w))
    )


SLOT_VERB = re.compile(
    r"\s+(?:is|was|has been|had been|says|said|states|stated|claims|claimed|testifies|testified|"
    r"asserts|asserted|insists|insisted|maintains|maintained|declares|declared|reports|reported|"
    r"lies|lied|is lying)\b"
)


def lower_slot(line: str, a: int, b: int) -> bool:
    """A known name written in lower case stands in a person's slot: after the role word ("Witness sofia says",
    "The witness, anthony,"), or as the subject of a speech verb or a copula and not after a determiner ("that mason
    is a swindler", not "the summer is hot")."""
    before = line[max(0, a - 60) : a]  # a window: megabyte lines stay linear
    if re.search(r"(?i)\bwitness(?:es)?\s*,?\s*$", before):
        return True
    return (
        bool(SLOT_VERB.match(line, b))
        and not DETERMINER.search(before)
        and not re.search(
            r"(?i)\b(?:will|would|can|could|shall|should|may|might|must|to|not|she|he|they|it|we|you|i)\s+$", before
        )
    )


MONTHS = {"January", "February", "March", "September", "October", "November", "December"}


NAME_MONTHS = {"April", "May", "June", "July", "August"}  # months that are also first names


STREET = {
    "St",
    "St.",
    "Street",
    "Avenue",
    "Ave",
    "Ave.",
    "Road",
    "Rd",
    "Rd.",
    "Lane",
    "Ln",
    "Boulevard",
    "Blvd",
    "Drive",
    "Square",
    "Plaza",
    "Parkway",
    "Terrace",
    "Highway",
    "Alley",
    "Crescent",
}


PLACE_LAST = {
    "Yard",
    "Station",
    "Records",
    "Hall",
    "Office",
    "Room",
    "Building",
    "Precinct",
    "Headquarters",
    "HQ",
    "Courthouse",
    "Chamber",
    "Chambers",
    "Archive",
    "Archives",
    "Registry",
    "Department",
    "Bureau",
    "Desk",
    "Lobby",
    "Corridor",
    "Wing",
    "Annex",
    "Ward",
    "Clinic",
    "Hospital",
    "Prison",
    "Jail",
    "Gaol",
}


PLACE_FIRST = {"Scotland", "Interview", "Briefing", "Station", "Main", "Police", "Court", "Records", "Evidence"}


LEGAL_ROLES = {
    "Appellant",
    "Appellee",
    "Respondent",
    "Petitioner",
    "Claimant",
    "Plaintiff",
    "Defendant",
    "Prosecution",
    "Defence",
    "Defense",
    "Prosecutor",
    "Complainant",
}


DOC_COMPOUND = re.compile(  # L3: the head noun of a document or proceeding after an opening adjective or noun
    r"\s+(?:argument|arguments|proceedings|submission|filing|declaration|deposition|affidavit|statement|statements|"
    r"testimony|copy|brief|memorandum|motion|summary)\s+(?:by|of|from|show|shows|showed|read|reads|state|states|"
    r"record|records|recorded|submitted|signed|filed|prepared)\b"
)


PARTICIPLE_OPENERS = frozenset(  # participles that open a sentence before its subject
    "having being written given taken faced asked pressed questioned confronted challenged shown seen heard told "
    "speaking looking seeing hearing knowing turning recalling reflecting testifying appearing answering responding "
    "returning sitting standing".split()
)


OPENER_NEXT = (
    "with|at|to|on|in|into|over|about|through|from|the|a|an|his|her|their|its|that|this|alongside|back|up|"
    "out|down|after|before|under|for|by|quietly|carefully|calmly|slowly"
)


SENTENCE_OPENERS = frozenset(  # words that open a sentence whose subject was left out ("Further added that ...")
    "always also further furthermore then later still yet thus hence moreover besides afterwards again once never "
    "often sometimes soon next first finally meanwhile instead otherwise indeed perhaps maybe only even just so".split()
)


GARBLED_OF = (
    "that",
    "says",
    "said",
    "this",
    "witness",
    "states",
    "stated",
    "claims",
    "claimed",
    "there",
    "they",
    "into",
)  # "CALLED ITNO QUESTION"


OPENERS = (
    "what",
    "during",
    "questioning",
    "when",
    "while",
    "under",
    "according",
    "after",
    "before",
    "throughout",
    "following",
    "speaking",
    "testifying",
    "asked",
    "pressed",
    "witness",
    "however",
    "later",
    "then",
    "also",
    "although",
    "though",
    "because",
    "since",
    "once",
    "regarding",
    "concerning",
    "addressing",
    "despite",
)


def lead_edit(a: str, b: str) -> bool:
    """The two words differ only by a letter added or dropped at the start ("olena", "lena"; not "aaron", "aron", where
    the letter may be the second): no generator's typing slip (ladder.levels edits interior letters, the ladder's typos
    substitute one letter), so two names."""
    if abs(len(a) - len(b)) != 1:
        return False
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return t[1:] == s and t[0] + t[2:] != s


def _ed1(a: str, b: str) -> bool:
    """Equal, or one typing slip apart as the generators garble (a letter dropped or doubled, two neighbours swapped);
    no substitution ("Saws" is a name, not "says")."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [k for k in range(len(a)) if a[k] != b[k]]
        return len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]]
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:k] + t[k + 1 :] == s for k in range(len(t)))


MANY = 2000  # more name forms than this: mentions() filters forms per line


SUFFIX_AT = re.compile(
    r",? (?:" + _DEGREES + r"|Jr\.?|Sr\.?|(?:II|III|IV)(?![\w'’\u2010\u2011-]))(?![\w])"
    r"| (?:V|VI|VII|VIII|IX|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX)(?![\w'’.\u2010\u2011-])"
)  # no comma


NUMBERED = re.compile(r"\b(?:Agent|Officer|Detective|Inspector|Sergeant|Juror|Number|Subject) (\d+)\b")


CAPS_TITLE = re.compile(rf"(?i)(?<![\w'’\u2010\u2011-])(?:{'|'.join(TITLE_WORDS)})\.?\s+$")


CAPS_INITIALS = re.compile(r"(?<![\w'’.\u2010\u2011-])(?:[A-Z]\.\s+){1,3}$")


CAPS_PARTICLES = re.compile(rf"\s+(?:(?i:{'|'.join(sorted(PARTICLES, key=len, reverse=True))})\s+){{1,3}}")


def caps_joins(line: str, out: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """A name in a line in capitals with its title, initials and particles: "CAPTAIN KATHERINE", "F. C.
    JAYDEN", "NOA VAN DER OAKLEY"."""
    got: list[tuple[int, int, str]] = []
    for a, b, _t in out:
        pre = line[max(0, a - 40) : a]
        for rx in (CAPS_INITIALS, CAPS_TITLE):
            m = rx.search(pre)
            if m:
                a -= len(pre) - m.start()
                pre = line[max(0, a - 40) : a]
        if got:
            g = CAPS_PARTICLES.fullmatch(line, got[-1][1], a)
            if g:
                a = got.pop()[0]
        got.append((a, b, line[a:b]))
    return got


def upper_line(line: str) -> bool:
    """Over 80% of the cased letters are upper case."""
    letters = [c for c in line if c.isalpha() and (c.isupper() or c.islower())]
    return bool(letters) and sum(c.isupper() for c in letters) > 0.8 * len(letters)


SPECIAL_NAME = re.compile(
    r"(?<![\w'’\u2010\u2011-])[A-Z][a-z][\w'’\u2010\u2011-]*\s+(?:'[A-Za-z][^'\n]{0,24}'|‘[^’\n]{1,25}’|\"[A-Za-z][^\"\n]{0,24}\"|“[^”\n]{1,25}”)"
    r"\s+[A-Z][\w'’\u2010\u2011-]*(?![\w\u2010\u2011-])"  # a quoted nickname inside a name
    r"|(?<![\w'’\u2010\u2011-])[A-Z][a-z]+ the (?:Bull|Great|Elder|Younger|Terrible|Kid|Shoe|Chin|Nose|Butcher|Hammer|Saint|Bold)\b"
    r"|(?<![\w'’\u2010\u2011-])(?P<epi>[A-Z][a-z]+ the (?!(?:Witness|Defendant|Court|Judge|Jury|Prosecutor|Accused|Victim)\b)"
    r"[A-Z][a-z]+)(?![\w'’\u2010\u2011-]| [A-Z])"  # "Barnaby the Bard", "Lila the Librarian": an epithet
    r"|(?<![\w'’\u2010\u2011-])(?P<num>[A-Z][a-z]+ \d{1,5})(?![\w.,-]?\d)(?![\w\u2010\u2011-])"  # "Inmate 4417" (in a speech slot)
    r"|(?<![\w'’\u2010\u2011-])[A-Z][a-z]+ (?:1st|2nd|3rd|[4-9]th|1\dth|20th)(?![\w\u2010\u2011-])"  # "Ana 3rd", "Louis 2nd"
    r"|(?<![\w.])(?:[A-Z]\.){2,3} ?[A-Z][a-z][\w'’\u2010\u2011-]*(?: [A-Z][a-z][\w'’\u2010\u2011-]*)?(?![\w'’\u2010\u2011-])"
)  # "D.D. Oyelaran"


CAPS_RUN = re.compile(
    r"(?<![\w'’.\u2010\u2011-])[A-Z]{2,}(?:[-'’][A-Z]+)?(?: [A-Z]{2,}(?:[-'’][A-Z]+)?){0,2}(?![\w'’\u2010\u2011-])"
)


ACRONYMS = {
    "FBI",
    "CEO",
    "DNA",
    "CCTV",
    "ATM",
    "USA",
    "UK",
    "US",
    "CIA",
    "NSA",
    "GPS",
    "ID",
    "TV",
    "OK",
    "NYPD",
    "LAPD",
    "IRS",
    "SUV",
    "CPA",
    "MD",
    "PHD",
    "QC",
    "KC",
    "RN",
    "NHS",
    "EU",
    "UN",
    "NATO",
    "BBC",
    "CNN",
    "DUI",
    "DA",
    "ER",
    "ICU",
    "IT",
    "HR",
    "PR",
    "AM",
    "PM",
    "VIP",
    "AI",
    "PC",
    "CFO",
    "CTO",
    "COO",
    "MP",
    "MI",
    "SWAT",
    "DEA",
    "ATF",
    "DOJ",
    "SEC",
    "LLC",
    "INC",
    "LTD",
    "CO",
    "NOT",
    "NO",
    "ALL",
    "NONE",
    "NEVER",
}


def joint_marker(word: str) -> bool:
    """The maintained joint-subject marker class, including its one-edit spellings."""
    word = word.casefold()
    markers = ("both", "each", "together", "jointly")
    return word in markers or any(len(marker) >= 4 and _ed1(word, marker) for marker in markers)


def joint_speaker(line: str, b: int) -> bool:
    """A name coordinated with further names before a speech verb is a joint speaker: every conjunct holds the
    speaker slot ("KANT AND ALIA SAY ...", "KANT, ALIA AND MUHAMMAD SAY ...")."""
    rest = line[b:]
    if not re.match(r"(?i)(?:\s*,\s*|\s+and\s+)(?-i:[A-Z])", rest):
        return False
    return bool(re.search(rf"(?i)\b(?:{rules_reader.SPEECH}|{REPORT_VERB}|say|speak|spoke|tell)\b", rest))


def person_slot(line: str, a: int, b: int, speech: bool = False) -> bool:
    """A span in a person's slot: after the role word, or before a speech verb, a copula or a possessive (with
    speech: before a speech verb only, so "Room 12 was locked" is no person)."""
    if re.search(r"(?i)\bwitness(?:es)?\s*,?\s*$", line[max(0, a - 30) : a]):
        return True
    if joint_speaker(line, b):
        return True
    if speech:
        return bool(
            re.match(
                r"\s+(?:\w+ly\s+)?(?:" + REPORT_VERB + r"|" + rules_reader.SPEECH + r"|affirm(?:s|ed)|say)\b",
                line[b : b + 40],
                re.I,
            )
        )  # speech verbs match in capitals too ("MUHAMMAD SAYS ...")
    if upper_line(line) and re.match(
        r"\s+(?:\w+ly\s+)?(?:" + REPORT_VERB + r"|" + rules_reader.SPEECH + r"|affirm(?:s|ed)|say)\b",
        line[b : b + 40],
        re.I,
    ):
        return True  # in an upper-case line a speech verb in capitals after the name is a speaker slot
    return bool(
        SLOT_VERB.match(line, b)
        or re.match(
            r"['’]s\b|\s+(?:also\s+)?(?:" + REPORT_VERB + r"|affirm(?:s|ed)|"
            r"[a-z]{3,}ed)\b",
            line[b : b + 40],
        )
    )  # ("KANT SAYS ...")


@dataclass(eq=False)
class Entity:
    eid: int
    forms: list[str] = field(default_factory=list)
    canon: str = ""
    roster: bool = False
