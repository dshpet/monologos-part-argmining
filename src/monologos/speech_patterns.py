"""Patterns of the rules reader: names, lists and initials in a line, speech verbs and frames (reported, quoted,
fronted, trailing, passive, joint), quotations, run-on sentences and sentence splitting, and the Puzzle and Graph
records the reader fills."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

MODEL = "qwen3.5:4b"


READER = f"{MODEL},{MODEL}@restate,{MODEL}@yn"  # majority of three readings by one 4B model


NAME = r"[^\W\d_][\w'’-]*"  # any word; names are the capitalised ones (checked in code)


POSS = re.compile(r"^(.+?)['’]s$")  # "Hanna-Lise's" -> "Hanna-Lise"


TITLE = (
    r"(?:Dr|Mr|Mrs|Ms|Mx|Prof|Professor|Officer|Detective|Judge|Sergeant|Inspector|Agent|Capt|Sgt|Lt|Rev|"
    r"Fr|Sr|Br|Det|Insp|Supt|Cpl|Col|Gen|Hon|Atty|Cmdr|Cdr|Maj|Adm|Pvt|Gov|Msgr|Brig|Mme|Mlle)\.?"
)  # a title written out in full takes no dot: "Magistrate. Hazel" is a sentence end (ABBREV)


PAIR_LIST_CUE = re.compile(
    r"\s*(?:,|;|&|\band\b|\bor\b|\bnor\b|\bare\b|\bwere\b|\bhave\b)"
)  # a list comma stays a list


PAIR_SLOT_BEFORE = re.compile(r"(?i)(?:witness|that)\s+$")  # the role word or "says that" before the pair


PAIR_SRC_FRAME = re.compile(  # a source frame before the role word ("According to witness X, Y ..."): the comma then
    r"(?i)\b(?:according\s+to|per|based\s+on|as|by|from|in\s+the\s+(?:\w+\s+){0,2}(?:words|view|opinion|assessment|"
    r"account|testimony|evidence)\s+of|testified|swore|stated|said|reported|claimed|declared|insisted|maintained|"
    r"asserted|added|noted|recounted|explained|pointed\s+out|remarked|admitted|conceded|answered|replied|warned|"
    r"countered|retorted|told|asked)\b[^.;:!?]{0,80}$"
)


PAIR_ROLE = re.compile(  # the second word of a name pair is a given name, never a role word or title
    r"(?i)^(?:witness|testifier|deponent|speaker|officer|detective|inspector|sergeant|judge|captain|lieutenant|constable|"
    r"professor|prof|doctor|dr|mr|mrs|ms|mx|nurse|sister|father|brother|mother|reverend|rev|major|colonel|general|agent|"
    r"chief|deputy|sheriff|governor|senator|pastor|bailiff|coroner|magistrate|mayor|auditor|investigator|examiner|"
    r"sir|dame|lady|lord|miss|madam|mister|commander|admiral|brigadier|monsignor)\.?$"
)


PAIR_ROSTER = re.compile(
    r"(?i)^(?:the\s+)?(?:witnesses\s*(?:are\s*)?:|individuals\s+testifying\s+as\s+witnesses\s+are\s+|"
    r"listed\s+as\s+witnesses\s*:|following\s+people\s+will\s+testify\s*:)"
)


NOT_NAME_CHAR = re.compile(r"[^\w'’.\x00\s-]")  # a character no left name (TITLE keeps its dot) contains


STOP = {  # capitalised words that start or join sentences, never names
    *"""Witness Witnesses According The A An Now Final End Answer If Every Each This That These Those It In On At He
    She They We I E You Under Upon Through While When Whenever During After Before Later Earlier Then Also Both
    Either Neither No Nobody None Some Someone Another One All Most Many Our Their His Her Its There Here As For From
    To With Without By Of Over Since Although Though Because Yet So But And Or Not Asked Today Yesterday Finally
    Meanwhile However Moreover Furthermore Records Official Court Police Testimony Statement Question Rule Facts
    Who What Which Where Why How Whose Whom Given Based Considering Despite Regarding Concerning Speaking Testifying
    Questioned Interviewed Cross-examined Sworn Next Additionally Similarly Likewise Separately Lastly First Second
    Third Fourth Afterwards Subsequently Instead Otherwise Still Indeed Notably Interestingly Importantly Again
    Elsewhere Next Thereafter Previously Initially Once Together Each Whereas While Unlike Like Even Only Yet
    Nevertheless Nonetheless Accordingly Consequently Thus Hence Therefore Overall Lastly Also Per Via Following
    Within Amid Among Between Behind Besides Beyond Throughout Pursuant Re As Against Toward Towards Across Around""".split(),
    # record nouns that head a line ("Deposition, Isaiah stated ...")
    *"""Deposition Depositions Transcript Record Affidavit Interview Exhibit Hearing Report Summary Minutes
    Interrogation Examination Questioning Session Inquiry Inquest Trial Evidence Recording Memo Excerpt Footage""".split(),
    # interjections, sentence adverbs, auxiliaries that open a question, and courtroom roles ("Oh, I'm sure ...",
    # "Perhaps, in the opinion of ...", "Isn't it true, Monroe, ...", "Did witness Reyna ...", "Counsel asked Emma")
    *"""Oh Ah Ahh Uh Um Hmm Huh Wow Gosh Alas Hey Yo Yeah Yes Yep Nope Nah Well Look Listen Okay Ok OK Alright Sure
    Right Exactly Absolutely Precisely Agreed Honestly Frankly Clearly Obviously Surely Apparently Basically Actually
    Really Perhaps Maybe Certainly Definitely Evidently Supposedly Allegedly Reportedly Presumably Probably Possibly
    Undoubtedly Ironically Sadly Thankfully Luckily Fortunately Unfortunately Admittedly Personally Seriously
    Literally Anyway Anyhow Plus Imagine Did Does Do Is Was Were Are Has Have Had Isn't Wasn't Weren't Aren't Doesn't
    Didn't Don't Wouldn't Couldn't Shouldn't Can't Won't Hasn't Haven't Hadn't Isn’t Wasn’t Doesn’t Didn’t Don’t
    Wouldn’t Couldn’t Shouldn’t Can’t Won’t Could Would Should Can Might Must Shall Counsel Prosecutor Prosecution
    Defense Defence Attorney Lawyer Bailiff Interviewer Examiner I'm I’m I've I’ve I'd I’d I'll I’ll We're We’re You're
    You’re They're They’re He's He’s She's She’s It's It’s That's That’s There's There’s Let's Let’s""".split(),
}


PARTICLES = {
    "van",
    "von",
    "de",
    "der",
    "den",
    "da",
    "di",
    "du",
    "del",
    "della",
    "la",
    "le",
    "bin",
    "ibn",
    "al",
    "el",
    "ten",
    "ter",
    "dos",
    "das",
    "st",
    "zu",
    "bint",
    "binti",
    "abu",
    "ben",
    "bat",
}  # zu, bint, abu  # lower-case words inside a name ("Anna van Dijk")


# The readers' complete-name grammar for lists and boundary checks: initials/titles, then capitalised words that
# lower-case particles may join ("Anna van Dijk"), as in slot()'s run extension.
PARTICLE_ALT = "|".join(sorted(PARTICLES, key=len, reverse=True))


LIST_NAME = (
    rf"(?:[^\W\d_][\w'’-]*[.\x00]\s+)*[A-Z][\w'’-]*"
    rf"(?:\s+(?:(?:{PARTICLE_ALT})\s+){{0,3}}[A-Z][\w'’-]*)*"
)


PLURAL = r"(?:are|were|have)"  # predicates a list completes; "has"/"is"/"was" keep a singular name whole


SOURCE_LIST_TAIL = re.compile(  # ", Alice and Bob are ...": a list after the source's name, not its clause comma
    rf"\s*,\s*{LIST_NAME}(?:\s*,\s*{LIST_NAME})*\s*,?\s+(?:and|or|nor|&)\s+{LIST_NAME}\s+{PLURAL}\b"
)


SPEECH_BASE = (
    (
        r"says|said|claims|claimed|states|stated|testifies|testified|reports|reported|maintains|maintained|asserts|"
        r"asserted|insists|insisted|argues|argued|declares|declared|alleges|alleged|swears|swore|tells us|told us|"
        r"suggests|suggested|believes|believed|thinks|thought|holds|held|contends|contended|affirms|affirmed|notes|noted"
    )
    + (  # submitted run 3 (unseen rule forms: speakers outside the name list dropped): two frames, only before
        # "that" or a colon
        r"|(?:was|is|remained|remains) adamant(?=\s+that\b|\s*:)|put it plainly(?=\s+that\b|\s*:)"
        if os.environ.get("PART_SPEECH_FRAMES", "1") != "0"
        else ""
    )
    + (  # submitted run 3: "Alba did aver that ...",
        r"|did (?:aver|declare|affirm|allege|state|say|testify|insist|swear|assert|maintain)(?=\s+that\b|\s*:)"  # "Alba was
        r"|(?:was|were) quoted as saying(?=\s+that\b|\s*:)"  # quoted as saying that ..."
        if os.environ.get("PART_INVERTED_REPORTS", "1") != "0"
        else ""
    )
)


NOUN_GUARD = "".join(  # no determiner or possessive before a noun-guarded form; "a"/"an" in lower case only, since
    # a slotted speaker is a capital letter ("A whispers that ...")
    [
        rf"(?<!(?i:{w}) )"
        for w in (
            r"['’]s",
            r"\bthe",
            r"\bhis",
            r"\bher",
            r"\btheir",
            r"\bits",
            r"\bour",
            r"\bmy",
            r"\byour",
            r"\bthese",
            r"\bthose",
        )
    ]
    + [rf"(?<!(?-i:{w}) )" for w in (r"\ba", r"\ban", r"\bAn")]
)


THAT_NEXT = r"(?=\s+that\b|\s*:)"  # a mined form is speech only before "that" or a colon


def lexwords_speech() -> str:
    """The speech verbs mined from open lexical resources (lexwords.json, built by scripts/lexicon/build.py). Every
    form is speech only before "that" or a colon; a "noun-guarded" form (also a noun: "remarks") also never after a
    determiner or a possessive. Off unless PART_LEXWORDS=1 (with the list, the rules reader and one
    own-set item lose answers the plain verbs got right)."""
    if os.environ.get("PART_LEXWORDS", "0") != "1":
        return ""
    path = Path(__file__).with_name("lexwords.json")  # ships with rules_reader.py; a tree copied without it fails here
    lw = json.loads(path.read_text(encoding="utf-8"))
    alts = [(f, re.escape(f) + THAT_NEXT) for f in [*lw["speech_plain"], *lw["speech_that"]]]
    alts += [(f, NOUN_GUARD + re.escape(f) + THAT_NEXT) for f in lw.get("speech_noun_guarded", {})]
    return "|".join(x for _, x in sorted(alts, key=lambda a: (-len(a[0]), a[0])))


SPEECH_LEX = lexwords_speech()


SPEECH = SPEECH_BASE + ("|" + SPEECH_LEX if SPEECH_LEX else "")


SPEECH_MODIFIER = r"(?:\w+ly|first|also|again|then|later|next|once|just|very|rather|quite|flat-out)"


FRAMES = [  # (regex over the slotted template, group for the speaker, group for the content)
    re.compile(  # "A swore to the fact that ..." is not this frame: the model reads it once
        rf"^(?:witness |the witness )?(A) (?:{SPEECH_MODIFIER}\s+)*(?:{SPEECH})(?: that|:)? "
        r"(?!(?:to|in|on|under|about|before|during|at|with|for|by|from|of|as|upon|after)\b)(.+)$",
        re.I,
    ),
    re.compile(r"^according to (?:witness |the witness )?(A),? (.+)$", re.I),
    re.compile(r"^(A)'s (?:testimony|statement|claim|account|view|position|story) (?:is|was) that (.+)$", re.I),
    re.compile(r"^(?:witness )?(A): ['\"“]?(.+?)['\"”]?$", re.I),
    re.compile(r"^in (A)'s (?:testimony|statement|account|view|words),? (.+)$", re.I),
]


COPULA = re.compile(r"^(?i:the )?(?i:witness )?([A-Z]) (?i:is|was|are|were|has been|had been) (.+)$")


# The finite speech frame supplies stronger evidence than letter case or a word list.
DIRECT_SPEECH = re.compile(
    rf"^(?:(?:the\s+)?witness\s+)?(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)\s+"
    rf"(?:{SPEECH})\s+that\s+(?P<content>.+)$",
    re.I,
)


QUOTE_NAME = rf"(?:(?:the|a|an)\s+{NAME}(?:\s+{NAME})*?|(?!(?:the|a|an)\s){NAME}(?:\s+{NAME})*?)"


QUOTE_REPORT = rf"(?:{SPEECH}|spoke|read|gave|put|went|asks?|asked|must ask)"


QUOTE_SPEECH: re.Pattern | None = None


QUOTE_OBJECT = re.compile(
    rf"^(?:(?:the\s+)?witness\s+)?(?P<name>(?:the|a|an)\s+{NAME}(?:\s+{NAME})*?):"
    rf"\s*['\"“]?(?P<content>.+?)['\"”]?$",
    re.I,
)


FRONTED_SPEECH = re.compile(
    rf"^according to\s+(?:(?:the\s+)?witness\s+)?(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?),\s*(?P<content>.+)$",
    re.I,
)


TRAILING_SPEECH = re.compile(
    rf"^(?P<content>.+?),\s*according to\s+(?:(?:the\s+)?witness\s+)?"
    rf"(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)[.]?$",
    re.I,
)


PASSIVE_SPEECH = re.compile(
    rf"^(?P<target>{NAME}(?:\s+{NAME})*?)\s+(?P<copula>is|was|are|were)\s+"
    rf"(?:{SPEECH})\s+by\s+(?:(?:the\s+)?witness\s+)?"
    rf"(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)\s+to be\s+(?P<content>.+)$",
    re.I,
)


JOINT_SPEECH = re.compile(
    rf"^(?:(?:the\s+)?witnesses?\s+)?(?P<name>{NAME}(?:\s+{NAME})*?\s+and\s+{NAME}(?:\s+{NAME})*?)"
    rf"\s+(?:{SPEECH}|say|claim|state|testify|report|assert|insist|maintain|declare|agree)\s+that\s+(?P<content>.+)$",
    re.I,
)


def speech_content(frame) -> str:
    if frame.re is PASSIVE_SPEECH:
        return frame.group("target") + " " + frame.group("copula") + " " + frame.group("content")
    return frame.group("content")


@lru_cache(maxsize=1)
def speech_wordclasses() -> dict[str, str]:
    return json.loads(Path(__file__).with_name("speech-wordclasses.json").read_text(encoding="utf-8"))["classes"]


def established_speech_names(lines, witnesses=(), attack=None) -> set[str]:
    """Collect identities and accusation subjects before any reader slots the puzzle."""
    from monologos import people

    by_fold = {}

    def admit(name):
        by_fold.setdefault(name.casefold(), name)

    for name in witnesses or ():
        admit(name)
    known = frozenset(by_fold.values())  # each snapshot is read-only (speech_names caches per frozenset)
    legacy = [(line, people.runs(line)) for line in lines]
    # A roster, an accusation subject, or a full form used on another line
    # establishes an identity independently of the current reporting slot.
    counts = Counter(name.casefold() for _, spans in legacy for name in {n for _, _, n in spans})
    for line, spans in legacy:
        frame = speech_frame(line)
        if frame and frame.re is not JOINT_SPEECH:
            for _, _, name in speech_names(line, attack, known)[1:]:
                admit(name)
        for _, _, name in spans:
            if counts[name.casefold()] > 1:
                admit(name)
    known = frozenset(by_fold.values())
    for line, spans in legacy:
        frame = speech_frame(line)
        resolved = speech_names(line, attack, known)
        for a, b, name in spans:
            # Case alone does not introduce a modifier as a second, independent name.
            modifier = (
                frame
                and frame.start("name") <= a
                and b <= frame.end("name")
                and speech_modifier(name)
                and not any(x <= a and b <= y for x, y, _ in resolved)
            )
            shortened = any(
                a == x and y < b and all(speech_modifier(w) for w in line[y:b].split()) for x, y, _ in resolved
            )
            if not modifier and not shortened:
                admit(name)
    known = frozenset(by_fold.values())
    framed = [(line, speech_names(line, attack, known)) for line in lines]
    for line, spans in framed:
        frame = speech_frame(line)
        if frame and frame.re is not JOINT_SPEECH:
            for _, _, name in spans[1:]:
                admit(name)
    for (line, spans), (_, legacy_spans) in zip(framed, legacy):
        frame = speech_frame(line)
        for a, b, name in spans if frame and frame.re is JOINT_SPEECH else spans[:1]:
            inside = [(x, y, n) for x, y, n in legacy_spans if a <= x and y <= b]
            if name.casefold() in by_fold or not inside:
                admit(name)
            else:
                for _, _, value in inside:
                    if not speech_modifier(value):
                        admit(value)
    return set(by_fold.values())


def speech_frame(line: str):
    """The same name/content fields across direct, quote and fronted frames."""
    direct = DIRECT_SPEECH.match(line)
    if direct and not re.search(
        rf"\b(?:{SPEECH}|and|or|is|was|are|were|by|to|that|who|which)\b", direct.group("name"), re.I
    ):
        return direct  # an explicit main-clause report owns its embedded content
    for pattern in (TRAILING_SPEECH, PASSIVE_SPEECH, JOINT_SPEECH):
        extended = pattern.match(line)
        if extended:
            return extended
    direct = DIRECT_SPEECH.match(line)
    if direct:
        return direct
    if ":" in line:
        quote = QUOTE_OBJECT.match(line)
        if quote:
            return quote  # an article-led established name keeps its complete noun phrase
        global QUOTE_SPEECH
        if QUOTE_SPEECH is None:
            from monologos import people

            QUOTE_SPEECH = re.compile(
                rf"^(?:(?:the\s+)?witness\s+)?(?P<name>{QUOTE_NAME})"
                rf"(?:\s+(?:{QUOTE_REPORT}|{people.TAG_VERB})(?:\s+{NAME})*)?:\s*['\"“]?(?P<content>.+?)['\"”]?$",
                re.I,
            )
        quote = QUOTE_SPEECH.match(line)
        if quote:
            return quote
    return FRONTED_SPEECH.match(line)


@cache
def speech_modifier(word: str, *, fuzzy: bool = False) -> bool:
    """One case-insensitive modifier rule; typo tolerance only protects an existing name span."""
    word = word.casefold()
    from monologos import people

    if people.is_first_name(word):
        return False
    classes = speech_wordclasses()
    if "r" in classes.get(word, ""):
        return True
    if fuzzy and len(word) >= 5:
        from monologos import people

        return any(
            "r" in pos and people._ed1(word, candidate)
            for candidate, pos in classes.items()
            if abs(len(candidate) - len(word)) <= 1 and candidate.endswith("ly")
        )
    return False


@lru_cache(maxsize=32)
def _known_forms(known: frozenset[str]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """The casefolded names, the words of those, and the casefolded words of the names (cached per name set)."""
    folded = frozenset(n.casefold() for n in known)
    return (
        folded,
        frozenset(w for n in folded for w in n.split()),
        frozenset(w.casefold() for n in known for w in n.split()),
    )


def known_forms(known: set[str] | frozenset[str]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """_known_forms, cached when the names come as a frozenset (a set may change between calls)."""
    return _known_forms(known) if isinstance(known, frozenset) else _known_forms.__wrapped__(frozenset(known))


def extends_known(name_folded: str, folded: frozenset[str]) -> bool:
    """Whether a known name and a space begin the name: any(name.startswith(n + " ") for n in folded), in time linear
    in the name instead of the number of known names."""
    return any(c == " " and name_folded[:i] in folded for i, c in enumerate(name_folded))


def speech_names(
    line: str, attack: str | None = None, known: set[str] | frozenset[str] = frozenset()
) -> list[tuple[int, int, str]]:
    """Exact name spans in a reporting frame, and its literal accusation subject."""
    m = speech_frame(line)
    if not m:
        return []
    if m.re is PASSIVE_SPEECH:
        raw_target = m.group("target")
        target = re.sub(r"(?i)^(?:the\s+)?witness\s+", "", raw_target)
        if (
            target == raw_target
            and target.casefold() not in known_forms(known)[0]
            and re.search(r"(?i)\b(?:which|who|whom|whose|what|whatever|whoever|whichever)\b", target)
        ):
            return []  # a passive inside a relative clause does not introduce the main-clause speaker
    name = m.group("name")
    if m.re is JOINT_SPEECH:
        from monologos import people

        out = []
        protected, protected_words, _ = known_forms(known)
        role = line[: m.start("name")]
        role = re.sub(r"(?i)witnesses\b", "witness", role)
        for piece in re.finditer(r"(?:^|\s+and\s+)(?P<person>.*?)(?=\s+and\s+|$)", name, re.I):
            value = piece.group("person").strip()
            if value:
                # A joint marker belongs to the coordination grammar, outside the final conjunct.
                if (
                    piece.end("person") == len(name)
                    and len(value.split()) > 1
                    and value.casefold() not in protected
                    and value.split()[-1].casefold() not in protected_words
                    and people.joint_marker(value.split()[-1])
                ):
                    value = value.rsplit(None, 1)[0]
                start = (
                    m.start("name")
                    + piece.start("person")
                    + len(piece.group("person"))
                    - len(piece.group("person").lstrip())
                )
                # Apply precisely the same identity/modifier policy to every conjunct.
                atom = role + value + " says that " + m.group("content")
                spans = speech_names(atom, attack, known)
                if spans:
                    a, b, value = spans[0]
                    out.append((start + a - len(role), start + b - len(role), value))
        return out
    if m.re is not DIRECT_SPEECH and re.search(r"['’]s(?:\s|$)", name, re.I):
        return []  # possessive attributions keep their existing person span
    if not m.start("name") and name.split()[0].casefold() in {"having", "being"}:
        return []  # a participial subordinate clause, not its main-clause speaker
    name_end = m.end("name")
    explicit = bool(re.search(r"\bwitness\s+$", line[: m.start("name")], re.I))
    known_folded, _, protected_words = known_forms(known)
    established = name.casefold() in known_folded
    # An explicit, ordinary multiword identity retains ambiguous lexical words;
    # pure adverbs remain modifiers unless a proper span or another name establishes them.
    proper = (
        not name.split()[0].islower()
        and not name.isupper()
        and all(w[:1].isupper() or w.casefold() in PARTICLES for w in name.split())
        and not extends_known(name.casefold(), known_folded)
    )
    ambiguous_name = (
        explicit
        and name.split()[0].casefold() not in {"the", "a", "an"}
        and any(c != "r" for c in speech_wordclasses().get(name.split()[-1].casefold(), ""))
        and not extends_known(name.casefold(), known_folded)
    )
    while (
        len(name.split()) > (2 if name.split()[0].casefold() in {"the", "a", "an"} else 1)
        and not proper
        and not ambiguous_name
        and name.casefold() not in known_folded
    ):
        word = name.split()[-1]
        if not speech_modifier(word, fuzzy=extends_known(name.casefold(), known_folded)):
            break
        name_end = m.start("name") + len(name[: -(len(word))].rstrip())
        name = line[m.start("name") : name_end]
    words = name.casefold().split()
    if (
        m.re not in (DIRECT_SPEECH, PASSIVE_SPEECH, TRAILING_SPEECH)
        and not explicit
        and not established
        and any(w in {s.casefold() for s in STOP} - PARTICLES for w in words)
    ):
        return []  # a reporting clause before a colon is not a multiword name
    if (
        words[0]
        in {
            "he",
            "she",
            "they",
            "it",
            "we",
            "you",
            "i",
            "this",
            "that",
            "these",
            "those",
            "nobody",
            "somebody",
            "anybody",
            "everybody",
            "someone",
            "anyone",
            "everyone",
            "none",
        }
        or words[-1] in {"the", "a", "an", "his", "her", "their", "its"}
        or re.fullmatch(
            r"(?:the|this|that)(?: same)? (?:witness|speaker|testifier|deponent|man|woman|person|individual|latter|former|first|second|pair|two|group|defen[cs]e(?: counsel)?|prosecution|counsel|court|jury)",
            name,
            re.I,
        )
        or (
            not explicit
            and not established
            and words[0] != "the"
            and name.split()[0].capitalize() in STOP
            and words[0] not in PARTICLES
        )
        or any(re.fullmatch(SPEECH, w) for w in words)
        or any(
            w
            in {
                "according",
                "when",
                "while",
                "because",
                "although",
                "unless",
                "that",
                "who",
                "by",
                "to",
                "and",
                "or",
                "is",
                "are",
                "was",
                "were",
                "has",
                "had",
                "heard",
                "shows",
                "showed",
                "indicates",
                "indicated",
                "also",
                "then",
                "later",
                "again",
            }
            for w in words
        )
    ):
        return []
    from monologos import people  # the maintained reporting grammar also covers continuation and attribution verbs

    if (
        m.re is not DIRECT_SPEECH
        and not explicit
        and len(name.split()) > 1
        and any(
            w.casefold().endswith(("ed", "ing")) and people.dict_word(w) and not people.is_first_name(w)
            for w in name.split()[1:]
        )
    ):
        return []  # a trailing speech tag is outside the name
    if (
        m.re is QUOTE_SPEECH
        and not established
        and not re.search(r":\s*['\"“‘]", line)
        and all(w in people.words() and not people.is_first_name(w) for w in words)
        and speech_names(m.group("content"))
    ):
        return []  # a nominal heading whose unquoted content has its own reporting subject
    if words[0] != "the" and any(w.islower() and re.fullmatch(people.REPORT_VERB, w) for w in name.split()):
        return []  # a continuation verb or nominal complement does not extend a person's name
    established = name.casefold() in known_forms(known)[0]
    documentary = words[0] in {"the", "a", "an"} or (
        len(words) > 1 and all(w in people.words() and not people.is_first_name(w) for w in words)
    )
    if documentary and not explicit and not established:
        return []  # reporting syntax alone does not turn a documentary source into a witness
    if (
        m.re is DIRECT_SPEECH
        and not explicit
        and re.search(
            rf",\s*(?:{SPEECH}|told|asserted|stated)\b|,\s*(?:witness\s+)?{NAME}(?:\s+{NAME})*?\s+(?:{SPEECH}|told)\b",
            m.group("content"),
            re.I,
        )
    ):
        return []  # a postposed report/tag is handled by the existing speaker grammar
    out = [(m.start("name"), name_end, name)]
    if attack:
        t = re.fullmatch(
            rf"(?:(?:the\s+)?witness\s+)?(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)\s+(?:is|was|are|were)\s+"
            + re.escape(attack)
            + r"[.]?",
            speech_content(m),
            re.I,
        )
        if t:
            a, b = t.span("name")
            offset = m.start("target") if m.re is PASSIVE_SPEECH else m.start("content")
            out.append((offset + a, offset + b, t.group("name")))
    return out


def norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[\"“”.,;:!?]+", " ", s)
    s = re.sub(r"\b(the|a|an|that)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Puzzle:
    rule: str
    attack: str | None  # the attack property P, as worded in the rule
    lines: list[str]
    claim: str | None  # the binary question's claim C
    multi: bool
    question: str = ""
    pairs: frozenset[str] = field(default_factory=frozenset)  # confirmed "Surname, Given" comma pairs


@dataclass
class Graph:
    speakers: list[str] = field(default_factory=list)
    attacks: set[tuple[str, str]] = field(default_factory=set)
    claimers: set[str] = field(default_factory=set)
    unread: list[str] = field(default_factory=list)
    statements: list[tuple[str, str]] = field(default_factory=list)  # (speaker, content with names)


QUESTION = re.compile(r"^(?:final question|question|query)\s*[:.-]?\s*(.+)$", re.I)


MULTI = re.compile(
    r"which (?:of the )?(?:witness|people|persons|individuals)|\bwho\b[^.?]*\b(?:believ|trust|credible)"
    r"|whom\b[^.?]*\b(?:believe|trust)|list (?:of )?(?:the )?names|names of (?:the|all)"
    r"|\b(?:list|name|identify)\b[^.?]*\bwitness|witnesses[^.?]*\b(?:believable|credible|trustworthy)",
    re.I,
)


INSTRUCTION = re.compile(r"^(?:end your answer|e\.g\.|answer\s*:|give your answer|respond with|format\s*:)", re.I)


ABBREV_NAMES = r"Dr|Mr|Mrs|Ms|Mx|Prof|Rev|Sgt|Lt|Capt|Det|Insp|Supt|Cpl|Col|Gen|Fr|Br|Cmdr|Cdr|Maj|Adm|Hon|Atty|Pvt|Gov|Msgr|Brig|Mme|Mlle"


ABBREV = re.compile(rf"\b({ABBREV_NAMES})\. (?=[A-Z])", re.I)  # military, police and clerical titles


# "rejected by Judge. Jaxon said" ends one (a title written out in full takes no dot)
SISTER = re.compile(r"(?<![\w.])(Sr)\. (?=[A-Z])")  # "Sr. Ines Torres" (Sister), not "Mallory Sr. Witness ..."


def _sister(text: str, m: re.Match) -> str:
    before = re.search(r"(\S+)\s+$", text[max(0, m.start() - 40) : m.start()])
    named = before and before.group(1)[:1].isupper() and before.group(1).lower() not in ("witness", "the")
    return m.group(0) if named else m.group(1) + ".\x00 "


COMPACT_INITIALS = re.compile(r"(?<![\w.])((?:[A-Z]\.){1,2}[A-Z])\. (?=[A-Z][a-z])")  # "D.D. Oyelaran"


INITIAL = re.compile(
    r"(?<![\w.])([A-Z])\. (?!Witness\b|WITNESS\b|The\b|In\b|At\b|To\b|When\b|After\b|During\b|Before\b|Under\b|According\b|Later\b|Then\b|Upon\b|On\b|As\b|While\b|Although\b|However\b|Meanwhile\b|Also\b|It\b|He\b|She\b|They\b|This\b|That\b|Asked\b|What\b|Before\b|Following\b|Next\b|Finally\b|Moreover\b|Furthermore\b|Despite\b|Although\b)(?=[A-Z](?:[a-zA-Z]|\. ))"
)  # "R. Hale", "H. F. Olwen", "F. C. JAYDEN"


LOWER_INITIAL = re.compile(r"(?<![\w.'’])([a-z])\. (?=[A-Z][a-z])")  # "v. Colette": a particle's initial


SUFFIX_MID = re.compile(r"\b(Sr|Jr|Esq)\. (?=[a-z])")  # "Mallory Sr. says": a name suffix before a lowercase word


UNICODE_NAME_DOT = re.compile(r"(?<![\w.])([^\W\d_]\w*)\. (?=([^\W\d_][\w'’-]*))")


DOTTED = re.compile(r"(?<![\w.])(?:[A-Za-z]\.){2,}(?= [a-z])")  # "U.S. embassy", "9 p.m. sharp": no sentence end


# inside; before a capital ("... at 10:00 a.m. Witness Sadie says ...") the sentence ends
DOTTED_SPLIT = re.compile(r"(?<![\w.])(?![aApP]\.[mM]\.)(?:[A-Za-z]\.){2,}(?= [a-z])")  # testimony split: a time's


STATEMENT_LABEL = re.compile(  # a statement label: "Statement 3:", "**Fact 2.**", "Item #4)" before the testimony
    r"(?i)^(?:\*\*|__)?(?:statement|testimony|fact|item|line|claim)\s*#?\d+\s*[:.)-]\s*(?:\*\*|__)?\s*"
)


INLINE_LABEL = re.compile(r"(?<=[.!?;]\s)(?:\*\*)?(?:Statement|Testimony|Fact|Item)\s*#?\d+\s*[:.)-]\s*(?:\*\*)?\s*")


SETTING = (
    re.compile(  # stmt: a fronted setting before the speaker ("In court, A declared that ..."; pipeline's TAG_END list)
        r"(?i)^(?:in court|under oath|on the stand|at (?:the )?trial|before the (?:court|judge|jury|panel)|"
        r"according to the (?:transcript|record|court record|minutes)),\s+(?=[^\W\d_])"
    )
)


TRAIL = re.compile(  # stmt (pipeline TAG_END): "C, said A", "C, told the court A" is "A said that C"
    r"^(?P<content>.+?),\s+(?P<verb>said|added|told the court|insisted|declared|stated|claimed|noted)\s+"
    r"(?:(?:the\s+)?witness\s+)?(?P<name>[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3})\W*$"
)


CLEFT = re.compile(  # stmt: "It was A who insisted that C" is "A insisted that C" (pipeline: "It was B who said ...")
    rf"^(?:It|it) (?:was|is) (?:(?:the\s+)?[Ww]itness\s+)?(?P<name>[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){{0,3}}),?\s+"
    rf"who\s+(?=(?:\w+ly\s+)?(?:{SPEECH}|averred|recalled)\b)"
)


ALIAS = re.compile(  # stmt: report verbs the ladder writes, read as "said" on the rules path ("A averred that C")
    r"^(?P<name>(?:[Ww]itness\s+)?[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3}?)\s+(?:avers|averred|recalls|recalled)"
    r"(?=\s+that\b)"
)


def unframe(line: str, trail: bool = True) -> str:
    """A testimony clause with its statement label, fronted setting and cleft speaker frame undone."""
    line = STATEMENT_LABEL.sub("", line)
    m = SETTING.match(line)
    if m and line[m.end()].isupper():  # any script's capital ("In court, Владимир declared ...")
        line = line[m.end() :]
    m = CLEFT.match(line)
    if m and all(w[0].isupper() for w in m.group("name").split()):
        line = m.group("name") + " " + line[m.end() :]
    line = ALIAS.sub(r"\g<name> said", line)
    m = TRAIL.match(line) if trail else None  # after split_testimony only: it splits the rewritten tag
    if m and all(w[0].isupper() for w in m.group("name").split()) and not re.search(r"[\"“”]", m.group("content")):
        verb = m.group("verb") if re.fullmatch(SPEECH, m.group("verb")) else "said"  # "added", "told the court"
        line = f"{m.group('name')} {verb} that {m.group('content')}"
    return line


GENERIC_REPORT = re.compile(
    rf"(?i)\W*(?:the|this|that|a)\s+(?:witness|testifier|deponent|speaker)\s+(?:\w+ly\s+)?"
    rf"(?:{SPEECH})\s+that\b"
)


SPK_FRAMED = re.compile(  # a clause with a speaker frame of its own (a name, then a verb of saying)
    rf"(?:^|[\s,(])(?:[A-Z][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}|testified|claimed|added|maintained|insisted|"
    r"put it|told|swore|declared|asserted|affirmed|alleged|recounted|explained|noted|stated)\b"
    rf"|\b(?:{SPEECH})\s+(?:[A-Z][\w'’.-]*\s*){{1,3}}(?:,|$)|\b(?:[Aa]ccording to|[Ii]n the (?:words|view|opinion) of|[Aa]s)\s+(?:witness\s+)?[A-Z]"
    r"|^\W*(?:Witness|WITNESS)\s+[A-Z]|[\"“:]"
)


FRONT_SOURCE = re.compile(  # "According to witness X", "As X mentioned", "As testimony from X revealed"
    r"(?:According to|In the (?:words|view|opinion) of|Per|As)\s+(?:(?:the\s+)?(?:testimony|evidence|account|words)\s+"
    r"(?:from|of)\s+)?(?:witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2}(?:\s+(?:\w+ly\s+)?(?:mentioned|said|"
    r"noted|explained|revealed|stated|put it|observed|recalled|indicated|reported))?"
)


REF_HEAD = re.compile(  # a testimony that opens with a reference to its speaker
    rf"(?i)(?:he|she|they|the\s+(?:latter|former)|(?:the|this|that)\s+same\s+(?:witness|person|individual))\s*"
    rf"(?::\s*\S|(?:\w+\s+)?(?:{SPEECH}|\w+(?:s|ed))\b)"
)


RUN_ON = re.compile(  # a sentence end lost in garbling: "... the bus door opened he rejects the idea that ..."
    r"(?i)(?<=[^\W\d_])\s+(?=(?:he|she|they|the same witness)\s+(?!(?:was|has|is|does|had)\b)[^\W\d_]+(?:s|ed)\b"
    r"[^.]*?(?:\b(?:that|tht|taht|thta|tat)\b|:|[\"“'‘]))"
)


RUN_ON_TIME = re.compile(  # "the gin he consumed that evening, according to Josephine": "that" + a time
    r"\s+(?:he|she|they)\s+[^\W\d_]+(?:s|ed)\s+(?:that|this)\s+(?:evening|night|morning|afternoon|day|week|month|"
    r"year|time|moment|weekend)\b",
    re.I,
)


RUN_ON_SRC = re.compile(  # a lost stop before a second named source: "... could not be counted on witness
    rf"(?i)(?<=[^\W\d_])[\s,]+(?=(?:(?:the\s+)?witness\s+(?-i:[A-Z])[\w'’.-]*(?:\s+(?-i:[A-Z])[\w'’.-]*){{0,2}}\s+"
    rf"(?:\w+ly\s+)?(?:{SPEECH}|observ\w*|scoff\w*|repeat\w*|reveal\w*|testif\w*|recount\w*|added|explained|answered|"
    r"replied|affirmed|asserted|declared|noted|maintained|insisted|claimed|pointed\s+out|remarked|mentioned|indicated|"
    r"admitted|conceded|warned|countered|retorted)\b)|(?:according\s+to\s+(?:witness\s+)?(?-i:[A-Z])[\w'’.-]*"
    r"(?:\s+(?-i:[A-Z])[\w'’.-]*){0,2},))"
)


NOT_END = re.compile(
    rf"(?i)\b(?:that|and|but|or|because|since|as|if|when|while|whether|so|which|who|whom|where|than|"
    rf"after|before|until|once|unless|though|although|knows|knew|{SPEECH})$"
)


def run_on(sent: str) -> list[str]:
    """A sentence split where a lower-case "he/she/they" + verb + that-clause starts a second testimony after six or more
    words that already end a clause."""
    return _run_on(sent, RUN_ON, with_time=True)


DETERMINERS = frozenset(
    "the a an this that these those his her their my your our its each every some any no all both".split()
)


ADVERB_MOD = re.compile(
    r"(?i)\w+ly|very|quite|so|too|rather|extremely|utterly|simply|almost|nearly|just|only|merely|"
    r"even"
)


SPEECH_FRAME = re.compile(  # a reporting frame inside a clause: for a split, the clause after it must be complete
    rf"(?i)\b(?:{SPEECH}|testified|claimed|added|maintained|insisted|put it|told|swore|declared|asserted|affirmed|"
    r"alleged|recounted|explained|noted|stated)\b"
)


FINITE_VERB = re.compile(
    r"(?i)\b(?:am|is|are|was|were|be|been|being|has|have|had|do|does|did|can|could|will|"
    r"would|shall|should|may|might|must)\b"
)  # not COPULA: that name is the template regex above


_NLP = None
_NLP_WARNED = False  # the missing model is reported once


_NP_HEAD: dict[str, bool] = {}


_LEMMA_NOUNS: set[str] | None = None


_LEMMA_WORDS: set[str] = set()


def _np_head(w: str) -> bool:  # a word that can head a noun phrase: a name, or a noun (spacy's tagger, loaded once)
    if not w or not w[0].isalpha():
        return False
    if w[0].isupper():
        return True  # a name
    if w.lower() in _NP_HEAD:
        return _NP_HEAD[w.lower()]
    global _NLP
    try:
        if _NLP is None:
            import spacy

            _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        head = _NLP(w)[0].pos_ in ("NOUN", "PROPN")
    except TimeoutError, MemoryError:  # the per-prompt time limit and memory errors must reach the run's guard
        raise
    except Exception as e:  # static lemma data supplies noun evidence without executing a POS model
        global _LEMMA_NOUNS, _LEMMA_WORDS, _NLP_WARNED
        if not _NLP_WARNED:  # the submitted runs had the model (extra `nlp`); without it a few readings can differ
            _NLP_WARNED = True
            print(
                f"speech_patterns: spaCy's en_core_web_sm unavailable ({type(e).__name__}); noun check by lemma data",
                file=sys.stderr,
            )
        try:
            if _LEMMA_NOUNS is None:
                from importlib.util import find_spec

                import srsly
                from spacy.strings import hash_string

                spec = find_spec("en_core_web_sm")
                location = next(Path(spec.origin).parent.glob("*/lemmatizer/lookups/lookups.bin"))
                index = srsly.read_msgpack(location)["lemma_index"]
                _LEMMA_NOUNS = set(index[hash_string("noun")])
                _LEMMA_WORDS = set().union(*index.values())
            head = (
                w.casefold() in _LEMMA_NOUNS
                if w.casefold() in _LEMMA_WORDS
                else not re.fullmatch(r"(?i)\w+(?:ed|ing|en|ous|ful|less|ive|able|ic|al|ant|ent)", w)
            )
        except TimeoutError, MemoryError:
            raise
        except Exception:
            head = not re.fullmatch(r"(?i)\w+(?:ed|ing|en|ous|ful|less|ive|able|ic|al|ant|ent)", w)
    _NP_HEAD[w.lower()] = head
    return head


_MOD_SUFFIX = re.compile(r"(?i)\w+(?:ed|ing|en|ous|ful|less|ive|able|ic|al|ant|ent)")  # an adjective or participle


def _dangling_complement(tail: str) -> bool:  # the words after a copula/auxiliary with no finished predicate yet
    ws = tail.split()
    if not ws:
        return True  # "Bo is", "Bo has": the auxiliary dangles
    if ws[-1].lower() in DETERMINERS:
        return True  # "Bo is the": the complement's head is still missing
    if ws[0].lower() in DETERMINERS:
        # Determine completion from the whole noun phrase. A trailing adverb
        # cannot undo an earlier head; a chain of modifiers still needs a noun.
        return all(
            ADVERB_MOD.fullmatch(w)
            or (_MOD_SUFFIX.fullmatch(w) and not _np_head(w))
            or (
                "a" in speech_wordclasses().get(w.casefold(), "")
                and "n" not in speech_wordclasses().get(w.casefold(), "")
            )
            for w in ws[1:]
        )
    return False


def _rel_subject(body: str, v_start: int) -> bool:
    """The finite verb at `v_start` takes a relative pronoun as its subject: walking left from the verb, only
    auxiliaries, adverbs, participles, negations and coordinations ("a man who has been respected", "who really is
    respected", "that is respected", "who is respected and is honest") stand between the pronoun and the verb; a
    comma ends the walk ("the witness, who was trusted, is honest": the aside closes before the verb)."""
    toks = list(re.finditer(r"[\w'’-]+", body[:v_start]))
    first = toks[0].start() if toks else 0
    prev_start = v_start
    for t in reversed(toks):
        if "," in body[t.end() : prev_start]:
            return False  # a comma: the subject stands before the aside, not inside it
        token = t.group(0)
        w = token.lower()
        if token[:1].isupper() and not body.isupper():
            return False  # mixed-case name spelling is subject evidence
        following = re.match(r"\s*([\w'’-]+)", body[t.end() :])
        if FINITE_VERB.fullmatch(w) and following and FINITE_VERB.fullmatch(following.group(1)):
            if w in {"has", "have", "had"}:
                complements = {"been", "had"}
            elif w in {"do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
                complements = {"be", "have", "do"}
            else:
                complements = {"being"}
            if following.group(1).casefold() not in complements:
                return False  # an invalid auxiliary chain supplies subject evidence
        if w in ("and", "but", "or", "nor", "so", "yet"):
            previous = list(FINITE_VERB.finditer(body[: t.start()]))
            if previous and _rel_subject(body, previous[-1].start()):
                return True
        if w in ("who", "whom", "whose", "which") or (w == "that" and t.start() > first):
            return True  # "that" after a word of its own is a relative pronoun; clause-initial it is the subject
        if (
            FINITE_VERB.fullmatch(w)
            or ADVERB_MOD.fullmatch(w)
            or (
                w not in {"he", "she", "they", "it", "we", "you", "i"}
                and not SPEECH_FRAME.fullmatch(w)
                and not _np_head(w)
            )
            or w in ("and", "but", "or", "nor", "so", "yet", "not")
        ):
            prev_start = t.start()
            continue
        return False
    return False


RUN_ON_SRC_CUE = re.compile(  # the clause before a second named source must itself hold a report or source cue
    rf"(?i)\b(?:{SPEECH}|according\s+to|per\b|as\s+\w+ed\s+by|in\s+the\s+(?:\w+\s+){{0,2}}?"
    r"(?:words|view|op+in+ion|oppinion|opinon)\s+of|witness|testified)\b"
)


def report_subject_gap(text: str) -> bool:
    """Only the first reporting frame can leave its subject to a preceding noun phrase."""
    frame = re.match(
        rf"(?i)^(?:(?:the\s+)?witness\s+)?(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?\s+"
        rf"{SPEECH_FRAME.pattern.removeprefix('(?i)')}",
        text,
    )
    return bool(frame and re.match(r"(?i)\s+(?:is|was|are|were|has|had|can|could|will|would)\b", text[frame.end() :]))


def _run_on(sent: str, pat: re.Pattern, with_time: bool = False) -> list[str]:
    out, cur = [], sent
    while True:
        q = quoted_spans(cur)  # a quotation is one testimony ('"Mila first mentioned they called ..."')
        m = next(
            (
                m
                for m in pat.finditer(cur)
                if len(cur[: m.start()].split()) >= 6
                and not NOT_END.search(cur[: m.start()])
                and not any(a < m.start() < b for a, b in q)
                and not (with_time and RUN_ON_TIME.match(cur, m.start()))
            ),
            None,
        )
        if not m:
            return [*out, cur]
        out.append(cur[: m.start()])
        cur = cur[m.end() :]


TIME_LABEL = r"\(?\d{1,2}[:.]\d{2}\b|\(\d+\)\s"  # "09:00, Station House: Daniel reported ...", "(53) After ..."


QUOTE_END = re.compile(rf"(?<=[.!?][\"”'’])\s+(?=[\"“'‘]?[^\W\d_]|{TIME_LABEL})")  # 'Ann said, "Bo lied." Cy says ...'


QUOTE_TAG = re.compile(  # '"Bo lied." Mia added.': a speaker tag after the quote, not a sentence of its own
    rf"(?:(?:the\s+)?witness\s+)?(?:[^\W\d_][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}|said|added|\w+ed)\s*(?:[.!?]|$)"
    r"|(?:he|she|they)\s+(?:\w+ly\s+)?\w+\s*(?:[.!?]|$)",
    re.I,
)


def sentences(text: str) -> list[str]:
    """Sentences of a line: after a sentence end, and after a sentence end inside a closing quote unless a short speaker
    tag follows it."""
    out = []
    for sent in re.split(rf"(?<=[.!?])\s+(?=[\"“'‘]?[^\W\d_]|{TIME_LABEL})", text):
        cur, pos = "", 0
        for m in QUOTE_END.finditer(sent):
            nxt = sent[m.end() :]
            c = nxt[:1]  # a caseless script ("张伟 says ...") starts a sentence as a capital does
            if (
                not (c.isupper() or (c.isalpha() and c.upper() == c.lower()))
                and c not in "\"“'‘"
                and not re.match(TIME_LABEL, nxt)
            ) or QUOTE_TAG.match(nxt):
                continue
            out.append(cur + sent[pos : m.start()])
            cur, pos = "", m.end()
        out.append(cur + sent[pos:])
    return out


QUOTED = re.compile(  # a quotation in curly quotes, or single ones that open after a space and close before one
    r"“[^”]*(?:”|$)|(?:(?<=^)|(?<=[\s(:,]))[\'‘](?=\S).*?(?<=\S)[\'’](?=[\s.,;:!?)]|$)"
)


def quoted_spans(sent: str) -> list[tuple[int, int]]:
    """Quotation spans; a straight double quote opens after a space, colon, comma or the line start and
    closes after a non-space, so a closing quote left over from a statement before ('college."; Azaria said: "...')
    opens nothing."""
    spans = [m.span() for m in QUOTED.finditer(sent)]
    start = None
    for m in re.finditer('"', sent):
        k = m.start()
        opens = (k == 0 or sent[k - 1] in " \t(:,[") and k + 1 < len(sent) and not sent[k + 1].isspace()
        if start is None and opens:
            start = k
        elif start is not None and not opens:
            spans.append((start, k + 1))
            start = None
    if start is not None:
        spans.append((start, len(sent)))
    return spans


REPORTING = re.compile(  # a reporting verb or cue: the clause has a speaker frame of its own
    rf"(?i)\b(?:{SPEECH}|according to|per|(?:recount|testif|affirm|assert|declar|swor|state|claim|insist|argu|"
    r"maintain|report|not|add|explain|answer|repl|respond|observ|remark|mention|indicat|admit|confirm|alleg|contend|"
    r"conclud|counter|correct|clarif|conced|warn|point)\w*)\b|:|[\"“‘]"
)


ENDORSE = re.compile(  # "..., and Olivia said so", "..., and Hunter believes it was meant to mislead"
    r"(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+(?:\w+ly\s+)?(?:said|says|stated|states|"
    r"believes|believed|thinks|thought|agreed|agrees|confirmed|confirms|recorded|noted|was clear|is clear|made clear|"
    r"put it)\b(?:\s+\w+)?\s+(?:so|it|this|as much|that(?=\s*(?:[.,;!?]|$)|\s+(?:as|from|in|at|on|to|with|for|plainly|"
    r"clearly)\b))\b"
)  # not "Witness K noted that Ethan's account ..." (a that-clause of its own)


OWN_SPEAKER = re.compile(  # a lower-case opening that still names its own speaker: "and then Bo said that ...",
    rf"(?:[a-z]+\s+){{0,3}}?(?:[a-z]+,\s+)?(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*,?\s+(?:\w+ly\s+)?"
    rf"(?:{SPEECH}|testified|declared|added|explained|answered|replied|recounted|affirmed|asserted)\b"
)


REFER_DOUBT = re.compile(  # a clause whose verb doubts what was said before ("Y disputes this account")
    r"(?i)\b(?:disput|contest|reject|den(?:y|ies|ied)|doubt|question|challeng|refut|contradict|discredit|dismiss)\w*\s+"
    r"(?:(?:this|that|the|her|his|their|such|these|those)\s+(?:\w+\s+)?(?:account|claim|story|statement|testimony|"
    r"version|assertion|report|description|allegation|recollection)s?|it|this|that)\b"
)


REACTS = re.compile(  # "..., whereas Jada expressed doubt ...", "..., and Lena recounted the deal": a named
    r"(?:(?:the\s+)?witness\s+)?(?:[A-Z][\w'’.-]*\s+){1,3}(?:\w+ly\s+)?[a-z]+ed\b"
)  # person acting, no content


TITLE_WORD = re.compile(
    r"(?:Dr|Mr|Mrs|Ms|Mx|Prof|Professor|Officer|Detective|Judge|Sergeant|Inspector|Agent|Captain|"
    r"Father|Sister|Nurse|Lieutenant|Constable|Sir|Dame|Lady|Lord|Reverend|Rev|Doctor|Miss|Brother|"
    r"Mother|Major|Colonel|General|Chief|Deputy|Sheriff|Witness)\.?$"
)


REFER_BACK = re.compile(  # a clause that judges what the clause before said ("it was a false account")
    r"(?i)\b(?:it|this|that|these|her|his|their|the|such)\s+(?:(?:account|claim|story|statement|testimony|version|witness|"
    r"detail|assertion|report|allegation|description|recollection|narrative|evidence)s?\s+)?(?:(?:was|is|were|are|"
    r"had been|has been|does|did|do|could|would|cannot|can't)\s+)?(?:(?:merely|simply|manifestly|completely|totally|"
    r"just|all|entirely|actively|deliberately|clearly|obviously|knowingly|a|an)\s+)*(?:false|lie|lies|lying|untru|fabricat|incorrect|wrong|inaccurate|mistaken|fiction|"
    r"invent|implausible|baseless|nonsense|absurd|unreliab|dishonest|doubtful|questionable|(?:not|never)\s+(?:\w+\s+)?"
    r"(?:true|accurate|reliable|credible|believ|trust|confer|hold|stand|what happened))"
)


NARRATION = re.compile(  # a sentence that only sets a person on the scene ("Nina's tone was icy", "Ruth leaned
    r"^\W*(?P<n>[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)?)(?:['’]s\s+[a-z]+\s+(?:was|is|went|grew|turned|stayed|remained)\b"
    r"|\s+(?:\w+ly\s+)?(?:leaned|leans|sighed|sighs|smiled|smiles|frowned|frowns|paused|pauses|shrugged|shrugs|"
    r"laughed|laughs|scoffed|scoffs|nodded|nods|shook|shakes|turned|turns|looked|looks|stood|stands|crossed|crosses|"
    r"folded|folds|glared|glares|snorted|snorts|hesitated|hesitates|winced|winces|bristled|bristles|rolled|rolls|"
    r"slammed|slams|tapped|taps|raised|raises|was|is|sounded|sounds|spoke|speaks|cleared|clears|met|meets)\b)"
    r"[^\"“”]{0,80}$"
)


OPEN_QUOTE = re.compile(r"^\s*[\"“]")


TURN = re.compile(  # a sentence that only gives one person the floor ("Selah spoke last.", "Bo took the stand.")
    r"^\W*(?:(?:the\s+)?witness\s+)?(?P<n>[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,2}?)\s+(?:then\s+|now\s+)?"
    r"(?:spoke|speaks|testified|testifies|(?:took|takes|had|has)\s+the\s+(?:stand|floor))"
    r"(?:\s+(?:first|second|third|fourth|fifth|next|last|then|again|later|afterwards|in\s+turn|"
    r"after\s+[^\W\d_][\w'’.-]*))?\s*[.!:]?\s*$",
    re.I,
)
