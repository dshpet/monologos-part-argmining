"""ArgMining 2027 PART: read each sentence pattern once, then solve exactly.

A puzzle states a rule ("believed unless there is believable testimony that they are P"), lists testimonies and asks
a binary question (can we believe that C?) or a multi-label one (which witnesses can be believed?). The system:

1. parses the rule's attack property P (or, failing that, takes the property most often said of a witness), the
   testimony lines and the question's claim C (also an inverted question such as "is the train late?");
2. finds each line's speaker from its frame ("X says that", "According to X,", "X's statement is that", "X: ..."),
   turns the line into a template by replacing names (runs of capitalised words, titles, possessives) with slots
   A, B, ... and reads it with rules: "A says that B is P" is an attack A -> B; any other statement is compared with C;
3. sends each template the rules cannot read (a paraphrased attack, an unknown property of a witness, an unknown
   frame) once to a small open-weight model (`--model`, default qwen3.5:4b, at most 8B as the task requires), which
   returns speaker, attack or statement, target and content; readings are cached by template across puzzles;
4. computes the grounded extension (the graphs are acyclic, so it is the unique answer) and answers: the binary answer
   is yes iff a believed witness asserts C; the multi-label answer lists the believed witnesses who testify.

    uv run python part.py eval DATA.jsonl [--mode rules|hybrid] [--attacks lexicon|literal]
    uv run python part.py predict TEST.jsonl --out RUN.jsonl [--mode ...]

`--mode rules` never calls a model; `hybrid` (default) calls it only for templates the rules cannot read.
`--attacks lexicon` (default) counts any training attack word as an attack and asks the model about other properties
of a witness; `literal` counts only the rule's own attack word. Model calls go through toolkit.lib.llm (family
`ollama`); cpu-ollama.sh runs a command against a CPU-only server while the GPU is busy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MODEL = "qwen3.5:4b"
READER = f"{MODEL},{MODEL}@restate,{MODEL}@yn"  # majority of three readings by one 4B model
NAME = r"[^\W\d_][\w'’-]*"  # any word; names are the capitalised ones (checked in code)
POSS = re.compile(r"^(.+?)['’]s$")  # "Hanna-Lise's" -> "Hanna-Lise"
TITLE = (r"(?:Dr|Mr|Mrs|Ms|Mx|Prof|Professor|Officer|Detective|Judge|Sergeant|Inspector|Agent|Capt|Sgt|Lt|Rev|"
         r"Fr|Sr|Br|Det|Insp|Supt|Cpl|Col|Gen|Hon|Atty|Cmdr|Cdr|Maj|Adm|Pvt|Gov|Msgr|Brig|Mme|Mlle)\.?"
         )  # a title written out in full takes no dot: "Magistrate. Hazel" is a sentence end (ABBREV)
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
    # record nouns that head a line ("Deposition, Isaiah stated ...", B26)
    *"""Deposition Depositions Transcript Record Affidavit Interview Exhibit Hearing Report Summary Minutes
    Interrogation Examination Questioning Session Inquiry Inquest Trial Evidence Recording Memo Excerpt Footage""".split(),
    # interjections, sentence adverbs, auxiliaries that open a question, and courtroom roles (B71: "Oh, I'm sure ...",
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
FRAMED: set[str] = set()  # stopwords this puzzle uses as names (set by parse)


def stopword(w: str) -> bool:
    """A sentence word, never a name, unless this puzzle frames it as a speaker (\"Witness Per says ...\")."""
    return w in STOP and w not in FRAMED


PARTICLES = {"van", "von", "de", "der", "den", "da", "di", "du", "del", "della", "la", "le", "bin", "ibn", "al", "el",
             "ten", "ter", "dos", "das", "st", "zu", "bint", "binti", "abu", "ben", "bat"}  # B258: zu, bint, abu  # lower-case words inside a name ("Anna van Dijk")


SPEECH = (
    r"says|said|claims|claimed|states|stated|testifies|testified|reports|reported|maintains|maintained|asserts|"
    r"asserted|insists|insisted|argues|argued|declares|declared|alleges|alleged|swears|swore|tells us|told us|"
    r"suggests|suggested|believes|believed|thinks|thought|holds|held|contends|contended|affirms|affirmed|notes|noted"
)
SPEECH_MODIFIER = r'(?:\w+ly|first|also|again|then|later|next|once|just|very|rather|quite|flat-out)'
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
    rf"(?:{SPEECH})\s+that\s+(?P<content>.+)$", re.I)
QUOTE_NAME = rf"(?:(?:the|a|an)\s+{NAME}(?:\s+{NAME})*?|(?!(?:the|a|an)\s){NAME}(?:\s+{NAME})*?)"
QUOTE_REPORT = rf"(?:{SPEECH}|spoke|read|gave|put|went|asks?|asked|must ask)"
QUOTE_SPEECH: re.Pattern | None = None
QUOTE_OBJECT = re.compile(
    rf"^(?:(?:the\s+)?witness\s+)?(?P<name>(?:the|a|an)\s+{NAME}(?:\s+{NAME})*?):"
    rf"\s*['\"“]?(?P<content>.+?)['\"”]?$", re.I)
FRONTED_SPEECH = re.compile(
    rf"^according to\s+(?:(?:the\s+)?witness\s+)?(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?),\s*(?P<content>.+)$", re.I)

TRAILING_SPEECH = re.compile(
    rf"^(?P<content>.+?),\s*according to\s+(?:(?:the\s+)?witness\s+)?"
    rf"(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)[.]?$", re.I)
PASSIVE_SPEECH = re.compile(
    rf"^(?P<target>{NAME}(?:\s+{NAME})*?)\s+(?P<copula>is|was|are|were)\s+"
    rf"(?:{SPEECH})\s+by\s+(?:(?:the\s+)?witness\s+)?"
    rf"(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)\s+to be\s+(?P<content>.+)$", re.I)
JOINT_SPEECH = re.compile(
    rf"^(?:(?:the\s+)?witnesses?\s+)?(?P<name>{NAME}(?:\s+{NAME})*?\s+and\s+{NAME}(?:\s+{NAME})*?)"
    rf"\s+(?:{SPEECH}|say|claim|state|testify|report|assert|insist|maintain|declare|agree)\s+that\s+(?P<content>.+)$", re.I)


def speech_content(frame) -> str:
    if frame.re is PASSIVE_SPEECH:
        return frame.group('target')+' '+frame.group('copula')+' '+frame.group('content')
    return frame.group('content')


@lru_cache(maxsize=1)
def speech_wordclasses() -> dict[str, str]:
    return json.loads(Path(__file__).with_name('speech-wordclasses.json').read_text())['classes']


def established_speech_names(lines, witnesses=(), attack=None) -> set[str]:
    """Collect identities and accusation subjects before any reader slots the puzzle."""
    from monologos import people
    by_fold = {}
    def admit(name):
        by_fold.setdefault(name.casefold(), name)
    for name in witnesses or ():
        admit(name)
    known = set(by_fold.values())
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
    known = set(by_fold.values())
    for line, spans in legacy:
        frame = speech_frame(line)
        resolved = speech_names(line, attack, known)
        for a, b, name in spans:
            # Case alone does not introduce a modifier as a second, independent name.
            modifier = (frame and frame.start('name') <= a and b <= frame.end('name')
                        and speech_modifier(name)
                        and not any(x <= a and b <= y for x, y, _ in resolved))
            shortened = any(a == x and y < b and all(speech_modifier(w) for w in line[y:b].split())
                            for x, y, _ in resolved)
            if not modifier and not shortened:
                admit(name)
    known = set(by_fold.values())
    framed = [(line, speech_names(line, attack, known)) for line in lines]
    for line, spans in framed:
        frame = speech_frame(line)
        if frame and frame.re is not JOINT_SPEECH:
            for _, _, name in spans[1:]:
                admit(name)
    for (line, spans), (_, legacy_spans) in zip(framed, legacy):
        frame = speech_frame(line)
        for a, b, name in (spans if frame and frame.re is JOINT_SPEECH else spans[:1]):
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
            rf"\b(?:{SPEECH}|and|or|is|was|are|were|by|to|that|who|which)\b",
            direct.group('name'), re.I):
        return direct  # an explicit main-clause report owns its embedded content
    for pattern in (TRAILING_SPEECH, PASSIVE_SPEECH, JOINT_SPEECH):
        extended = pattern.match(line)
        if extended:
            return extended
    direct = DIRECT_SPEECH.match(line)
    if direct:
        return direct
    if ':' in line:
        quote = QUOTE_OBJECT.match(line)
        if quote:
            return quote  # an article-led established name keeps its complete noun phrase
        global QUOTE_SPEECH
        if QUOTE_SPEECH is None:
            from monologos import people
            QUOTE_SPEECH = re.compile(
                rf"^(?:(?:the\s+)?witness\s+)?(?P<name>{QUOTE_NAME})"
                rf"(?:\s+(?:{QUOTE_REPORT}|{people.TAG_VERB})(?:\s+{NAME})*)?:\s*['\"“]?(?P<content>.+?)['\"”]?$", re.I)
        quote = QUOTE_SPEECH.match(line)
        if quote:
            return quote
    return FRONTED_SPEECH.match(line)


@lru_cache(maxsize=None)
def speech_modifier(word: str, *, fuzzy: bool = False) -> bool:
    """One case-insensitive modifier rule; typo tolerance only protects an existing name span."""
    word = word.casefold()
    from monologos import people
    if people.is_first_name(word):
        return False
    classes = speech_wordclasses()
    if 'r' in classes.get(word, ''):
        return True
    if fuzzy and len(word) >= 5:
        from monologos import people
        return any('r' in pos and people._ed1(word, candidate)
                   for candidate, pos in classes.items()
                   if abs(len(candidate)-len(word)) <= 1 and candidate.endswith('ly'))
    return False


def speech_names(line: str, attack: str | None = None, known: set[str] | frozenset[str] = frozenset()) -> list[tuple[int, int, str]]:
    """Exact name spans in a reporting frame, and its literal accusation subject."""
    m = speech_frame(line)
    if not m:
        return []
    if m.re is PASSIVE_SPEECH:
        raw_target = m.group('target')
        target = re.sub(r'(?i)^(?:the\s+)?witness\s+', '', raw_target)
        if (target == raw_target and target.casefold() not in {n.casefold() for n in known}
                and re.search(r'(?i)\b(?:which|who|whom|whose|what|whatever|whoever|whichever)\b', target)):
            return []  # a passive inside a relative clause does not introduce the main-clause speaker
    name = m.group('name')
    if m.re is JOINT_SPEECH:
        from monologos import people
        out = []
        protected = {n.casefold() for n in known}
        protected_words = {word for name in protected for word in name.split()}
        role = line[:m.start('name')]
        role = re.sub(r'(?i)witnesses\b', 'witness', role)
        for piece in re.finditer(r'(?:^|\s+and\s+)(?P<person>.*?)(?=\s+and\s+|$)', name, re.I):
            value = piece.group('person').strip()
            if value:
                # A joint marker belongs to the coordination grammar, outside the final conjunct.
                if (piece.end('person') == len(name) and len(value.split()) > 1
                        and value.casefold() not in protected
                        and value.split()[-1].casefold() not in protected_words
                        and people.joint_marker(value.split()[-1])):
                    value = value.rsplit(None, 1)[0]
                start = m.start('name') + piece.start('person') + len(piece.group('person')) - len(piece.group('person').lstrip())
                # Apply precisely the same identity/modifier policy to every conjunct.
                atom = role + value + ' says that ' + m.group('content')
                spans = speech_names(atom, attack, known)
                if spans:
                    a, b, value = spans[0]
                    out.append((start+a-len(role), start+b-len(role), value))
        return out
    if m.re is not DIRECT_SPEECH and re.search(r"['’]s(?:\s|$)", name, re.I):
        return []  # possessive attributions keep their existing person span
    if not m.start('name') and name.split()[0].casefold() in {'having', 'being'}:
        return []  # a participial subordinate clause, not its main-clause speaker
    name_end = m.end('name')
    explicit = bool(re.search(r'\bwitness\s+$', line[:m.start('name')], re.I))
    known_folded = {n.casefold() for n in known}
    protected_words = {w.casefold() for n in known for w in n.split()}
    established = name.casefold() in known_folded
    # An explicit, ordinary multiword identity retains ambiguous lexical words;
    # pure adverbs remain modifiers unless a proper span or another name establishes them.
    proper = (not name.split()[0].islower() and not name.isupper()
              and all(w[:1].isupper() or w.casefold() in PARTICLES for w in name.split())
              and not any(name.casefold().startswith(n+' ') for n in known_folded))
    ambiguous_name = (explicit and name.split()[0].casefold() not in {'the','a','an'} and any(c != 'r' for c in speech_wordclasses().get(name.split()[-1].casefold(), ''))
                      and not any(name.casefold().startswith(n+' ') for n in known_folded))
    while (len(name.split()) > (2 if name.split()[0].casefold() in {'the', 'a', 'an'} else 1)
           and not proper and not ambiguous_name and name.casefold() not in known_folded):
        word = name.split()[-1]
        if not speech_modifier(word, fuzzy=any(name.casefold().startswith(n+' ') for n in known_folded)):
            break
        name_end = m.start('name') + len(name[:-(len(word))].rstrip())
        name = line[m.start('name'):name_end]
    words = name.casefold().split()
    if (m.re not in (DIRECT_SPEECH, PASSIVE_SPEECH, TRAILING_SPEECH) and not explicit and not established
            and any(w in {s.casefold() for s in STOP} - PARTICLES for w in words)):
        return []  # a reporting clause before a colon is not a multiword name
    if (words[0] in {'he', 'she', 'they', 'it', 'we', 'you', 'i', 'this', 'that', 'these', 'those',
                     'nobody', 'somebody', 'anybody', 'everybody', 'someone', 'anyone', 'everyone', 'none'}
            or words[-1] in {'the', 'a', 'an', 'his', 'her', 'their', 'its'}
            or re.fullmatch(r'(?:the|this|that)(?: same)? (?:witness|speaker|testifier|deponent|man|woman|person|individual|latter|former|first|second|pair|two|group|defen[cs]e(?: counsel)?|prosecution|counsel|court|jury)', name, re.I)
            or (not explicit and not established and words[0] != 'the' and name.split()[0].capitalize() in STOP and words[0] not in PARTICLES)
            or any(re.fullmatch(SPEECH, w) for w in words)
            or any(w in {'according', 'when', 'while', 'because', 'although', 'unless', 'that', 'who', 'by', 'to',
                         'and', 'or', 'is', 'are', 'was', 'were', 'has', 'had', 'heard',
                         'shows', 'showed', 'indicates', 'indicated', 'also', 'then', 'later', 'again'} for w in words)):
        return []
    from monologos import people  # the maintained reporting grammar also covers continuation and attribution verbs
    if (m.re is not DIRECT_SPEECH and not explicit and len(name.split()) > 1
            and any(w.casefold().endswith(('ed', 'ing')) and people.dict_word(w)
                    and not people.is_first_name(w) for w in name.split()[1:])):
        return []  # a trailing speech tag is outside the name
    if (m.re is QUOTE_SPEECH and not established and not re.search(r":\s*['\"“‘]", line)
            and all(w in people.words() and not people.is_first_name(w) for w in words)
            and speech_names(m.group('content'))):
        return []  # a nominal heading whose unquoted content has its own reporting subject
    if words[0] != 'the' and any(w.islower() and re.fullmatch(people.REPORT_VERB, w) for w in name.split()):
        return []  # a continuation verb or nominal complement does not extend a person's name
    established = name.casefold() in {n.casefold() for n in known}
    documentary = (words[0] in {'the', 'a', 'an'}
                   or (len(words) > 1 and all(w in people.words() and not people.is_first_name(w) for w in words)))
    if documentary and not explicit and not established:
        return []  # reporting syntax alone does not turn a documentary source into a witness
    if m.re is DIRECT_SPEECH and not explicit and re.search(rf',\s*(?:{SPEECH}|told|asserted|stated)\b|,\s*(?:witness\s+)?{NAME}(?:\s+{NAME})*?\s+(?:{SPEECH}|told)\b', m.group('content'), re.I):
        return []  # a postposed report/tag is handled by the existing speaker grammar
    out = [(m.start('name'), name_end, name)]
    if attack:
        t = re.fullmatch(rf"(?:(?:the\s+)?witness\s+)?(?P<name>(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?)\s+(?:is|was|are|were)\s+"
                         + re.escape(attack) + r"[.]?", speech_content(m), re.I)
        if t:
            a, b = t.span('name')
            offset = m.start('target') if m.re is PASSIVE_SPEECH else m.start('content')
            out.append((offset+a, offset+b, t.group('name')))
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


@dataclass
class Reading:
    speaker: str
    kind: str  # attack | claim | other
    target: str | None = None
    via: str = "rules"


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


ABBREV = re.compile(r"\b(Dr|Mr|Mrs|Ms|Mx|Prof|Rev|Sgt|Lt|Capt|Det|Insp|Supt|Cpl|Col|Gen|Fr|Br|Cmdr|Cdr|Maj|Adm|Hon|Atty|"
                    r"Pvt|Gov|Msgr|Brig|Mme|Mlle)\. (?=[A-Z])", re.I)  # B254: military, police and clerical titles  # "Dr. Smith", "MRS. EVERÉTT": not a sentence end;
# "rejected by Judge. Jaxon said" ends one (a title written out in full takes no dot)
SISTER = re.compile(r"(?<![\w.])(Sr)\. (?=[A-Z])")  # B254: "Sr. Ines Torres" (Sister), not "Mallory Sr. Witness ..."


def _sister(text: str, m: re.Match) -> str:
    before = re.search(r"(\S+)\s+$", text[max(0, m.start() - 40):m.start()])
    named = before and before.group(1)[:1].isupper() and before.group(1).lower() not in ("witness", "the")
    return m.group(0) if named else m.group(1) + ".\x00 "


COMPACT_INITIALS = re.compile(r"(?<![\w.])((?:[A-Z]\.){1,2}[A-Z])\. (?=[A-Z][a-z])")  # B262: "D.D. Oyelaran"
INITIAL = re.compile(r"(?<![\w.])([A-Z])\. (?!Witness\b|WITNESS\b|The\b|In\b|At\b|To\b|When\b|After\b|During\b|Before\b|Under\b|According\b|Later\b|Then\b|Upon\b|On\b|As\b|While\b|Although\b|However\b|Meanwhile\b|Also\b|It\b|He\b|She\b|They\b|This\b|That\b|Asked\b|What\b|Before\b|Following\b|Next\b|Finally\b|Moreover\b|Furthermore\b|Despite\b|Although\b)(?=[A-Z](?:[a-zA-Z]|\. ))")  # "R. Hale", "H. F. Olwen", "F. C. JAYDEN" (B211)
LOWER_INITIAL = re.compile(r"(?<![\w.'’])([a-z])\. (?=[A-Z][a-z])")  # "v. Colette": a particle's initial
SUFFIX_MID = re.compile(r"\b(Sr|Jr|Esq)\. (?=[a-z])")  # "Mallory Sr. says": a name suffix before a lowercase word (B24)

DOTTED = re.compile(r"(?<![\w.])(?:[A-Za-z]\.){2,}(?= [a-z])")  # "U.S. embassy", "9 p.m. sharp": no sentence end
# inside; before a capital ("... at 10:00 a.m. Witness Sadie says ...") the sentence ends
DOTTED_SPLIT = re.compile(r"(?<![\w.])(?![aApP]\.[mM]\.)(?:[A-Za-z]\.){2,}(?= [a-z])")  # testimony split: a time's
# "a.m." / "p.m." ends a sentence also before a lower-case word ("10:00 a.m. under oath, Matthew affirmed ...": garbling)


def protect_dots(text: str) -> str:
    """Dots that end no sentence marked with \\x00 after them (B206, B207, B214): titles ("Mrs. Lee"), initials ("R. Hale",
    "H. F. Olwen"), name suffixes ("Mallory Sr. be"), dotted abbreviations ("U.S. embassy", "9 p.m. sharp")."""
    t = ABBREV.sub(lambda m: m.group(1) + ".\x00 ", text)
    t = SISTER.sub(lambda m: _sister(t, m), t)
    t = re.sub(r"(?<![\w.])([A-Z])\. (?=[A-Z])", lambda m: m.group(1) + ".\x00 ", t)
    t = COMPACT_INITIALS.sub(lambda m: m.group(1) + ".\x00 ", t)  # B262: "D.D. Oyelaran"
    t = re.sub(r"\b(Sr|Jr|St|Esq)\. (?=[a-z])", lambda m: m.group(1) + ".\x00 ", t)
    return DOTTED.sub(lambda m: m.group(0) + "\x00", t)


def clean(line: str) -> str:
    """A testimony line without list markers and markdown emphasis."""
    line = re.sub(r"^\s*(?:[-*•–·]|\(?\d+[.)]|\(?[a-z][.)])\s+", "", line)
    line = re.sub(  # "Next, Bob said ...", "In addition, ..."
        r"^(?:next|additionally|similarly|likewise|separately|lastly|finally|also|then|later|meanwhile|moreover|"
        r"furthermore|however|in addition|in turn|afterwards|subsequently|first|second|third|fourth|fifth|"
        r"on the other hand|by contrast|in contrast),?\s+(?=[^\W\d_])",
        "",
        line,
        flags=re.I,
    )
    if not speech_names(line):
        line = line[:1].upper() + line[1:]
    return re.sub(r"(\*\*|__|(?<!\w)\*(?=\w)|(?<=\w)\*(?!\w))", "", line).strip()


GENERIC_REPORT = re.compile(rf"(?i)\W*(?:the|this|that|a)\s+(?:witness|testifier|deponent|speaker)\s+(?:\w+ly\s+)?"
                            rf"(?:{SPEECH})\s+that\b")  # B320
SPK_FRAMED = re.compile(  # B320: a clause with a speaker frame of its own (a name, then a verb of saying)
    rf"(?:^|[\s,(])(?:[A-Z][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}|testified|claimed|added|maintained|insisted|"
    r"put it|told|swore|declared|asserted|affirmed|alleged|recounted|explained|noted|stated)\b"
    rf"|\b(?:{SPEECH})\s+(?:[A-Z][\w'’.-]*\s*){{1,3}}(?:,|$)|\b(?:[Aa]ccording to|[Ii]n the (?:words|view|opinion) of|[Aa]s)\s+(?:witness\s+)?[A-Z]"
    r"|^\W*(?:Witness|WITNESS)\s+[A-Z]|[\"“:]")
FRONT_SOURCE = re.compile(  # B320: "According to witness X", "As X mentioned", "As testimony from X revealed"
    r"(?:According to|In the (?:words|view|opinion) of|Per|As)\s+(?:(?:the\s+)?(?:testimony|evidence|account|words)\s+"
    r"(?:from|of)\s+)?(?:witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2}(?:\s+(?:\w+ly\s+)?(?:mentioned|said|"
    r"noted|explained|revealed|stated|put it|observed|recalled|indicated|reported))?")
REF_HEAD = re.compile(  # a testimony that opens with a reference to its speaker
    rf"(?i)(?:he|she|they|the\s+(?:latter|former)|(?:the|this|that)\s+same\s+(?:witness|person|individual))\s*"
    rf"(?::\s*\S|(?:\w+\s+)?(?:{SPEECH}|\w+(?:s|ed))\b)")
RUN_ON = re.compile(  # a sentence end lost in garbling: "... the bus door opened he rejects the idea that ..."
    r"(?i)(?<=[^\W\d_])\s+(?=(?:he|she|they|the same witness)\s+(?!(?:was|has|is|does|had)\b)[^\W\d_]+(?:s|ed)\b"
    r"[^.]*?(?:\b(?:that|tht|taht|thta|tat)\b|:|[\"“'‘]))")
RUN_ON_TIME = re.compile(  # B320: "the gin he consumed that evening, according to Josephine": "that" + a time
    r"\s+(?:he|she|they)\s+[^\W\d_]+(?:s|ed)\s+(?:that|this)\s+(?:evening|night|morning|afternoon|day|week|month|"
    r"year|time|moment|weekend)\b", re.I)
RUN_ON_SRC = re.compile(  # R2P-08: a lost stop before a second named source: "... could not be counted on witness
    rf"(?i)(?<=[^\W\d_])[\s,]+(?=(?:(?:the\s+)?witness\s+(?-i:[A-Z])[\w'’.-]*(?:\s+(?-i:[A-Z])[\w'’.-]*){{0,2}}\s+"
    rf"(?:\w+ly\s+)?(?:{SPEECH}|observ\w*|scoff\w*|repeat\w*|reveal\w*|testif\w*|recount\w*|added|explained|answered|"
    r"replied|affirmed|asserted|declared|noted|maintained|insisted|claimed|pointed\s+out|remarked|mentioned|indicated|"
    r"admitted|conceded|warned|countered|retorted)\b)|(?:according\s+to\s+(?:witness\s+)?(?-i:[A-Z])[\w'’.-]*"
    r"(?:\s+(?-i:[A-Z])[\w'’.-]*){0,2},))")
NOT_END = re.compile(rf"(?i)\b(?:that|and|but|or|because|since|as|if|when|while|whether|so|which|who|whom|where|than|"
                     rf"after|before|until|once|unless|though|although|knows|knew|{SPEECH})$")


def run_on(sent: str) -> list[str]:
    """A sentence split where a lower-case "he/she/they" + verb + that-clause starts a second testimony after six or more
    words that already end a clause."""
    return _run_on(sent, RUN_ON, with_time=True)


DETERMINERS = frozenset("the a an this that these those his her their my your our its each every some any no all "
                        "both".split())


ADVERB_MOD = re.compile(r"(?i)\w+ly|very|quite|so|too|rather|extremely|utterly|simply|almost|nearly|just|only|merely|"
                        r"even")


def _ends_clause(text: str) -> bool:  # the text ends with a clause-final word: a stopword, a verb form or a particle;
    # a dangling determiner ("Bo is the") or a modifier chain after a determiner ("the very retired") is no clause end
    w = re.search(r"([\w'’-]+)\s*$", text)
    if not w:
        return False
    last = w.group(1)
    if last.lower() in DETERMINERS:
        return False
    if re.fullmatch(r"(?i)\w+(?:ed|ly|ing)", last):
        for prev in re.finditer(r"([\w'’-]+)", text[:w.start()]):
            pw = prev.group(1).lower()
            if pw in DETERMINERS:
                return False  # "the retired", "the very retired": no head noun or verb, so no clause
            if not ADVERB_MOD.fullmatch(pw):
                break
    return bool(stopword(last.capitalize()) or re.fullmatch(r"(?i)\w+(?:ed|ly|ing)", last)
                or re.fullmatch(r"(?i)on|off|up|down|out|over|through|again", last))


SPEECH_FRAME = re.compile(  # a reporting frame inside a clause: for a split, the clause after it must be complete
    rf"(?i)\b(?:{SPEECH}|testified|claimed|added|maintained|insisted|put it|told|swore|declared|asserted|affirmed|"
    r"alleged|recounted|explained|noted|stated)\b")
FINITE_VERB = re.compile(r"(?i)\b(?:am|is|are|was|were|be|been|being|has|have|had|do|does|did|can|could|will|"
                         r"would|shall|should|may|might|must)\b")  # not COPULA: that name is the template regex above


_NLP = None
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
    except Exception:  # static lemma data supplies noun evidence without executing a POS model
        global _LEMMA_NOUNS, _LEMMA_WORDS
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
            head = (w.casefold() in _LEMMA_NOUNS if w.casefold() in _LEMMA_WORDS else not re.fullmatch(
                r"(?i)\w+(?:ed|ing|en|ous|ful|less|ive|able|ic|al|ant|ent)", w))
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
        return all(ADVERB_MOD.fullmatch(w) or (_MOD_SUFFIX.fullmatch(w) and not _np_head(w))
                   or ('a' in speech_wordclasses().get(w.casefold(), '')
                       and 'n' not in speech_wordclasses().get(w.casefold(), ''))
                   for w in ws[1:])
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
        if "," in body[t.end():prev_start]:
            return False  # a comma: the subject stands before the aside, not inside it
        token = t.group(0)
        w = token.lower()
        if token[:1].isupper() and not body.isupper():
            return False  # mixed-case name spelling is subject evidence
        following = re.match(r"\s*([\w'’-]+)", body[t.end():])
        if FINITE_VERB.fullmatch(w) and following and FINITE_VERB.fullmatch(following.group(1)):
            if w in {'has', 'have', 'had'}:
                complements = {'been', 'had'}
            elif w in {'do', 'does', 'did', 'can', 'could', 'will', 'would',
                       'shall', 'should', 'may', 'might', 'must'}:
                complements = {'be', 'have', 'do'}
            else:
                complements = {'being'}
            if following.group(1).casefold() not in complements:
                return False  # an invalid auxiliary chain supplies subject evidence
        if w in ("and", "but", "or", "nor", "so", "yet"):
            previous = list(FINITE_VERB.finditer(body[:t.start()]))
            if previous and _rel_subject(body, previous[-1].start()):
                return True
        if w in ("who", "whom", "whose", "which") or (w == "that" and t.start() > first):
            return True  # "that" after a word of its own is a relative pronoun; clause-initial it is the subject
        if (FINITE_VERB.fullmatch(w) or ADVERB_MOD.fullmatch(w)
                or (w not in {'he', 'she', 'they', 'it', 'we', 'you', 'i'}
                    and not SPEECH_FRAME.fullmatch(w) and not _np_head(w))
                or w in ("and", "but", "or", "nor", "so", "yet", "not")):
            prev_start = t.start()
            continue
        return False
    return False


def _complete_clause(body: str) -> bool:
    """A complete independent clause: a subject that is no relative pronoun and a finite verb with a finished
    predicate (not a dangling determiner or modifier), or — with no auxiliary — a clause-final word ("Bo lied")."""
    verbs = list(FINITE_VERB.finditer(body))
    if verbs:
        v = verbs[-1]
        if _rel_subject(body, v.start()):
            return False  # "a man who is respected", "a man who has been respected": the verb's subject is a
            # relative pronoun — an embedded clause, not a statement of its own
        if re.match(r"(?i)\s*(?:the|a|an|this|that|these|those)\b", body):
            sf = SPEECH_FRAME.search(body[:v.start()])
            if sf and not any(not ADVERB_MOD.fullmatch(w) for w in body[sf.end():v.start()].split()):
                return False  # "the man Bo said was honest": a determiner-initial clause whose report has no
                # subject between the speech verb and the finite verb is a relative clause with a gap; "the
                # witness said Dee was honest" has that subject, so it is an independent clause of its own
        return not _dangling_complement(body[v.end():].strip())  # clause with a gap, no independent clause
    return _ends_clause(body)


def _first_part_complete(before: str, sep: str) -> bool:
    """A split between two statements needs the first part to parse on its own as a complete statement: with a
    reporting frame, the clause after the frame must be complete (a complementizer plus a clause, or a clause right
    after the verb); without one, a comma separator or a clause-final word."""
    frames = list(SPEECH_FRAME.finditer(before))
    if not frames:
        return "," in sep or _ends_clause(before)
    rest = before[frames[-1].end():]
    cm = re.match(r"\s*(?:that|whether|if)\b", rest, re.I)
    return _complete_clause(rest[cm.end():] if cm else rest)





RUN_ON_SRC_CUE = re.compile(  # R2P-08: the clause before a second named source must itself hold a report or source cue
    rf"(?i)\b(?:{SPEECH}|according\s+to|per\b|as\s+\w+ed\s+by|in\s+the\s+(?:\w+\s+){{0,2}}?"
    r"(?:words|view|op+in+ion|oppinion|opinon)\s+of|witness|testified)\b")


def report_subject_gap(text: str) -> bool:
    """Only the first reporting frame can leave its subject to a preceding noun phrase."""
    frame = re.match(
        rf"(?i)^(?:(?:the\s+)?witness\s+)?(?:{TITLE}\s+)?{NAME}(?:\s+{NAME})*?\s+"
        rf"{SPEECH_FRAME.pattern.removeprefix('(?i)')}", text)
    return bool(frame and re.match(
        r"(?i)\s+(?:is|was|are|were|has|had|can|could|will|would)\b", text[frame.end():]))


def run_on_src(sent: str) -> list[str]:
    """R2P-08: the same for a named source after a lost stop: "... could not be counted on witness O'Jorja observed, ..."."""
    out, cur = [], sent
    while True:
        q = quoted_spans(cur)  # B314: a quotation is one testimony ('"Mila first mentioned they called ..."')

        def _completed_clause(m: re.Match) -> bool:  # a split needs both parts to parse on their own as complete
            sep, before, after = cur[m.start():m.end()], cur[:m.start()], cur[m.end():]  # statements, each with its own
            if re.match(r"(?i)according\s+to\b", after):  # speech frame and a complete clause
                am = re.match(r"(?i)according\s+to\s+(?:witness\s+)?(?-i:[A-Z])[\w'’.-]*(?:\s+(?-i:[A-Z])[\w'’.-]*){0,2},",
                              after)
                if not am:
                    return False
                rest = after[am.end():]  # a trailing attribution attaches to the clause before it whatever follows
                if re.match(r"(?i)\s*(?:who|whom|whose|which|that|as|when|while|because|since|although|though|if|"
                            r"unless|until|before|after|once|despite|even)\b", rest):
                    return False  # the name: a relative or subordinate clause ("according to Cy, who saw him lie",
                return _complete_clause(rest)  # "until he speaks"); only a complete clause of its own ("according
                # to Willow, the bus was full") starts a second testimony
            if re.match(r"(?i)(?:the\s+)?witness\s+", after) and report_subject_gap(after):
                return False  # a subject gap continues the preceding noun phrase
            return _first_part_complete(before, sep)  # "counted on witness ...", "(473) The witness ...",
            # "discussion, witness ..."; not "the retired witness Bo claimed ..." or "Amy says the man, witness ...":
            # the first part is no complete statement on its own

        m = next((m for m in RUN_ON_SRC.finditer(cur) if (len(cur[:m.start()].split()) >= 6 or (
                  "," in cur[m.start():m.end()] and re.search(rf"(?i)\b(?:{SPEECH})\b", cur[:m.start()])))
                  # R2P-08 fix round: a comma after a short first statement ("Amy says Bo lied, witness Cy said ...")
                  # also opens a second source, when the words before the comma hold a speech verb
                  and RUN_ON_SRC_CUE.search(cur[:m.start()])
                  and not re.match(r"(?i)^\W*(?:though|although|even\s+though|while|whilst|whereas|when|despite|"
                                   r"in\s+spite\s+of|because|since|given|if|unless|as\b|after|before)\b", cur)
                  and not NOT_END.search(cur[:m.start()])
                  and not re.search(r"(?i)\b(?:statements?|accounts?|testimon(?:y|ies)|evidence|claims?|depositions?|"
                                    r"versions?|words?|reports?)\s+of\s*$", cur[:m.start()])  # "the statement of
                  # witness Detective Nina revealed ...": content, not a second source
                  and not any(a < m.start() < b for a, b in q) and _completed_clause(m)), None)
        if not m:
            return [*out, cur]
        out.append(cur[:m.start()])
        cur = cur[m.end():]


def _run_on(sent: str, pat: re.Pattern, with_time: bool = False) -> list[str]:
    out, cur = [], sent
    while True:
        q = quoted_spans(cur)  # B314: a quotation is one testimony ('"Mila first mentioned they called ..."')
        m = next((m for m in pat.finditer(cur) if len(cur[:m.start()].split()) >= 6
                  and not NOT_END.search(cur[:m.start()]) and not any(a < m.start() < b for a, b in q)
                  and not (with_time and RUN_ON_TIME.match(cur, m.start()))), None)
        if not m:
            return [*out, cur]
        out.append(cur[:m.start()])
        cur = cur[m.end():]


TIME_LABEL = r"\(?\d{1,2}[:.]\d{2}\b|\(\d+\)\s"  # B143: "09:00, Station House: Daniel reported ...", "(53) After ..."
QUOTE_END = re.compile(rf"(?<=[.!?][\"”'’])\s+(?=[\"“'‘]?[^\W\d_]|{TIME_LABEL})")  # 'Ann said, "Bo lied." Cy says ...'
QUOTE_TAG = re.compile(  # '"Bo lied." Mia added.': a speaker tag after the quote, not a sentence of its own
    rf"(?:(?:the\s+)?witness\s+)?(?:[^\W\d_][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}|said|added|\w+ed)\s*(?:[.!?]|$)"
    r"|(?:he|she|they)\s+(?:\w+ly\s+)?\w+\s*(?:[.!?]|$)", re.I)


def sentences(text: str) -> list[str]:
    """Sentences of a line: after a sentence end, and after a sentence end inside a closing quote unless a short speaker
    tag follows it."""
    out = []
    for sent in re.split(rf"(?<=[.!?])\s+(?=[\"“'‘]?[^\W\d_]|{TIME_LABEL})", text):
        cur, pos = "", 0
        for m in QUOTE_END.finditer(sent):
            nxt = sent[m.end():]
            c = nxt[:1]  # B210: a caseless script ("张伟 says ...") starts a sentence as a capital does
            if (not (c.isupper() or (c.isalpha() and c.upper() == c.lower())) and c not in "\"“'‘"
                    and not re.match(TIME_LABEL, nxt)) or QUOTE_TAG.match(nxt):
                continue
            out.append(cur + sent[pos:m.start()])
            cur, pos = "", m.end()
        out.append(cur + sent[pos:])
    return out


QUOTED = re.compile(  # a quotation in curly quotes, or single ones that open after a space and close before one
    r'“[^”]*(?:”|$)|(?:(?<=^)|(?<=[\s(:,]))[\'‘](?=\S).*?(?<=\S)[\'’](?=[\s.,;:!?)]|$)')


def quoted_spans(sent: str) -> list[tuple[int, int]]:
    """B140, B161: quotation spans; a straight double quote opens after a space, colon, comma or the line start and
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
    r"conclud|counter|correct|clarif|conced|warn|point)\w*)\b|:|[\"“‘]")
ENDORSE = re.compile(  # "..., and Olivia said so", "..., and Hunter believes it was meant to mislead" (B142)
    r"(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+(?:\w+ly\s+)?(?:said|says|stated|states|"
    r"believes|believed|thinks|thought|agreed|agrees|confirmed|confirms|recorded|noted|was clear|is clear|made clear|"
    r"put it)\b(?:\s+\w+)?\s+(?:so|it|this|as much|that(?=\s*(?:[.,;!?]|$)|\s+(?:as|from|in|at|on|to|with|for|plainly|"
    r"clearly)\b))\b")  # B165: not "Witness K noted that Ethan's account ..." (a that-clause of its own)
OWN_SPEAKER = re.compile(  # a lower-case opening that still names its own speaker: "and then Bo said that ..." (B142),
    rf"(?:[a-z]+\s+){{0,3}}?(?:[a-z]+,\s+)?(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*,?\s+(?:\w+ly\s+)?"
    rf"(?:{SPEECH}|testified|declared|added|explained|answered|replied|recounted|affirmed|asserted)\b")


REFER_DOUBT = re.compile(  # B313: a clause whose verb doubts what was said before ("Y disputes this account")
    r"(?i)\b(?:disput|contest|reject|den(?:y|ies|ied)|doubt|question|challeng|refut|contradict|discredit|dismiss)\w*\s+"
    r"(?:(?:this|that|the|her|his|their|such|these|those)\s+(?:\w+\s+)?(?:account|claim|story|statement|testimony|"
    r"version|assertion|report|description|allegation|recollection)s?|it|this|that)\b")
REACTS = re.compile(  # B323: "..., whereas Jada expressed doubt ...", "..., and Lena recounted the deal": a named
    r"(?:(?:the\s+)?witness\s+)?(?:[A-Z][\w'’.-]*\s+){1,3}(?:\w+ly\s+)?[a-z]+ed\b")  # person acting, no content
CONTENT_JOIN = os.environ.get("PART_CONTENT_JOIN", "1") != "0"  # B315 (separable: PART_CONTENT_JOIN=0)
Q_JOIN = os.environ.get("PART_Q_JOIN") == "1"  # round q wrapped-line joining (join_wrapped, the v3 prepare join
# condition): off by default, on with PART_Q_JOIN=1; three fix rounds have not made it loss-free on the own sets
TITLE_WORD = re.compile(r"(?:Dr|Mr|Mrs|Ms|Mx|Prof|Professor|Officer|Detective|Judge|Sergeant|Inspector|Agent|Captain|"
                        r"Father|Sister|Nurse|Lieutenant|Constable|Sir|Dame|Lady|Lord|Reverend|Rev|Doctor|Miss|Brother|"
                        r"Mother|Major|Colonel|General|Chief|Deputy|Sheriff|Witness)\.?$")
REFER_BACK = re.compile(  # B279: a clause that judges what the clause before said ("it was a false account")
    r"(?i)\b(?:it|this|that|these|her|his|their|the|such)\s+(?:(?:account|claim|story|statement|testimony|version|witness|"
    r"detail|assertion|report|allegation|description|recollection|narrative|evidence)s?\s+)?(?:(?:was|is|were|are|"
    r"had been|has been|does|did|do|could|would|cannot|can't)\s+)?(?:(?:merely|simply|manifestly|completely|totally|"
    r"just|all|entirely|actively|deliberately|clearly|obviously|knowingly|a|an)\s+)*(?:false|lie|lies|lying|untru|fabricat|incorrect|wrong|inaccurate|mistaken|fiction|"
    r"invent|implausible|baseless|nonsense|absurd|unreliab|dishonest|doubtful|questionable|(?:not|never)\s+(?:\w+\s+)?"
    r"(?:true|accurate|reliable|credible|believ|trust|confer|hold|stand|what happened))")


NARRATION = re.compile(  # B285: a sentence that only sets a person on the scene ("Nina's tone was icy", "Ruth leaned
    r"^\W*(?P<n>[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)?)(?:['’]s\s+[a-z]+\s+(?:was|is|went|grew|turned|stayed|remained)\b"
    r"|\s+(?:\w+ly\s+)?(?:leaned|leans|sighed|sighs|smiled|smiles|frowned|frowns|paused|pauses|shrugged|shrugs|"
    r"laughed|laughs|scoffed|scoffs|nodded|nods|shook|shakes|turned|turns|looked|looks|stood|stands|crossed|crosses|"
    r"folded|folds|glared|glares|snorted|snorts|hesitated|hesitates|winced|winces|bristled|bristles|rolled|rolls|"
    r"slammed|slams|tapped|taps|raised|raises|was|is|sounded|sounds|spoke|speaks|cleared|clears|met|meets)\b)"
    r"[^\"“”]{0,80}$")
OPEN_QUOTE = re.compile(r"^\s*[\"“]")


def narrated(sents: list[str]) -> list[str]:
    """B285: a narrative sentence about one person followed by an untagged quotation is that person's testimony, one
    line ('Nina's tone was icy. "Sam's testimony is a joke."')."""
    out: list[str] = []
    for s in sents:
        if (out and OPEN_QUOTE.match(s) and NARRATION.match(out[-1].replace("\x00", "."))
                and re.fullmatch(r"\s*[\"“][^\"“”]+[\"”]\W*", s)):  # the quotation carries no tag of its own
            out[-1] = out[-1].rstrip() + ". " + s.strip() if not re.search(r"[.!?:]\s*$", out[-1]) else out[-1] + " " + s
        else:
            out.append(s)
    return out


NAMED_ADD = re.compile(r"(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+(?:\w+ly\s+)?(?:added|"
                       r"emphasi[sz]ed|stressed|noted|agreed)\s+that\b")  # B320 (D6a): "..., and Y added that"
NAMED_LEAD = re.compile(rf"\b[A-Z][\w'’.-]*\s+(?:\w+ly\s+|\w+\s+){{0,2}}(?:{SPEECH}|was clear|was the one|didn['’]t miss|"
                        r"did not miss|invites|pointed out|answered|protest\w*|insisted|said so)")  # B320 (D6b)
NAMED_TAG = re.compile(rf",\s*(?:{SPEECH})\s+(?:(?:the\s+)?witness\s+)?(?:[A-Z][\w'’.-]*\s*){{1,3}}\W*$")  # B320 (D6b)


def named_second(cl: str, sep: str, nxt: str) -> str | None:
    """B320, B324: whether a first clause `cl` is the testimony of the named speaker in the clause `nxt` after `sep`,
    and where that speaker stands: "lead" when it opens `nxt` ("The witness stated that X ..., and Y added that ...";
    "It was established that X's account was false, and witness Y pointed out that ..."), "tag" when a closing tag
    names it ("..., stated Witness Y"), None otherwise. split_testimony keeps such clauses together;
    v3.guess_speaker gives the joined line to that speaker, not to "the witness" or the first name."""
    if not sep.startswith(","):
        return None
    if GENERIC_REPORT.match(cl) and NAMED_ADD.match(nxt):
        return "lead"
    if SPK_FRAMED.search(cl) or REF_HEAD.match(cl) or GENERIC_REPORT.match(cl) or not (
            re.search(r"(?<!^)\b[A-Z][\w'’-]+", cl) or re.search(r"[A-Z][\w'’-]+['’]s\b", cl)):
        return None
    if NAMED_LEAD.search(nxt):
        return "lead"
    if NAMED_TAG.search(nxt):
        return "tag"
    return None


def split_testimony(line: str) -> list[str]:
    """One testimony per item: split sentences (a paragraph of testimony) and clauses joined by "; ", ", and ",
    ", while " where the next clause starts a testimony of its own."""
    protected = ABBREV.sub(lambda m: m.group(1) + "\x00 " if m.group(1)[0].isupper() else m.group(0), line)  # "the agent." ends one
    protected = SISTER.sub(lambda m: m.group(0) if _sister(protected, m) == m.group(0) else m.group(1) + "\x00 ",
                           protected)  # B254: "Sr. Ines Torres"
    protected = COMPACT_INITIALS.sub(lambda m: m.group(1) + "\x00 ", protected)  # B262
    protected = INITIAL.sub(lambda m: m.group(1) + "\x00 ", protected)  # "S. Zafira": an initial, not a sentence end
    protected = LOWER_INITIAL.sub(lambda m: m.group(1) + "\x00 ", protected)
    protected = SUFFIX_MID.sub(lambda m: m.group(1) + "\x00 ", protected)
    protected = DOTTED_SPLIT.sub(lambda m: m.group(0)[:-1] + "\x00", protected)  # B214: "U.S. embassy", not a.m./p.m.
    protected = re.sub(r"(?<![\w.])([aApP]\.[mM])\.(?= (?:as|that|than|which|whereas|because|rather|when|according)\b)",
                       "\\1\x00", protected)  # B317: "11:45 p.m. as D'Willow said": a time before a clause that goes on
    if os.environ.get("PART_FULL_CLAIM") == "1":
        # Keep the complete-claim segmentation change in the same opt-in arm.
        protected = re.sub(r"(?<![\w.])([aApP]\.[mM])\.(?= [a-z]+[.!?]?$)", "\\1\x00", protected)
    protected = re.sub(r"\b(Co|Ltd|Inc|Bros|Corp|vs|etc)\. (?=[a-z])", "\\1\x00 ", protected)  # B295: "Still and Co. corroborated"
    out = []
    sents = narrated([x for sent in sentences(protected) for x in run_on(sent) for x in run_on_src(sent)])
    for sent in sents:
        parts = re.split(r"(;\s+|,\s+(?:and|while|whereas|but)\s+)", sent)
        cur = parts[0]
        quotes = quoted_spans(sent)
        at = len(parts[0])
        for sep, nxt in zip(parts[1::2], parts[2::2], strict=True):
            starts = nxt[:1].upper() + nxt[1:]
            inside, at = any(a < at < b for a, b in quotes), at + len(sep) + len(nxt)
            joint = sep.strip() in (",", ";") or sep.startswith(", and") or sep.startswith(";")
            if inside or (joint and (  # B140: a quotation is one testimony
                    (sep.startswith(", and") and nxt.startswith("that "))  # B141: "..., and that X was lying"
                    or (re.match(r"[a-z]+\b", nxt) and not REF_HEAD.match(nxt) and not OWN_SPEAKER.match(nxt)  # B142: "and added
                        and not re.match(r"(?i)(?:the\s+|this\s+|that\s+)?(?:witness|according to|per|as)\b", nxt))
                    or (not REPORTING.search(cur.replace("\x00", ".")) and ENDORSE.match(nxt)))):  # that ...", "and
                cur += sep + nxt  # thus X cannot be believed"; "X's account was false, and Olivia said so"
                continue
            names = [w for w in re.findall(NAME, nxt) if is_cap(w) and not stopword(w)]
            reported = rf"\b(?:that|according to|witness|testimony|statement|deposition|account|{SPEECH})\b|:|\b(?:recount|testif|affirm|assert|declar|swor|state|claim)\w*"
            testimony = bool(names) and bool(re.search(reported, nxt, re.I))
            back = re.match(r"(?:that|this|which|such|the (?:claim|assertion|statement|allegation|report|account|"
                            r"suggestion))\b(?! [A-Z])", nxt)  # "..., but that was rejected by Y" answers the clause before
            listing = sep.startswith(",") and re.search(  # B138: "A alleged that B, C, D, and E are lying": one list
                r"(?:\bthat|:)\s+(?:[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s*,\s*)+[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*$",
                cur.replace("\x00", "."))
            persons = {r for r in re.findall(r"[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*)*", " ".join(  # B309, B313: one
                w if (is_cap(w) and not stopword(w) and not TITLE_WORD.match(w.replace("\x00", "."))) else "|"  # B322: "Dr."
                for w in nxt.split())) if r}
            # person per run of names ("Professor Xavier", "Gil Marsh")
            content = (CONTENT_JOIN and sep.strip() in (",", ", and", ", but") and not REACTS.match(nxt) and re.search(rf"\b(?:{SPEECH}|allowed|admitted|conceded|"
                       r"added|noted|explained|insisted|maintained)\s+that\b", cur.replace("\x00", "."), re.I)
                       and not re.search(rf"(?i)\b(?:{SPEECH})\b|\b[a-z]+(?:ed|s)\s+(?:that|whether|if)\b|"
                                         r"\b(?:said|told|added|noted|explained|answered|replied|countered|warned)\b", nxt))  # B315: "X allowed
            # that it was not tampering, but Y had handled the evidence badly": the second clause is X's content
            cl = cur.replace("\x00", ".")  # B320: clause joins of large-puzzle templates
            held = False
            if named_second(cl, sep, nxt):  # B320 (D6a, D6b): the clause is the named speaker's after it (B324)
                held = True
            if sep.strip() == ", but" and re.search(rf",\s*(?:(?:{SPEECH})\s+(?:[A-Z][\w'’.-]*\s*){{1,3}}|"
                    rf"(?:[A-Z][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}))\s*$", cl) and not re.search(
                    r"\b[A-Z][\w'’-]+", re.sub(r",[^,]*$", "", cl)[1:]):
                held = True  # "It is not exactly contradictory, said Nolan Liora, but Aniyah Camila insists ...": the tag
            if sep.strip() == ", but" and re.search(r"\bnot\b", cl) and re.match(
                    r"(?:an?|the|merely|rather|just|only)\b", nxt) and not re.search(
                    r"\b(?:is|was|are|were|has|had|have|did|does|said|says|\w+ed)\b", nxt):
                held = True  # "... was not a gift at all, but an attempt to buy Arlo Perla's loyalty": "not X but Y"
            if sep.strip() in (", while", ", whereas") and FRONT_SOURCE.fullmatch(cl.strip()):
                held = True  # "According to witness Al-Kowalski, while Zaila was sober, ...": the source phrase only
            if sep.startswith(", and") and re.match(r"(?i)witness\s+[A-Z]", nxt) and not re.search(
                    rf"\b(?:{SPEECH}|that)\b|[\"“:]", nxt) and SPK_FRAMED.search(cl):
                held = True  # "Penny put it plainly: the account was garbled, and witness Lorelei knew it was garbled"
            if held or back or listing or content or (sep.startswith(",") and (re.match(r"what\s", nxt) or (
                    sep.strip() == ", but" and re.match(r"\W*not only\b", cur, re.I)) or (
                    re.match(r"(?:then\s+|also\s+|later\s+|even\s+)*(?:went\s+further|further)\b", nxt)) or (  # B309:
                    # "..., but then went further and said that X is lying": the speaker before goes on
                    len(persons) <= 1 and (REFER_BACK.search(nxt.replace("*", "")) or REFER_DOUBT.search(nxt))
                    and re.search(NAME, cur.replace("\x00", "."))))):  # B279: "Isla claimed to have seen it, but
                cur += sep + nxt  # Lillian stated it was a false account"; "..., and what Octavia said ... is not true"
            elif sep.startswith(";") and REF_HEAD.match(nxt):  # "...; The latter says that ...": a reference opens one
                out.append(cur)
                cur = starts
            elif speaker_of(starts.replace("\x00", "."), frozenset()) is not None or (
                testimony and (sep.strip() in (";", ", while", ", whereas") or sep.startswith(";")
                               or re.search(reported, cur, re.I))
            ):
                out.append(cur)
                cur = starts
            else:
                cur += sep + nxt
        out.append(cur)
    return [t.replace("\x00", ".").strip().rstrip(".").strip() for t in out if t.strip(" .")]


PRONOUNS = {"He", "She", "They", "It", "We", "You", "I", "His", "Her", "Their", "This", "That", "These", "Those"}


def framed_stopwords(rows: list[str]) -> set[str]:
    """Stopwords that a "Witness W" frame introduces as a speaker ("Witness Per says ..."); never a pronoun."""
    out = set()
    for ln in rows:
        m = re.match(rf"^\W*(?:the\s+)?witness\s+({NAME})\b", ln, re.I)
        w = m and m.group(1)
        if w and w in STOP and is_cap(w) and w not in PRONOUNS:
            out.add(w)
    return out


CLAIM_LINE = re.compile(  # a line that states the claim the question refers to ("this claim")
    r"^(?:the\s+)?(?:claim|statement|assertion|proposition)(?:\s+(?:in question|under (?:consideration|evaluation)|"
    r"to (?:evaluate|assess|consider)|being (?:evaluated|considered)))?\s*(?:is)?\s*:\s*[\"“]?(.+?)[\"”]?\.?$",
    re.I,
)


def question_claim(question: str) -> str | None:
    """Extract a complete proposition from a belief question, independently of testimony overlap."""
    noun = r"(?:statement|claim|assertion|proposition)"
    end = r"\s*[?.]?\s*$"
    patterns = (
        rf"\b{noun}\s+(?:that\s+)?(.+?)\s+(?:is\s+(?:true|accurate)|credible enough to be believed|"
        r"holds? up(?:\s+under\s+scrutiny)?\s+(?:as believable|to be believed)|as believable)" + end,
        rf"\b{noun}\s+(?:that\s+)?(.+?)\s+"
        r"(?:(?:(?:can|could|should|may|might|must|will|would)\s+)?be\s+"
        r"(?:(?:considered|regarded)\s+)?(?:believed|accepted|trusted|credited|trustworthy|taken)(?:\s+as\s+true)?"
        r"(?:,\s*based\s+on\b[^?]*)?|worthy of belief|trustworthy|reliable|believable|deserves? belief)" + end,
        rf"\b(?:(?:trust|confidence|belief)\s+in|rely\s+on)\s+(?:the\s+)?{noun}\s+(?:that\s+)?(.+?)" + end,
        rf"\b(?:believability|reliability|credibility)\s+of\s+(?:the\s+)?{noun}\s+(?:that\s+)?(.+?)" + end,
        r"(?:believe|believed|accept|accepted|trust|trusted|conclude|concluded|true|the case|establish|established|credit)"
        rf"\s+(?:(?:the\s+)?{noun}\s+)?that\s+(.+?)(?:\s+as\s+(?:true|believable))?" + end,
    )
    for pattern in patterns:
        m = re.search(pattern, question, re.I)
        if m:
            return m.group(1).strip()
    if not (ABOUT.match(question) or about_name(question)):
        m = re.search(r"\b(?:believe|accept|trust|credit)\s+(.+?)(?:\s+as\s+true)?" + end, question, re.I)
        if m:
            return m.group(1).strip()
    return None


ROWVERB = (rf"{SPEECH}|testified|testifies|declared|declares|recounted|recounts|mentioned|mentions|remarked|"
           r"remarks|revealed|reveals|explained|explains|added|adds|admitted|admits|confirmed|confirms|alleged|"
           r"alleges|accused|accuses|described|describes|pointed out|attested|averred|professed|told|tells|wrote|"
           r"writes|replied|answered|denied|denies|disputed|disputes|recalled|recalls|observed|observes|responded|"
           r"responds|narrated|affirmed|contended|contends|reported|noted|insisted|maintained|asserted|swears|"
    r"acknowledged|acknowledges|emphasized|emphasised|emphasises|stressed|clarified|concluded|submitted|offered|"
    r"presented|vowed|spoke|spoken|questioned|wondered|repeated|assured|persuaded|convinced|implied|countered|"
    r"protested|objected|opined|witnessed|verified|discovered|learned|overheard|saw|noticed|found|believes|believed|"
    r"knew|knows|thinks|thought|suggests|suggested|hypothesized|predicted|expected|assumes|assumed|infers|inferred|"
    r"charges|charged|maintains|cautioned|warned|warns|inform|informed|informs|reckons|reckoned|concedes|conceded|"
    r"admits|admitted|denies|denied|disputes|disputed|accuses|accused|alleges|alleged|disclosed|discloses|reveals|"
    r"revealed|mentioned|mentions|remarked|remarks|recounted|recounts|heard|hears|hear")
ROW_FRAME = re.compile(  # a row that opens a statement of its own: a capitalised name (or the role word) before a
    rf"^\W*(?:[-*•–·]|\(?\d+[.)]\]?\s*|\[[^\]]+\]\s*)?(?:[Tt]he\s+)?(?:[Ww]itness\s+)?"
    rf"[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){{0,3}}(?:,\s*\w+ly)?(?:\s+\w+){{0,2}}?\s+(?:{ROWVERB})\b"
    r"|^\W*(?:[Aa]ccording\s+to|[Pp]er\s+(?=[^\W\d_])|[Aa]s\s+per\s+|[Bb]ased\s+on|[Ii]n\s+the\s+(?:words|"
    r"view|opinion|testimony|account|statement)\s+of)\b"
    r"|^\W*[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3}['’]s\s+(?:[Tt]estimony|statement|claim|account|view|position|"
    r"story)\b"
    r"|^\W*(?:[Tt]he\s+)?[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3}\s*:\s+\S")
DANGLING = re.compile(r"(?i)\b(?:that|the|a|an|and|or|but|of|to|is|are|was|were|be|been|being|has|had|have|"
                      r"who|which|whose|whom|than|because)\W*$|,\s*$")  # words that cannot end a
# statement; not a particle or preposition ("the light was left on", "brought in"), not a pronoun or adverb that can
# ("when it comes to this", "he thinks not")

def _reads_statement(line: str) -> bool:
    """A speech frame with content introduces the line (the slotted template matches a frame)."""
    t, names = slot(line, set(), frozenset())
    if not names:
        return False
    for fr in FRAMES:
        m = fr.match(t)
        if m and m.group(2).strip():
            return True
    return False


NAMERUN = re.compile(r"(?:[Tt]he\s+)?[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*)*")
VERBISH = frozenset(  # a word that opens a predicate after a whole name ("Will is a fraudster")
    "is was are were has had have did does do will would can could should must may might shall says said claims "
    "claimed states stated testifies testified reports reported insists insisted argues argued denies denied admits "
    "admitted notes noted adds added swears swore tells told thinks thought believes believed holds held seems "
    "appears looks remains became becomes told".split())


_ATTACK_WORDS: set[str] | None = None
FUNCTION = frozenset(  # words that stand alone and that the lemma list lacks: function words and their forms
    "a i an the and or but if then than as so because since while until when where who whom whose which what why how "
    "that this these those it its they them their he she his her hers we us our you your mine me my "
    "is are was were be been being am has had have do does did done can could will would shall should must may might "
    "not no nor yes in on at by to of for from with into onto over under about after before during through without "
    "within between among against toward towards per via all any both each few more most other some such only just "
    "also even still yet too very here there again once ever never always often sometimes now "
    "went came took gave got let put saw made said told knew thought heard felt ran began brought bought wrote read "
    "won met says believes thinks holds contends affirms notes reports claims states testifies insists argues declares "
    "alleges swears suggests maintains meant sent spent lent built caught taught fought sought stood understood shook "
    "spoke broke chose drove rose fell drew grew threw blew flew ate beat became drank sang rang sank swam lay paid "
    "led fed fled shed spread cut shut hit set upset hurt burst cost cast split rid kept left were was is are am "
    "does do did done has had have having swore sworn tore worn bore borne gave given took taken spoke spoken swore "
    "forgot forgotten forgave forgiven forgone went gone did done saw seen ate eaten fell fallen grew grown knew "
    "known threw thrown drew drawn flew flown blew blown rode ridden rose risen broke broken chose chosen drove "
    "driven froze frozen stole stolen took taken shook shaken took took".split())


def _word(x: str) -> bool:
    """A lower-case word that can stand alone: a function word, an attack word of the training set, a dictionary word
    or a regular inflection of one, a contraction; a hyphenated compound whose parts are words. The common-words
    list is not used here: it holds name fragments ("abi", "gail", "int")."""
    global _ATTACK_WORDS
    from monologos.people import words  # the lexicon (en-words); people imports part, already loaded

    if _ATTACK_WORDS is None:
        _ATTACK_WORDS = {w for phrase in LEXICON for w in phrase.split()}
    x = x.lower()
    if not x:
        return False
    if "'" in x or "’" in x:
        left, _, right = re.split(r"['’]", x, maxsplit=1)[0], "", re.split(r"['’]", x, maxsplit=1)[-1]
        return _word(left) and right in ("t", "s", "d", "ll", "re", "ve", "m", "em")  # "can't", "doesn't"
    if len(x) == 1:
        return x in ("a", "i")
    if x in FUNCTION or x in _ATTACK_WORDS:
        return True
    if "-" in x:
        return all(_word(p) for p in x.split("-") if p)
    ws = words()
    stems = {x} | {x[: -len(t)] for t in ("s", "es", "ed", "d", "ing", "ly") if x.endswith(t) and len(x) - len(t) >= 2}
    stems |= {t + "e" for t in stems if x.endswith(("ed", "ing"))}
    stems |= {x[:-3] + "y" for _ in (0,) if x.endswith("ied")}  # "testified" -> "testify"
    stems |= {t[:-1] for t in stems if len(t) >= 3 and t[-1] == t[-2] and t[-1] not in "lsz"}  # "submitted"
    return bool(stems & ws)


def _fragment(w: str) -> bool:
    """A lower-case token that is no word, or a capitalised token that is neither a first name nor a dictionary
    word: the piece of a name or word cut by a line break ("uthful", "Abi", "Aubr")."""
    if not w:
        return False
    if w[:1].isupper():
        from monologos.people import is_first_name

        return not (is_first_name(w.capitalize()) or _word(w.lower()))
    return not _word(w)


def _glue(prev: str, ln: str, rows: list[str]) -> bool:
    """The break was inside a word. The last word of the row before and the first word of the row complete one word:
    a lower-case word where a side that stands alone as a word keeps the two apart ("in" + "to", "a" + "way", "on" +
    "record"), or a name that the row's opening fragment completes ("that Aubr" + "ee is ...", "Car" + "l is ..."),
    that is a first name before a predicate ("Alli" + "son is ..."), or that the testimony writes elsewhere ("that
    Opheli" + "a is ..."); a name's first half before a verb, where only the glued line reads as a statement
    ("Witness Annab" + "ell says that ..."). A predicate's opening word ("is", "was") after a whole name keeps the
    two apart ("Will" + "is a fraudster")."""
    last = re.search(r"[^\W\d_][\w'’-]*$", prev)
    first = re.match(r"(?:-|[^\W\d_])[\w'’-]*", ln)
    if not (last and first) or not (ln[:1].islower() or ln.startswith("-")):
        return False
    a, b = last.group(0), first.group(0)
    if b[:1] == "-" or a[-1:] == "-":
        return True  # "snake" + "-oil salesman", "snake-" + "oil salesman": a compound split at its hyphen
    if a[-2:].lower() == "'s" or a[-1:] == "’":
        return False  # "Jackson's" + "statement": a possessive ends a word
    if b.casefold() in VERBISH:
        following = re.match(r"\s+([\w'’-]+)", ln[first.end():])
        if not following or following.group(1).casefold() not in VERBISH:
            return False
    merged = a + b
    if len(a) == 1:
        if a.isupper():
            return not _word(b)  # "that E" + "viana is ...": a name cut after its first letter
        return a != "a" and _word(merged)  # "t" + "hat": a lone letter ends the row before
    if merged[:1].islower():
        return _word(merged) and (not _word(a) or not _word(b))
    if not _word(b):  # the row opens on a fragment that completes a name ("that Aubr" + "ee is ...")
        return True
    if (a[:1].isupper() and not _word(a) and not _reads_statement(prev + " " + ln)
            and _reads_statement(prev + ln)):
        return True
    pat = re.compile(rf"(?<![\w'’-]){re.escape(merged)}(?![\w'’-])")
    if any(pat.search(x) for x in rows if x is not ln):
        return True  # the completed name is written elsewhere
    from monologos.people import is_first_name

    if not is_first_name(merged):
        return False  # "Will" + "is a fraudster", "Lou" + "is unreliable": the row opens the name's predicate
    if b not in FUNCTION:
        return True  # "Alli" + "son is ...": a first name before a predicate
    nxt = re.match(r"\s*([\w'’-]+)", ln[first.end():])  # "that Opheli" + "a is ...", "Witness El" + "i says that
    return bool(nxt) and nxt.group(1).lower() in VERBISH  # ...": a function word that is the tail of a name; "In" +
    # "a sworn deposition" completes no name


OPENER = re.compile(r"^\W*(?:[-*•–·]|\(?\d+[.)]\]?\s*|\[[^\]]+\]\s*)?(?:[Tt]he\s+)?[Ww]itness\s+\S")
ROLE_OPEN = re.compile(r"^(?:[Tt]he\s+)?[Ww]itness\s+[^\W\d_]")
CUT_OBJECT = re.compile(rf"(?i:{ROWVERB})\s+that\s+(?:the\s+|an?\s+)?(?P<object>[^\W\d_][\w'’.-]*)$")  # "... says that
# Alli": a statement cut right after the name its clause is about
SAY = re.compile(rf"\b(?:{ROWVERB})\b", re.I)
POSSESS = re.compile(r"^\W*(?i:it|this|that)\s+(?:was|is|were|are)\s+(?:\w+ly\s+)?(?:\w+\s+){0,2}[^\W\d_][\w'’.-]*"
                     r"(?:\s+[^\W\d_][\w'’.-]*){0,2}['’][sS]\s+(?i:testimony|statement|claim|account|view|position|story|"
                     r"contention|assertion|allegation|observation|recollection|evidence|opinion|belief)\b")
NAME_VERB = re.compile(r"(?P<name>[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,2})\s+(?:\w+ly\s+)?"
                       r"(?:is|was|has|had|does|did|can|could|will|would|should|must|may|might|[a-z]+(?:ed|es|s))\b")
PRED_START = re.compile(r"^(?:is|are|was|were|be|been|being|am|has|had|have|will|would|can|could|shall|should|must|"
                        r"may|might|does|did|do|not|no|never|always|often|sometimes|probably|allegedly|a|an|the|this|"
                        r"that|these|those|his|her|their|its|my|our|your|to|of|in|at|on|by|for|from|with|into|onto|"
                        r"over|under|about|as|than|because|since|when|while|before|after|during|saw|went|came|took|"
                        r"gave|found|left|kept|made|said|told|knew|thought|heard|felt|ran|began|brought|bought|wrote|"
                        r"read|won|met|got|let|put|[a-z]+(?:ed|ing|es))\b")  # a predicate word opens a wrapped
# continuation after a whole clause


SUBJ_START = re.compile(r"^(?:this|that|these|those|the)\s+(?:\w+\s+)?(?:speaker|witnesses|people|persons|"
                         r"source|observer|testifier|deponent|defendant|claimant|prosecution|defen[cs]e|record|"
                         r"report|statement|testimony|evidence|documents|notes)\b")  # "this speaker pointed to ...",
# "the witness stated that ...": a subject phrase opens a statement
FRAME_NOUN = re.compile(r"(?:^|[\s,])(?:[^\W\d_][\w'’.-]*)(?:\s+[^\W\d_][\w'’.-]*){0,3}\s+"
                        r"(?i:gave|given|gives|offers|offered|delivered|presents|presented)\s+(?:[\w’'-]+\s+){0,3}?testimony\b")
# a capitalised name before "gave testimony" anywhere in the row ("in open court, Collins gave testimony ..."): the
# row holds a speech frame of its own


ATTRIBUTION = re.compile(rf"[,;]\s*(?i:according\s+to|as\s+per|in\s+the\s+(?:words|view|opinion)\s+of)"
                         rf"\s+(?i:witness\s+)?{NAME}(?:\s+{NAME}){{0,3}}[.!?]?$")
PASSIVE_REPORT = re.compile(rf"^\W*(?i:it\s+(?:was|is|has\s+been|had\s+been)\s+(?:\w+ly\s+)?"
                            rf"(?:{ROWVERB})\s+by)\s+{NAME}(?:\s+{NAME}){{0,3}}?\s+(?i:that)\s+\S")
NAMED_SPEECH = re.compile(rf"(?<![\w'’-])(?=(?P<subject>{NAME}(?:\s+{NAME}){{0,2}}?)\s+"
                          rf"(?:\w+ly\s+)?(?i:{ROWVERB})\b\s+\S)")
PASSIVE_SOURCE = re.compile(rf"\b(?i:was|were|is|are|has\s+been|had\s+been)\s+(?:\w+ly\s+)?"
                           rf"(?i:{ROWVERB}|[\w]+ed)\b[^.!?\n]*?\b(?i:by)\s+(?P<source>{NAME})")


def _row_frame(ln: str):
    """An opening frame has a subject and content; a passive predicate alone has neither."""
    frame = ROW_FRAME.match(ln)
    if frame and re.match(r"^\W*(?i:according\s+to|per|as\s+per)\b", ln):
        rest = ln[frame.end():].split()
        if len(rest) < 2 or rest[0] in VERBISH:
            return None
    if frame and SAY.search(frame.group(0)):
        speech = list(SAY.finditer(frame.group(0)))[-1]
        subject = re.search(rf"({NAME})\s*$", ln[:speech.start()])
        word = subject.group(1) if subject else ""
        frame = frame if (word and ln[speech.end():].strip() and (
            (word[:1].isupper() and not stopword(word))
            or word.casefold() in {"he", "she", "they", "witness", "speaker", "latter", "former"}
            or word in FRAMED)) else None
    return frame


def _own_statement(ln: str) -> bool:
    """An independent opening, report noun, finite subject, or suffix attribution."""
    if (_row_frame(ln) or POSSESS.match(ln)
            or (re.match(r"(?i)^(?:rule\s*:\s*)?(?:the\s+)?witness(?:es)?\b", ln) and rule_attack(ln))
            or SUBJ_START.match(ln) or FRAME_NOUN.search(ln) or ATTRIBUTION.search(ln) or PASSIVE_REPORT.match(ln)
            or re.match(rf"^\W*(?i:he|she|they|this witness|the witness)\s+(?:{ROWVERB})\b", ln, re.I)):
        return True
    tokens = list(re.finditer(NAME, ln))
    finite = any(token.group(0)[:1].isupper() and NAME_VERB.match(ln, token.start())
                 for token in tokens[2:10])
    if finite:
        return True
    passive = PASSIVE_SOURCE.search(ln)
    if passive and passive.group("source")[:1].isupper():
        return True
    named = any(not stopword(m.group("subject").split()[0]) and all(
        word[:1].isupper() or word in PARTICLES or word in FRAMED for word in m.group("subject").split())
                for m in NAMED_SPEECH.finditer(ln))
    return named


def complete_frame(ln: str) -> bool:
    """A report with its own attribution and content, rather than a bare content clause."""
    quoted = False
    while opening := re.match(r"^\W*?(?:\(?\d+[.)]\s*)?([\"“'‘])", ln):
        closer = {'"': '"', "“": "”", "'": "'", "‘": "’"}[opening.group(1)]
        end = ln.rfind(closer)
        if end >= opening.end() and not ln[end + 1:].strip(" ,.;:!?"):
            ln = ln[opening.end():end].strip()
            quoted = True
        else:
            break
    quote_open = re.search(r"(?:^|[\s(:,])[\"“'‘](?=[^\W\d_])", ln)
    if (ln.count('"') % 2 or "”" in ln) and not quote_open:
        return False
    if (re.match(r"(?i)^that\s+", ln) and ln.split()[0] not in FRAMED
            and not re.match(r"(?i)^that\s+(?:witness|speaker|reporter|latter|former|observer|source|person|"
                             r"man|woman|deponent|testifier)\b", ln)):
        return False
    if re.match(rf"(?i)^(?:he|she|they|(?:this|that|the)\s+(?:witness|speaker|latter|former))"
                rf"\s+(?:{ROWVERB})\s+\S", ln):
        return True
    speech = SAY.search(ln)
    if OPENER.match(ln) and speech and ln[speech.end():].strip():
        return True
    attribution = ATTRIBUTION.search(ln)
    attributed_content = bool(attribution and any(char.isalpha() for char in ln[:attribution.start()]))
    if attribution and not attributed_content:
        return False
    frame = _row_frame(ln)
    if (quoted and frame and re.search(r"['’]s\b", frame.group(0)) and not SAY.search(ln)
            and not attributed_content and not re.search(r"(?i)\bthat\b", ln[frame.end():])):
        return False
    if frame and ":" in frame.group(0) and not any(word[:1].isupper() or word in FRAMED
                                                for word in frame.group(0).rstrip(" :").split()):
        frame = None
    if frame or POSSESS.match(ln) or FRAME_NOUN.search(ln) or attributed_content or PASSIVE_REPORT.match(ln):
        return True
    if quote_open and re.search(rf"[\"”'’],?\s+(?i:{ROWVERB})\s+(?:{TITLE}\s+)?[A-Z][\w'’.-]*", ln):
        return True
    tag = re.search(rf"[,;]\s*(?i:as\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){{0,3}}\s+(?i:{ROWVERB})\W*$", ln)
    if tag and any(char.isalpha() for char in ln[:tag.start()]):
        return True
    passive = PASSIVE_SOURCE.search(ln)
    return bool((passive and passive.group("source")[:1].isupper()
                 and any(char.isalpha() for char in ln[:passive.start()])) or any(
        not stopword(m.group("subject").split()[0]) and any(
            word[:1].isupper() or word in FRAMED for word in m.group("subject").split()) and all(
            word[:1].isupper() or word in PARTICLES or word in FRAMED for word in m.group("subject").split())
        for m in NAMED_SPEECH.finditer(ln)))


def extends_name(prev: str, ln: str, rows: list[str]) -> bool:
    """A bare role/name prefix extends to a full name attested elsewhere in this puzzle."""
    if not ROLE_OPEN.match(prev) or not NAMERUN.fullmatch(prev):
        return False
    speech = SAY.search(ln)
    if not speech:
        return False
    suffix = ln[:speech.start()].strip()
    if not suffix or not NAMERUN.fullmatch(suffix):
        return False
    prefix = re.sub(r"(?i)^(?:the\s+)?witness\s+", "", prev)
    name = prefix + " " + suffix
    pattern = r"(?<![\w'’.-])" + r"\s+".join(re.escape(word) for word in name.split()) + r"(?![\w'’.-])"
    return any(re.search(pattern, row) for row in rows if row not in (prev, ln))


def extends_intro(prev: str, ln: str) -> bool:
    """A split introductory prefix takes its object before the row's report frame."""
    if re.fullmatch(r"(?i)(?:it|this|that)\s+(?:was|is|has\s+been|had\s+been)", prev):
        frame = _row_frame(ln)
        if (frame and re.search(r"['’]s\b", frame.group(0))
                and re.match(r"(?i)\s*that\b", ln[frame.end():])):
            return True
    if complete_frame(prev) or "," not in ln:
        return False
    head = ln.split(",", 1)[0].strip()
    if not head[:1].islower() or SAY.search(head):
        return False
    return bool(re.fullmatch(r"(?i)\w+ing", prev) or re.search(
        r"(?i)\b(?:by|of|at|on|in|to|under|as|for|from|during)$", prev))


def _continues(prev: str, ln: str) -> bool:
    """A row after a whole clause (the row before ends on a word that can end a statement) that is the rest of it:
    a one-word rest, an upper-case rest, or a lower-case rest that opens on a predicate word or on a fragment, or
    whose row before ends on a fragment ("... says t")."""
    words = ln.split()
    if (len(words) == 1 and ln[:1].islower() and not re.search(r"[:;,]", ln) and ln.rstrip(".!?") not in FUNCTION):
        return True  # "salesman", "building", "believed.", the rule word's "witness" after "a false"; not "18", not
        # "WITNESS", "ON" or "to" alone (the first word of the next statement in a broken layout: a function word
        # never ends a statement)
    if (2 <= len(words) <= 3 and ln.isupper() and not re.search(r"[:;,]", ln) and not OPENER.match(ln)
            and (words[0].lower() in FUNCTION or PRED_START.match(words[0].lower()))):
        return True  # "THE EVENT", "IS UNTRUSTWORTHY": the rest of a line in capitals; "DAVID CAHRACTERISED" opens one
    if ln[:1].islower():
        first = re.match(r"(?:-|[^\W\d_])[\w'’-]*", ln)
        last = re.search(r"[^\W\d_][\w'’-]*$", prev)
        return bool(PRED_START.match(ln) or (first and _fragment(first.group(0)))
                    or _fragment(last.group(0) if last else ""))
    return False


def needs_continuation(prev: str, ln: str, rows: list[str]) -> bool:
    """Require an unfinished quotation, frame, word, or complement before joining."""
    if _glue(prev, ln, rows):
        return True
    last = re.search(r"[^\W\d_]+$", prev)
    first = re.match(r"[^\W\d_]+", ln)
    if last and first and ln[:1].islower() and _word(last.group(0) + first.group(0)):
        return True
    if ((prev.count('"') % 2 and re.search(r'(?:^|[\s(:,])"[^"]*$', prev))
            or prev.count("“") > prev.count("”")):
        return True
    if re.search(r"[.!?:;\"”]$", prev):
        return False
    # A closing quotation followed by punctuation is complete. A speech verb
    # after it may still lack the postposed speaker.
    if re.search(r"[\"”]", prev):
        return bool(re.search(rf"[\"”]\s*(?i:{ROWVERB})$", prev))
    if DANGLING.search(prev):
        return True
    if re.fullmatch(r"(?i)(?:the\s+)?(?:witness|speaker|statement|testimony|claim|report|account)", prev):
        return True
    if re.search(r"(?i)\b(?:could|would|should|will|can|may|might|must|shall|do|does|did|not|never|his|her|their|"
                 r"our|your|its|own|this|these|those|very|some|any|no|as|in|under|behind|around|for)$|\w+n['’]t$", prev):
        return True
    if re.search(r"['’]s$|\b(?:he|she|they|we|I)$", prev):
        return True
    if re.search(r"(?i)\b(?:is|was|are|were|be|been|being)\s+(?:\w+ly|already|still|quite|rather|very|so)$", prev):
        return True
    if re.search(r"(?i)\b(?:by|between|with|against|into|toward|towards|from|on|at|before|after|until|during)$", prev):
        return True
    if ROLE_OPEN.match(prev) and NAMERUN.fullmatch(prev) and all(w[:1].isupper() for w in prev.split()):
        return True
    words = prev.split()
    prefix = prev.rsplit(",", 1)[-1].strip()
    from monologos.people import is_first_name

    if (prefix and NAMERUN.fullmatch(prefix) and not SAY.search(prefix)
            and all(word[:1].isupper() for word in prefix.split())
            and all(word.casefold() not in FUNCTION or word in FRAMED or is_first_name(word.capitalize())
                    for word in prefix.split())):
        return True
    if re.match(r"(?i)that\b", ln) and re.search(r"[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+\w+$", prev):
        return True
    if (ROLE_OPEN.match(prev) and len(words) >= 3 and all(w[:1].isupper() for w in words[:-1])
            and any(verb.isalpha() and verb.startswith(words[-1]) for verb in ROWVERB.split("|"))):
        return True
    cut = CUT_OBJECT.search(prev)
    if cut and cut.group("object")[:1].isupper():
        return True
    clause = re.search(r"(?i)\bthat\s+(.+)$", prev)
    if clause and SAY.search(prev[:clause.start()]):
        content = clause.group(1).split()
        if ((len(content) == 2 and content[0].casefold() in {"the", "a", "an"})
                or not any(word.casefold() in VERBISH or re.fullmatch(r"(?i)[^\W\d_]+(?:ed|es|s)", word)
                           for word in content[1:])):
            return True
        # A terminal predicate still has its object, result or manner slot
        # available; a preposition/determiner phrase can still lack its head.
        if re.search(r"(?i)\b\w+(?:ed|ing)$", clause.group(1)):
            return True
        if (re.fullmatch(r"(?i)\w+(?:es|s)", content[-1])
                and not any(word.casefold() in VERBISH or re.fullmatch(r"(?i)\w+(?:ed|es|s)", word)
                            for word in content[1:-1])):
            return True
        if re.search(r"(?i)\b(?:was|were|is|are|be|been|being)\s+(?:made|sent|left|given|taken|put|kept|held|"
                     r"brought|seen|heard|known|found)$", clause.group(1)):
            return True
        if (re.search(r"(?i)\b(?:to|of|for|with|by|from)\s+(?:a|an|the)\s+\w+$", clause.group(1))
                and len(ln.split()) == 1 and ln[:1].islower() and _word(ln.rstrip(".!?"))
                and ln.rstrip(".!?").casefold() not in FUNCTION):
            return True
    if (re.fullmatch(r"(?i)\w+ly[.!?]?", ln) and ln[:1].islower()
            and re.search(r",[^.!?]*\b\w+ing\b[^.!?]*$", prev)):
        return True
    if (re.match(r"(?i)(?:the|an?|his|her|their|its)\b", ln) and not _own_statement(ln)
            and re.search(r"(?i)\b\w+ed$", prev)):
        return True
    if re.search(r"(?i)\b\w+ed$", prev) and re.match(r"(?i)at\s+\d", ln):
        return True
    if re.search(r"(?i)\b(?:that|because|so|and|but|while|when)\s+(?:he|she|they|it|we|you|I)$", prev):
        return True
    if (re.match(r"(?i)(?:to|by|with|for)\b", ln)
            and re.search(r"(?i)\b(?:was|were|is|are|be|been|being)\s+(?:\w+\s+){0,3}"
                          r"(?:\w+ed|given|brought|taken|sent)(?:\s+in)?$", prev)):
        return True
    if re.search(rf"\b(?i:{ROWVERB})$", prev):
        return not _reads_statement(prev)
    # Training attack expressions supply complement requirements without
    # treating every lower-case next line as part of a complete assertion.
    tail = norm(prev)
    return (not any(tail.endswith(" " + phrase) for phrase in LEXICON)
            and any(tail.endswith(" " + phrase[:pos])
                    for phrase in LEXICON for pos, char in enumerate(phrase) if char == " "))


def join_wrapped(rows: list[str]) -> list[str]:
    """Join only unfinished testimony to a row without its own complete attribution.

    An open quote, incomplete frame, word fragment or pending complement must
    precede the break. An attested name may span it. `_glue` decides whether
    the restored boundary is inside a word or between words.

    The rule runs only with PART_Q_JOIN=1 (Q_JOIN); with it off every row
    passes through unjoined, as code-run2 reads them.
    """
    if not Q_JOIN:
        return rows
    out: list[str] = []
    for ln in rows:
        if out:
            prev = out[-1]
            if prev and needs_continuation(prev, ln, rows):
                continued_frame = extends_name(prev, ln, rows) or extends_intro(prev, ln)
                opener = bool(_row_frame(ln) or OPENER.match(ln)) and not continued_frame
                own = complete_frame(ln) and not continued_frame
                cut = CUT_OBJECT.search(prev)
                incomplete = (bool(ROLE_OPEN.match(prev)) and bool(NAMERUN.fullmatch(prev))
                              and all(w[:1].isupper() for w in prev.split())) or bool(
                                  cut and cut.group("object")[:1].isupper())  # "Witness Annab", "Witness Capt. Rune", "Witness Meadow says that Alli": a statement the
                # role word opened and that lacks its verb or its predicate continues in the next row, whatever
                # that row looks like alone ("A says that ...", "ell says that ...", "son is a fabulist")
                strong = bool(DANGLING.search(prev)) and not prev.endswith(",") and len(prev.split()) >= 2
                # "... says that", "... is not to be"; a lone word ("Said") is a broken piece of the row before it
                first = re.match(r"(?:-|[^\W\d_])[\w'’-]*", ln)
                last = re.search(r"[^\W\d_][\w'’-]*$", prev)
                fragment = bool(re.match(r"-[^\W\d_]", ln))  # "-oil salesman", not the list marker "- Reyna made it
                # clear ..."
                if ln[:1].islower() and first and (_fragment(first.group(0)) or _fragment(last.group(0) if last else "")):
                    # "... says t" + "hat ...", "that Abi" + "gail is ...", "the fingerpr" + "int matches": a cut
                    # piece is joined only when the two pieces complete a word or a name (a misspelt word that opens
                    # a statement of its own, "addreessing the jury, Sophia recounted ...", completes none)
                    fragment = _glue(prev, ln, rows)
                after_comma = prev.endswith(",") and not strong
                rest = not own and (after_comma or _continues(prev, ln))
                if not own and (
                        continued_frame or (incomplete and not OPENER.match(ln)) or (strong and not opener)
                        or (not opener and (fragment or rest))):
                    out[-1] = prev + ln if _glue(prev, ln, rows) else prev + " " + ln
                    continue
        out.append(ln)
    return out


def parse(prompt: str, multi: bool | None = None) -> Puzzle:
    """`multi`: the answer type given by the prompt field (binary or multi-label); None infers it from the question."""
    text = prompt.replace("\r", "")
    rows = [ln.strip() for ln in text.splitlines()]
    FRAMED.clear()
    FRAMED.update(framed_stopwords(rows))
    qi = next((i for i in range(len(rows) - 1, -1, -1) if QUESTION.match(rows[i])), None)
    if qi is None:
        qi = next((i for i in range(len(rows) - 1, -1, -1) if "?" in rows[i] and len(rows[i]) < 400
                   and re.search(r"\?(?!\s*[\"“”'‘’])", rows[i])), None)  # not a testimony paragraph that
        # quotes a question, nor a quoted rhetorical one ("Anna asked, 'How could Emory know?'")
    if qi is None:  # an imperative question ("List every witness ..."): the first line of the last paragraph
        last = max((i for i, ln in enumerate(rows) if not ln), default=-1) + 1
        qi = last if last < len(rows) else len(rows)
    question = rows[qi] if qi < len(rows) else ""
    qm = QUESTION.match(question)
    question = qm.group(1) if qm else question
    if "?" in question:  # the question sentence, without instructions after it
        q = protect_dots(question[: question.index("?") + 1])  # "Mrs. Lee", "R. Hale", "U.S.": no end (B206, B207)
        question = re.split(r"(?<=[.!:])\s+", q)[-1].replace("\x00", "")
    if multi is None:
        multi = bool(MULTI.search(question + " " + " ".join(rows[qi:])))
    full_claim = os.environ.get("PART_FULL_CLAIM") == "1"
    claim = None
    qc = re.sub(r"\b(?:statement|claim|assertion|proposition)\s+(?=(?:the|a|an|that)\b)", "", question, flags=re.I)
    # "Can statement the witness was bribed be believed?": the noun naming the claim is not part of it
    if not multi:
        if full_claim:
            cm = question_claim(question)
        else:
            cm = re.search(
                r"(?:believe|believed|accept|accepted|trust|trusted|conclude|concluded|true|the case|established|credit)"
                r"\s+that\s+(.+?)\s*\??$",
                qc,
                re.I,
            )
            cm = cm.group(1) if cm else None
        if cm:
            claim = cm
        elif re.match(r"^(?:is|are|was|were|has|have|had|did|does|do|can|could|will|would)\b", qc, re.I) and not (
            ABOUT.match(question) or about_name(question)
        ):
            claim = qc.rstrip("?").strip()
    labelled = None  # "The claim in question is: C." before "Can this claim be believed?" (B64)
    if not multi and claim is None:
        for i in range(qi - 1, -1, -1):
            lm = CLAIM_LINE.match(rows[i])
            if lm:
                labelled, claim = i, lm.group(1).rstrip(".").strip()
                break
    head = text.split("\n\n")[0] if "\n\n" in text else text[:400]
    rm = re.search(
        r"unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states)\s+(?:they|he|she|the witness|the witnesses|"
        r"a witness|it|them|this witness)\s+(?:are|is|were|was|have been|has been|had been)\s+(.+?)(?:[.;,]\s|\.$|;|\n\n|$)",
        " ".join(head.split()),
        re.I,
    )
    attack = rm.group(1).strip() if rm else None
    start = 0
    for i, ln in enumerate(rows[:qi]):
        if re.search(r"(?:facts|testimon(?:y|ies)|statements|following)\s*:\s*$", ln, re.I):
            start = i + 1
    if start == 0:  # no list header: the testimony starts after the first blank line
        start = next((i + 1 for i, ln in enumerate(rows[:qi]) if not ln), 0)
    block = [ln for i, ln in enumerate(rows[start:qi], start)
             if ln and i != labelled and not INSTRUCTION.match(ln)]
    lines = [t for ln in join_wrapped(block) for t in split_testimony(clean(ln))]
    if not lines and qi < len(rows):  # the question comes before the testimony: read the lines after its block
        after = next((i for i in range(qi + 1, len(rows)) if not rows[i]), len(rows))
        block = [ln for ln in rows[after:] if ln and not INSTRUCTION.match(ln) and not QUESTION.match(ln)]
        lines = [t for ln in join_wrapped(block) for t in split_testimony(clean(ln))]
    if attack is None:
        attack = rule_attack(head)
    if not multi and (claim is None or ((not full_claim or (cm is None and labelled is None)) and not any(
            f" {norm(claim)} " in f" {norm(ln)} "
            or ((frame := speech_frame(ln)) is not None
                and norm(frame.group('content').strip("'‘’")) == norm(claim))
            for ln in lines))):
        claim = shared_span(qc, lines) or claim
    return Puzzle(head, attack, lines, claim, multi, question)


def rule_attack(head: str) -> str | None:
    """The attack property of a rule worded without "unless ... that they are P": the phrase after the last copula or
    "as" of the exception clause ("barring testimony that they are P", "pending testimony that they are P", "unless
    testimony identifies them as P")."""
    flat = " ".join(head.split())
    m = re.search(r"\b(?:unless|barring|except|save for|until|pending|absent|without|in the absence of)\b(.*?)"
                  r"(?:\.\s|\.$|;|$)", flat, re.I)
    if not m:
        return None
    hits = list(re.finditer(r"\b(?:are|is|were|was|be|being|been|as)\s+", m.group(1), re.I))
    if not hits:
        return None
    clause, cut = m.group(1), hits[-1].end()
    neg = re.search(r"\bnot(?:\s+to)?\s+$", clause[:hits[-1].start()])  # "they are not to be believed"
    return clause[neg.start() if neg else cut:].strip(" ,") or None


def shared_span(question: str, lines: list[str]) -> str | None:
    """The longest run of the question's words (at least two) found in a testimony line: the claim of a binary
    question worded in any way ("Is it safe to believe C?", "Can statement C be believed?")."""
    q = norm(question).split()
    hay = [f" {norm(ln)} " for ln in lines]
    for n in range(len(q), 1, -1):
        for i in range(len(q) - n + 1):
            span = " ".join(q[i:i + n])
            if any(f" {span} " in h for h in hay):
                return span
    return None


def is_cap(w: str) -> bool:
    return w[0].isupper()



def role_prefix(line: str, end: int, known=()) -> bool:
    """A role introduces an adjacent name token, rather than a finite predicate."""
    nxt = re.match(rf"\s+({NAME})", line[end:])
    if not nxt:
        return False
    word = nxt.group(1)
    established = {name.split()[0].casefold() for name in known if name.split()}
    return word.casefold() in established or (word[:1].isupper() and not stopword(word))

def slot(line: str, known: set[str], keep: frozenset[str] = frozenset(),
         attack: str | None = None) -> tuple[str, list[str]]:
    """Replace witness names with slots A, B, ... in order of appearance. A name is a run of capitalised words
    (with an optional title) that is not a sentence word, an acronym or a word of the question's claim (`keep`);
    a possessive keeps its "'s" outside the slot. A run already known as a speaker is always a name."""
    names: list[str] = []
    out: list[str] = []
    pos = 0
    forced = speech_names(line, attack, known)
    if known:
        pattern = r"(?<![\w'’-])(?:" + '|'.join(map(re.escape, sorted(known, key=len, reverse=True))) + r")(?![\w'’-])"
        forced += [(m.start(), m.end(), m.group()) for m in re.finditer(pattern, line)
                   if not any(a < m.end() and m.start() < b for a, b, _ in forced)]
    forced_at = {a: (b, n) for a, b, n in forced}
    toks = [m for m in re.finditer(rf"(?<![\w’-])(?<!\w'){NAME}(?![\w'’-])", line)
            if not any(a < m.end() and m.start() < b for a, b, _ in forced)]
    toks += [re.compile(re.escape(n)).match(line, a) for a, _, n in forced]
    toks.sort(key=lambda m: m.start())
    i = 0
    while i < len(toks):
        m = toks[i]
        w = m.group(0)
        if m.start() not in forced_at and re.fullmatch(rf'(?:{SPEECH}|that)', w, re.I):
            i += 1
            continue
        if (i == 0 and w.casefold() == "witness" and len(toks) > 1
                and role_prefix(line, m.end(), known | FRAMED)):
            i += 1
            continue  # the role word that opens a line introduces the name after it; it is never part of one
        run = [m]
        if m.start() not in forced_at and is_cap(w):  # extend over "John Smith", "Dr. Smith"
            j = i + 1
            while j < len(toks) and toks[j].start() not in forced_at and re.fullmatch(r"\.? ", line[run[-1].end() : toks[j].start()]) and (
                is_cap(toks[j].group(0))
                or (toks[j].group(0) in PARTICLES and j + 1 < len(toks) and is_cap(toks[j + 1].group(0))
                    and line[toks[j].end() : toks[j + 1].start()] == " ")  # "Anna van Dijk"
            ):
                if line[run[-1].end() : toks[j].start()] == ". " and not (
                        re.fullmatch(TITLE, run[-1].group(0) + ".")
                        or (len(run[-1].group(0)) == 1 and run[-1].group(0).isupper()
                            and toks[j].group(0).casefold() != "witness" and not stopword(toks[j].group(0)))):
                    break  # "Dr. Smith"; an initial extends ("R. Hale", "A. L. Quill"), not "X. Witness H"
                run.append(toks[j])
                j += 1
        text = line[run[0].start() : run[-1].end()]
        suffix = ""
        pm = POSS.match(text)
        if pm and (pm.group(1) in known or is_cap(pm.group(1))):
            text, suffix = pm.group(1), text[len(pm.group(1)) :]
        first = text.split()[0]
        name = None
        if m.start() in forced_at or text in known:
            name = text
        elif (
            is_cap(text)
            and not stopword(first)
            and text not in keep
            and not (len(text) > 1 and text.isupper())
            and not (  # "Testifying, ..." but not "Sterling testified ..."
                run[0].start() == 0
                and len(run) == 1
                and re.search(r"(?:ed|ing)$", text)
                and len(text) > 5
                and re.match(rf"{re.escape(text)}(?:,| (?:to|about|under|before|after|with|in|on)\b)", line)
            )
        ):
            name = text
        if name is None and len(run) > 1:  # "According to Kofi": only the first word is a sentence word
            i += 1
            continue
        if name is None:
            i += 1
            continue
        if name is not None:
            name = next((n for n in known if n.casefold() == name.casefold()), name)
        if name not in names:
            names.append(name)
        k = names.index(name)
        out.append(line[pos : run[0].start()])
        out.append(("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[k] if k < 26 else name) + suffix)
        pos = run[-1].end()
        i += len(run)
    out.append(line[pos:])
    return "".join(out), names


TRAIN_ATTACKS = (  # the 41 attack words of the training set
    "a charlatan|a con artist|a deceiver|a double agent|a fabulist|a fake|a faker|a false witness|a fraud|a fraudster|"
    "a mole|a perjurer|a phony|a saboteur|a sleeper agent|a snake-oil salesman|a spy|a swindler|a traitor|a trickster|"
    "a turncoat|an impostor|deceitful|deceiving|dishonest|fabricating|lying|mendacious|not believable|not credible|"
    "not reliable|not to be believed|not to be trusted|not trustworthy|not truthful|not worthy of belief|unbelievable|"
    "unreliable|untrustworthy|untruthful|unworthy of belief"
)
LEXICON = {norm(w) for w in TRAIN_ATTACKS.split("|")}
SUPPORT = {  # properties that vouch for a witness: never an attack
    norm(w)
    for w in "honest|truthful|telling the truth|reliable|credible|trustworthy|believable|sincere|to be trusted|"
    "to be believed|a reliable witness|an honest witness|a credible witness|being truthful|being honest".split("|")
}


def read_rules(
    template: str, attack: str | None, policy: str
) -> tuple[str, str, str | None, str] | None:
    """(speaker slot, kind, target slot, content) for a slotted template, or None when the rules cannot read it.
    kind is "attack" or "statement". `policy` decides a property of a witness other than the rule's attack word:
    "lexicon" counts a training attack word as an attack and asks the model about the rest; "literal" counts only the
    rule's own attack word."""
    for fr in FRAMES:
        m = fr.match(template)
        if not m:
            continue
        speaker, content = m.group(1).upper(), m.group(2).strip().strip("\"“”'‘’").rstrip(".!").strip("\"“”'‘’")
        cm = COPULA.match(content)
        if cm:
            prop = norm(cm.group(2))
            words = {norm(attack or "")} | (LEXICON if policy == "lexicon" else set())
            if prop in words:
                return speaker, "attack", cm.group(1).upper(), content
            if prop.startswith("not ") and prop[4:] in words or "not " + prop in words or prop in SUPPORT:
                return speaker, "statement", None, content  # "B is not lying", "B is honest"
            if policy == "literal":
                return speaker, "statement", None, content
            return None
        if re.search(r"\b[B-Z]\b", content):
            return None  # mentions another witness in an unknown way
        return speaker, "statement", None, content
    return None


DENY_VERB = r"den(?:y|ies|ied|ying)|disput(?:e|es|ed|ing)|doubt(?:s|ed|ing)?|reject(?:s|ed|ing)?|refut(?:e|es|ed)"
CLAIM_NEG = r"not true|untrue|false|not the case|never happened"
NEGATED = r"(?:never|not|n't|no one|nobody|\bno\b(?! one)|cannot|could not|would not)\s+(?:\w+\s+){0,2}$"  # "never doubted",
# "would not deny", "has no doubt"
REPORTED = r"(?:the|a|an|his|her|their|another|one|some)\s+[\w\s'’-]{1,40}?"  # a reported subject: "the guard"


def embedded(prefix: str) -> bool:
    """Text before a claim that does not commit the speaker to it (claims/taxonomy.md):
    - a denial verb governs the claim ("denies that C", "says the defendant denied that C"), unless it is negated
      ("never doubted that C", "would not deny that C": double negation commits);
    - a negation governs it ("says it is not true that C", "says that it is false that C");
    - hearsay: a speech verb whose subject is another, reported party ("says the guard said that C", "heard that C").
    Endorsement ("as the guard confirmed", "agrees that C") and frames before the speech verb ("When questioned by
    the detective, A said that C") commit."""
    pre = prefix.lower().rstrip()
    gov = list(re.finditer(rf"\b(?:{DENY_VERB}|{SPEECH}|heard)\b", pre))
    if gov:
        g = gov[-1]
        tail = pre[g.end():]
        if re.fullmatch(rf"(?:{DENY_VERB})", g.group(0)):
            return not re.search(NEGATED, pre[: g.start()])
        if re.search(rf"\b(?:{CLAIM_NEG})\b", tail) and not re.search(rf"\b(?:{CLAIM_NEG})\b.*\b(?:{CLAIM_NEG})\b", tail):
            return True
        if g.group(0) == "heard":
            return True
        if len(gov) >= 2 and re.search(rf"\b(?:{SPEECH})\b\s+(?:that\s+)?{REPORTED}\s+(?:{SPEECH})\s*(?:that)?\s*$", pre):
            return True
    if re.search(ANTECEDENT, pre) or re.search(DOCUMENT, pre):  # B122
        return True
    return bool(re.search(rf"(?:^|\b(?:that|says|said)\s+)it\s+is\s+(?:{CLAIM_NEG})\s+that\s*$", pre))


# B122 (claims/taxonomy.md K10, K11, K12, K15 and disjunction): a question, a condition, one side of an "or", a claim
# taken back, or a document's report states the claim without committing the speaker to it
ANTECEDENT = (r"\b(?:whether|if|supposing|assuming|provided|unless|either|in case|on the (?:hypothesis|assumption|"
              r"supposition) that)\s*$")  # "asked whether C", "says that if C, ...", "either C or D"
DOCUMENT = (r"(?:\bread\s+in\s+(?:the|a|an)\s+[\w-]+|\b(?:file|files|record|records|report|logbook|ledger|"
            r"document|article|log|minutes|notes|entry)\s+(?:\w+\s+)?(?:shows?|showed|states?|stated|says|said|"
            r"indicates?|indicated|reads?|records?|recorded|contains?|contained|details?|detailed|proclaim\w*|"
            r"confirms?|confirmed|lists?|listed)(?:\s+(?:the|that|following|entry|of))*|\b(?:it|this) (?:is|was) on record)"
            r"\s*(?:that)?\s*:?\s*$")  # "stated on record that C" is a formal assertion, not a document
DISJUNCT = re.compile(r"^\s*(?:or\b(?!\s+(?:thereabouts|so\b|rather|similar|something like))|unless\b)")
RETRACT = re.compile(r"\b(?:withdr[ae]w|withdraw(?:s|n|ing)?|retract\w*|recant\w*|took (?:it |that )?back|"
                     r"corrected (?:that|it|the record|the statement|themselves|himself|herself))\b")


def claim_pattern(claim: str | None) -> re.Pattern | None:
    """The claim's words in order, articles and "that" skipped, over text as _light leaves it."""
    nc = norm(re.sub(r"[()\[\]]", " ", claim or "")).split()  # B215: "(a tall man)"
    if not nc:
        return None
    return re.compile(r"(?<!\w)" + r"(?:\s+(?:the|a|an|that))*\s+".join(map(re.escape, nc)) + r"(?!\w)")  # B215: "50%"


def _light(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"“”.,;:!?()\[\]]+", " ", text.lower().replace("’", "'")))


def mentions_claim(lines: list[str], claim: str | None) -> bool:
    """Some line contains the claim word for word, whatever frames it (a denial and hearsay included)."""
    pat = claim_pattern(claim)
    return pat is not None and any(pat.search(_light(ln)) for ln in lines)


NONCOMMIT = {  # B264: claim frames that do not commit the speaker (runs/claimforms dev, fixes.md: hedges, reported
    # sources other than the speaker's own words, negated speech or belief, counterfactuals, requests to confirm)
    'hedge_frame': re.compile("\\b(?:suspects?\\s+that|suspected\\s+that|(?:not|n't|never)\\s+(?:entirely\\s+|fully\\s+|quite\\s+|completely\\s+|totally\\s+)?(?:sure|certain|convinced|positive)|inclined\\s+to\\s+(?:think|believe)|tends?\\s+to\\s+(?:think|believe)|lean(?:s|ed)?\\s+towards?(?:\\s+the\\s+view)?|half[- ](?:believes?|believed|remembers?|remembered|thinks?|thought)|vaguely\\s+(?:thinks?|thought|remembers?|remembered|recalls?|recalled|believes?|believed)|(?:guess|guesses|guessed|imagines?|imagined|supposes?|supposed|speculated?|speculates|surmised?)|(?:has|had)\\s+(?:a\\s+)?(?:hunch|feeling|suspicion)|thinks?\\s+it\\s+(?:likely|possible|probable))\\b[^.]*$"),
    'reported_source': re.compile("\\b(?:(?:told|informed|assured|advised|notified)\\s+by\\s+[\\w\\s'-]{1,40}|according\\s+to\\s+(?:the|a|an|his|her|their)\\s+[\\w\\s'-]{1,40}|as\\s+(?:the|a|an)?\\s*[\\w\\s'-]{1,40}\\s+put\\s+it|(?:account|version|story|report)\\s+(?:has\\s+it|claims?|holds|states?)|by\\s+[\\w\\s-]{1,40}'s\\s+(?:reckoning|account)|(?:recalls?|recalled|remembers?|remembered|heard)\\s+(?:the|a|an|his|her)\\s+[\\w\\s'-]{1,40}\\s+(?:saying|mentioning|remarking|stating|claiming|say|telling))\\b[^.]*$"),
    'negated_speech_or_belief': re.compile("\\b(?:never|not|n't)\\s+(?:\\w+\\s+)?(?:said|say|claimed|claim|stated|state|asserted|assert|maintained|alleged|believe|believes|believed|think|thinks|thought|know|knows|knew)\\b(?![^.]*\\b(?:false|untrue|not\\s+true|not\\s+the\\s+case)\\b)[^.]*$|\\b(?:cannot|can't|could\\s+not|couldn't)\\s+say\\b[^.]*$"),
    'counterfactual_frame': re.compile('(?:\\b(?:if|unless|supposing|assuming|provided)\\s+it\\s+(?:were|was|had\\s+been|is)\\s+(?:true|the\\s+case)\\s+that|\\bhad\\s+it\\s+been\\s+(?:true|the\\s+case)\\s+that|\\bonly\\s+if|\\bin\\s+case|\\bprovided(?:\\s+that)?)\\s*$'),
    'confirm_request': re.compile('\\b(?:asked|asks|requested|requests|urged)\\b[^.]{0,60}\\b(?:to\\s+)?(?:confirm|verify|check)\\s+(?:that|whether|if)?\\s*$|\\b(?:would|could|can|will)\\s+(?:you|the\\s+\\w+|they)\\s+(?:confirm|show|verify)\\s+(?:that)?\\s*$'),
}
RETRACT_AFTER = re.compile('\\b(?:takes?\\s+(?:it|that|this|the\\s+\\w+)?\\s*back|took\\s+(?:it|that|this|the\\s+\\w+)?\\s*back|no\\s+longer|(?:was|had\\s+been|been)\\s+mistaken|misremember\\w*|unsa(?:y|id))\\b')  # B264: "C, though she no longer believes it", "... was mistaken"


def commits_to(line: str, claim: str | None) -> bool:
    """The line commits its speaker to the claim: some clause of it (split at sentence ends and at ", ") contains the
    claim, and the words before it in that clause are not ones that `embedded` rejects. Matching skips articles and
    "that" (as `norm` does), but `embedded` sees the clause with them, since its patterns end on "that"."""
    framed = speech_names(line)
    if (framed and framed[0][2].casefold().startswith('the ')
            and not (claim and framed[0][2].casefold() in claim.casefold())):
        a, b, _ = framed[0]
        line = line[:a] + 'A' + line[b:]
    pat = claim_pattern(claim)
    if pat is None:
        return False
    whole = _light(line)
    for seps in (r"(?<=[.;!?\]])\s+|,\s+", r"(?<=[.;!?\]])\s+"):  # B205: no clause holds it whole: try sentences
        seen = False
        for clause in [c.replace("\x00", "") for c in re.split(seps, protect_dots(line))]:  # B214: "Mrs. Lee", "p.m."
            light = _light(clause)
            m = pat.search(light)
            if m:
                seen = True
                prefix = re.sub(r"(?:\s+(?:the|a|an))+\s*$", "", " " + light[: m.start()]).strip()
                if embedded(prefix) or DISJUNCT.match(light[m.end():]) or any(
                        rx.search(prefix) for rx in NONCOMMIT.values()):
                    continue
                w = pat.search(whole)  # the rest of the line, past the clause: "C, then withdrew it"
                if w and (RETRACT.search(whole[w.end():]) or RETRACT_AFTER.search(whole[w.end():])):
                    continue
                return True
        if seen:
            return False
    return False


def asserts_claim(content: str, p: Puzzle) -> bool:
    """The statement is the question's claim: equal to the parsed claim, or (when the question wraps it in other
    words) a statement of two or more words that the question contains. A reader may return the whole sentence as
    content ("It was A who maintained that C"), so the part after its last "that" or colon is tried too."""
    tail = re.split(r"\b(?:that|:)\s+", content)[-1]
    head = content[: len(content) - len(tail)]
    cands = [content] if embedded(head) else [content, tail]  # "the defendant denied that C" does not assert C
    for c in dict.fromkeys(cands):
        if re.search(r"\b[B-Z]\b", c):
            continue  # about another witness
        if p.claim is not None and same_claim(c, p.claim):
            return True
        n = norm(c)
        if not p.multi and len(n.split()) >= 2 and f" {n} " in f" {norm(p.question)} ":
            return True
    return False


def fill(content: str, names: list[str]) -> str:
    """The content with slot letters B, C, ... replaced by their names ("the parcel was sent to Berlin")."""
    idx = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return re.sub(r"\b[B-Z]\b", lambda m: names[idx.index(m.group(0))] if idx.index(m.group(0)) < len(names) else m.group(0), content)


def learn_frame(template: str, reading: tuple[str, str, str | None, str]) -> str | None:
    """The frame before the content ("In court, A declared that ") when the model's content ends the template."""
    spk, _, _, content = reading
    c = content.strip().rstrip(".")
    if spk != "A" or not c or not template.lower().endswith(c.lower()):
        return None
    prefix = template[: len(template) - len(c)]
    if re.findall(r"\b[A-Z]\b", prefix) != ["A"] or not prefix.endswith((" ", ", ")):
        return None
    return prefix


def same_claim(content: str, claim: str) -> bool:
    """Equal statements, also when the question inverts them ("is the train late" ~ "the train is late")."""
    a, b = norm(content), norm(claim)
    return a == b or sorted(a.split()) == sorted(b.split())


SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": "string"},
        "kind": {"type": "string", "enum": ["attack", "statement"]},
        "target": {"type": ["string", "null"]},
        "content": {"type": "string"},
    },
    "required": ["speaker", "kind", "target", "content"],
}

PROMPT = """You read one sentence from a puzzle about witness testimony. Witness names are replaced by capital letters \
(A, B, C, ...). In the puzzle a witness is believed unless believable testimony casts doubt on them.

Sentence: "{template}"

Return JSON with:
- "speaker": the letter of the witness who gives this testimony;
- "kind": "attack" if what the speaker says casts doubt on whether another witness, or that witness's testimony, \
can be believed or relied on, in any wording (lying, dishonest, unreliable, a fraud, mistaken, their account should \
not be accepted or taken at face value, be cautious about their words); "statement" for anything else: claims about \
events, neutral remarks about a witness (where they were, what they look like), and statements that a witness is \
honest or can be trusted;
- "target": the letter of the witness the attack is about, otherwise null;
- "content": what the speaker asserts, as a plain sentence, keeping the letters.

Examples: "A says that B lied to the police" -> attack, target B. "A says that nobody should rely on B's story" -> \
attack, target B. "A says that B was at the station" -> statement. "A says that B is not lying" -> statement. \
"A says that the train was late" -> statement."""


PROMPT2 = """A sentence from a puzzle about witness testimony; witness names are capital letters (A, B, C, ...).

Sentence: "{template}"

First restate it in the form "<letter> says that <statement>". Then decide: does the statement cast doubt on whether \
another witness, or that witness's testimony, can be believed or relied on (an attack on that witness), or is it any \
other statement? Remarks about where a witness was or what they did, and statements that a witness is honest, are not \
attacks.
Return JSON: {{"restated": ..., "speaker": letter, "kind": "attack" or "statement", "target": letter or null, \
"content": the statement}}."""
SCHEMA2 = {
    "type": "object",
    "properties": {"restated": {"type": "string"}} | SCHEMA["properties"],
    "required": ["restated", *SCHEMA["required"]],
}
STATS: Counter = Counter()


YES_NO = """A sentence from witness testimony in a puzzle; witnesses are capital letters.

Sentence: "{template}"

Question: does witness {s}'s testimony express doubt that witness {t}, or what {t} says, can be believed or relied \
on? Saying that {t} is honest, is not lying or tells the truth is not doubt. Saying where {t} was, what {t} did or \
what {t} looks like is not doubt. Return JSON {{"answer": "yes" or "no"}}."""
YES_NO_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
                 "required": ["answer"]}


def read_model(template: str, model: str, second: bool = False) -> tuple[str, str, str | None, str]:
    """One reading. `model` may carry a variant: "M@restate" (the restate-first prompt) or "M@yn" (the JSON reading
    gives speaker and content; one yes/no question per other witness decides attack and target)."""
    from toolkit.lib import llm

    model, _, variant = model.partition("@")
    second = second or variant == "restate"
    prompt, schema = (PROMPT2, SCHEMA2) if second else (PROMPT, SCHEMA)
    r = llm.ask_json("ollama", prompt.format(template=template), "argpart-template", schema=schema, model=model,
                     timeout=600)
    kind = "attack" if r.get("kind") == "attack" else "statement"
    tgt = str(r.get("target") or "").strip().upper() or None
    spk = str(r.get("speaker") or "A").strip().upper()
    content = str(r.get("content") or "")
    if variant == "yn":
        kind, tgt = "statement", None
        for other in sorted(set(re.findall(r"\b[A-Z]\b", template)) - {spk}):
            a = llm.ask_json("ollama", YES_NO.format(template=template, s=spk, t=other), "argpart-yn",
                             schema=YES_NO_SCHEMA, model=model, timeout=600)
            if a.get("answer") == "yes":
                kind, tgt = "attack", other
                break
    return spk, kind, tgt if kind == "attack" else None, content


def read_template(template: str, model: str) -> tuple[str, str, str | None, str]:
    """One reader, or several separated by commas. Two ("M1,M2"): agreement on speaker, kind and target stands,
    otherwise M1 reads again with the restate-first prompt and the majority decides (M1 when all differ). Three or
    more: the majority of all readings (the first reader on a tie)."""
    specs = model.split(",")
    readings = [read_model(template, m) for m in specs[:2]]
    if len(specs) == 1:
        return readings[0]
    if len(specs) == 2:
        r1, r2 = readings
        if r1[:3] == r2[:3]:
            STATS["agree"] += 1
            return r1
        r3 = read_model(template, specs[0], second=True)
        STATS["disagree"] += 1
        if r3[:3] == r2[:3]:
            STATS["second reader wins"] += 1
            return r2[:3] + (r1[3] if r1[1] == r2[1] == "statement" else r2[3],)
        return r1
    readings += [read_model(template, m) for m in specs[2:]]
    votes = Counter(r[:3] for r in readings)
    top, n = votes.most_common(1)[0]
    STATS["unanimous" if n == len(readings) else "split"] += 1
    if n == 1:
        return readings[0]
    return next(r for r in readings if r[:3] == top)


def speaker_of(line: str, keep: frozenset[str], known=frozenset()) -> str | None:
    """The speaker's name if a known frame introduces the line."""
    t, names = slot(line, set(known), keep)
    for fr in FRAMES:
        m = fr.match(t)
        if m and len(m.group(1)) == 1:
            k = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(m.group(1).upper())
            return names[k] if k < len(names) else None
    return None


def guess_attack(lines: list[str], known: set[str], keep: frozenset[str]) -> str | None:
    """The attack property when the rule cannot be parsed: the property most often said of a named witness."""
    props: Counter = Counter()
    for ln in lines:
        t, _ = slot(ln, known, keep)
        for fr in FRAMES:
            m = fr.match(t)
            if m:
                cm = COPULA.match(m.group(2).strip())
                if cm:
                    props[norm(cm.group(2))] += 1
                break
    return props.most_common(1)[0][0] if props else None


def claim_keep(claim: str | None, lines: list[str]) -> frozenset[str]:
    """The claim's capitalised words, which are no names in testimony ("the trip to Paris"), less the words of any
    name a speaker frame introduces: "Witness Ann says ..." keeps Ann a person when the claim is "Ann was at home"."""
    keep = frozenset(w for w in re.findall(NAME, claim or "") if is_cap(w))
    if not keep:
        return keep
    spk = {w for ln in lines for w in (speaker_of(ln, frozenset()) or "").split()}
    return keep - spk


def build(
    p: Puzzle,
    mode: str,
    model: str,
    memo: dict,
    policy: str = "lexicon",
    witnesses: list[str] | None = None,
    rebut: bool = False,
) -> Graph:
    """The attack graph. `witnesses`, when the data lists them, are names from the start."""
    g = Graph()
    keep = claim_keep(p.claim, p.lines) - set(witnesses or [])
    introduced = established_speech_names(p.lines, witnesses, p.attack)
    expanded = []
    for line in p.lines:
        frame = speech_frame(line)
        if frame and frame.re in (PASSIVE_SPEECH, TRAILING_SPEECH, JOINT_SPEECH):
            spans = speech_names(line, known=introduced)
            expanded.extend(name+' says that '+speech_content(frame) for _, _, name in spans)
        else:
            expanded.append(line)
    p = Puzzle(p.rule, p.attack, expanded, p.claim, p.multi, p.question)
    for ln in p.lines:
        spk = speaker_of(ln, keep, introduced)
        if not spk and (framed := speech_names(ln, known=introduced)):
            spk = framed[0][2]
        if spk:
            spk = next((n for n in witnesses or [] if n.casefold() == spk.casefold()), spk)
        if spk and spk.casefold() not in {n.casefold() for n in g.speakers}:
            g.speakers.append(spk)
    known = set(g.speakers) | set(witnesses or [])
    keep = keep - known
    attack = p.attack or guess_attack(p.lines, known, keep)
    idx = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def name(letter: str | None, names: list[str]) -> str | None:
        k = idx.find(letter.strip().upper()) if letter and len(letter.strip()) == 1 else -1
        return names[k] if 0 <= k < len(names) else None

    for ln in p.lines:
        template, names = slot(ln, known, keep, attack)
        if not names:
            continue
        got = read_rules(template, attack, policy)
        direct = speech_frame(ln)
        framed = speech_names(ln, known=known)
        modifiers = (ln[framed[0][1]:direct.end('name')].strip()
                     if direct and direct.re is DIRECT_SPEECH and framed else '')
        from monologos import polarity
        uncertain_modifiers = bool(modifiers and polarity.UNSURE.search(modifiers))
        if (got is None and modifiers and not uncertain_modifiers
                and all(speech_modifier(word) for word in modifiers.split())):
            # The shared name span identified these adverbs outside the speaker.
            # Preserve the reporting verb/content and use the existing finite-frame reader.
            finite = ln[:framed[0][1]] + ln[direct.end('name'):]
            template, names = slot(finite, known, keep, attack)
            got = read_rules(template, attack, policy)
        query_target = name(got[2], names) if got and got[1] == 'attack' else None
        unnamed_fact = (query_target is not None and query_target.split()[0].casefold() in {'the', 'a', 'an'}
                        and query_target.casefold() not in {n.casefold() for n in known})
        if (direct and framed and not uncertain_modifiers and p.claim and norm(direct.group('content')) == norm(p.claim)
                and (got is None or got[1] == 'statement' or unnamed_fact)):
            # A claim may itself mention a noun also used as somebody's name.
            # Its original content is authoritative; placeholder letters lose that text.
            names = [next((n for n in known if n.casefold() == framed[0][2].casefold()), framed[0][2])]
            got = ('A', 'statement', None, direct.group('content'))
        if got is None and mode == "rules":
            g.unread.append(ln)
            continue
        if got is None:
            frames = memo.setdefault(("frames",), set())
            prefix = next((f for f in sorted(frames, key=len, reverse=True) if template.startswith(f)), None)
            if prefix is not None:  # a frame read before: only the content is new
                template = "A says that " + template[len(prefix) :]
                got = read_rules(template, attack, policy)
        if got is None:
            if template not in memo:
                memo[template] = read_template(template, model)
                learned = learn_frame(template, memo[template])
                if learned and learned != "A says that ":
                    memo[("frames",)].add(learned)
            got = memo[template]
        spk, kind, tgt, content = got
        speaker = name(spk, names) or (spk if spk in names else names[0])
        if speaker not in g.speakers:
            g.speakers.append(speaker)
        target = name(tgt, names) or (tgt if tgt in names else None)
        if kind == "attack" and target:  # a self-accusation is a self-attack: never believed
            g.attacks.add((speaker, target))
        elif kind == "statement":
            g.statements.append((speaker, fill(re.split(r"\b(?:that|:)\s+", content)[-1], names)))
            if asserts_claim(fill(content, names), p):
                g.claimers.add(speaker)
    if rebut:
        g.attacks |= rebuttals(g.statements)
    return g


NEGATION = re.compile(r"\b(?:not|n't|never|no longer)\b|^it is (?:false|untrue|not true) that\b", re.I)


def rebuttals(statements: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """`--rebut`: a statement that negates another witness's statement attacks that witness ("the train is not late"
    against "the train is late"); the negated statement is the attacker."""
    def base(c: str) -> str:
        c = re.sub(r"^it is (?:false|untrue|not true) that\s+", "", c, flags=re.I)
        return norm(re.sub(r"\b(?:not|n't|never|no longer)\b", " ", c, flags=re.I))

    out = set()
    for a, ca in statements:
        if not NEGATION.search(ca):
            continue
        for b, cb in statements:
            if a != b and not NEGATION.search(cb) and base(ca) == norm(cb) and len(norm(cb).split()) >= 2:
                out.add((a, b))
    return out


def grounded(args: set[str], attacks: set[tuple[str, str]]) -> set[str]:
    acc: set[str] = set()
    rej: set[str] = set()
    changed = True
    while changed:
        changed = False
        for a in args - acc - rej:
            atk = {x for x, y in attacks if y == a}
            if atk <= rej:
                acc.add(a)
                changed = True
            elif atk & acc:
                rej.add(a)
                changed = True
    return acc


ABOUT = re.compile(  # a binary question about a witness, not a statement: "Can Alice be believed?"
    r"^(?:(?:can|could|should|may) (?:we |one )?(?:believe|trust) (?:the )?(?:witness )?(?P<a>.+?)"
    r"|(?:can|could|should|may|is) (?:the )?(?:witness )?(?P<b>.+?) (?:be )?"
    r"(?:believed|trusted|believable|credible|trustworthy|reliable)"
    r"|is (?:the )?(?:witness )?(?P<c>.+?) an? (?:believable|credible|trustworthy|reliable|honest) (?:witness|source|person))"
    r"\s*\??$",
    re.I,
)


_CRED = (r"(?:believed|trusted|believable|credible|trustworthy|reliable|dependable|honest|truthful|"
         r"relied\s+(?:up)?on|depended\s+(?:up)?on|taken\s+at\s+(?:their|his|her|its)\s+word|"
         r"(?:considered|regarded\s+as|accepted\s+as)\s+(?:an?\s+)?(?:credible|reliable|trustworthy|believable|truthful|"
         r"honest)(?:\s+(?:witness|source|person))?)(?:\s+for\s+[\w\s]+?)?(?:\s+at\s+all)?")
_GOOD = r"(?:believable|credible|trustworthy|reliable|dependable|honest|truthful|good)"
_MODAL = r"(?:can|could|should|must|might|would|shall|may|will)"
_SUBJ = (r"(?:the\s+(?:testimony|word|account|statements?|evidence)\s+of\s+)?(?:the\s+)?(?:witness\s+)?"
         r"(?P<n>[^\W\d_].*?)")
_JUDGE = r"(?:we|one|you|the\s+(?:court|jury|tribunal|panel|judge|reader))"
_TRUST = r"(?:believe|trust|credit|rely\s+(?:up)?on|depend\s+(?:up)?on)"
_FIT = r"(?:proper|permissible|advisable|wise|reasonable|safe|right|sensible)"
ABOUT_MORE = [re.compile(x, re.I) for x in (  # B124: the open models' wordings of a question about one witness
    rf"^{_MODAL}\s+{_SUBJ}\s+(?:really\s+|still\s+)?be\s+{_CRED}$",
    rf"^ought\s+{_SUBJ}\s+to\s+be\s+{_CRED}$",
    rf"^is\s+{_SUBJ}\s+(?:to\s+be\s+{_CRED}|{_GOOD}|an?\s+(?:{_GOOD}\s+)?(?:witness|source|person)(?:\s+(?:who|whose\s+"
    rf"(?:statements?|testimony|account|word))\s+(?:can|could|should|may|is\s+to)\s+be\s+{_CRED})?)$",
    rf"^(?:does|do|did)\s+{_SUBJ}\s+(?:tell|speak)\s+the\s+truth$",
    rf"^(?:does|do|did)\s+{_SUBJ}\s+deserve\s+to\s+be\s+{_CRED}$",
    rf"^(?:{_MODAL}|do|does)\s+{_JUDGE}\s+(?:really\s+)?{_TRUST}\s+{_SUBJ}$",
    rf"^(?:is|would)\s+it\s+(?:be\s+)?{_FIT}\s+that\s+{_SUBJ}\s+(?:should\s+)?be\s+{_CRED}$",
    rf"^(?:is|would)\s+it\s+(?:be\s+)?{_FIT}\s+to\s+{_TRUST}\s+{_SUBJ}$",
    rf"^is\s+there\s+(?:any\s+|good\s+)?reason\s+to\s+{_TRUST}\s+{_SUBJ}$",
)]
_ABOUT_TAIL = re.compile(  # a qualifying clause after the question proper: "..., even though ...", "... simply because"
    r"(?:\s*,\s*|\s+)(?:even\s+though|although|though|given(?:\s+that)?|despite|provided(?:\s+that)?|considering|"
    r"simply\s+because|because|since|when|while|or\s+(?:does|do|did|is|are|was|should|can|could|would|has|have))\b.*$",
    re.I)


def about_name(question: str) -> str | None:
    """The witness a binary question asks about ("Can Alice be believed?", "Is Alice a believable witness?")."""
    q = question.strip()
    m = ABOUT.match(q)
    n = _about_witness(next(g for g in m.groups() if g)) if m else None
    if n is None:  # B124: other wordings, without a qualifying clause after the question proper
        core = _ABOUT_TAIL.sub("", q.rstrip("?").strip()).strip()
        m = next((x for r in ABOUT_MORE if (x := r.match(core))), None)
        n = _about_witness(m.group("n")) if m and m.group("n")[:1].isupper() else None
    return n


def _about_witness(n: str) -> str | None:
    """The name a question about a witness names, or None when the phrase is a claim or a clause."""
    n = n.strip()
    if re.match(r"(?i)(?:that|it|this|the|claim|statement|account|testimony|story|assertion)\b", n) or " that " in n:
        return None  # a claim ("Is the claim that ... credible?"), not a witness
    bare = re.sub(r"['’]s\s+(?:testimony|statement|claims?|account|word|story|evidence|version)$", "", n, flags=re.I)
    if len(bare.split()) > 1 and any(w[:1].islower() and w.lower() not in PARTICLES for w in bare.split()):
        return None  # "can we believe Ann was at home?": a claim without "that", not the witness Ann
    return n

def answer(
    prompt: str,
    mode: str = "hybrid",
    model: str = MODEL,
    memo: dict | None = None,
    policy: str = "lexicon",
    witnesses: list[str] | None = None,
    rebut: bool = False,
    multi: bool | None = None,
) -> tuple[object, Graph]:
    p = parse(prompt, multi)
    g = build(p, mode, model, {} if memo is None else memo, policy, witnesses, rebut)
    args = set(g.speakers) | {x for e in g.attacks for x in e}
    believed = grounded(args, g.attacks) & set(g.speakers)
    if p.multi:
        return sorted(believed), g
    who = about_name(p.question)  # "Can Alice be believed?", "Is Alice a believable witness?"
    if who and who in args and not g.claimers:
        return ("yes" if who in believed else "no"), g
    return ("yes" if g.claimers & believed else "no"), g


def run(
    rows: list[dict], mode: str, model: str, policy: str = "lexicon", trace: list | None = None, rebut: bool = False
) -> list[dict]:
    """Predictions; `trace` collects each item's graphs (speakers, attacks, claimers) for error analysis."""
    memo: dict = {}
    out = []
    for r in rows:
        pred: dict = {"id": r["id"]}
        graphs = {}
        if "binary_prompt" in r:
            pred["binary"], graphs["binary"] = answer(r["binary_prompt"], mode, model, memo, policy, r.get("witnesses"), rebut,
                                                         multi=False)
        if "multi_label_prompt" in r:
            pred["multi_label"], graphs["multi"] = answer(
                r["multi_label_prompt"], mode, model, memo, policy, r.get("witnesses"), rebut, multi=True
            )
        if trace is not None:
            trace.append({"id": r["id"]} | {
                k: {"speakers": sorted(g.speakers), "attacks": sorted(g.attacks), "claimers": sorted(g.claimers),
                    "unread": g.unread} for k, g in graphs.items()
            })
        out.append(pred)
    frames = memo.pop(("frames",), set())
    print(f"templates read by the model: {len(memo)}; frames learned: {len(frames)}; {dict(STATS)}", file=sys.stderr)
    return out


def score(rows: list[dict], preds: list[dict]) -> dict:
    by = {p["id"]: p for p in preds}
    tp = Counter()
    nb = nm = okb = okm = 0
    f1s = []
    for r in rows:
        p = by.get(r["id"], {})
        if "binary" in r:
            nb += 1
            okb += p.get("binary") == r["binary"]
            tp[(r["binary"], p.get("binary"))] += 1
        if "multi_label" in r:
            nm += 1
            gold = {x.lower() for x in r["multi_label"]}
            got = {x.lower() for x in p.get("multi_label", [])}
            okm += gold == got
            inter = len(gold & got)
            f1s.append(1.0 if not gold and not got else (2 * inter / (len(gold) + len(got)) if gold or got else 0))
    f = []
    for c in ("yes", "no"):
        t = tp[(c, c)]
        fp = sum(v for (g, q), v in tp.items() if q == c and g != c)
        fn = sum(v for (g, q), v in tp.items() if g == c and q != c)
        f.append(2 * t / (2 * t + fp + fn) if t else 0.0)
    return {
        "binary_acc": round(okb / nb, 4) if nb else None,
        "binary_macro_f1": round(sum(f) / 2, 4) if nb else None,
        "multi_exact": round(okm / nm, 4) if nm else None,
        "multi_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "n": len(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("data", type=Path)
    ap.add_argument("--mode", choices=["rules", "hybrid"], default="hybrid")
    ap.add_argument("--model", default=READER, help="reader spec: MODEL[@variant], comma-separated for a vote")
    ap.add_argument("--attacks", choices=["lexicon", "literal"], default="lexicon")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--trace", type=Path, help="write each item's graphs here")
    ap.add_argument("--rebut", action="store_true", help="a statement negating another witness's statement attacks them")
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.data.open()]
    trace: list | None = [] if a.trace else None
    preds = run(rows, a.mode, a.model, a.attacks, trace, a.rebut)
    if a.trace and trace is not None:
        a.trace.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trace))
    ids = [p["id"] for p in preds]
    assert ids == [r["id"] for r in rows] and len(set(ids)) == len(ids), "ids must match the input, once each"
    for p in preds:
        assert p.get("binary") in ("yes", "no") and isinstance(p.get("multi_label"), list), p["id"]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds))
    if a.cmd == "eval":
        res = score(rows, preds)
        print(json.dumps(res))
        try:
            import ledger
        except Exception as e:  # a code copy without ledger.py, or a broken one: the eval goes on
            print("results: " + " ".join(f"{type(e).__name__}: {e}".split()), file=sys.stderr)
        else:
            ledger.record_part(__file__, a, res)


if __name__ == "__main__":
    main()
