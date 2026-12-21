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

    python -m monologos.rules_reader eval DATA.jsonl [--mode rules|hybrid] [--attacks lexicon|literal]
    python -m monologos.rules_reader predict TEST.jsonl --out RUN.jsonl [--mode ...]

`--mode rules` never calls a model; `hybrid` (default) calls it only for templates the rules cannot read.
`--attacks lexicon` (default) counts any training attack word as an attack and asks the model about other properties
of a witness; `literal` counts only the rule's own attack word. Model calls go through monologos.llm (family
`ollama`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from monologos.speech_patterns import (  # noqa: F401  (re-exported: rules_reader.X stays valid)
    ABBREV,
    ABBREV_NAMES,
    ADVERB_MOD,
    COMPACT_INITIALS,
    COPULA,
    DETERMINERS,
    DIRECT_SPEECH,
    DOTTED,
    DOTTED_SPLIT,
    ENDORSE,
    FINITE_VERB,
    FRAMES,
    FRONT_SOURCE,
    GENERIC_REPORT,
    INITIAL,
    INLINE_LABEL,
    INSTRUCTION,
    JOINT_SPEECH,
    LIST_NAME,
    LOWER_INITIAL,
    MODEL,
    MULTI,
    NAME,
    NARRATION,
    NOT_END,
    NOT_NAME_CHAR,
    OPEN_QUOTE,
    OWN_SPEAKER,
    PAIR_LIST_CUE,
    PAIR_ROLE,
    PAIR_ROSTER,
    PAIR_SLOT_BEFORE,
    PAIR_SRC_FRAME,
    PARTICLE_ALT,
    PARTICLES,
    PASSIVE_SPEECH,
    PLURAL,
    POSS,
    QUESTION,
    QUOTE_TAG,
    REACTS,
    READER,
    REF_HEAD,
    REFER_BACK,
    REFER_DOUBT,
    REPORTING,
    RUN_ON_SRC,
    RUN_ON_SRC_CUE,
    SISTER,
    SOURCE_LIST_TAIL,
    SPEECH,
    SPEECH_BASE,
    SPEECH_FRAME,
    SPEECH_MODIFIER,
    SPK_FRAMED,
    STOP,
    SUFFIX_MID,
    TITLE,
    TITLE_WORD,
    TRAILING_SPEECH,
    TURN,
    UNICODE_NAME_DOT,
    Graph,
    Puzzle,
    _dangling_complement,
    _rel_subject,
    _sister,
    established_speech_names,
    lexwords_speech,
    norm,
    quoted_spans,
    report_subject_gap,
    run_on,
    sentences,
    speech_content,
    speech_frame,
    speech_modifier,
    speech_names,
    unframe,
)


def comma_candidates(line: str):
    """Complete candidate spans around each comma, including overlapping pairs."""
    # Supported titles and initials ("R. Smith", "Sr. Smith") carry the shared name-punctuation mask (\x00 for
    # their dot), so discovery reads the same names as the boundary checks and tokenizers.
    dotted = r"[^\W\d_][\w'’-]*\x00\s+"
    left = re.compile(rf"(?:{TITLE}\s+|{dotted})*[A-Z][\w'’-]*(?:\s+(?:[A-Z][\w'’-]*|{PARTICLE_ALT}))*$")
    right = re.compile(rf" (?:{dotted})*[A-Z][\w'’-]*(?: (?:{dotted})*[A-Z][\w'’-]*)*(?![\w'’-])")
    masked = protect_name_dots(line)
    for comma in re.finditer(",", line):
        # The left name holds only word characters, apostrophes, hyphens, masked dots and spaces, so its
        # search starts after the last other character (the same leftmost match, linear instead of quadratic).
        cut = max((m.end() for m in NOT_NAME_CHAR.finditer(masked, 0, comma.start())), default=0)
        x = left.search(masked, cut, comma.start())
        y = right.match(masked, comma.end())
        if not x or not y:
            continue
        a = x.start()
        words = list(re.finditer(r"\S+", x[0]))
        while words and stopword(words[0][0]):
            words.pop(0)
        if not words:
            continue
        a += words[0].start()
        yield a, y.end(), line[a : comma.start()], line[comma.end() : y.end()].strip()


def comma_source(line: str, end: int):
    """An unfinished source frame; abbreviation dots do not end its scope.

    A reporting verb immediately before a name already opens its content, even
    without 'that'. A source following a preposition still needs a clause comma.
    """
    protected = protect_name_dots(line)
    source = PAIR_SRC_FRAME.search(protected[:end])
    title = TITLE_WORD.pattern.removesuffix("$")
    if source and re.fullmatch(
        rf"(?:{SPEECH})\s+(?:(?:that|the|witness|{title}|{ABBREV_NAMES}|Sr|[A-Z])"
        r"(?:\x00|\.)?\s+)*",
        source[0],
        re.I,
    ):
        return None
    return source


def comma_name_spans(line: str, pairs: frozenset[str], *, roster: bool = False):
    """Match complete confirmed names; preserve this occurrence's clause/list commas."""
    matches = []
    for pair in sorted(pairs, key=len, reverse=True):
        pattern = re.compile(r"(?<![\w'’-])" + re.escape(pair) + r"(?![\w'’-])", re.I)
        matches.extend((m.start(), m.end()) for m in pattern.finditer(line))
    accepted = []
    for a, b in sorted(set(matches)):
        if accepted and a < accepted[-1][1]:
            continue
        if not roster:
            before, after = line[:a], line[b:]
            # A source frame ends at its comma unless the complete name is itself
            # followed by the source/clause delimiter.
            source = comma_source(line, a)
            if (
                source
                and not re.search(r"(?i)\bthat\b|,", source[0])
                and (not re.match(r"\s*,", after) or SOURCE_LIST_TAIL.match(after))
            ):
                # A following comma alone does not close a compound source: when it opens a list that
                # a plural predicate completes, the given-name half is the list's first conjunct.
                continue
            if re.match(rf"\s*{PLURAL}\b", after):
                # A plural predicate belongs to the entire list, regardless of
                # whether the preceding conjunct was a simple or compound name.
                conjunction = re.search(r"\s+(?:and|or|nor|&)\s*$", before)
                head = before[: conjunction.start()].rstrip() if conjunction else ""
                ordinary = re.search(rf"{LIST_NAME}$", head)
                if not conjunction or not (
                    any(d == len(head) for _, d in accepted) or ordinary and not stopword(ordinary[0].split()[-1])
                ):
                    continue
        accepted.append((a, b))
    return accepted


def name_pairs(lines: list[str], extra=()) -> frozenset[str]:
    """The "Surname, Given" comma pairs the text uses as one name in a speaker or target slot, as casefolded "X, Y":
    the word before the pair is the role word or "that" (a speaker head or a "says that" target), with no source frame
    ("According to witness X, ...") before it; no list cue follows the pair, so a list comma ("B, C and D are liars")
    stays a list; both halves may contain multiple words; given-name words are not roles, titles or possessives;
    an appositive ("Smith, the baker, says") is no pair. The
    pair is confirmed by a roster or witness list (`extra`), another distinct line using it in a slot, or a naming
    convention corroborated by different slot pairs on different lines with no separately named components.
    Repetition on one line is not independent confirmation. Answers keep the surface form the text uses."""
    pairs = {n.casefold() for n in extra if isinstance(n, str) and ", " in n}
    slot_occ: dict[str, set[str]] = {}
    roster_occ: dict[str, set[str]] = {}
    seen_occ: dict[str, set[str]] = {}  # every line holding the candidate verbatim, in any position
    for ln in lines:
        for a, b, x, y in comma_candidates(ln):
            pair = ln[a:b].casefold()
            seen_occ.setdefault(pair, set()).add(ln)
            if PAIR_ROSTER.match(ln):
                roster_occ.setdefault(pair, set()).add(ln)
                continue
            before = ln[:a]
            if not PAIR_SLOT_BEFORE.search(before):
                continue
            if re.search(r"(?i)witness\s+$", before) and comma_source(ln, a):
                continue  # "According to witness X, Y ...": the comma separates the source from its clause
            if PAIR_LIST_CUE.match(ln, b):
                continue
            if re.search(r"['’][sS]$", y) or any(PAIR_ROLE.match(w) or stopword(w) for w in y.split()) or stopword(x):
                continue
            if re.match(r"\s*[A-Z]", ln[b:]):
                continue  # another name follows at once: a list or appositive, not one name
            slot_occ.setdefault(pair, set()).add(ln)
    for p, occurrences in slot_occ.items():
        if len(occurrences | roster_occ.get(p, set())) >= 2:
            pairs.add(p)
    # Multiple independent slot pairs establish a puzzle-wide naming convention; a slot pair repeated verbatim on
    # another line (a list conjunct there) is corroborated the same way. Either extends only to pairs whose
    # components are never named alone.
    convention = len(slot_occ) >= 2 and len(set().union(*slot_occ.values())) >= 2
    repeated = [p for p in slot_occ if len(seen_occ.get(p, set()) | slot_occ[p]) >= 2]
    if convention or repeated:
        outside = set()
        for ln in lines:
            masked = ln
            for a, b, _, _ in reversed(list(comma_candidates(ln))):
                masked = masked[:a] + " " * (b - a) + masked[b:]
            outside.update(w.casefold() for w in re.findall(r"[A-Z][\w'’-]*", masked))
        for p in slot_occ if convention else repeated:
            if not outside.intersection(p.split(", ")):
                pairs.add(p)
    return frozenset(pairs)


FRAMED: set[str] = set()  # stopwords this puzzle uses as names (set by parse)


def stopword(w: str) -> bool:
    """A sentence word, never a name, unless this puzzle frames it as a speaker (\"Witness Per says ...\")."""
    return w in STOP and w not in FRAMED


# "a.m." / "p.m." ends a sentence also before a lower-case word ("10:00 a.m. under oath, Matthew affirmed ...": garbling)


def protect_name_dots(text: str) -> str:
    """Mask supported name punctuation without changing offsets or sentence ends."""
    t = ABBREV.sub(lambda m: m[0].replace(".", "\x00") if m[1][0].isupper() else m[0], text)
    t = SISTER.sub(lambda m: m[0] if _sister(t, m) == m[0] else m[0].replace(".", "\x00"), t)
    for pattern in (COMPACT_INITIALS, INITIAL, LOWER_INITIAL, SUFFIX_MID):
        t = pattern.sub(lambda m: m[0].replace(".", "\x00"), t)

    def unicode_dot(m):
        prefix, following = m[1], m[2]
        # Keep the established ASCII sentence-boundary exceptions. The span
        # reader also accepts Unicode initials and capitalised/caseless names.
        first = following[0]
        if prefix.isascii() and first.isascii():
            return m[0]
        if not (first.isupper() or first.isalpha() and not first.islower()):
            return m[0]
        initial = len(prefix) == 1 and prefix.isupper() and not stopword(following) and not stopword(following.title())
        title = prefix[0].isupper() and (re.fullmatch(ABBREV_NAMES, prefix, re.I) or prefix == "Sr")
        if not (initial or title) or prefix == "Sr" and _sister(t, m) == m[0]:
            return m[0]
        return m[0].replace(".", "\x00")

    return UNICODE_NAME_DOT.sub(unicode_dot, t)


def protect_dots(text: str) -> str:
    """Dots that end no sentence marked with \\x00 after them: titles ("Mrs. Lee"), initials ("R. Hale",
    "H. F. Olwen"), name suffixes ("Mallory Sr. be"), dotted abbreviations ("U.S. embassy", "9 p.m. sharp")."""
    t = protect_name_dots(text).replace("\x00", ".\x00")
    t = re.sub(r"\b(Sr|Jr|St|Esq)\. (?=[a-z])", lambda m: m.group(1) + ".\x00 ", t)
    return DOTTED.sub(lambda m: m.group(0) + "\x00", t)


def unknown_lower(line: str) -> bool:
    """The line opens with a lower-case word that is no dictionary word, no sentence word and no first name: the
    capital clean() would add is the only evidence of a name, so the word keeps its case (a nonsense
    distractor line is not read as a witness)."""
    m = re.match(r"[^\W\d_]+(?![\w'’-])", line)
    if not m or not m.group(0).islower():
        return False
    from monologos import people

    w = m.group(0)
    return not (people.dict_word(w) or stopword(w.capitalize()) or people.is_first_name(w.capitalize()))


def clean(line: str, frames: bool = False) -> str:
    """A testimony line without list markers and markdown emphasis; `frames` (this reader only, never pipeline) also
    strips statement labels and undoes speaker frames, so pipeline's input stays as it was."""
    if frames:
        line = re.sub(r"^\s*>\s*", "", line)  # a blockquote mark
    line = re.sub(r"^\s*(?:[-*•–·]|\(?\d+[.)]|\(?[a-z][.)])\s+", "", line)
    if frames:
        line = INLINE_LABEL.sub("", unframe(line, trail=False))
    line = re.sub(  # "Next, Bob said ...", "In addition, ..."
        r"^(?:next|additionally|similarly|likewise|separately|lastly|finally|also|then|later|meanwhile|moreover|"
        r"furthermore|however|in addition|in turn|afterwards|subsequently|first|second|third|fourth|fifth|"
        r"on the other hand|by contrast|in contrast),?\s+(?=[^\W\d_])",
        "",
        line,
        flags=re.I,
    )
    if not speech_names(line) and not unknown_lower(line):
        line = line[:1].upper() + line[1:]
    return re.sub(r"(\*\*|__|(?<!\w)\*(?=\w)|(?<=\w)\*(?!\w))", "", line).strip()


def _ends_clause(text: str) -> bool:  # the text ends with a clause-final word: a stopword, a verb form or a particle;
    # a dangling determiner ("Bo is the") or a modifier chain after a determiner ("the very retired") is no clause end
    w = re.search(r"([\w'’-]+)\s*$", text)
    if not w:
        return False
    last = w.group(1)
    if last.lower() in DETERMINERS:
        return False
    if re.fullmatch(r"(?i)\w+(?:ed|ly|ing)", last):
        for prev in re.finditer(r"([\w'’-]+)", text[: w.start()]):
            pw = prev.group(1).lower()
            if pw in DETERMINERS:
                return False  # "the retired", "the very retired": no head noun or verb, so no clause
            if not ADVERB_MOD.fullmatch(pw):
                break
    return bool(
        stopword(last.capitalize())
        or re.fullmatch(r"(?i)\w+(?:ed|ly|ing)", last)
        or re.fullmatch(r"(?i)on|off|up|down|out|over|through|again", last)
    )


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
            sf = SPEECH_FRAME.search(body[: v.start()])
            if sf and not any(not ADVERB_MOD.fullmatch(w) for w in body[sf.end() : v.start()].split()):
                return False  # "the man Bo said was honest": a determiner-initial clause whose report has no
                # subject between the speech verb and the finite verb is a relative clause with a gap; "the
                # witness said Dee was honest" has that subject, so it is an independent clause of its own
        return not _dangling_complement(body[v.end() :].strip())  # clause with a gap, no independent clause
    return _ends_clause(body)


def _first_part_complete(before: str, sep: str) -> bool:
    """A split between two statements needs the first part to parse on its own as a complete statement: with a
    reporting frame, the clause after the frame must be complete (a complementizer plus a clause, or a clause right
    after the verb); without one, a comma separator or a clause-final word."""
    frames = list(SPEECH_FRAME.finditer(before))
    if not frames:
        return "," in sep or _ends_clause(before)
    rest = before[frames[-1].end() :]
    cm = re.match(r"\s*(?:that|whether|if)\b", rest, re.I)
    return _complete_clause(rest[cm.end() :] if cm else rest)


def run_on_src(sent: str) -> list[str]:
    """The same for a named source after a lost stop: "... could not be counted on witness O'Jorja observed, ..."."""
    out, cur = [], sent
    while True:
        q = quoted_spans(cur)  # a quotation is one testimony ('"Mila first mentioned they called ..."')

        def _completed_clause(m: re.Match) -> bool:  # a split needs both parts to parse on their own as complete
            sep, before, after = (
                cur[m.start() : m.end()],
                cur[: m.start()],
                cur[m.end() :],
            )  # statements, each with its own
            if re.match(r"(?i)according\s+to\b", after):  # speech frame and a complete clause
                am = re.match(
                    r"(?i)according\s+to\s+(?:witness\s+)?(?-i:[A-Z])[\w'’.-]*(?:\s+(?-i:[A-Z])[\w'’.-]*){0,2},", after
                )
                if not am:
                    return False
                rest = after[am.end() :]  # a trailing attribution attaches to the clause before it whatever follows
                if re.match(
                    r"(?i)\s*(?:who|whom|whose|which|that|as|when|while|because|since|although|though|if|"
                    r"unless|until|before|after|once|despite|even)\b",
                    rest,
                ):
                    return False  # the name: a relative or subordinate clause ("according to Cy, who saw him lie",
                return _complete_clause(rest)  # "until he speaks"); only a complete clause of its own ("according
                # to Willow, the bus was full") starts a second testimony
            if re.match(r"(?i)(?:the\s+)?witness\s+", after) and report_subject_gap(after):
                return False  # a subject gap continues the preceding noun phrase
            return _first_part_complete(before, sep)  # "counted on witness ...", "(473) The witness ...",
            # "discussion, witness ..."; not "the retired witness Bo claimed ..." or "Amy says the man, witness ...":
            # the first part is no complete statement on its own

        m = next(
            (
                m
                for m in RUN_ON_SRC.finditer(cur)
                if (
                    len(cur[: m.start()].split()) >= 6
                    or ("," in cur[m.start() : m.end()] and re.search(rf"(?i)\b(?:{SPEECH})\b", cur[: m.start()]))
                )
                # a comma after a short first statement ("Amy says Bo lied, witness Cy said ...")
                # also opens a second source, when the words before the comma hold a speech verb
                and RUN_ON_SRC_CUE.search(cur[: m.start()])
                and not re.match(
                    r"(?i)^\W*(?:though|although|even\s+though|while|whilst|whereas|when|despite|"
                    r"in\s+spite\s+of|because|since|given|if|unless|as\b|after|before)\b",
                    cur,
                )
                and not NOT_END.search(cur[: m.start()])
                and not re.search(
                    r"(?i)\b(?:statements?|accounts?|testimon(?:y|ies)|evidence|claims?|depositions?|"
                    r"versions?|words?|reports?)\s+of\s*$",
                    cur[: m.start()],
                )  # "the statement of
                # witness Detective Nina revealed ...": content, not a second source
                and not any(a < m.start() < b for a, b in q)
                and _completed_clause(m)
            ),
            None,
        )
        if not m:
            return [*out, cur]
        out.append(cur[: m.start()])
        cur = cur[m.end() :]


CONTENT_JOIN = os.environ.get("PART_CONTENT_JOIN", "1") != "0"  # off with PART_CONTENT_JOIN=0
# wrapped-line joining (join_wrapped, the pipeline prepare join condition): off by default, on with PART_Q_JOIN=1;
# it is not yet loss-free on the generated sets
Q_JOIN = os.environ.get("PART_Q_JOIN") == "1"


def turn_of(sent: str) -> str | None:
    """The person a turn sentence gives the floor to ("Selah spoke last." -> "Selah"), or None."""
    m = TURN.match(sent.replace("\x00", "."))
    if not m or not all(is_cap(w) and not stopword(w) for w in m.group("n").split()):
        return None
    return m.group("n")


def frameless(sent: str) -> bool:
    """A sentence with no speaker of its own: no speech verb, no speech frame, no quotation, not a turn."""
    t = sent.replace("\x00", ".").strip()
    return bool(
        t[:1]
        and is_cap(t[:1])
        and not OPEN_QUOTE.match(t)
        and not re.search(r"[\"“”]", t)
        and not re.search(rf"\b(?:{SPEECH}|according\s+to)\b", t, re.I)
        and not re.match(r"(?i)\W*(?:the\s+)?witness(?:es)?\s+(?-i:[A-Z])", t)
        and speech_frame(t) is None
        and speaker_of(t, frozenset()) is None
        and turn_of(t) is None
    )


def narrated(sents: list[str]) -> list[str]:
    """A narrative sentence about one person followed by an untagged quotation is that person's testimony, one
    line ('Nina's tone was icy. "Sam's testimony is a joke."'). Likewise a sentence that only gives one person
    the floor ("Selah spoke last.") followed by a sentence with no speaker of its own ("Piotr is suspicious."): the
    content is what that person said, one line."""
    out: list[str] = []
    for s in sents:
        if (
            out
            and OPEN_QUOTE.match(s)
            and NARRATION.match(out[-1].replace("\x00", "."))
            and re.fullmatch(r"\s*[\"“][^\"“”]+[\"”]\W*", s)
        ):  # the quotation carries no tag of its own
            out[-1] = (
                out[-1].rstrip() + ". " + s.strip() if not re.search(r"[.!?:]\s*$", out[-1]) else out[-1] + " " + s
            )
        elif out and turn_of(out[-1]) and frameless(s):
            out[-1] = out[-1].rstrip() + (" " if re.search(r"[.!?:]\s*$", out[-1]) else ". ") + s.strip()
        else:
            out.append(s)
    return out


NAMED_ADD = re.compile(
    r"(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+(?:\w+ly\s+)?(?:added|"
    r"emphasi[sz]ed|stressed|noted|agreed)\s+that\b"
)  # "..., and Y added that"
NAMED_LEAD = re.compile(
    rf"\b[A-Z][\w'’.-]*\s+(?:\w+ly\s+|\w+\s+){{0,2}}(?:{SPEECH}|was clear|was the one|didn['’]t miss|"
    r"did not miss|invites|pointed out|answered|protest\w*|insisted|said so)"
)
NAMED_TAG = re.compile(rf",\s*(?:{SPEECH})\s+(?:(?:the\s+)?witness\s+)?(?:[A-Z][\w'’.-]*\s*){{1,3}}\W*$")


def named_second(cl: str, sep: str, nxt: str) -> str | None:
    """Whether a first clause `cl` is the testimony of the named speaker in the clause `nxt` after `sep`,
    and where that speaker stands: "lead" when it opens `nxt` ("The witness stated that X ..., and Y added that ...";
    "It was established that X's account was false, and witness Y pointed out that ..."), "tag" when a closing tag
    names it ("..., stated Witness Y"), None otherwise. split_testimony keeps such clauses together;
    pipeline.guess_speaker gives the joined line to that speaker, not to "the witness" or the first name."""
    if not sep.startswith(","):
        return None
    if GENERIC_REPORT.match(cl) and NAMED_ADD.match(nxt):
        return "lead"
    if (
        SPK_FRAMED.search(cl)
        or REF_HEAD.match(cl)
        or GENERIC_REPORT.match(cl)
        or not (re.search(r"(?<!^)\b[A-Z][\w'’-]+", cl) or re.search(r"[A-Z][\w'’-]+['’]s\b", cl))
    ):
        return None
    if NAMED_LEAD.search(nxt):
        return "lead"
    if NAMED_TAG.search(nxt):
        return "tag"
    return None


def split_testimony(line: str) -> list[str]:
    """One testimony per item: split sentences (a paragraph of testimony) and clauses joined by "; ", ", and ",
    ", while " where the next clause starts a testimony of its own."""
    protected = protect_name_dots(line)
    protected = DOTTED_SPLIT.sub(lambda m: m.group(0)[:-1] + "\x00", protected)  # "U.S. embassy", not a.m./p.m.
    protected = re.sub(
        r"(?<![\w.])([aApP]\.[mM])\.(?= (?:as|that|than|which|whereas|because|rather|when|according)\b)",
        "\\1\x00",
        protected,
    )  # "11:45 p.m. as D'Willow said": a time before a clause that goes on
    if os.environ.get("PART_FULL_CLAIM") == "1":
        # Keep the complete-claim segmentation change in the same opt-in arm.
        protected = re.sub(r"(?<![\w.])([aApP]\.[mM])\.(?= [a-z]+[.!?]?$)", "\\1\x00", protected)
    protected = re.sub(
        r"\b(Co|Ltd|Inc|Bros|Corp|vs|etc)\. (?=[a-z])", "\\1\x00 ", protected
    )  # "Still and Co. corroborated"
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
            if inside or (
                joint
                and (  # a quotation is one testimony
                    (sep.startswith(", and") and nxt.startswith("that "))  # "..., and that X was lying"
                    or (
                        re.match(r"[a-z]+\b", nxt)
                        and not REF_HEAD.match(nxt)
                        and not OWN_SPEAKER.match(nxt)  # "and added
                        and not re.match(r"(?i)(?:the\s+|this\s+|that\s+)?(?:witness|according to|per|as)\b", nxt)
                    )
                    or (not REPORTING.search(cur.replace("\x00", ".")) and ENDORSE.match(nxt))
                )
            ):  # that ...", "and
                cur += sep + nxt  # thus X cannot be believed"; "X's account was false, and Olivia said so"
                continue
            names = [w for w in re.findall(NAME, nxt) if is_cap(w) and not stopword(w)]
            reported = rf"\b(?:that|according to|witness|testimony|statement|deposition|account|{SPEECH})\b|:|\b(?:recount|testif|affirm|assert|declar|swor|state|claim)\w*"
            testimony = bool(names) and bool(re.search(reported, nxt, re.I))
            back = re.match(
                r"(?:that|this|which|such|the (?:claim|assertion|statement|allegation|report|account|"
                r"suggestion))\b(?! [A-Z])",
                nxt,
            )  # "..., but that was rejected by Y" answers the clause before
            listing = sep.startswith(",") and re.search(  # "A alleged that B, C, D, and E are lying": one list
                r"(?:\bthat|:)\s+(?:[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s*,\s*)+[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*$",
                cur.replace("\x00", "."),
            )
            persons = {
                r
                for r in re.findall(
                    r"[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*)*",
                    " ".join(  # one
                        w
                        if (is_cap(w) and not stopword(w) and not TITLE_WORD.match(w.replace("\x00", ".")))
                        else "|"  # "Dr."
                        for w in nxt.split()
                    ),
                )
                if r
            }
            # person per run of names ("Professor Xavier", "Gil Marsh")
            content = (
                CONTENT_JOIN
                and sep.strip() in (",", ", and", ", but")
                and not REACTS.match(nxt)
                and re.search(
                    rf"\b(?:{SPEECH}|allowed|admitted|conceded|"
                    r"added|noted|explained|insisted|maintained)\s+that\b",
                    cur.replace("\x00", "."),
                    re.I,
                )
                and not re.search(
                    rf"(?i)\b(?:{SPEECH})\b|\b[a-z]+(?:ed|s)\s+(?:that|whether|if)\b|"
                    r"\b(?:said|told|added|noted|explained|answered|replied|countered|warned)\b",
                    nxt,
                )
            )  # "X allowed
            # that it was not tampering, but Y had handled the evidence badly": the second clause is X's content
            cl = cur.replace("\x00", ".")  # clause joins of large-puzzle templates
            held = False
            if named_second(cl, sep, nxt):  # the clause is the named speaker's after it
                held = True
            if (
                sep.strip() == ", but"
                and re.search(
                    rf",\s*(?:(?:{SPEECH})\s+(?:[A-Z][\w'’.-]*\s*){{1,3}}|"
                    rf"(?:[A-Z][\w'’.-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{SPEECH}))\s*$",
                    cl,
                )
                and not re.search(r"\b[A-Z][\w'’-]+", re.sub(r",[^,]*$", "", cl)[1:])
            ):
                held = (
                    True  # "It is not exactly contradictory, said Nolan Liora, but Aniyah Camila insists ...": the tag
                )
            if (
                sep.strip() == ", but"
                and re.search(r"\bnot\b", cl)
                and re.match(r"(?:an?|the|merely|rather|just|only)\b", nxt)
                and not re.search(r"\b(?:is|was|are|were|has|had|have|did|does|said|says|\w+ed)\b", nxt)
            ):
                held = True  # "... was not a gift at all, but an attempt to buy Arlo Perla's loyalty": "not X but Y"
            if sep.strip() in (", while", ", whereas") and FRONT_SOURCE.fullmatch(cl.strip()):
                held = True  # "According to witness Al-Kowalski, while Zaila was sober, ...": the source phrase only
            if (
                sep.startswith(", and")
                and re.match(r"(?i)witness\s+[A-Z]", nxt)
                and not re.search(rf"\b(?:{SPEECH}|that)\b|[\"“:]", nxt)
                and SPK_FRAMED.search(cl)
            ):
                held = True  # "Penny put it plainly: the account was garbled, and witness Lorelei knew it was garbled"
            if (
                held
                or back
                or listing
                or content
                or (
                    sep.startswith(",")
                    and (
                        re.match(r"what\s", nxt)
                        or (sep.strip() == ", but" and re.match(r"\W*not only\b", cur, re.I))
                        or (re.match(r"(?:then\s+|also\s+|later\s+|even\s+)*(?:went\s+further|further)\b", nxt))
                        or (
                            # "..., but then went further and said that X is lying": the speaker before goes on
                            len(persons) <= 1
                            and (REFER_BACK.search(nxt.replace("*", "")) or REFER_DOUBT.search(nxt))
                            and re.search(NAME, cur.replace("\x00", "."))
                        )
                    )
                )
            ):  # "Isla claimed to have seen it, but
                cur += sep + nxt  # Lillian stated it was a false account"; "..., and what Octavia said ... is not true"
            elif sep.startswith(";") and REF_HEAD.match(nxt):  # "...; The latter says that ...": a reference opens one
                out.append(cur)
                cur = starts
            elif speaker_of(starts.replace("\x00", "."), frozenset()) is not None or (
                testimony
                and (
                    sep.strip() in (";", ", while", ", whereas")
                    or sep.startswith(";")
                    or re.search(reported, cur, re.I)
                )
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


ROWVERB = (
    rf"{SPEECH}|testified|testifies|declared|declares|recounted|recounts|mentioned|mentions|remarked|"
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
    r"revealed|mentioned|mentions|remarked|remarks|recounted|recounts|heard|hears|hear"
)
ROW_FRAME = re.compile(  # a row that opens a statement of its own: a capitalised name (or the role word) before a
    rf"^\W*(?:[-*•–·]|\(?\d+[.)]\]?\s*|\[[^\]]+\]\s*)?(?:[Tt]he\s+)?(?:[Ww]itness\s+)?"
    rf"[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){{0,3}}(?:,\s*\w+ly)?(?:\s+\w+){{0,2}}?\s+(?:{ROWVERB})\b"
    r"|^\W*(?:[Aa]ccording\s+to|[Pp]er\s+(?=[^\W\d_])|[Aa]s\s+per\s+|[Bb]ased\s+on|[Ii]n\s+the\s+(?:words|"
    r"view|opinion|testimony|account|statement)\s+of)\b"
    r"|^\W*[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3}['’]s\s+(?:[Tt]estimony|statement|claim|account|view|position|"
    r"story)\b"
    r"|^\W*(?:[Tt]he\s+)?[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,3}\s*:\s+\S"
)
DANGLING = re.compile(
    r"(?i)\b(?:that|the|a|an|and|or|but|of|to|is|are|was|were|be|been|being|has|had|have|"
    r"who|which|whose|whom|than|because)\W*$|,\s*$"
)  # words that cannot end a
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
    "appears looks remains became becomes told".split()
)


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
    "driven froze frozen stole stolen took taken shook shaken took took".split()
)


def _word(x: str) -> bool:
    """A lower-case word that can stand alone: a function word, an attack word of the training set, a dictionary word
    or a regular inflection of one, a contraction; a hyphenated compound whose parts are words. The common-words
    list is not used here: it holds name fragments ("abi", "gail", "int")."""
    global _ATTACK_WORDS
    from monologos.people import words  # the lexicon (en-words); a lazy import: people imports this module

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
        following = re.match(r"\s+([\w'’-]+)", ln[first.end() :])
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
    if a[:1].isupper() and not _word(a) and not _reads_statement(prev + " " + ln) and _reads_statement(prev + ln):
        return True
    pat = re.compile(rf"(?<![\w'’-]){re.escape(merged)}(?![\w'’-])")
    if any(pat.search(x) for x in rows if x is not ln):
        return True  # the completed name is written elsewhere
    from monologos.people import is_first_name

    if not is_first_name(merged):
        return False  # "Will" + "is a fraudster", "Lou" + "is unreliable": the row opens the name's predicate
    if b not in FUNCTION:
        return True  # "Alli" + "son is ...": a first name before a predicate
    nxt = re.match(r"\s*([\w'’-]+)", ln[first.end() :])  # "that Opheli" + "a is ...", "Witness El" + "i says that
    return bool(nxt) and nxt.group(1).lower() in VERBISH  # ...": a function word that is the tail of a name; "In" +
    # "a sworn deposition" completes no name


OPENER = re.compile(r"^\W*(?:[-*•–·]|\(?\d+[.)]\]?\s*|\[[^\]]+\]\s*)?(?:[Tt]he\s+)?[Ww]itness\s+\S")
ROLE_OPEN = re.compile(r"^(?:[Tt]he\s+)?[Ww]itness\s+[^\W\d_]")
CUT_OBJECT = re.compile(rf"(?i:{ROWVERB})\s+that\s+(?:the\s+|an?\s+)?(?P<object>[^\W\d_][\w'’.-]*)$")  # "... says that
# Alli": a statement cut right after the name its clause is about
SAY = re.compile(rf"\b(?:{ROWVERB})\b", re.I)
POSSESS = re.compile(
    r"^\W*(?i:it|this|that)\s+(?:was|is|were|are)\s+(?:\w+ly\s+)?(?:\w+\s+){0,2}[^\W\d_][\w'’.-]*"
    r"(?:\s+[^\W\d_][\w'’.-]*){0,2}['’][sS]\s+(?i:testimony|statement|claim|account|view|position|story|"
    r"contention|assertion|allegation|observation|recollection|evidence|opinion|belief)\b"
)
NAME_VERB = re.compile(
    r"(?P<name>[^\W\d_][\w'’.-]*(?:\s+[^\W\d_][\w'’.-]*){0,2})\s+(?:\w+ly\s+)?"
    r"(?:is|was|has|had|does|did|can|could|will|would|should|must|may|might|[a-z]+(?:ed|es|s))\b"
)
PRED_START = re.compile(
    r"^(?:is|are|was|were|be|been|being|am|has|had|have|will|would|can|could|shall|should|must|"
    r"may|might|does|did|do|not|no|never|always|often|sometimes|probably|allegedly|a|an|the|this|"
    r"that|these|those|his|her|their|its|my|our|your|to|of|in|at|on|by|for|from|with|into|onto|"
    r"over|under|about|as|than|because|since|when|while|before|after|during|saw|went|came|took|"
    r"gave|found|left|kept|made|said|told|knew|thought|heard|felt|ran|began|brought|bought|wrote|"
    r"read|won|met|got|let|put|[a-z]+(?:ed|ing|es))\b"
)  # a predicate word opens a wrapped
# continuation after a whole clause


SUBJ_START = re.compile(
    r"^(?:this|that|these|those|the)\s+(?:\w+\s+)?(?:speaker|witnesses|people|persons|"
    r"source|observer|testifier|deponent|defendant|claimant|prosecution|defen[cs]e|record|"
    r"report|statement|testimony|evidence|documents|notes)\b"
)  # "this speaker pointed to ...",
# "the witness stated that ...": a subject phrase opens a statement
FRAME_NOUN = re.compile(
    r"(?:^|[\s,])(?:[^\W\d_][\w'’.-]*)(?:\s+[^\W\d_][\w'’.-]*){0,3}\s+"
    r"(?i:gave|given|gives|offers|offered|delivered|presents|presented)\s+(?:[\w’'-]+\s+){0,3}?testimony\b"
)
# a capitalised name before "gave testimony" anywhere in the row ("in open court, Collins gave testimony ..."): the
# row holds a speech frame of its own


ATTRIBUTION = re.compile(
    rf"[,;]\s*(?i:according\s+to|as\s+per|in\s+the\s+(?:words|view|opinion)\s+of)"
    rf"\s+(?i:witness\s+)?{NAME}(?:\s+{NAME}){{0,3}}[.!?]?$"
)
PASSIVE_REPORT = re.compile(
    rf"^\W*(?i:it\s+(?:was|is|has\s+been|had\s+been)\s+(?:\w+ly\s+)?"
    rf"(?:{ROWVERB})\s+by)\s+{NAME}(?:\s+{NAME}){{0,3}}?\s+(?i:that)\s+\S"
)
NAMED_SPEECH = re.compile(
    rf"(?<![\w'’-])(?=(?P<subject>{NAME}(?:\s+{NAME}){{0,2}}?)\s+"
    rf"(?:\w+ly\s+)?(?i:{ROWVERB})\b\s+\S)"
)
PASSIVE_SOURCE = re.compile(
    rf"\b(?i:was|were|is|are|has\s+been|had\s+been)\s+(?:\w+ly\s+)?"
    rf"(?i:{ROWVERB}|[\w]+ed)\b[^.!?\n]*?\b(?i:by)\s+(?P<source>{NAME})"
)


def _row_frame(ln: str):
    """An opening frame has a subject and content; a passive predicate alone has neither."""
    frame = ROW_FRAME.match(ln)
    if frame and re.match(r"^\W*(?i:according\s+to|per|as\s+per)\b", ln):
        rest = ln[frame.end() :].split()
        if len(rest) < 2 or rest[0] in VERBISH:
            return None
    if frame and SAY.search(frame.group(0)):
        speech = list(SAY.finditer(frame.group(0)))[-1]
        subject = re.search(rf"({NAME})\s*$", ln[: speech.start()])
        word = subject.group(1) if subject else ""
        frame = (
            frame
            if (
                word
                and ln[speech.end() :].strip()
                and (
                    (word[:1].isupper() and not stopword(word))
                    or word.casefold() in {"he", "she", "they", "witness", "speaker", "latter", "former"}
                    or word in FRAMED
                )
            )
            else None
        )
    return frame


def _own_statement(ln: str) -> bool:
    """An independent opening, report noun, finite subject, or suffix attribution."""
    if (
        _row_frame(ln)
        or POSSESS.match(ln)
        or (re.match(r"(?i)^(?:rule\s*:\s*)?(?:the\s+)?witness(?:es)?\b", ln) and rule_attack(ln))
        or SUBJ_START.match(ln)
        or FRAME_NOUN.search(ln)
        or ATTRIBUTION.search(ln)
        or PASSIVE_REPORT.match(ln)
        or re.match(rf"^\W*(?i:he|she|they|this witness|the witness)\s+(?:{ROWVERB})\b", ln, re.I)
    ):
        return True
    tokens = list(re.finditer(NAME, ln))
    finite = any(token.group(0)[:1].isupper() and NAME_VERB.match(ln, token.start()) for token in tokens[2:10])
    if finite:
        return True
    passive = PASSIVE_SOURCE.search(ln)
    if passive and passive.group("source")[:1].isupper():
        return True
    named = any(
        not stopword(m.group("subject").split()[0])
        and all(word[:1].isupper() or word in PARTICLES or word in FRAMED for word in m.group("subject").split())
        for m in NAMED_SPEECH.finditer(ln)
    )
    return named


def complete_frame(ln: str) -> bool:
    """A report with its own attribution and content, rather than a bare content clause."""
    quoted = False
    while opening := re.match(r"^\W*?(?:\(?\d+[.)]\s*)?([\"“'‘])", ln):
        closer = {'"': '"', "“": "”", "'": "'", "‘": "’"}[opening.group(1)]
        end = ln.rfind(closer)
        if end >= opening.end() and not ln[end + 1 :].strip(" ,.;:!?"):
            ln = ln[opening.end() : end].strip()
            quoted = True
        else:
            break
    quote_open = re.search(r"(?:^|[\s(:,])[\"“'‘](?=[^\W\d_])", ln)
    if (ln.count('"') % 2 or "”" in ln) and not quote_open:
        return False
    if (
        re.match(r"(?i)^that\s+", ln)
        and ln.split()[0] not in FRAMED
        and not re.match(
            r"(?i)^that\s+(?:witness|speaker|reporter|latter|former|observer|source|person|"
            r"man|woman|deponent|testifier)\b",
            ln,
        )
    ):
        return False
    if re.match(
        rf"(?i)^(?:he|she|they|(?:this|that|the)\s+(?:witness|speaker|latter|former))"
        rf"\s+(?:{ROWVERB})\s+\S",
        ln,
    ):
        return True
    speech = SAY.search(ln)
    if OPENER.match(ln) and speech and ln[speech.end() :].strip():
        return True
    attribution = ATTRIBUTION.search(ln)
    attributed_content = bool(attribution and any(char.isalpha() for char in ln[: attribution.start()]))
    if attribution and not attributed_content:
        return False
    frame = _row_frame(ln)
    if (
        quoted
        and frame
        and re.search(r"['’]s\b", frame.group(0))
        and not SAY.search(ln)
        and not attributed_content
        and not re.search(r"(?i)\bthat\b", ln[frame.end() :])
    ):
        return False
    if (
        frame
        and ":" in frame.group(0)
        and not any(word[:1].isupper() or word in FRAMED for word in frame.group(0).rstrip(" :").split())
    ):
        frame = None
    if frame or POSSESS.match(ln) or FRAME_NOUN.search(ln) or attributed_content or PASSIVE_REPORT.match(ln):
        return True
    if quote_open and re.search(rf"[\"”'’],?\s+(?i:{ROWVERB})\s+(?:{TITLE}\s+)?[A-Z][\w'’.-]*", ln):
        return True
    tag = re.search(rf"[,;]\s*(?i:as\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){{0,3}}\s+(?i:{ROWVERB})\W*$", ln)
    if tag and any(char.isalpha() for char in ln[: tag.start()]):
        return True
    passive = PASSIVE_SOURCE.search(ln)
    return bool(
        (passive and passive.group("source")[:1].isupper() and any(char.isalpha() for char in ln[: passive.start()]))
        or any(
            not stopword(m.group("subject").split()[0])
            and any(word[:1].isupper() or word in FRAMED for word in m.group("subject").split())
            and all(word[:1].isupper() or word in PARTICLES or word in FRAMED for word in m.group("subject").split())
            for m in NAMED_SPEECH.finditer(ln)
        )
    )


def extends_name(prev: str, ln: str, rows: list[str]) -> bool:
    """A bare role/name prefix extends to a full name attested elsewhere in this puzzle."""
    if not ROLE_OPEN.match(prev) or not NAMERUN.fullmatch(prev):
        return False
    speech = SAY.search(ln)
    if not speech:
        return False
    suffix = ln[: speech.start()].strip()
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
        if frame and re.search(r"['’]s\b", frame.group(0)) and re.match(r"(?i)\s*that\b", ln[frame.end() :]):
            return True
    if complete_frame(prev) or "," not in ln:
        return False
    head = ln.split(",", 1)[0].strip()
    if not head[:1].islower() or SAY.search(head):
        return False
    return bool(
        re.fullmatch(r"(?i)\w+ing", prev) or re.search(r"(?i)\b(?:by|of|at|on|in|to|under|as|for|from|during)$", prev)
    )


def _continues(prev: str, ln: str) -> bool:
    """A row after a whole clause (the row before ends on a word that can end a statement) that is the rest of it:
    a one-word rest, an upper-case rest, or a lower-case rest that opens on a predicate word or on a fragment, or
    whose row before ends on a fragment ("... says t")."""
    words = ln.split()
    if len(words) == 1 and ln[:1].islower() and not re.search(r"[:;,]", ln) and ln.rstrip(".!?") not in FUNCTION:
        return True  # "salesman", "building", "believed.", the rule word's "witness" after "a false"; not "18", not
        # "WITNESS", "ON" or "to" alone (the first word of the next statement in a broken layout: a function word
        # never ends a statement)
    if (
        2 <= len(words) <= 3
        and ln.isupper()
        and not re.search(r"[:;,]", ln)
        and not OPENER.match(ln)
        and (words[0].lower() in FUNCTION or PRED_START.match(words[0].lower()))
    ):
        return True  # "THE EVENT", "IS UNTRUSTWORTHY": the rest of a line in capitals; "DAVID CAHRACTERISED" opens one
    if ln[:1].islower():
        first = re.match(r"(?:-|[^\W\d_])[\w'’-]*", ln)
        last = re.search(r"[^\W\d_][\w'’-]*$", prev)
        return bool(
            PRED_START.match(ln) or (first and _fragment(first.group(0))) or _fragment(last.group(0) if last else "")
        )
    return False


def needs_continuation(prev: str, ln: str, rows: list[str]) -> bool:
    """Require an unfinished quotation, frame, word, or complement before joining."""
    if _glue(prev, ln, rows):
        return True
    last = re.search(r"[^\W\d_]+$", prev)
    first = re.match(r"[^\W\d_]+", ln)
    if last and first and ln[:1].islower() and _word(last.group(0) + first.group(0)):
        return True
    if (prev.count('"') % 2 and re.search(r'(?:^|[\s(:,])"[^"]*$', prev)) or prev.count("“") > prev.count("”"):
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
    if re.search(
        r"(?i)\b(?:could|would|should|will|can|may|might|must|shall|do|does|did|not|never|his|her|their|"
        r"our|your|its|own|this|these|those|very|some|any|no|as|in|under|behind|around|for)$|\w+n['’]t$",
        prev,
    ):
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

    if (
        prefix
        and NAMERUN.fullmatch(prefix)
        and not SAY.search(prefix)
        and all(word[:1].isupper() for word in prefix.split())
        and all(
            word.casefold() not in FUNCTION or word in FRAMED or is_first_name(word.capitalize())
            for word in prefix.split()
        )
    ):
        return True
    if re.match(r"(?i)that\b", ln) and re.search(r"[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*\s+\w+$", prev):
        return True
    if (
        ROLE_OPEN.match(prev)
        and len(words) >= 3
        and all(w[:1].isupper() for w in words[:-1])
        and any(verb.isalpha() and verb.startswith(words[-1]) for verb in ROWVERB.split("|"))
    ):
        return True
    cut = CUT_OBJECT.search(prev)
    if cut and cut.group("object")[:1].isupper():
        return True
    clause = re.search(r"(?i)\bthat\s+(.+)$", prev)
    if clause and SAY.search(prev[: clause.start()]):
        content = clause.group(1).split()
        if (len(content) == 2 and content[0].casefold() in {"the", "a", "an"}) or not any(
            word.casefold() in VERBISH or re.fullmatch(r"(?i)[^\W\d_]+(?:ed|es|s)", word) for word in content[1:]
        ):
            return True
        # A terminal predicate still has its object, result or manner slot
        # available; a preposition/determiner phrase can still lack its head.
        if re.search(r"(?i)\b\w+(?:ed|ing)$", clause.group(1)):
            return True
        if re.fullmatch(r"(?i)\w+(?:es|s)", content[-1]) and not any(
            word.casefold() in VERBISH or re.fullmatch(r"(?i)\w+(?:ed|es|s)", word) for word in content[1:-1]
        ):
            return True
        if re.search(
            r"(?i)\b(?:was|were|is|are|be|been|being)\s+(?:made|sent|left|given|taken|put|kept|held|"
            r"brought|seen|heard|known|found)$",
            clause.group(1),
        ):
            return True
        if (
            re.search(r"(?i)\b(?:to|of|for|with|by|from)\s+(?:a|an|the)\s+\w+$", clause.group(1))
            and len(ln.split()) == 1
            and ln[:1].islower()
            and _word(ln.rstrip(".!?"))
            and ln.rstrip(".!?").casefold() not in FUNCTION
        ):
            return True
    if re.fullmatch(r"(?i)\w+ly[.!?]?", ln) and ln[:1].islower() and re.search(r",[^.!?]*\b\w+ing\b[^.!?]*$", prev):
        return True
    if (
        re.match(r"(?i)(?:the|an?|his|her|their|its)\b", ln)
        and not _own_statement(ln)
        and re.search(r"(?i)\b\w+ed$", prev)
    ):
        return True
    if re.search(r"(?i)\b\w+ed$", prev) and re.match(r"(?i)at\s+\d", ln):
        return True
    if re.search(r"(?i)\b(?:that|because|so|and|but|while|when)\s+(?:he|she|they|it|we|you|I)$", prev):
        return True
    if re.match(r"(?i)(?:to|by|with|for)\b", ln) and re.search(
        r"(?i)\b(?:was|were|is|are|be|been|being)\s+(?:\w+\s+){0,3}"
        r"(?:\w+ed|given|brought|taken|sent)(?:\s+in)?$",
        prev,
    ):
        return True
    if re.search(rf"\b(?i:{ROWVERB})$", prev):
        return not _reads_statement(prev)
    # Training attack expressions supply complement requirements without
    # treating every lower-case next line as part of a complete assertion.
    tail = norm(prev)
    return not any(tail.endswith(" " + phrase) for phrase in LEXICON) and any(
        tail.endswith(" " + phrase[:pos]) for phrase in LEXICON for pos, char in enumerate(phrase) if char == " "
    )


def join_wrapped(rows: list[str]) -> list[str]:
    """Join only unfinished testimony to a row without its own complete attribution.

    An open quote, incomplete frame, word fragment or pending complement must
    precede the break. An attested name may span it. `_glue` decides whether
    the restored boundary is inside a word or between words.

    The rule runs only with PART_Q_JOIN=1 (Q_JOIN); with it off every row
    passes through unjoined, as the submitted run 2 reads them.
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
                incomplete = (
                    bool(ROLE_OPEN.match(prev))
                    and bool(NAMERUN.fullmatch(prev))
                    and all(w[:1].isupper() for w in prev.split())
                ) or bool(
                    cut and cut.group("object")[:1].isupper()
                )  # "Witness Annab", "Witness Capt. Rune", "Witness Meadow says that Alli": a statement the
                # role word opened and that lacks its verb or its predicate continues in the next row, whatever
                # that row looks like alone ("A says that ...", "ell says that ...", "son is a fabulist")
                strong = bool(DANGLING.search(prev)) and not prev.endswith(",") and len(prev.split()) >= 2
                # "... says that", "... is not to be"; a lone word ("Said") is a broken piece of the row before it
                first = re.match(r"(?:-|[^\W\d_])[\w'’-]*", ln)
                last = re.search(r"[^\W\d_][\w'’-]*$", prev)
                fragment = bool(re.match(r"-[^\W\d_]", ln))  # "-oil salesman", not the list marker "- Reyna made it
                # clear ..."
                if (
                    ln[:1].islower()
                    and first
                    and (_fragment(first.group(0)) or _fragment(last.group(0) if last else ""))
                ):
                    # "... says t" + "hat ...", "that Abi" + "gail is ...", "the fingerpr" + "int matches": a cut
                    # piece is joined only when the two pieces complete a word or a name (a misspelt word that opens
                    # a statement of its own, "addreessing the jury, Sophia recounted ...", completes none)
                    fragment = _glue(prev, ln, rows)
                after_comma = prev.endswith(",") and not strong
                rest = not own and (after_comma or _continues(prev, ln))
                if not own and (
                    continued_frame
                    or (incomplete and not OPENER.match(ln))
                    or (strong and not opener)
                    or (not opener and (fragment or rest))
                ):
                    out[-1] = prev + ln if _glue(prev, ln, rows) else prev + " " + ln
                    continue
        out.append(ln)
    return out


def wrapped_comma_name(previous: str, following: str) -> bool:
    """A physical break inside the given-name half of an unfinished person slot."""
    if not (previous and following and not stopword(following.split()[0].rstrip("."))):
        return False
    # The continuation may carry supported initials and titles ("P. Jones says"), and may itself
    # break again ("P." alone, then "Jones says"): it continues the slot while it holds only name
    # words, or ends it at the verb. Both halves are read with the shared name-punctuation mask.
    joined = previous + " " + following
    masked = protect_name_dots(joined).replace("\x00", ".")
    rest = masked[len(previous) + 1 :]
    unfinished = re.fullmatch(r"[^\W\d_][\w'’-]*\.?(?:\s+[^\W\d_][\w'’-]*\.?)*\s*", rest) and all(
        w[:1].isupper() for w in rest.split()
    )
    verb = re.match(rf"(?:(?:[^\W\d_][\w'’-]*\.\s+)*[A-Z][\w'’-]*\s+)+(?:{SPEECH}|is|was|are|were|has|have)\b", rest)
    if not (unfinished or verb):
        return False
    # The slot's name must run from the previous line across the break.
    return any(
        joined.find(",", a) < len(previous) < b and PAIR_SLOT_BEFORE.search(joined[:a]) and not comma_source(joined, a)
        for a, b, _, _ in comma_candidates(joined)
    )


SECTION_RESET = re.compile(r"(?i)\b(?:actual|real|genuine|true)\b")
EXAMPLE_HEAD = re.compile(r"(?i)\b(?:examples?|samples?|illustrations?|illustrative|practice|demo)\b")


def testimony_row(ln: str) -> bool:
    """A row that reads as a witness's statement: a speech word, no rule wording, no answer instruction."""
    return (
        bool(ln)
        and not INSTRUCTION.match(ln)
        and not re.match(r"(?i)(?:\W*rule\b|question\b)", ln)
        and not re.search(r"(?i)\b(?:unless|barring|in the absence of)\b", ln)
        and bool(re.search(rf"(?i)\b(?:{SPEECH})\b", ln))
    )


def parse(prompt: str, multi: bool | None = None, frames: bool = False) -> Puzzle:
    """`multi`: the answer type given by the prompt field (binary or multi-label); None infers it from the question.
    `frames`: labels and speaker frames undone (`clean`); this reader sets it, pipeline does not."""
    text = prompt.replace("\r", "")
    rows = [ln.strip() for ln in text.splitlines()]
    FRAMED.clear()
    FRAMED.update(framed_stopwords(rows))
    joined = []
    for row in rows:
        if joined and wrapped_comma_name(joined[-1], row):
            joined[-1] += " " + row
        else:
            joined.append(row)
    rows = joined
    qi = next((i for i in range(len(rows) - 1, -1, -1) if QUESTION.match(rows[i])), None)
    if qi is None:
        qi = next(
            (
                i
                for i in range(len(rows) - 1, -1, -1)
                if "?" in rows[i] and len(rows[i]) < 400 and re.search(r"\?(?!\s*[\"“”'‘’])", rows[i])
            ),
            None,
        )  # not a testimony paragraph that
        # quotes a question, nor a quoted rhetorical one ("Anna asked, 'How could Emory know?'")
    if qi is None:  # an imperative question ("List every witness ..."): the first line of the last paragraph
        last = max((i for i, ln in enumerate(rows) if not ln), default=-1) + 1
        qi = last if last < len(rows) else len(rows)
    question = rows[qi] if qi < len(rows) else ""
    qm = QUESTION.match(question)
    question = qm.group(1) if qm else question
    if "?" in question:  # the question sentence, without instructions after it
        q = protect_dots(question[: question.index("?") + 1])  # "Mrs. Lee", "R. Hale", "U.S.": no end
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
    labelled = None  # "The claim in question is: C." before "Can this claim be believed?"
    if not multi and claim is None:
        for i in range(qi - 1, -1, -1):
            lm = CLAIM_LINE.match(rows[i])
            if lm:
                labelled, claim = i, lm.group(1).rstrip(".").strip()
                break
    head = text.split("\n\n")[0] if "\n\n" in text else text[:400]
    if LIT_VARIANTS:  # "that they are, in fact, two-faced": an aside is no part of the phrase
        head = RULE_ASIDE.sub(" ", head)
    rm = re.search(
        r"unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states)\s+(?:they|he|she|the witness|the witnesses|"
        r"a witness|it|them|this witness)\s+(?:are|is|were|was|have been|has been|had been)\s+(.+?)(?:[.;,]\s|\.$|;|\n\n|$)",
        " ".join(head.split()),
        re.I,
    )
    attack = rm.group(1).strip() if rm else None
    if attack is None and LIT_VARIANTS:  # a verbal rule ("that they lie through their teeth")
        vm = RULE_VERBAL.search(" ".join(head.split()))
        attack = vm.group("vp").strip() if vm else None
    start, heads, said = 0, set(), False
    for i, ln in enumerate(rows[:qi]):
        if re.search(r"(?:facts|testimon(?:y|ies)|statements|following)\s*:\s*$", ln, re.I):
            if said and not SECTION_RESET.match(ln) and not EXAMPLE_HEAD.match(rows[start - 1]):
                # a second testimony heading after testimony lines continues the testimony, unless it
                # resets the section ("Actual testimony:") or the open block is an example
                heads.add(i)
                continue
            start = i + 1
            said = False
        elif (
            start
            and testimony_row(ln)
            and re.search(r"(?:testimon(?:y|ies)|statements)\s*:\s*$", rows[start - 1], re.I)
        ):
            said = True
    if start == 0:  # no list header: the testimony starts after the first blank line
        start = next((i + 1 for i, ln in enumerate(rows[:qi]) if not ln), 0)
    block = [
        ln
        for i, ln in enumerate(rows[start:qi], start)
        if ln and i != labelled and i not in heads and not INSTRUCTION.match(ln)
    ]
    lines = [unframe(t) if frames else t for ln in join_wrapped(block) for t in split_testimony(clean(ln, frames))]
    if not lines and qi < len(rows):  # the question comes before the testimony: read the lines after its block
        after = next((i for i in range(qi + 1, len(rows)) if not rows[i]), len(rows))
        block = [ln for ln in rows[after:] if ln and not INSTRUCTION.match(ln) and not QUESTION.match(ln)]
        lines = [unframe(t) if frames else t for ln in join_wrapped(block) for t in split_testimony(clean(ln, frames))]
    if attack is None:
        attack = rule_attack(head)
    if not multi and (
        claim is None
        or (
            (not full_claim or (cm is None and labelled is None))
            and not any(
                f" {norm(claim)} " in f" {norm(ln)} "
                or (
                    (frame := speech_frame(ln)) is not None and norm(frame.group("content").strip("'‘’")) == norm(claim)
                )
                for ln in lines
            )
        )
    ):
        claim = shared_span(qc, lines) or claim
    return Puzzle(head, attack, lines, claim, multi, question, name_pairs(lines))


def rule_attack(head: str) -> str | None:
    """The attack property of a rule worded without "unless ... that they are P": the phrase after the last copula or
    "as" of the exception clause ("barring testimony that they are P", "pending testimony that they are P", "unless
    testimony identifies them as P")."""
    flat = " ".join(head.split())
    m = re.search(
        r"\b(?:unless|barring|except|save for|until|pending|absent|without|in the absence of)\b(.*?)"
        r"(?:\.\s|\.$|;|$)",
        flat,
        re.I,
    )
    if not m:
        return None
    hits = list(re.finditer(r"\b(?:are|is|were|was|be|being|been|as)\s+", m.group(1), re.I))
    if not hits:
        return None
    clause, cut = m.group(1), hits[-1].end()
    neg = re.search(r"\bnot(?:\s+to)?\s+$", clause[: hits[-1].start()])  # "they are not to be believed"
    if not neg and LIT_VARIANTS:  # "they cannot be trusted", "they can't be believed"
        neg = re.search(
            r"(?i)\b(?:cannot|can\s+not|can['’]t|could\s+not|couldn['’]t|should\s+not|shouldn['’]t|"
            r"must\s+not|mustn['’]t|will\s+not|won['’]t)\s+$",
            clause[: hits[-1].start()],
        )
    return clause[neg.start() if neg else cut :].strip(" ,") or None


def shared_span(question: str, lines: list[str]) -> str | None:
    """The longest run of the question's words (at least two) found in a testimony line: the claim of a binary
    question worded in any way ("Is it safe to believe C?", "Can statement C be believed?")."""
    q = norm(question).split()
    hay = [f" {norm(ln)} " for ln in lines]
    for n in range(len(q), 1, -1):
        for i in range(len(q) - n + 1):
            span = " ".join(q[i : i + n])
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


def conjuncts(line: str, spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """The reporting frame's spans with an accusation subject that coordinates names ("both B and C", "B, C and D")
    split into one span per name ("both Liam and Fabio" are two witnesses); the speaker span stays whole."""
    out = spans[:1]
    for a, b, n in spans[1:]:
        m = re.fullmatch(r"(?i:both\s+)?(.+?)(?:\s*,\s*|\s+)(?i:and)\s+(.+)", n)
        parts = re.split(r"\s*,\s*", m.group(1)) + [m.group(2)] if m else []
        items = []
        for x in parts:
            x = re.sub(r"(?i)^(?:the\s+)?witness\s+", "", x)
            if not x or not all(w[:1].isupper() or w in PARTICLES for w in x.split()) or stopword(x.split()[0]):
                break
            k = line.find(x, items[-1][1] if items else a, b)
            if k < 0:
                break
            items.append((k, k + len(x), x))
        out.extend(items if len(items) == len(parts) >= 2 else [(a, b, n)])
    return out


def slot(
    line: str,
    known: set[str],
    keep: frozenset[str] = frozenset(),
    attack: str | None = None,
    pairs: frozenset[str] = frozenset(),
) -> tuple[str, list[str]]:
    """Replace witness names with slots A, B, ... in order of appearance. A name is a run of capitalised words
    (with an optional title) that is not a sentence word, an acronym or a word of the question's claim (`keep`);
    a possessive keeps its "'s" outside the slot. A run already known as a speaker is always a name. A confirmed
    "Surname, Given" pair (`pairs`, see name_pairs) joins over its comma: one name, surface form kept."""
    names: list[str] = []
    out: list[str] = []
    pos = 0
    comma_spans = comma_name_spans(line, pairs)
    forced = conjuncts(
        line,
        [
            (a, b, n)
            for a, b, n in speech_names(line, attack, known)
            if not any(x < b and a < y for x, y in comma_spans)
        ],
    )
    if known:
        pattern = r"(?<![\w'’-])(?:" + "|".join(map(re.escape, sorted(known, key=len, reverse=True))) + r")(?![\w'’-])"
        forced += [
            (m.start(), m.end(), m.group())
            for m in re.finditer(pattern, line)
            if not any(a < m.end() and m.start() < b for a, b, _ in forced)
            and not any(a < m.end() and m.start() < b for a, b in comma_spans)
        ]
    forced_at = {a: (b, n) for a, b, n in forced}
    toks = [
        m
        for m in re.finditer(rf"(?<![\w’-])(?<!\w'){NAME}(?![\w'’-])", line)
        if not any(a < m.end() and m.start() < b for a, b, _ in forced)
    ]
    toks += [re.compile(re.escape(n)).match(line, a) for a, _, n in forced]
    toks.sort(key=lambda m: m.start())
    protected = {line.index(",", a, b) for a, b in comma_name_spans(line, pairs)}
    i = 0
    while i < len(toks):
        m = toks[i]
        w = m.group(0)
        if m.start() not in forced_at and re.fullmatch(rf"(?:{SPEECH}|that)", w, re.I):
            i += 1
            continue
        if i == 0 and w.casefold() == "witness" and len(toks) > 1 and role_prefix(line, m.end(), known | FRAMED):
            i += 1
            continue  # the role word that opens a line introduces the name after it; it is never part of one
        run = [m]
        if m.start() not in forced_at and is_cap(w):  # extend over "John Smith", "Dr. Smith", "Haddad, Phoenix"
            j = i + 1
            while (
                j < len(toks)
                and toks[j].start() not in forced_at
                and (
                    re.fullmatch(r"\.? ", line[run[-1].end() : toks[j].start()])
                    and (
                        is_cap(toks[j].group(0))
                        or (
                            toks[j].group(0) in PARTICLES
                            and j + 1 < len(toks)
                            and is_cap(toks[j + 1].group(0))
                            and line[toks[j].end() : toks[j + 1].start()] == " "
                        )  # "Anna van Dijk"
                    )
                    or line[run[-1].end() : toks[j].start()] == ", "
                    and run[-1].end() in protected
                    and is_cap(toks[j].group(0))
                    and not (len(toks[j].group(0)) > 1 and toks[j].group(0).isupper())
                )
            ):
                if line[run[-1].end() : toks[j].start()] == ". " and not (
                    re.fullmatch(TITLE, run[-1].group(0) + ".")
                    or (
                        len(run[-1].group(0)) == 1
                        and run[-1].group(0).isupper()
                        and toks[j].group(0).casefold() != "witness"
                        and not stopword(toks[j].group(0))
                    )
                ):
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


def read_rules(template: str, attack: str | None, policy: str) -> tuple[str, str, str | None, str] | None:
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
            lv = lit_variant(attack, content)
            if lv is not None:  # the rule's own phrase in another surface form (litforms.py)
                return (speaker, "attack", lv[0], content) if lv[1] else (speaker, "statement", None, content)
            if prop.startswith("not ") and prop[4:] in words or "not " + prop in words or prop in SUPPORT:
                return speaker, "statement", None, content  # "B is not lying", "B is honest"
            if policy == "literal":
                return speaker, "statement", None, content
            return None
        lv = lit_variant(attack, content)
        if lv is not None:  # "B made the whole thing up", "B lies through her teeth", "B never deceived anyone"
            return (speaker, "attack", lv[0], content) if lv[1] else (speaker, "statement", None, content)
        if re.search(r"\b[B-Z]\b", content):
            return None  # mentions another witness in an unknown way
        return speaker, "statement", None, content
    return None


GROUP_COPULA = re.compile(  # "both B and C are P", "B, C and D were P": one property said of several witnesses
    r"^(?:both\s+)?(?:the\s+)?(?:witness(?:es)?\s+)?([A-Z])((?:\s*,\s*(?:the\s+)?(?:witness\s+)?[A-Z])*)\s*,?\s+and\s+"
    r"(?:the\s+)?(?:witness\s+)?([A-Z])\s+(?:are|were|have\s+been|had\s+been)\s+(?:both\s+|all\s+)?(.+)$",
    re.I,
)


def group_attack(template: str, attack: str | None, policy: str) -> tuple[str, list[str]] | None:
    """(speaker slot, target slots) when a slotted template says that several witnesses together have the attack
    property ("A stated that both B and C are P"): each of them is attacked, as if said one by one (the
    plain rules do not read such a line). None for anything else, a negated property included."""
    for fr in FRAMES:
        m = fr.match(template)
        if not m:
            continue
        content = m.group(2).strip().strip("\"“”'‘’").rstrip(".!").strip("\"“”'‘’")
        g = GROUP_COPULA.match(content)
        if not g:
            return None
        targets = [g.group(1).upper(), *re.findall(r"[A-Z]", g.group(2)), g.group(3).upper()]
        prop = norm(g.group(4))
        words = {norm(attack or "")} - {""} | (LEXICON if policy == "lexicon" else set())
        plural = {w + s for w in words for s in ("s", "es")}
        if prop not in words | plural or m.group(1).upper() in targets or len(set(targets)) < len(targets):
            return None
        return m.group(1).upper(), targets
    return None


LIT_VARIANTS = os.environ.get("PART_LIT_VARIANTS", "1") != "0"  # rule-phrase variants (switch: PART_LIT_VARIANTS=0)
RULE_ASIDE = re.compile(
    r"(?i),\s*(?:in fact|indeed|really|actually|in truth|truly|clearly|of course|in reality|"
    r"in other words|that is|after all|for that matter)\s*,\s*"
)
RULE_VERBAL = re.compile(  # the exception clause's own verb phrase when it has no copula
    r"(?i)unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states)\s+(?:they|he|she|the witness|the witnesses|"
    r"a witness|this witness)\s+(?:(?:have|has|had)\s+|(?:do|does|did)\s+|(?:always|habitually|routinely)\s+)?"
    r"(?P<vp>(?!(?:are|is|were|was|be|been|being|am|have|has|had|do|does|did|can|cannot|could|should|must|will|would|"
    r"may|might|shall|not|never)\b)[a-z][a-z'’-]*(?:\s+[a-z'’-]+){0,6}?)\s*(?:[.;,]\s|\.$|;|$)"
)
LIT_SUBJECT = re.compile(
    r"^(?i:the )?(?i:witness )?([A-Z])(?:\s*,\s*(?:too|also)\s*,)?\s+(?!(?:and|or|says?|said)\b)(.+)$"
)


def lit_variant(attack: str | None, content: str) -> tuple[str, bool] | None:
    """(target slot, asserted) when a slotted clause "T <predicate>" states the rule's own phrase in another surface
    form (litforms.verbal: inflection, pronoun slots, particle movement, derivation, spelling, negation); None when it
    does not or the clause names a second witness."""
    if not LIT_VARIANTS or not attack:
        return None
    m = LIT_SUBJECT.match(content)
    if not m or re.search(r"(?<![\w'’])[A-Z](?![\w'’])", m.group(2)):
        return None
    from monologos import litforms

    v = litforms.verbal(attack, m.group(2))
    return None if v is None else (m.group(1).upper(), v == 0)


DENY_VERB = r"den(?:y|ies|ied|ying)|disput(?:e|es|ed|ing)|doubt(?:s|ed|ing)?|reject(?:s|ed|ing)?|refut(?:e|es|ed)"
CLAIM_NEG = r"not true|untrue|false|not the case|never happened"
NEGATED = (
    r"(?:never|not|n't|no one|nobody|\bno\b(?! one)|cannot|could not|would not)\s+(?:\w+\s+){0,2}$"  # "never doubted",
)
# "would not deny", "has no doubt"
REPORTED = r"(?:the|a|an|his|her|their|another|one|some)\s+[\w\s'’-]{1,40}?"  # a reported subject: "the guard"


def embedded(prefix: str) -> bool:
    """Text before a claim that does not commit the speaker to it (docs/claim-commitment.md):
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
        tail = pre[g.end() :]
        if re.fullmatch(rf"(?:{DENY_VERB})", g.group(0)):
            return not re.search(NEGATED, pre[: g.start()])
        if re.search(rf"\b(?:{CLAIM_NEG})\b", tail) and not re.search(
            rf"\b(?:{CLAIM_NEG})\b.*\b(?:{CLAIM_NEG})\b", tail
        ):
            return True
        if g.group(0) == "heard":
            return True
        if len(gov) >= 2 and re.search(
            rf"\b(?:{SPEECH})\b\s+(?:that\s+)?{REPORTED}\s+(?:{SPEECH})\s*(?:that)?\s*$", pre
        ):
            return True
    if re.search(ANTECEDENT, pre) or re.search(DOCUMENT, pre):
        return True
    return bool(re.search(rf"(?:^|\b(?:that|says|said)\s+)it\s+is\s+(?:{CLAIM_NEG})\s+that\s*$", pre))


# A question, a condition, one side of an "or", a claim taken back, or a document's report states the claim without
# committing the speaker to it (docs/claim-commitment.md: K10, K11, K12, K15 and disjunction)
ANTECEDENT = (
    r"\b(?:whether|if|supposing|assuming|provided|unless|either|in case|on the (?:hypothesis|assumption|"
    r"supposition) that)\s*$"
)  # "asked whether C", "says that if C, ...", "either C or D"
DOCUMENT = (
    r"(?:\bread\s+in\s+(?:the|a|an)\s+[\w-]+|\b(?:file|files|record|records|report|logbook|ledger|"
    r"document|article|log|minutes|notes|entry)\s+(?:\w+\s+)?(?:shows?|showed|states?|stated|says|said|"
    r"indicates?|indicated|reads?|records?|recorded|contains?|contained|details?|detailed|proclaim\w*|"
    r"confirms?|confirmed|lists?|listed)(?:\s+(?:the|that|following|entry|of))*|\b(?:it|this) (?:is|was) on record)"
    r"\s*(?:that)?\s*:?\s*$"
)  # "stated on record that C" is a formal assertion, not a document
DISJUNCT = re.compile(r"^\s*(?:or\b(?!\s+(?:thereabouts|so\b|rather|similar|something like))|unless\b)")
RETRACT = re.compile(
    r"\b(?:withdr[ae]w|withdraw(?:s|n|ing)?|retract\w*|recant\w*|took (?:it |that )?back|"
    r"corrected (?:that|it|the record|the statement|themselves|himself|herself))\b"
)


def claim_pattern(claim: str | None) -> re.Pattern | None:
    """The claim's words in order, articles and "that" skipped, over text as _light leaves it."""
    nc = norm(re.sub(r"[()\[\]]", " ", claim or "")).split()  # "(a tall man)"
    if not nc:
        return None
    return re.compile(r"(?<!\w)" + r"(?:\s+(?:the|a|an|that))*\s+".join(map(re.escape, nc)) + r"(?!\w)")  # "50%"


def _light(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"“”.,;:!?()\[\]]+", " ", text.lower().replace("’", "'")))


def mentions_claim(lines: list[str], claim: str | None) -> bool:
    """Some line contains the claim word for word, whatever frames it (a denial and hearsay included)."""
    pat = claim_pattern(claim)
    return pat is not None and any(pat.search(_light(ln)) for ln in lines)


NONCOMMIT = {  # claim frames that do not commit the speaker (hedges, reported
    # sources other than the speaker's own words, negated speech or belief, counterfactuals, requests to confirm)
    "hedge_frame": re.compile(
        "\\b(?:suspects?\\s+that|suspected\\s+that|(?:not|n't|never)\\s+(?:entirely\\s+|fully\\s+|quite\\s+|completely\\s+|totally\\s+)?(?:sure|certain|convinced|positive)|inclined\\s+to\\s+(?:think|believe)|tends?\\s+to\\s+(?:think|believe)|lean(?:s|ed)?\\s+towards?(?:\\s+the\\s+view)?|half[- ](?:believes?|believed|remembers?|remembered|thinks?|thought)|vaguely\\s+(?:thinks?|thought|remembers?|remembered|recalls?|recalled|believes?|believed)|(?:guess|guesses|guessed|imagines?|imagined|supposes?|supposed|speculated?|speculates|surmised?)|(?:has|had)\\s+(?:a\\s+)?(?:hunch|feeling|suspicion)|thinks?\\s+it\\s+(?:likely|possible|probable))\\b[^.]*$"
    ),
    "reported_source": re.compile(
        "\\b(?:(?:told|informed|assured|advised|notified)\\s+by\\s+[\\w\\s'-]{1,40}|according\\s+to\\s+(?:the|a|an|his|her|their)\\s+[\\w\\s'-]{1,40}|as\\s+(?:the|a|an)?\\s*[\\w\\s'-]{1,40}\\s+put\\s+it|(?:account|version|story|report)\\s+(?:has\\s+it|claims?|holds|states?)|by\\s+[\\w\\s-]{1,40}'s\\s+(?:reckoning|account)|(?:recalls?|recalled|remembers?|remembered|heard)\\s+(?:the|a|an|his|her)\\s+[\\w\\s'-]{1,40}\\s+(?:saying|mentioning|remarking|stating|claiming|say|telling))\\b[^.]*$"
    ),
    "negated_speech_or_belief": re.compile(
        "\\b(?:never|not|n't)\\s+(?:\\w+\\s+)?(?:said|say|claimed|claim|stated|state|asserted|assert|maintained|alleged|believe|believes|believed|think|thinks|thought|know|knows|knew)\\b(?![^.]*\\b(?:false|untrue|not\\s+true|not\\s+the\\s+case)\\b)[^.]*$|\\b(?:cannot|can't|could\\s+not|couldn't)\\s+say\\b[^.]*$"
    ),
    "counterfactual_frame": re.compile(
        "(?:\\b(?:if|unless|supposing|assuming|provided)\\s+it\\s+(?:were|was|had\\s+been|is)\\s+(?:true|the\\s+case)\\s+that|\\bhad\\s+it\\s+been\\s+(?:true|the\\s+case)\\s+that|\\bonly\\s+if|\\bin\\s+case|\\bprovided(?:\\s+that)?)\\s*$"
    ),
    "confirm_request": re.compile(
        "\\b(?:asked|asks|requested|requests|urged)\\b[^.]{0,60}\\b(?:to\\s+)?(?:confirm|verify|check)\\s+(?:that|whether|if)?\\s*$|\\b(?:would|could|can|will)\\s+(?:you|the\\s+\\w+|they)\\s+(?:confirm|show|verify)\\s+(?:that)?\\s*$"
    ),
}
RETRACT_AFTER = re.compile(
    "\\b(?:takes?\\s+(?:it|that|this|the\\s+\\w+)?\\s*back|took\\s+(?:it|that|this|the\\s+\\w+)?\\s*back|no\\s+longer|(?:was|had\\s+been|been)\\s+mistaken|misremember\\w*|unsa(?:y|id))\\b"
)  # "C, though she no longer believes it", "... was mistaken"


def commits_to(line: str, claim: str | None) -> bool:
    """The line commits its speaker to the claim: some clause of it (split at sentence ends and at ", ") contains the
    claim, and the words before it in that clause are not ones that `embedded` rejects. Matching skips articles and
    "that" (as `norm` does), but `embedded` sees the clause with them, since its patterns end on "that"."""
    framed = speech_names(line)
    if (
        framed
        and framed[0][2].casefold().startswith("the ")
        and not (claim and framed[0][2].casefold() in claim.casefold())
    ):
        a, b, _ = framed[0]
        line = line[:a] + "A" + line[b:]
    pat = claim_pattern(claim)
    if pat is None:
        return False
    whole = _light(line)
    for seps in (r"(?<=[.;!?\]])\s+|,\s+", r"(?<=[.;!?\]])\s+"):  # no clause holds it whole: try sentences
        seen = False
        for clause in [c.replace("\x00", "") for c in re.split(seps, protect_dots(line))]:  # "Mrs. Lee", "p.m."
            light = _light(clause)
            m = pat.search(light)
            if m:
                seen = True
                prefix = re.sub(r"(?:\s+(?:the|a|an))+\s*$", "", " " + light[: m.start()]).strip()
                if (
                    embedded(prefix)
                    or DISJUNCT.match(light[m.end() :])
                    or any(rx.search(prefix) for rx in NONCOMMIT.values())
                ):
                    continue
                w = pat.search(whole)  # the rest of the line, past the clause: "C, then withdrew it"
                if w and (RETRACT.search(whole[w.end() :]) or RETRACT_AFTER.search(whole[w.end() :])):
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
    return re.sub(
        r"\b[B-Z]\b",
        lambda m: names[idx.index(m.group(0))] if idx.index(m.group(0)) < len(names) else m.group(0),
        content,
    )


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
YES_NO_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
}


def read_model(template: str, model: str, second: bool = False) -> tuple[str, str, str | None, str]:
    """One reading. `model` may carry a variant: "M@restate" (the restate-first prompt) or "M@yn" (the JSON reading
    gives speaker and content; one yes/no question per other witness decides attack and target)."""
    from monologos import llm

    model, _, variant = model.partition("@")
    second = second or variant == "restate"
    prompt, schema = (PROMPT2, SCHEMA2) if second else (PROMPT, SCHEMA)
    r = llm.ask_json(
        "ollama", prompt.format(template=template), "argpart-template", schema=schema, model=model, timeout=600
    )
    kind = "attack" if r.get("kind") == "attack" else "statement"
    tgt = str(r.get("target") or "").strip().upper() or None
    spk = str(r.get("speaker") or "A").strip().upper()
    content = str(r.get("content") or "")
    if variant == "yn":
        kind, tgt = "statement", None
        for other in sorted(set(re.findall(r"\b[A-Z]\b", template)) - {spk}):
            a = llm.ask_json(
                "ollama",
                YES_NO.format(template=template, s=spk, t=other),
                "argpart-yn",
                schema=YES_NO_SCHEMA,
                model=model,
                timeout=600,
            )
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


def speaker_of(line: str, keep: frozenset[str], known=frozenset(), pairs: frozenset[str] = frozenset()) -> str | None:
    """The speaker's name if a known frame introduces the line."""
    pairs = pairs | frozenset(n.casefold() for n in known if ", " in n)
    t, names = slot(line, {n for n in known if not (", " in n and n == n.casefold())}, keep, pairs=pairs)
    for fr in FRAMES:
        m = fr.match(t)
        if m and len(m.group(1)) == 1:
            k = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(m.group(1).upper())
            return names[k] if k < len(names) else None
    return None


def guess_attack(
    lines: list[str], known: set[str], keep: frozenset[str], pairs: frozenset[str] = frozenset()
) -> str | None:
    """The attack property when the rule cannot be parsed: the property most often said of a named witness."""
    props: Counter = Counter()
    for ln in lines:
        t, _ = slot(ln, known, keep, pairs=pairs)
        for fr in FRAMES:
            m = fr.match(t)
            if m:
                cm = COPULA.match(m.group(2).strip())
                if cm:
                    props[norm(cm.group(2))] += 1
                break
    return props.most_common(1)[0][0] if props else None


def claim_keep(claim: str | None, lines: list[str], pairs: frozenset[str] = frozenset()) -> frozenset[str]:
    """The claim's capitalised words, which are no names in testimony ("the trip to Paris"), less the words of any
    name a speaker frame introduces: "Witness Ann says ..." keeps Ann a person when the claim is "Ann was at home"."""
    keep = frozenset(w for w in re.findall(NAME, claim or "") if is_cap(w))
    if not keep:
        return keep
    spk = {w for ln in lines for w in (speaker_of(ln, frozenset(), pairs) or "").split()}
    return keep - spk


_SP = r"[^\S\n]+"  # groups: spaces within one line
GROUP_WORD = r"(?:[A-Za-z][A-Za-z-]+)"
GROUP_NOUN = rf"{GROUP_WORD}(?:{_SP}{GROUP_WORD}){{0,2}}"  # groups: "committee", "Committee", "JURY", "review panel"
_GROUP_TAIL = r"(?P<l>(?:[^.;:\n!?]|\.\x00)+?)[^\S\n]*(?=[.;:\n!?](?!\x00)|$)"  # "Dr.\x00 Ann": protect_dots
GROUP_FRAMES = (  # groups: a named group and its members, each frame read from the opening of its sentence
    re.compile(
        rf"\b(?i:the){_SP}(?P<g>{GROUP_NOUN}){_SP}(?i:(?:consists|consisted){_SP}of|(?:is|was){_SP}made{_SP}up{_SP}of|"
        rf"comprises|comprised|(?:is|was){_SP}(?:composed{_SP}of|formed{_SP}by)){_SP}{_GROUP_TAIL}"
    ),
    re.compile(rf"\b(?i:the{_SP}members{_SP}of{_SP}the){_SP}(?P<g>{GROUP_NOUN}){_SP}(?i:are|were){_SP}{_GROUP_TAIL}"),
    re.compile(
        rf"(?:^|(?<=[.;:\n!?])(?!\x00))[^\S]*(?P<l>(?:[^.;:\n!?]|\.\x00)+?){_SP}(?i:form|formed|make{_SP}up|"
        rf"made{_SP}up|constitute|constituted){_SP}(?i:the){_SP}(?P<g>{GROUP_NOUN})[^\S\n]*(?=[.;:\n!?](?!\x00)|$)"
    ),
    # anchored at a sentence start: one scan of a long sentence, not one per word
)
UNASSERTED = re.compile(
    r"(?i)(?:suppose|supposing|assume|assuming|imagine|if|unless|whether|perhaps|maybe|possibly|"
    r"nobody|no|not|never|neither|nor|it)$"
)  # groups: a sentence that opens so asserts no definition
REPORTED_LEAD = re.compile(  # groups: a clause before a colon that makes what follows someone's words or a supposition
    rf"(?i)\b(?:{SPEECH}|say|said|says|state|claim|write|wrote|writes|add|added|adds|reply|replied|replies|"
    r"announce|announced|announces|testify|declare|suppose|supposing|assume|assuming|imagine|hypothetically|"
    r"what if|if|let us say|let's say)\b"
)
GROUP_ITEM = re.compile(r"[^\W\d_][\w'’.\x00-]*(?:\s+[^\W\d_][\w'’.\x00-]*){0,3}")
QUOTES = "\"“”'‘’«»"


def _group_key(g: str) -> str:
    return " ".join(g.lower().split())


def _speaker_label(clause: str, declared: bool = False) -> bool:
    """groups: "Witness Ann", "Dr. Ann Lee": a clause that is only a speaker's name, as before a turn's colon."""
    text = clause.replace("\x00", "")
    explicit = re.match(r"(?i)^\s*(?:the\s+)?witness\s+", text)
    name = text[explicit.end() :].strip() if explicit else text.strip()
    if declared and explicit:
        return bool(GROUP_ITEM.fullmatch(name))
    ws = name.split()
    return 0 < len(ws) <= 4 and all(
        (is_cap(w) and (explicit or not stopword(w.rstrip(".")))) or re.fullmatch(TITLE + r"\.?", w) for w in ws
    )


def _group_in_quote(text: str, pos: int) -> bool:
    """Quotation state across physical lines; lexical apostrophes open no quotation."""
    pairs = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»"}
    stack: list[tuple[str, bool]] = []
    for i, char in enumerate(text[:pos]):
        before = text[i - 1] if i else ""
        after = text[i + 1] if i + 1 < len(text) else ""
        if char in "'’" and before.isalnum() and (after.isalnum() or not stack or stack[-1][0] != char):
            continue
        if stack and char == stack[-1][0]:
            following = re.match(r"\s+([^\W\d_][\w'’-]*)", text[i + 1 :])
            tail = text[i + 1 : pos].lstrip()
            quote_tail = tail.replace("\x00", "").strip()
            end = re.search(r"[.!?](?!\x00)(?=\s|$)", tail)
            if end:
                tail = tail[: end.end()]
            tail = tail.replace("\x00", "").strip()
            report_tag = QUOTE_TAG.match(quote_tail) or NAMED_TAG.match(", " + tail)
            # Clause quotations can contain possessives; inline quoted phrases
            # still close before a following noun.
            boundary = re.compile(
                r"(?i)(?:is|are|was|were|be|been|being|has|have|had|do|does|did|can|could|"
                r"may|might|must|shall|should|will|would|the|a|an|this|that|these|those|"
                r"and|but|or|as|according|per|said|swore|thought|held)"
            )
            if (
                char in "'’"
                and before.lower() == "s"
                and stack[-1][1]
                and following
                and not boundary.fullmatch(following.group(1))
                and not report_tag
            ):
                continue
            stack.pop()
        elif char in pairs and (not before.isalnum() or char in "“‘«"):
            row_start = text.rfind("\n", 0, i) + 1
            row_end = text.find("\n", i)
            if row_end < 0:
                row_end = len(text)
            standalone = not text[row_start:i].strip() and not text[i + 1 : row_end].strip()
            lead = re.split(r"[.!?;:](?!\x00)|\n[^\S\n]*\n", text[:i])[-1].strip()
            clause_open = standalone or not lead or bool(re.search(rf"(?i)\b(?:{SPEECH})(?:\s+that)?$", lead))
            stack.append((pairs[char], clause_open))
    return bool(stack)


def _asserted_at(t: str, pos: int, end: int) -> bool:
    """groups: whether the definition t[pos:end] is asserted: a sentence of its own (nothing but spaces opens it, it
    ends at its own full stop or line end, no quotation mark after it), in no open quotation of its line, and the clause
    before a colon that introduces it reports, supposes or labels nothing ("Alice says:", "Suppose:", "Witness Ann:";
    the puzzle's "following facts:" asserts)."""
    start = max((x.end() for x in re.finditer(r"[.!?;:\n](?!\x00)", t[:pos])), default=0)
    if not re.fullmatch(r"\s*", t[start:pos]):
        return False
    if not re.match(r"(?:[.!\n]|$)(?!\x00)[^\S\n]*(?:$|\n|[^\s" + QUOTES + r")\]])", t[end:]):
        return False  # the sentence goes on ("A and B; it says ...", "\" is false", ": ...")
    if _group_in_quote(t, pos):
        return False
    head = re.sub(r"[\s\"“'‘(]+$", "", t[:start])
    # A line break inside a denial, condition or reporting frame keeps its
    # complement in that frame. Complete preceding statements remain separate.
    prior = re.split(r"[.!?;\n](?!\x00)", head)[-1]
    if UNASSERTED.fullmatch(prior.strip()):
        return False
    if re.search(r"(?i)\b(?:that|if|unless|whether|suppose|supposing|assume|assuming|imagine)$", prior):
        return False
    report = re.search(rf"(?i)\b(?:{SPEECH})$", prior)
    if report:
        subject = re.sub(rf"(?i)(?:\s+(?:{SPEECH_MODIFIER}))+$", "", prior[: report.start()].strip())
        if _speaker_label(subject) or UNASSERTED.fullmatch(subject) or GENERIC_REPORT.fullmatch(prior + " that"):
            return False
    if head.endswith(":"):
        clause = re.split(r"[.!?;\n](?!\x00)", head[:-1])[-1]
        if (
            UNASSERTED.fullmatch(clause.strip())
            or REPORTED_LEAD.search(clause)
            or _speaker_label(clause, declared=True)
        ):
            return False
    return True


def group_defs(text: str) -> list[tuple[str, list[str]]]:
    """groups: (group noun, items) for each definition the text asserts (_asserted_at: "It is false that the committee
    consists of A and B", 'Ann says: "The jury consists of A and B."' and "Suppose: ..." define nothing), two or more
    items, each a capitalised name or "the <group noun>" (a nested group). The noun is case-folded ("the Committee",
    "the COMMITTEE": "committee")."""
    t = protect_dots(text)  # "Dr. Ann": no sentence end
    out = []
    for rx in GROUP_FRAMES:
        for m in rx.finditer(t):
            if not _asserted_at(t, m.start("l") if rx is GROUP_FRAMES[2] else m.start(), m.end()):
                continue
            items = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+|\s*&\s*", m.group("l")) if x.strip()]
            if not items or UNASSERTED.match(items[0].split()[0]):
                continue
            ok = len(items) >= 2 and all(
                re.fullmatch(rf"(?i:the)\s+{GROUP_NOUN}", x)
                or (GROUP_ITEM.fullmatch(x) and all(is_cap(w) and not stopword(w) for w in x.split()))
                for x in items
            )
            if ok:
                out.append((_group_key(m.group("g")), [x.replace("\x00", "") for x in items]))
    return out


def groups_of(text: str) -> dict[str, list[str]]:
    """groups: group noun -> its members' names; the first definition of a noun holds; an item "the <noun>" of a
    defined group stands for that group's members (nested groups, in any order of definition; each group expanded
    once, a cycle or an undefined inner group gives no members)."""
    raw: dict[str, list[str]] = {}
    for g, items in group_defs(text):
        raw.setdefault(g, items)
    done: dict[str, list[str] | None] = {}

    def expand(g: str, visiting: frozenset) -> list[str] | None:
        if g in done:
            return done[g]
        out: list[str] | None = []
        for x in raw[g]:
            m = re.fullmatch(r"(?i:the)\s+(.+)", x)
            if m:
                k = _group_key(m.group(1))
                sub = expand(k, visiting | {k}) if k in raw and k not in visiting else None
                if sub is None:
                    out = None
                    break
                out += [y for y in sub if y not in out]
            elif x not in out:
                out.append(x)
        done[g] = out
        return out

    res = {}
    for g in raw:
        mem = expand(g, frozenset({g}))
        if mem and len(mem) >= 2:
            res[g] = mem
    return res


def _group_spans(text: str, groups) -> list[tuple[int, int, str]]:
    """groups: (start, end, noun) of each "the <noun>" of a defined group in text, the longest noun first and no two
    overlapping ("the committee panel" is never "the committee")."""
    out: list[tuple[int, int, str]] = []
    for g in sorted(groups, key=len, reverse=True):
        noun = r"\s+".join(map(re.escape, g.split()))
        for m in re.finditer(rf"(?i)\bthe\s+{noun}\b", text):
            if not any(a < m.end() and m.start() < b for a, b, _ in out):
                out.append((m.start(), m.end(), g))
    return sorted(out)


def group_nouns_said(text: str) -> set[str]:
    """groups: the words of a defined group's noun where the text writes "the <noun>", and the whole noun, as written and
    capitalised ("JURY", "Jury"): no person. A word the text also writes outside every group's noun ("Green says ..."
    beside "the Green Committee") stays a name."""
    spans = _group_spans(text, groups_of(text))
    rest, k = [], 0
    for a, b, _ in spans:
        rest.append(text[k:a])
        k = b
    rest = " ".join(rest + [text[k:]])
    outside = {w.casefold() for w in re.findall(r"[^\W\d_][\w'’-]*", rest) if is_cap(w)}
    out = set()
    for a, b, _ in spans:
        ws = text[a:b].split()[1:]
        caps = [w for w in ws if is_cap(w)]
        out |= {v for w in caps if w.casefold() not in outside for v in (w, w.capitalize())}
        if len(caps) == len(ws):
            out |= {" ".join(ws), " ".join(w.capitalize() for w in ws)}
    return out


def group_line(line: str, groups: dict) -> tuple[str, str] | None:
    """groups: (group noun, report) when the line's subject is a defined group that speaks ("The committee panel says
    that T is P"); the longest noun that matches, so "the committee panel" is never "the committee"."""
    for g in sorted(groups, key=len, reverse=True):
        noun = r"\s+".join(map(re.escape, g.split()))
        m = re.match(rf"(?i)\W*the\s+{noun}\s+(?P<r>(?:\w+ly\s+)?(?:{SPEECH})\b.*)$", line)
        if m:
            return g, m.group("r")
    return None


def group_said(line: str, groups: dict[str, list[str]]) -> str | None:
    """The report after a speaking group's noun ("says that T is P"), or None."""
    gl = group_line(line, groups)
    return gl[1] if gl else None


def group_speakers(line: str, groups: dict[str, list[str]]) -> list[str] | None:
    """The members of the group that speaks the line (the same match as group_said), or None."""
    gl = group_line(line, groups)
    return groups[gl[0]] if gl else None


GROUP_PH = "Qzgroupvox"  # groups: a name no puzzle uses, put where a group's noun stands to read the line's frame


def group_speaking(line: str, groups) -> tuple[int, int, str] | None:
    """groups: (start, end, noun) of the "the <noun>" a defined group speaks the line from, in any frame the parser
    reads for one person ("According to the panel, C is P", "C is P, according to the panel", "The panel: ..."): the
    span read as one name, the line's speech frame names it its speaker. A group the line speaks about is no speaker."""
    for a, b, g in _group_spans(line, groups):
        frame = speech_frame(line[:a] + GROUP_PH + line[b:])
        if frame and "name" in frame.re.groupindex and (frame.group("name") or "").strip() == GROUP_PH:
            return a, b, g
    return None


def turn_content(line: str) -> tuple[str, str] | None:
    """(speaker, content) of a line joined by narrated() from a turn sentence and a frameless one; a title's
    or a suffix's dot ("Dr. Ann", "Ann Jr.") ends no sentence (protect_dots)."""
    parts = [x.replace("\x00", "") for x in re.split(r"(?<=[.!])\s+", protect_dots(line), maxsplit=1)]
    if len(parts) == 2 and (n := turn_of(parts[0])) and frameless(parts[1]):
        return n, parts[1].rstrip(".")
    return None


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
    pairs = p.pairs | {w.casefold() for w in witnesses or [] if isinstance(w, str) and ", " in w}
    keep = claim_keep(p.claim, p.lines, pairs) - set(witnesses or [])
    keep |= group_nouns_said("\n".join(p.lines + [p.rule or ""])) - set(witnesses or [])
    introduced = established_speech_names(p.lines, witnesses, p.attack)
    expanded = []
    groups = groups_of("\n".join(p.lines + [p.rule or ""]))

    def plain(line: str) -> list[str]:
        frame = speech_frame(line)
        if frame and frame.re in (PASSIVE_SPEECH, TRAILING_SPEECH, JOINT_SPEECH):
            spans = speech_names(line, known=introduced)
            return [name + " says that " + speech_content(frame) for _, _, name in spans]
        return [line]

    for line in p.lines:
        turn = turn_content(line)
        gl = group_line(line, groups) if groups else None
        gs = group_speaking(line, groups) if groups and not gl else None
        if turn:
            expanded.append(f"{turn[0]} says that {turn[1]}")
        elif gl:  # groups: "The committee says that ...": every member says it
            expanded.extend(f"{m} {gl[1]}" for m in groups[gl[0]])
        elif gs:  # groups: "According to the panel, ...": the line once per member, the member in the group's place
            for m in groups[gs[2]]:
                expanded.extend(plain(line[: gs[0]] + m + line[gs[1] :]))
        else:
            expanded.extend(plain(line))
    p = Puzzle(p.rule, p.attack, expanded, p.claim, p.multi, p.question, pairs)
    for ln in p.lines:
        spk = speaker_of(ln, keep, introduced, pairs)
        if not spk and (framed := speech_names(ln, known=introduced)):
            spk = framed[0][2]
        if spk:
            spk = next((n for n in witnesses or [] if n.casefold() == spk.casefold()), spk)
        if spk and spk.casefold() not in {n.casefold() for n in g.speakers}:
            g.speakers.append(spk)
    known = set(g.speakers) | set(witnesses or [])
    keep = keep - known
    attack = p.attack or guess_attack(p.lines, known, keep, pairs)
    idx = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def name(letter: str | None, names: list[str]) -> str | None:
        k = idx.find(letter.strip().upper()) if letter and len(letter.strip()) == 1 else -1
        return names[k] if 0 <= k < len(names) else None

    for ln in p.lines:
        template, names = slot(ln, known, keep, attack, pairs=pairs)
        if not names:
            continue
        # A complete slotted subject list shares one literal attack property.
        # Each confirmed name occupies one slot, including comma-form names.
        listed = None
        for fr in FRAMES:
            fm = fr.match(template)
            lm = (
                re.fullmatch(
                    r"([A-Z](?:\s*(?:,\s*(?:and\s+)?|and\s+|&)\s*[A-Z])+)\s+"
                    r"(?:are|were|have been|had been)\s+(.+?)[.!]?",
                    fm[2],
                )
                if fm
                else None
            )
            if lm and norm(lm[2]) in ({norm(attack or "")} | (LEXICON if policy == "lexicon" else set())):
                listed = (fm[1], re.findall(r"[A-Z]", lm[1]))
                break
        if listed:
            speaker = name(listed[0], names)
            if speaker:
                if speaker not in g.speakers:
                    g.speakers.append(speaker)
                g.attacks.update((speaker, target) for letter in listed[1] if (target := name(letter, names)))
                continue
        got = read_rules(template, attack, policy)
        direct = speech_frame(ln)
        framed = speech_names(ln, known=known)
        modifiers = (
            ln[framed[0][1] : direct.end("name")].strip() if direct and direct.re is DIRECT_SPEECH and framed else ""
        )
        from monologos import polarity

        uncertain_modifiers = bool(modifiers and polarity.UNSURE.search(modifiers))
        if (
            got is None
            and modifiers
            and not uncertain_modifiers
            and all(speech_modifier(word) for word in modifiers.split())
        ):
            # The shared name span identified these adverbs outside the speaker.
            # Preserve the reporting verb/content and use the existing finite-frame reader.
            finite = ln[: framed[0][1]] + ln[direct.end("name") :]
            template, names = slot(finite, known, keep, attack, pairs=pairs)
            got = read_rules(template, attack, policy)
        group = group_attack(template, attack, policy) if got is None else None
        if group and all(name(x, names) for x in group[1]):
            speaker = name(group[0], names)
            if speaker not in g.speakers:
                g.speakers.append(speaker)
            g.attacks.update((speaker, name(x, names)) for x in group[1])
            continue
        query_target = name(got[2], names) if got and got[1] == "attack" else None
        unnamed_fact = (
            query_target is not None
            and query_target.split()[0].casefold() in {"the", "a", "an"}
            and query_target.casefold() not in {n.casefold() for n in known}
        )
        if (
            direct
            and framed
            and not uncertain_modifiers
            and p.claim
            and norm(direct.group("content")) == norm(p.claim)
            and (got is None or got[1] == "statement" or unnamed_fact)
        ):
            # A claim may itself mention a noun also used as somebody's name.
            # Its original content is authoritative; placeholder letters lose that text.
            names = [next((n for n in known if n.casefold() == framed[0][2].casefold()), framed[0][2])]
            got = ("A", "statement", None, direct.group("content"))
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


_CRED = (
    r"(?:believed|trusted|believable|credible|trustworthy|reliable|dependable|honest|truthful|"
    r"relied\s+(?:up)?on|depended\s+(?:up)?on|taken\s+at\s+(?:their|his|her|its)\s+word|"
    r"(?:considered|regarded\s+as|accepted\s+as)\s+(?:an?\s+)?(?:credible|reliable|trustworthy|believable|truthful|"
    r"honest)(?:\s+(?:witness|source|person))?)(?:\s+for\s+[\w\s]+?)?(?:\s+at\s+all)?"
)
_GOOD = r"(?:believable|credible|trustworthy|reliable|dependable|honest|truthful|good)"
_MODAL = r"(?:can|could|should|must|might|would|shall|may|will)"
_SUBJ = (
    r"(?:the\s+(?:testimony|word|account|statements?|evidence)\s+of\s+)?(?:the\s+)?(?:witness\s+)?"
    r"(?P<n>[^\W\d_].*?)"
)
_JUDGE = r"(?:we|one|you|the\s+(?:court|jury|tribunal|panel|judge|reader))"
_TRUST = r"(?:believe|trust|credit|rely\s+(?:up)?on|depend\s+(?:up)?on)"
_FIT = r"(?:proper|permissible|advisable|wise|reasonable|safe|right|sensible)"
ABOUT_MORE = [
    re.compile(x, re.I)
    for x in (  # the open models' wordings of a question about one witness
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
    )
]
ABOUT_WIDE = re.compile(  # "is X a witness we can believe?", read only by pipeline (about_name(wide=True)); the
    # rules reader keeps reading it as a claim, since its graph misses most attacks in the puzzles that word it so
    rf"^is\s+{_SUBJ}\s+an?\s+(?:{_GOOD}\s+)?(?:witness|source|person)(?:\s+(?:that|whom))?\s+{_JUDGE}\s+{_MODAL}\s+{_TRUST}$",
    re.I,
)
_ABOUT_TAIL = re.compile(  # a qualifying clause after the question proper: "..., even though ...", "... simply because"
    r"(?:\s*,\s*|\s+)(?:even\s+though|although|though|given(?:\s+that)?|despite|provided(?:\s+that)?|considering|"
    r"simply\s+because|because|since|when|while|or\s+(?:does|do|did|is|are|was|should|can|could|would|has|have))\b.*$",
    re.I,
)


def about_name(question: str, wide: bool = False) -> str | None:
    """The witness a binary question asks about ("Can Alice be believed?", "Is Alice a believable witness?"); `wide`
    also reads ABOUT_WIDE."""
    q = question.strip()
    m = ABOUT.match(q)
    n = _about_witness(next(g for g in m.groups() if g)) if m else None
    if n is None:  # other wordings, without a qualifying clause after the question proper
        core = _ABOUT_TAIL.sub("", q.rstrip("?").strip()).strip()
        m = next((x for r in ABOUT_MORE + [ABOUT_WIDE] * wide if (x := r.match(core))), None)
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
    p = parse(prompt, multi, frames=True)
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
            pred["binary"], graphs["binary"] = answer(
                r["binary_prompt"], mode, model, memo, policy, r.get("witnesses"), rebut, multi=False
            )
        if "multi_label_prompt" in r:
            pred["multi_label"], graphs["multi"] = answer(
                r["multi_label_prompt"], mode, model, memo, policy, r.get("witnesses"), rebut, multi=True
            )
        if trace is not None:
            trace.append(
                {"id": r["id"]}
                | {
                    k: {
                        "speakers": sorted(g.speakers),
                        "attacks": sorted(g.attacks),
                        "claimers": sorted(g.claimers),
                        "unread": g.unread,
                    }
                    for k, g in graphs.items()
                }
            )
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
            if not isinstance(p.get("multi_label"), list):  # no answer is a wrong answer, as in evaluate
                f1s.append(0.0)
                continue
            gold = {x.lower() for x in r["multi_label"]}
            got = {x.lower() for x in p["multi_label"]}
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
    ap.add_argument(
        "--rebut", action="store_true", help="a statement negating another witness's statement attacks them"
    )
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.data.open(encoding="utf-8")]
    trace: list | None = [] if a.trace else None
    preds = run(rows, a.mode, a.model, a.attacks, trace, a.rebut)
    if a.trace and trace is not None:
        a.trace.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trace), encoding="utf-8")
    ids = [p["id"] for p in preds]
    assert ids == [r["id"] for r in rows] and len(set(ids)) == len(ids), "ids must match the input, once each"
    for p in preds:
        assert p.get("binary") in ("yes", "no") and isinstance(p.get("multi_label"), list), p["id"]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
    if a.cmd == "eval":
        res = score(rows, preds)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
