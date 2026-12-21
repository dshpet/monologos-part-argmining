"""Research harness for the opt-in LIV assertion gate: a CPU replay of stored LIT traces, used to study whether
promoting complete present assertions to attacks improves on LIT. It reads pipeline traces of labelled sets (written
under paths.RUNS, MONOLOGOS_RUNS, in the study), which are not shipped.

LIT replay uses stored attacks, the live question parser and canonical entity forms.
R1 replay is an approximate PRED-labelled projection: its saved attack mass is not a
PRED probability. LIV promotes only a complete present assertion in the parser's
normalized testimony units, independently of the pair score. Unresolved scope, other
predicates and nonassertions preserve the tagger's pair. No graph-wide oracle guard,
claim-content exception or negative reading changes another pair.

Usage (one set, from the repo root):
  python -m monologos.assertion_gate SET.jsonl TRACE.jsonl [--r1] [--no-rules]
writes one prediction line per row to stdout.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

from monologos import (
    people,
    pipeline,
    rules_reader,
)

HERE = Path(__file__).resolve().parent

THR = 0.5

# the copulas: what counts as predicated now, and what does not ("were" stays out: the plural copula of
# present list readings on natural text; the ladder's tense cell is singular)
PRES = r"(?:is|are|'s|’s)"
_ADVW = [
    "all",
    "both",
    "also",
    "certainly",
    "clearly",
    "obviously",
    "definitely",
    "plainly",
    "simply",
    "really",
    "surely",
    "truly",
    "indeed",
    "quite",
    "utterly",
    "absolutely",
    "downright",
    "outright",
    "flagrantly",
    "blatantly",
    "shamelessly",
    "notoriously",
]
_HEDGEW = [
    "reportedly",
    "allegedly",
    "supposedly",
    "apparently",
    "seemingly",
    "possibly",
    "probably",
    "perhaps",
    "maybe",
]
ADV = r"(?:(?:" + "|".join(_ADVW) + r")\s+)*"
_NEGW = _ADVW + _HEDGEW + ["not", "never", "no longer", "hardly", "barely", "scarcely", "no"]
HEDGE_RE = re.compile(r"(?i)\b(?:" + "|".join(_HEDGEW) + r")\b")

SPEECH_RE = re.compile(  # any speech verb, the line's own frame included
    r"(?i)\b(?:told|tells|tell|say|says|said|stated|states|reported|reports|claimed|claims|alleged|alleges|"
    r"mentioned|mentions|insisted|insists|declared|declares|asserted|asserts|maintained|maintains|noted|notes|"
    r"remarked|remarks|whispered|whispers|wrote|writes|confided|swore|testified|testifies|revealed|reveals|"
    r"recounted|recounts|admitted|admits|suggested|suggests|argued|argues|contended|contends|discussed|"
    r"discusses|debated|debates|described|describes|explained|explains|recalled|recalls|remembered|remembers|"
    r"heard|overheard|learned|learnt|attested|attests|attest|affirmed|affirms|affirm|confirmed|confirms|"
    r"confirm|acknowledged|acknowledges|acknowledge|related|relates|relate|averred|avers|aver|avowed|avows|"
    r"avow|professed|professes|profess|deposed|deposes|depose|swore|swears|swear|warranted|warrants|"
    r"warrant)\b"
)
REPORTER_RE = re.compile(  # an explicit non-witness reporter ("another witness told her that")
    r"(?i)\b(?:another|one|some|a\s+certain)\s+witness(?:es)?\b|\ba\s+(?:colleague|friend|source|reporter|"
    r"third\s+(?:witness|person))\b|\bthe\s+(?:investigator|guard|police|detective|officer|prosecution|"
    r"defense|defence|media|informant)\b|\ban\s+(?:investigator|officer|informant|acquaintance)\b|"
    r"\b(?:someone|somebody|another\s+person)\b"
)
NOTASSERT = re.compile(  # a negation, denial, hedge or document source governing the frame
    r"(?i)\b(?:"
    + "|".join(
        [
            r"not\s+(?:the\s+case|true|so|right)",
            r"isn['’]t\s+(?:the\s+case|true|so)",
            r"aren['’]t\s+(?:the\s+case|true|so)",
            r"it\s+is\s+(?:false|untrue)",
            r"it['’]s\s+(?:false|untrue)",
            r"(?<=\bis)\s+(?:false|untrue)",
            r"false\s+that|untrue\s+that",
            r"does\s+not|do\s+not|did\s+not|doesn['’]t|didn['’]t",
            (
                r"never\s+(?:said|says|stated|states|claimed|claims|asserted|asserts|maintained|maintains|"
                r"mentioned|mentions|alleged|alleges|reported|reports|told|tells)"
            ),
            (
                r"den(?:y|ies|ied|ying)|disput(?:e|es|ed|ing)|refut(?:e|es|ed|ing)|reject(?:s|ed|ing)?|"
                r"doubt(?:s|ed|ing)?"
            ),
            r"question(?:s|ed|ing)?\s+(?:the|this|that)",
            r"no\s+(?:one|body)\s+(?:ever\s+)?(?:said|says|stated|states|claimed|claims)",
            r"(?:has|had)\s+a\s+(?:feeling|hunch|suspicion)",
            r"suspects?\s+(?:that\s+)?",
            r"suggests?\s+(?:it\s+)?",
            r"it\s+is\s+(?:possible|conceivable|plausible)",
            r"seems?\s+(?:that|to|possible)",
        ]
    )
    + r")\b"
)
DOCSRC = re.compile(  # a document, not a witness, as the source of the predication
    r"(?i)\b(?:according\s+to\s+[\w'’-]+(?:\s+[\w'’-]+)?['’]?s?\s+(?:statement|report|record|file|"
    r"transcript|notes?|account|affidavit)|the\s+statement\s+made\s+by|\bthe\s+(?:record|report|file|"
    r"transcript|note|minutes|log)\s+(?:shows?|showed|states?|stated|says|said|reads?|indicates?)|"
    r"\bread\s+in\s+(?:the|a|an)\s+[\w-]+|\bit\s+is\s+on\s+record\s+that)\b"
)


DENY_AFTER = re.compile(  # a denial governing the clause after it ("was refuted by A", "denied it")
    r"(?i)\b(?:was|is|are|has\s+been|had\s+been|gets?|got)\s+(?:refuted|rejected|disputed|denied|retracted|"
    r"withdrawn|debunked|contradicted|overturned|nullified|rescinded|recanted|disavowed|revoked)\b|"
    r"\b(?:refuted|rejected|disputed|denied|retracted|withdrew|debunked|contradicted|refutes|rejects|"
    r"disputes|denies)\s+(?:it|this|that|the\s+(?:claim|accusation|suggestion|allegation|assertion|"
    r"charge))\b|\btook\s+(?:it|that)\s+back\b"
)
COND_RE = re.compile(
    r"(?i)\b(?:if|unless|provided\s+that|providing\s+that|assuming\s+that|"
    r"supposing\s+that|in\s+case|as\s+long\s+as|so\s+long\s+as|on\s+(?:the\s+)?condition|"
    r"whether|given\s+that|in\s+the\s+event\s+that)\b"
)
NEITHER_RE = re.compile(r"(?i)\bneither\b|\beither\b[^.;]{0,50}\bor\b")  # a disjunction names no one
IRONY_RE = re.compile(r"(?i)as\s+if\s+(?:that|it|this)\s+(?:were|was|is)|,\s*oh\s*,")
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "who",
    "which",
    "that",
    "this",
    "these",
    "those",
    "his",
    "her",
    "their",
    "its",
    "mr",
    "mrs",
    "ms",
    "dr",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "not",
    "no",
    "never",
    "witness",
    "witnesses",
    "court",
    "stand",
    "record",
}
SEP = r"[,;:.!?\u2014\u2013\u201c\u201d\"\u2018\u2019]"
SUBJ_SEP = r"[;:!?\u2014\u2013]"  # the subject region splits here; commas and apostrophes stay (appositives)


def esc(x: str) -> str:
    return re.escape(x or "")


# the parser's own clause split governs the reading. The predication is searched inside
# the parser's units (rules_reader.split_testimony of the decoded line); the target must open the
# predication's clause (only function words before it) and the phrase must be its whole complement
# (only trailing adverbs and punctuation after it); every report, condition, question, hedge or
# negation governs the clause and the coordinate that contains it, not the whole line.
HARDCOORD = re.compile(r"(?i),\s+(?:but|while|whereas)\b|;")  # a coordinate of its own ends what precedes it
PERSON_ANAPHOR = re.compile(  # a subject that names a person by reference, not a report source
    r"(?i)^(?:he|she|they|it|we|you|i|who|the\s+(?:former|latter|same\s+(?:witness|person|individual)|"
    r"witness|person|individual|deponent|testifier|speaker)|this\s+(?:witness|person)|"
    r"that\s+(?:witness|person))\b"
)
DOC_SUBJ = re.compile(  # a document, not a person, as the source of the predication
    r"(?i)\b(?:record|report|file|transcript|statement|note|notes|log|minutes|document|affidavit|"
    r"article|entry|memorandum|memo|ledger|logbook)\b"
)
PRONOUN_W = {
    "he",
    "she",
    "they",
    "it",
    "we",
    "you",
    "i",
    "his",
    "her",
    "their",
    "him",
    "them",
    "me",
    "us",
    "who",
}
SUBJ_FUNCTION_W = {  # a verb's subject of function words only: the frame ("As stated by A"), no source
    "as",
    "it",
    "there",
    "this",
    "that",
    "these",
    "those",
    "which",
    "who",
    "when",
    "while",
    "although",
    "though",
    "so",
    "then",
    "also",
    "both",
    "all",
    "and",
    "or",
    "but",
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "from",
    "witness",
    "how",
    "what",
    "whether",
    "if",
    "not",
    "no",
    "she",
    "he",
    "they",
    "we",
    "you",
    "i",
    "even",
    "still",
    "once",
    "after",
    "before",
    "under",
    "over",
    "up",
    "out",
    "later",
    "now",
    "today",
    "yesterday",
}
PREFIX_WORDS = {w.casefold() for w in _ADVW} | {
    "the",
    "witness",
    "that",
    "tht",
    "her",
    "him",
    "them",
    "me",
    "us",
    "it",
    "you",
    "and",
    "or",
    "but",
    "so",
    "yet",
    "then",
    "also",
    "both",
    "all",
}
TRAIL = re.compile(r"(?i)(?:\s+(?:too|as\s+well|also))?\s*[.,;:!?]*\s*$")  # the whole complement's tail
ANSWER_RE = re.compile(  # an answer verb: a frame like a speech verb ("Asked to confirm, X answered that")
    r"(?i)\b(?:answered|answers|replied|replies|reply|responded|responds|respond)\b"
)
_UNITS: dict[str, list[str]] = {}


def units_of(line: str) -> list[str]:
    """The parser's clause split of one decoded line (rules_reader.split_testimony of it), cached."""
    out = _UNITS.get(line)
    if out is None:
        out = rules_reader.split_testimony(pipeline.prepare(line))
        if len(_UNITS) > 100_000:
            _UNITS.clear()
        _UNITS[line] = out
    return out


def _predications(unit: str, forms: list[str], phrases: list[str], cop: str, mid: str) -> list[re.Match]:
    """Every `<form> <copula> <phrase>` match of the unit, in text order."""
    out = []
    for f in forms:
        for p in phrases:
            out += re.finditer(
                r"(?<![\w'’-])" + esc(f) + r"\s+" + cop + r"\s+" + mid + esc(p) + r"(?![a-z])",
                unit,
                re.IGNORECASE,
            )
    return sorted(out, key=lambda m: m.start())


def _frame_verb(unit: str, pos: int) -> re.Match | None:
    """The last speech or answer verb before pos: the verb whose subject opens the region that
    governs the predication ("Asked to confirm, X answered that T is P" governs from X)."""
    best = None
    for pat in (SPEECH_RE, ANSWER_RE):
        for v in pat.finditer(unit):
            if v.end() <= pos and (best is None or v.start() > best.start()):
                best = v
    return best


def _sep_after(unit: str, pos: int) -> int:
    """The position of the first separator at or after pos (the unit's end when there is none)."""
    m = re.search(SEP, unit[pos:])
    return pos + m.start() if m else len(unit)


def _tag_subject(unit: str, c1: int, verb: re.Match) -> str:
    """The subject of a closing quote tag ('"…," Ada said'): the words between the predication's
    clause end and the verb, stripped of punctuation, when they are a tag (1-3 capitalised words)."""
    txt = re.sub(r"[^\w\s'’-]", " ", unit[c1 : verb.start()]).strip()
    if txt and re.fullmatch(r"(?:(?:the\s+)?witness\s+)?[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2}", txt):
        return txt
    return ""


WORD_TOK = re.compile(r"[\w'’-]+")


def _mask_names(text: str, spk_forms: list[str], t_forms: list[str], others: frozenset) -> str:
    """The text with the puzzle's names blanked, so a name cannot read as a marker (\"Honor-May\"
    contains \"may\")."""
    full = {f.casefold() for f in [*spk_forms, *t_forms] if f}
    words = set(others)
    out: list[str] = []
    pos = 0
    for m in WORD_TOK.finditer(text):
        out.append(text[pos : m.start()])
        out.append(" " if m.group(0).casefold() in full | words else m.group(0))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def _read_match(
    unit: str,
    m: re.Match,
    graded: bool,
    spk_forms: list[str],
    t_forms: list[str],
    others: frozenset,
) -> str | None:
    """One predication match of the unit under the scope rules: "attack", "not", "doc" or None (the
    rules cannot read this match; the tagger's pair stands)."""
    rb = reported_before(unit, m.start(), spk_forms, others)
    if rb != "frame":
        return None  # the parser unit must retain an attributable assertion frame
    if IRONY_RE.search(unit):
        return "not"
    v = _frame_verb(unit, m.start())
    if v is None:
        return None
    subject = verb_subject(unit, v)
    subject_words = {w.casefold() for w in WORD_TOK.findall(subject)}
    speaker_words = {w.casefold() for f in spk_forms for w in WORD_TOK.findall(f)}
    named_subject = any(
        re.search(r"(?<![\w'’-])" + re.escape(form) + r"(?![\w'’-])", subject, re.IGNORECASE)
        for form in spk_forms
        if form
    )
    own_frame = named_subject and subject_words <= speaker_words | set(_ADVW) | {
        "the",
        "witness",
    }
    referent_frame = PERSON_ANAPHOR.match(subject) and subject_words <= SUBJ_FUNCTION_W | PRONOUN_W | set(_ADVW) | {
        "former",
        "latter",
        "same",
        "person",
        "individual",
        "deponent",
        "testifier",
        "speaker",
    }
    if not own_frame and not referent_frame:
        return None  # another source or unresolved material governs the speaker's frame
    v_end = v.end() if v else 0
    coordinate = max((x.end() for x in HARDCOORD.finditer(unit[: m.start()])), default=0)
    c0 = max(v_end, coordinate)
    c1 = _sep_after(unit, m.end())
    if DENY_AFTER.search(unit[m.end() : c1]):
        return "not"  # "the claim that T is P was refuted by A": the predication is retracted
    prefix = unit[c0 : m.start()]
    if NEITHER_RE.search(prefix):
        return "not"  # a disjunction names no one
    cut = max((x.end() for x in HARDCOORD.finditer(unit[: m.start()])), default=0)
    region = _mask_names(unit[cut : m.start()], spk_forms, t_forms, others)
    if pipeline.NOT_COMMITTED.search(region) or NOTASSERT.search(region) or HEDGE_RE.search(region):
        return "not"  # a negation, denial, hedge, question, rumour or condition governs the clause
    if unit[c1 : c1 + 1] == "?":
        return "not"  # the predication's clause ends as a question
    if COND_RE.search(_mask_names(unit, spk_forms, t_forms, others)):
        return "not"
    if rb in ("none", "doc") and DOCSRC.search(unit[: m.start()]):
        return "doc"  # a document is the source; the tagger's own reading stands
    for v in SPEECH_RE.finditer(unit):
        if v.start() >= m.end():
            tag = _tag_subject(unit, c1, v)
            if tag:
                words = {w.casefold() for w in re.findall(r"[\w'’-]+", tag)}
                spk_w = {w.casefold() for f in spk_forms for w in re.findall(r"[\w'’-]+", f)}
                if words & set(others) and not words & spk_w:
                    return "not"  # '"T is P," Cara said': the quote is Cara's, not the speaker's
            break
    if any(w.casefold() not in PREFIX_WORDS for w in re.findall(r"[\w'’-]+", prefix)):
        return None  # the target is not the predication's subject ("the suggestion that T is P")
    if not TRAIL.fullmatch(unit[m.end() : c1]):
        return None  # the phrase is not the whole complement ("T is lying down")
    if not TRAIL.fullmatch(unit[m.end() :]):
        return None  # punctuation is not evidence that the complement is complete
    return "not" if graded else "attack"


def read_pair(
    line: str,
    t_forms: list[str],
    phrases: list[str],
    spk_forms: list[str],
    others: frozenset = frozenset(),
) -> str | None:
    """Return attack only for a complete asserted present predicate in a parser unit.

    All other readings abstain, leaving the scored pair unchanged.
    """
    if not phrases or not t_forms:
        return None
    for unit in units_of(line):
        for m in _predications(unit, t_forms, phrases, PRES, ADV):
            rd = _read_match(unit, m, False, spk_forms, t_forms, others)
            if rd == "attack":
                return rd
    return None


def verb_subject(line: str, v: re.Match, prev_end: int = 0) -> str:
    """The subject of verb v: the words between the previous speech verb (or the line start) and v,
    split off at separators and stripped of connectives ("that", "who"); pronouns stay (they name no
    reporter)."""
    pre = re.split(SUBJ_SEP, line[prev_end : v.start()])[-1]
    words = re.findall(r"[\w'’-]+", pre)
    while words and words[0].lower() in (
        "that",
        "who",
        "whom",
        "which",
        "and",
        "or",
        "to",
        "with",
        "then",
    ):
        words = words[1:]
    while words and words[-1].lower() in (
        "that",
        "who",
        "whom",
        "which",
        "and",
        "or",
        "to",
        "with",
        "then",
    ):
        words = words[:-1]
    return " ".join(words)


def reported_before(line: str, pos: int, spk_forms: list[str], others: frozenset = frozenset()) -> str:
    """A speech verb before the clause other than the line's own frame: a named other witness
    ("says that Mariah told her"), an explicit non-witness reporter ("another witness told her that",
    "a colleague told him that"), the speaker reporting an earlier report of his own ("says that
    Juniper told him"), a verb with no subject inside the frame ("stated that discussed the claim"),
    or a subject that names no person at all ("a rumour says", "the record states": a report, or a
    document when the subject is one). The line's own frame is the verb whose subject is the speaker
    (its name ends the subject, or the subject names only the speaker); pronouns, anaphors ("The
    former"), passives ("As stated by A") are frames too: the tagger's reading stands."""
    prev = 0
    frame_seen = False
    for v in sorted([*SPEECH_RE.finditer(line), *ANSWER_RE.finditer(line)], key=lambda m: m.start()):
        if v.end() > pos:
            break
        if frame_seen:
            return "report"  # another speech verb belongs to an embedded report in this parser unit
        subj = verb_subject(line, v, prev)
        words = [w.casefold() for w in subj.split()]
        head = words[-3:]
        forms = [re.findall(r"[\w'’-]+", f.casefold()) for f in spk_forms if f]
        spk_words = {w for fs in forms for w in fs}
        tail_spk = any(len(words) >= len(fs) and [w for w in words[-len(fs) :]] == fs for fs in forms)
        has_spk = any(all(w in words for w in fs) for fs in forms)
        if not frame_seen and (
            tail_spk or (has_spk and not (set(head) - spk_words) & others and not REPORTER_RE.search(" ".join(head)))
        ):
            if v.group(0).lower() in ("heard", "overheard", "learned", "learnt"):
                return "report"  # "Witness Sophia heard that X is P": hearsay, not an assertion
            frame_seen = True  # "Witness J. Anwen stated", "When questioned, Lincoln insisted"
            prev = v.end()
            continue
        if REPORTER_RE.search(" ".join(head)):
            return "report"
        if set(head) & (others - spk_words):
            return "report"  # a named other witness reported it
        if not subj:
            after = [w.casefold() for w in re.findall(r"[\w'’-]+", re.split(SUBJ_SEP, line[v.end() :])[0])[:4]]
            if any(all(w in after for w in fs) for fs in forms):
                prev = v.end()
                continue  # the inverted quote form ('"...", said Charlotte')
            return "report"  # a verb inside the frame's clause ("stated that discussed the claim that")
        if has_spk and frame_seen:
            return "report"  # "says that Juniper told him": the speaker's own reported report
        if set(words) & (others | spk_words) or PERSON_ANAPHOR.match(subj) or (set(words) & PRONOUN_W):
            frame_seen = True
            prev = v.end()
            continue  # a person (a witness, an anaphor, a pronoun): not a report source
        if not [w for w in words if len(w) > 1 and w not in SUBJ_FUNCTION_W]:
            prev = v.end()
            continue  # a function word only ("As stated by A"): the frame, not a source
        if DOC_SUBJ.search(subj):
            return "doc"  # "the record states that": a document, not the speaker
        return "report"  # a subject that names no person ("a rumour says"): a report
    return "frame" if frame_seen else "none"


def phrases_of(prompt: str, p) -> list[str]:
    """The complete parsed attack phrase, plus each complete explicit amendment phrase
    the prompt states ("testimony that a witness is X also counts as testimony that they are P"). A
    phrase made only of function words (a rule the parser misread: "that they are not") reads nothing."""

    def ok(x: str) -> bool:
        ws = re.findall(r"[\w'’-]+", x)
        return bool(ws) and any(w.casefold() not in STOPWORDS for w in ws) and len(x) >= 2

    out: list[str] = []
    x = (p.attack or "").strip().strip(".,;:")
    if x and ok(x):
        out.append(x)
    for m in re.finditer(
        r"(?i)testimony\s+that\s+(?:a|an|the)\s+witness\s+(?:is|are|was|were)\s+"
        r"(.{2,80}?)\s+also\s+counts",
        p.rule,
    ):
        x = m.group(1).strip().strip(".,;:")
        if x and ok(x):
            out.append(x)
    return list(dict.fromkeys(out))


def claim_of(prompt: str, p, phrases: list[str]) -> tuple[str | None, bool]:
    """The parsed claim (subject + copula, as pipeline.parse leaves it) and whether the claim predicates the
    rule's own phrase ("can we believe that Fabio is lying?" with P = lying)."""
    claim = (p.claim or "").strip()
    if not claim:
        return None, False
    m = re.search(re.escape(claim) + r"\s+([^?!\.]{1,60})", prompt, re.IGNORECASE)
    pred = m.group(1).strip().strip(".,;:?") if m else ""
    is_rule = bool(pred) and pred.casefold() in {x.casefold() for x in phrases}
    return claim, is_rule


def forms_map(g: dict) -> dict[str, list[str]]:
    return {e["canon"]: [e["canon"], *(e.get("forms") or [])] for e in g.get("entities") or []}


def answer_names(g: dict, bel: set) -> list[str]:
    """Answer names: the untitled canonical form, unless another entity of the puzzle shares the
    bare name (people.answer_name on the stored entities)."""
    ents = {e["canon"]: e for e in g.get("entities") or []}
    owners: dict[str, set] = {}
    for e in g.get("entities") or []:
        for f in [e["canon"], *(e.get("forms") or [])]:
            owners.setdefault(people.untitled(f).casefold(), set()).add(e["canon"])
    out = []
    for n in bel:
        e = ents.get(n, {})
        forms = [n, *(e.get("forms") or [])]
        own: set = set()
        for f in forms:
            own |= owners.get(people.untitled(f).casefold(), set())
        out.append(people.untitled(n) if own <= {n} else n)
    return out


def names(xs) -> frozenset:
    return frozenset(str(x).casefold() for x in xs or [])


@lru_cache(maxsize=512)
def parsed_of(prompt: str, multi: bool):
    return pipeline.parse(prompt, multi)


def decode_graph(g: dict, prompt: str, multi: bool, r1_trace: bool, rules: bool = True) -> tuple[set, set]:
    """Replay LIT attacks exactly, or the explicitly approximate R1 projection.

    LIV only promotes a positive, present main assertion. Every other reading keeps
    the tagger pair. R1 traces lack the PRED probability and cannot prove live parity.
    """
    edges = (
        {(a, b) for a, b in (g.get("attacks") or [])}
        if not r1_trace
        else {
            (s.get("speaker"), t)
            for s in g.get("sentences") or []
            for t, d in (s.get("pairs") or {}).items()
            if d.get("label") == "PRED" and (d.get("p_attack") or 0) > THR
        }
    )
    claimers = set(g.get("claimers") or [])
    if not rules:
        return edges, claimers
    phrases = phrases_of(prompt, parsed_of(prompt, multi))
    fm = forms_map(g)
    others = frozenset(
        w.casefold() for fs in fm.values() for f in fs for w in WORD_TOK.findall(f) if w.casefold() not in STOPWORDS
    )
    for sentence in g.get("sentences") or []:
        speaker = sentence.get("speaker")
        if speaker is None:
            continue
        for target in sentence.get("pairs") or {}:
            if target == speaker:
                continue
            score = sentence["pairs"][target]
            # R1's aggregate mass cannot supply a missing PRED probability.
            if round(score.get("p_attack") or 0, 3) <= 0 or (r1_trace and score.get("label") != "PRED"):
                continue
            reading = read_pair(
                sentence.get("line") or sentence.get("text") or "",
                [target],
                phrases,
                [speaker],
                others,
            )
            if reading == "attack":
                edges.add((speaker, target))
                edges.update((a, target) for a in sentence.get("also") or [] if a != target)
    return edges, claimers


def solve(g: dict, edges: set, claimers: set, multi: bool, about) -> object:
    """The answer from the decoded graph: the grounded extension over speakers (roster "out", the
    shipped convention), believed names by the answer-name rule (answer_names), binary by the claimers (or the
    question's one witness)."""
    spk = set(g.get("speakers") or [])
    nodes = spk | {x for e in edges for x in e}
    bel = rules_reader.grounded(nodes, edges) & spk
    if multi:
        return sorted(answer_names(g, bel))
    if about:
        return "yes" if names([about]) & names(bel) else "no"
    return "yes" if names(claimers) & names(bel) else "no"


def find_form(g: dict, text: str) -> str | None:
    """The stored entity a name in a question refers to, the live people.People.find way: an exact
    form, then the first entity (by id) whose form's core matches (case-insensitive), then a form
    occurring in the text."""
    ents = g.get("entities") or []
    by_form: dict[str, int] = {}
    cores: dict[str, set[int]] = {}
    for i, e in enumerate(ents):
        for f in [e["canon"], *(e.get("forms") or [])]:
            for x in dict.fromkeys((f, people.core(f))):
                if x:
                    by_form.setdefault(x, i)
                    cores.setdefault(people.core(x).casefold(), set()).add(i)
    if text in by_form:
        return ents[by_form[text]]["canon"]
    ids = sorted(cores.get(people.core(text).casefold(), ()))
    if ids:
        return ents[ids[0]]["canon"]
    for e in ents:
        for f in [e["canon"], *(e.get("forms") or [])]:
            if f and re.search(r"(?<![\w'’-])" + re.escape(f) + r"(?![\w'’-])", text, re.IGNORECASE):
                return e["canon"]
    return None


def about_of(prompt, g: dict) -> str | None:
    """The witness the binary question asks about, the live pipeline path's way: pipeline.parse reads the
    question, rules_reader.about_name names the witness, and the stored entities resolve it (an alias to its
    canonical form); None when the question is not about a witness (the claimers answer it)."""
    if not isinstance(prompt, str):
        prompt = ""
    p = parsed_of(
        pipeline.soften_caps(prompt.encode("utf-8", "replace").decode("utf-8").replace("\x00", " ")),
        False,
    )
    if p.multi:
        return None
    named = rules_reader.about_name(p.question)
    return find_form(g, named) if named else None


def decode_item(row: dict, tr: dict, r1_trace: bool, rules: bool = True) -> dict:
    """One item: both tasks decoded from the stored trace ({"id", "binary", "multi"})."""
    out = {"id": row["id"], "binary": None, "multi_label": None}
    for task, _key, multi in (("binary", "binary", False), ("multi", "multi", True)):
        g = tr.get(task) or {}
        if not g or "fallback" in g:
            out["binary" if task == "binary" else "multi_label"] = "no" if task == "binary" else []
            continue
        prompt = row.get("binary_prompt" if task == "binary" else "multi_label_prompt") or ""
        edges, claimers = decode_graph(g, prompt, multi, r1_trace, rules)
        out["binary" if task == "binary" else "multi_label"] = solve(
            g, edges, claimers, multi, about_of(prompt, g) if not multi else None
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--r1", action="store_true", help="R1 guard traces (p_attack is R1 mass)")
    ap.add_argument("--no-rules", action="store_true", help="the baseline re-decode only")
    a = ap.parse_args()
    rows = {r["id"]: r for r in (json.loads(x) for x in a.set.open(encoding="utf-8"))}
    for t in (json.loads(x) for x in a.trace.open(encoding="utf-8")):
        r = rows.get(t["id"])
        if r is None:
            continue
        print(json.dumps(decode_item(r, t, a.r1, not a.no_rules), ensure_ascii=False))


if __name__ == "__main__":
    main()
