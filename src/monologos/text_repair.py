"""Line-level repairs before reading: pronoun, plural and front references resolved to names, verb and cue typos fixed,
layout and document labels told apart from speakers, a witness's own statement and postposed reports recognised, and
the pool of placeholder names."""

from __future__ import annotations

import re

from monologos import (
    generator,
    paths,
    people,
    rules_reader,
    tagger,
)

LABELS = tagger.LABELS


TRAIN = paths.TRAIN  # official PART training data


MAX_PROMPT_CHARS = 2**20


HEAD_WORDS = (
    r"(?:testimony|testimonies|statements?|facts|evidence|accounts?|record(?:ed)? statements|witness statements)"
)


LIST_SEP = re.compile(r"\s*(?:,\s*(?:and\s+|&\s*)?|\s+and\s+|\s*&\s*|;\s*)")


TESTIFY = (
    r"declared|asserted|insisted|contended|noted|reported|maintained|testified|swore|stated|claimed|argued|"
    r"recounted|mentioned|remarked|indicated|revealed|explained|added|told|admitted|confirmed|alleged|accused|"
    r"described|pointed out|according to"
)


_POOL: list[str] | None = None


DANGLING = re.compile(r"(?i)\b(?:that|by|is|are|was|were|of|the|an?|and|or|because|than|whose)$")  # not speech


# verbs: they end postposed frames ('"…," Greer asserted'); not "to": "what they testified to"
LIST_ACCUSE = re.compile(
    r"(?i)\b(?:are|is|were|was)\s+(?:all\s+|both\s+)?(?:lying|liars?|deceitful|dishonest|"
    r"untrustworthy|unreliable|frauds?|fabricating|not\s+(?:to\s+be\s+)?trusted|not\s+"
    r"reliable|not\s+truthful)\b|\bidentified as\b|\baccused\b|\b(?:lied|deceived)\b"
)


ADDS = re.compile(r",\s*(he|she|they)\s+(?:adds|added|continues|continued)\W*$", re.I)


def _near(w: str, words: tuple[str, ...]) -> bool:
    """w is one of words or one edit (or one transposition) away from one of at least four letters."""
    w = w.lower()
    return w in words or any(len(x) >= 4 and _ed1(w, x) for x in words)


FUZZ_WORDS = (
    "were",
    "heard",
    "questioned",
    "called",
    "examined",
    "sworn",
    "next",
    "took",
    "stand",
    "testified",
    "spoke",
    "right",
    "after",
    "turn",
    "both",
    "each",
    "together",
    "also",
)


def unfuzz(s: str) -> str:
    """s with every word one edit from a FUZZ_WORDS word spelled as that word ("wee heard", "questiond", "botth"): the
    intro and plural patterns only test it, spans come from the original line."""

    def fix(m: re.Match) -> str:
        w = m.group(0).lower()
        if w in FUZZ_WORDS or len(w) < 3:
            return m.group(0)
        return next((x for x in FUZZ_WORDS if _ed1(w, x)), m.group(0))

    return re.sub(r"[^\W\d_]+", fix, s)


def also(ln: str) -> bool:
    """ "He also says", with a one-edit typo of the adverb ("alsso", "aslo", "ALLSO")."""
    m = re.match(r"^\W*(?:He|She)\s+(\w+)", ln, re.I)
    return bool(m) and _near(m.group(1), ("also", "further", "again", "additionally"))


NAMED_ADDS = re.compile(
    r",\s*(?:witness\s+)?(?P<n>[^\W\d_][\w'’.\u2010\u2011-]*(?:\s+[^\W\d_][\w'’.\u2010\u2011-]*){0,2})\s+"
    r"(?:adds|added|continues|continued|goes on|went on|chimes in|chimed in|insists|insisted|notes|"
    r"noted|says|said|claims|claimed|states|stated|maintains|maintained|argues|argued|remarks|"
    r"remarked|observes|observed|asserts|asserted|declares|declared|explains|explained|replies|"
    r"replied|told (?:the|us|me|them|him|her)(?: \w+)?)\b\s*(?:,|\W*$)"
)


def named_adds(ln: str, ms: list) -> int | None:
    """A tag ", <name> adds" at the line end or before a comma, with a name read in the line ("That woman is also
    dishonest about the shipment value, Matthew adds", "He cannot be believed on the petty cash either, Anna added,
    because ..."): the name speaks (its entity is returned, else None), so a reference opening the line is someone
    accused before: by that speaker first ("Lillian says Zane is P. He in turn says ... He is also P, Lillian adds"),
    else the one just accused."""
    m = NAMED_ADDS.search(ln)
    return next((e for a, _, e in ms if m and a == m.start("n")), None)


def gender_clash(word: str | None, e: int, ppl) -> bool:
    """A pronoun "he" or "she" whose gender the entity's name (or title) contradicts."""
    if not word or word.lower() not in ("he", "she"):
        return False
    g, alt = people.gender(ppl.name(e)), people.title_name_gender(ppl.name(e))
    return g is not None and g != word.lower() and alt in (None, g)  # "Major Lorelei": unsure


def gendered_puzzle(lines: list[str], ments: list, ppl, least: int = 3, share: float = 0.8) -> bool:
    """The puzzle uses "he"/"she" by the names' genders: of the lines that open on "He"/"She" after a line whose
    first name has a known gender, at least `least` and a `share` of them agree (the L4 puzzles of the r5
    training sets write pronouns at random: with one or two agreeing lines the check fired on them, "She in turn" after
    a man's name)."""
    agree = n = 0
    for k in range(1, len(lines)):
        m = re.match(r"\W*(he|she)\b", lines[k], re.I)
        if not m or not ments[k - 1]:
            continue
        e = ments[k - 1][0][2]
        g, alt = people.gender(ppl.name(e)), people.title_name_gender(ppl.name(e))
        if g is None or alt not in (None, g):
            continue
        n += 1
        agree += g == m.group(1).lower()
    return n >= least and agree >= share * n


_RV = (
    r"(?:" + people.REPORT_VERB + r"|warn(?:s|ed)|inform(?:s|ed)|assur(?:es|ed)|reckon(?:s|ed)|conced(?:es|ed)|"
    r"admit(?:s|ted)|swor?e|believ(?:es|ed)|th(?:inks|ought)|suggest(?:s|ed)|contend(?:s|ed)|affirm(?:s|ed))"
)


FRONT_SAY = re.compile(
    r"(?i)\bthat\b|\b(?:said|says|stated|states|claimed|claims|testified|testifies|told|tells|"
    r"insisted|insists|declared|declares|asserted|asserts|alleged|alleges|swore|swears|accused|"
    r"accuses|added|adds|argued|argues|reported|reports|warned|warns)\b"
)


FRONT_REF = re.compile(  # a speaker pronoun after a parenthetical or a fronted clause
    r"^\W*(?P<p>He|She|They)\s*,\s*(?P<f>[^,;:\"“]{1,100}?),\s*(?:[a-z]+ly\s+)?" + _RV + r"\b"
    r"|^(?P<f2>[^;:\"“]{3,200}?),\s*(?:and\s+)?(?P<p2>he|she|they)\s*(?:,\s*[^,;:\"“]{1,100}?,\s*)?"
    r"(?:[a-z]+ly\s+)?" + _RV + r"\b"
    r"|^\W*(?P<r>(?:The|This|That)\s+(?:same\s+)?(?:" + people.ROLE_NOUNS + "|" + people.GENERIC_NOUNS + r")"
    r"|The\s+(?P<lat>latter)|The\s+(?P<for>former))\s*,\s*(?P<f3>[^,;:\"“]{1,100}?),\s*(?:[a-z]+ly\s+)?" + _RV + r"\b",
    re.I,
)


APPOS_NOT = frozenset(
    "when after before while during despite though although as upon on in at with without from by to of "
    "for his her their its the a an being having again still once later then now visibly".split()
)


class PronounAt:
    """A reference inside or after a parenthetical (FRONT_REF) read as people.REF's match: group 1 the pronoun,
    group 2 "latter", group 3 "former" (each None when absent); start and end are the reference's."""

    def __init__(self, m: re.Match):
        self.g = next(g for g in ("p", "p2", "r") if m.group(g))
        self.m = m

    def group(self, i: int = 0) -> str | None:
        if i == 0:
            return self.m.group(self.g)
        if i == 1:
            return self.m.group(self.g) if self.g != "r" else None
        return self.m.group("lat" if i == 2 else "for") if self.g == "r" else None

    def start(self, i: int = 0) -> int:
        return self.m.start(self.g)

    def end(self, i: int = 0) -> int:
        return self.m.end(self.g)


def front_ref(ln: str, ms: list) -> PronounAt | None:
    """ "He, pointing to the documents, asserted that ...", "When pressed on the dates, she told the court that
    ...": the pronoun speaks and refers like a line-opening one. The fronted clause or the parenthetical has no speech
    verb and no "that", and no name speaks in it; no name follows the reference ("The witness, Ivan, stated": an
    apposition)."""
    m = FRONT_REF.match(ln)
    if not m:
        return None
    f = m.group("f") if m.group("p") else m.group("f2") if m.group("p2") else m.group("f3")
    if FRONT_SAY.search(f) or re.match(r"(?i)\s*(?:then|also|too)\b", f):
        return None
    if re.fullmatch(r"\s*[^\W\d_][\w'’\u2010\u2011-]*(?:\s+[^\W\d_][\w'’\u2010\u2011-]*){0,2}\s*", f) and not any(
        w.lower() in APPOS_NOT or re.search(r"(?:ing|ed|ly)$", w.lower()) for w in f.split()
    ):
        return None  # "The witness, anya diaz, asserted": an apposition written in lower case
    at = PronounAt(m)
    if any(at.end() <= a <= at.end() + 3 for a, _, _ in ms) or any(a <= at.start() < b for a, b, _ in ms):
        return None
    if at.start() > 0 and any(a < at.start() for a, _, _ in ms):
        return None  # "When Melanie presented the data, they argued ...": the pronoun is the name before it
    return at


LATFOR = re.compile(  # the former / the latter / the first / the second in a person's slot
    r"(?i)\bthe\s+(?P<w>latter|former|first|second)(?:\s+(?:one|witness|man|woman|person|individual)|\s+of\s+"
    r"(?:the\s+two|them|the\s+pair))?\b(?!\s+(?:reports?|accounts?|statements?|versions?|time|day|night|interview|hearing|"
    r"session|occasion|instance|place|round|report)\b)(?=\s*,\s*(?:who|however|in turn|too|also)\b|\s+(?:[a-z]+ly\s+)?(?:is|was|were|are|"
    r"has|had|have|could|can|cannot|can't|couldn't|should|shouldn't|would|wouldn't|will|won't|did|didn't|does|"
    r"doesn't|must|might|may|lied|lies|lying|[a-z]+ed|" + people.REPORT_VERB + r")\b)"
)


def latfor(ln: str, ms: list) -> list[tuple[int, int, str]]:
    """(start, end, word) of each "the former/latter/first/second (one, witness)" before a verb, not inside a name."""
    return [
        (x.start(), x.end(), x.group("w").lower())
        for x in LATFOR.finditer(ln)
        if not any(a < x.end() and x.start() < b for a, b, _ in ms)
    ]


_PERSONS = (
    r"(?:men|women|people|persons|witnesses|guards|officers|sailors|soldiers|sisters|brothers|friends|"
    r"colleagues|neighbou?rs|cousins|partners|nurses|doctors|clerks|cooks|maids|suspects|defendants|"
    r"plaintiffs|residents|students|patients|agents|clients|tenants|servants|attendants|assistants|"
    r"accountants|consultants|participants|parents|siblings|twins|deputies|constables|detectives|"
    r"[a-z]+(?:ers|ors|ists|ians|men|esses))"
)


_VERB_NEXT = (
    r"(?=\s*,\s*(?:who|however|in turn|too|also)\b|\s+(?:[a-z]+ly\s+)?(?:is|was|were|are|has|had|have|"
    r"could|can|cannot|can't|couldn't|should|shouldn't|would|wouldn't|will|won't|did|didn't|does|doesn't|"
    r"do|don't|must|might|may|lied|lie|lying|both|each|together|[a-z]+ed|" + people.REPORT_VERB + r")\b)"
)


PLURAL_REF = re.compile(  # a reference to two people: "They both", "the pair", "both women", "the two officers"
    r"(?i)\b(?:(?P<a>they)\s+(?P<b>both|each)|(?P<a2>both)\s+(?P<b2>of\s+them|(?:the\s+)?" + _PERSONS + r")"
    r"|(?P<a3>the|these|those)\s+(?P<b3>pair|couple|duo|two(?:\s+of\s+them|\s+" + _PERSONS + r")?))\b" + _VERB_NEXT
)


_SLOT_VERB = rf"(?:{people.REPORT_VERB}|{rules_reader.SPEECH}|believes?|believed|thinks?|thought|feels?|felt)"


PLURAL_SLOT = re.compile(  # a plural reference inside a line is someone's accused only right after a report
    rf"(?i)\b{_SLOT_VERB}\s+(?:that\s+)?$"  # verb; or after its object ("told the investigator that the two")
    rf"|(?i:\b(?:{_SLOT_VERB}|informed|informs|assured|assures|warned|warns|reminded|reminds))"
    r"(?:\s+(?!(?i:only|just|merely|also|even)\b)(?![\w'’\u2010\u2011-]+ly\b)[\w'’\u2010\u2011-]+){1,3}\s+(?i:that)\s+$"
)


def plural_refs(ln: str, ms: list) -> list[tuple[int, int, int, int]]:
    """(start, end of the first part, start of the second, end) of each reference to two people; the parts take
    the two people of the line before (last_two), and people.rewrite writes them "A and B"."""
    out = []
    for x in PLURAL_REF.finditer(ln):
        g1, g2 = next((g, g.replace("a", "b")) for g in ("a", "a2", "a3") if x.group(g))
        if not any(a < x.end() and x.start() < b for a, b, _ in ms):
            out.append((x.start(g1), x.end(g1), x.start(g2), x.end(g2)))
    return out


def plural_pair(spans: list, joins: set[int]) -> tuple[int, int] | None:
    """The two entities of a reference read as two spans (plural_refs; joins holds the second span's start), or None."""
    sp = sorted(spans)
    for (_a1, _b1, e1), (a2, _b2, e2) in zip(sp, sp[1:]):
        if a2 in joins and e1 != e2:
            return e1, e2
    return None


TAG_PRONOUN = re.compile(r"[\"”'’]\s*,?\s*(?P<p>he|she|they)\s+(?:[a-z]+ly\s+)?" + _RV + r"\b")


PREV_WITNESS = re.compile(
    r"(?i)\b(?:that|tht)\s+(?P<r>(?:that|the same)\s+witness|the previous (?:speaker|witness))"
    r"(?=\s+(?:[a-z]+ly\s+)?(?:is|was|were|had|has|could|can|cannot|should|would|did|lied|"
    r"[a-z]+ed)\b)"
)


def tag_pronouns(ln: str, ms: list) -> list[tuple[int, int, str]]:
    """(start, end, pronoun) of a speech tag's pronoun after a closing quote ("'X lied,' he answered"): it
    speaks; unless a name stands between the quote and it."""
    return [
        (m.start("p"), m.end("p"), m.group("p"))
        for m in TAG_PRONOUN.finditer(ln)
        if not any(m.start() <= a < m.start("p") for a, _, _ in ms)
    ]


def prev_witness(ln: str, ms: list) -> list[tuple[int, int]]:
    """ "that witness", "the same witness", "the previous speaker" as the subject of a that-clause ("Jeremiah
    stated that that witness was lying"): the speaker decoded before."""
    return [(m.start("r"), m.end("r")) for m in PREV_WITNESS.finditer(ln) if ms and ms[0][0] < m.start("r")]


def last_two(ments: list, k: int, back: int = 3) -> tuple[int, int] | None:
    """The two people, in order of first mention, of the nearest of the last `back` lines with names, when that
    line names exactly two (the antecedent of "the former", "the second")."""
    for j in range(k - 1, max(-1, k - 1 - back), -1):
        ids = list(dict.fromkeys(e for _, _, e in ments[j]))
        if ids:
            return (ids[0], ids[1]) if len(ids) == 2 else None
    return None


def in_turn(s: str) -> bool:
    """ "in turn", with a one-edit typo of "turn" ("in tuurn", "in tunr")."""
    return any(_near(m.group(1), ("turn",)) for m in re.finditer(r"\bin\s+(\w+)", s, re.I))


INTRO = re.compile(
    r"\b(?:were|was) (?:heard|questioned|called|examined|sworn in|next)\b|\btook the stand\b|"
    r"\b(?:testified|were heard|spoke) (?:next|in turn|one after the other)\b",
    re.I,
)


PLURAL = re.compile(
    r"^\W*(?:They\s+both|Both\s+of\s+them|The\s+two\s+of\s+them|They\s+each|Each\s+of\s+them|"
    r"Together,?\s+they)\b",
    re.I,
)


def pool_set() -> frozenset[str]:
    global _POOL_SET
    if _POOL_SET is None:
        _POOL_SET = frozenset(pool())
    return _POOL_SET


_POOL_SET: frozenset[str] | None = None


def pool() -> list[str]:
    global _POOL
    if _POOL is None:
        _POOL = [n for n in generator.train_facts(TRAIN)[0] if re.fullmatch(r"[A-Z][a-z]+", n)]
    return _POOL


VERBS = [
    "says",
    "said",
    "claims",
    "claimed",
    "states",
    "stated",
    "testifies",
    "testified",
    "reports",
    "reported",
    "asserts",
    "asserted",
    "insists",
    "insisted",
    "argues",
    "argued",
    "declares",
    "declared",
    "alleges",
    "alleged",
    "maintains",
    "maintained",
    "contends",
    "contended",
    "notes",
    "noted",
    "affirms",
    "affirmed",
    "swears",
    "swore",
]


def _ed1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [k for k in range(len(a)) if a[k] != b[k]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:k] + t[k + 1 :] == s for k in range(len(t)))


def fix_verb(m: re.Match) -> str:
    """A lower-case one-typo speech verb before "that" ("syas that"): the verb. A capitalised word (a name, or an
    upper-case line), a dictionary word, or a typo two verbs share stays as written."""
    w = m.group(1)
    lw = w.lower()
    if w != lw or lw in VERBS or real_word(lw) or len(lw) < 3:  # a capitalised word may be a name ("Saia")
        return m.group(0)
    hits = [v for v in VERBS if _ed1(lw, v)]
    if len(hits) != 1:
        return m.group(0)
    return hits[0] + m.group(2)


def real_word(w: str) -> bool:
    """A dictionary word or a regular inflection of one (no typo tolerance: "testifed" is not a word)."""
    ws = people.words()
    stems = {w} | {w[: -len(x)] for x in ("s", "es", "ed", "d", "ing", "ly") if w.endswith(x) and len(w) - len(x) >= 2}
    stems |= {x + "e" for x in stems if w.endswith(("ed", "ing"))}
    return bool(stems & ws) or w in people.common()


VERB_TYPO = re.compile(r"\b([^\W\d_]+)(\s+that\b)", re.I)


CUE_WORDS = ("according", "stated", "testimony", "provided", "statement", "claimed", "witness")


CUE_TOKEN = re.compile(r"\b[A-Za-z]{5,11}\b")


THAT_TYPO = re.compile(
    r"(?i)\b(was|is|were|are|said|out|[a-z]+(?:ed|es)|by\s+[A-Z][\w'’\u2010\u2011-]*(?:\s+[A-Z][\w'’\u2010\u2011-]*)*)\s+"
    r"(tht|thta|thaat|taht|tat|thhat|htat|thatt|tha)\b"
)


def typos(s: str) -> str:
    """The typing-slip repairs of a prepared line, in the order prepare applies them (the oracle reads gold
    texts the same way)."""
    return VERB_TYPO.sub(fix_verb, fix_cues(VERB_TYPO.sub(fix_verb, s)))


def fix_cues(s: str) -> str:
    """One typing slip in a cue word ("Acocrding to", "As statd by", "Stateemnt") or in "that" after a copula,
    a speech verb or an agent ("was thta", "by Leila thhat"); dictionary words stay, and a capitalised word only
    becomes "according" or "statement" (a name is no slip of the others)."""

    def one(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if lw in CUE_WORDS or real_word(lw):
            return w
        hit = [c for c in CUE_WORDS if _ed1(lw, c)]
        if len(hit) != 1 or (w[0].isupper() and not w.isupper() and hit[0] not in ("according", "statement")):
            return w
        c = hit[0]
        return c.upper() if w.isupper() else c.capitalize() if w[0].isupper() else c

    s = CUE_TOKEN.sub(one, s)
    return THAT_TYPO.sub(lambda m: m.group(1) + " " + ("THAT" if m.group(2).isupper() else "that"), s)


TIME_STAMP = re.compile(r"^\(?\d{1,2}[:.]\d{2}\)?(?:\s*(?:hrs|h|AM|PM|a\.m\.|p\.m\.))?\s*[,:–—-]\s*")


PLACE_LABEL = re.compile(
    r"^(?:[^\W\d_][\w'’]*\.?\s+){0,3}(?:[^\W\d_][\w'’]*|\d+\w?)\s*:\s+(?=\S)"
)  # "12:00, briefing:"


WORD_LABEL = re.compile(  # "Field notes:", "Judge's Ruling:", "Scene of Crime:"; the label ends on a label noun
    r"^((?:[A-Z][\w'’]*\s+(?:of\s+(?:the\s+)?)?){0,2}(?:[Nn]otes?|[Rr]uling|[Rr]ecords?|[Ll]og|[Ee]ntry|[Mm]emo|[Mm]inutes|"
    r"[Oo]bservations?|[Oo]bjection|[Ss]ummary|[Tt]ranscript|[Cc]rime|[Ee]xcerpt|[Ee]xtract|[Uu]pdate|[Ff]indings?|"
    r"[Rr]emarks?|[Ff]ile|[Dd]iary|[Jj]ournal))\s*:\s+(?=\S)"
)


KEEP_LABEL = re.compile(r"(?i)^(?:claim|statement|question|rule|task|fact|testimony|item|line|note that)\b")


LIST_MARK = re.compile(r"^(?:[-*•–·]|\(?\d+[.)])\s+")


WORD_LABEL2 = re.compile(  # "Formal Courtroom Register:", "Case file addendum:", "Notes from the 5 August interview:"
    r"^((?:[A-Z][\w'’]*)(?:\s+[\w'’]+){0,3}?\s+(?i:register|addendum|form|docket|report|observations?|notes?|log|"
    r"records?|entry|memo|minutes|summary|transcript|excerpt|extract|findings?|file)"
    r"|(?:Notes?|Minutes|Transcript|Excerpt|Extract|Records?)\s+(?:from|of)\s+[^:\"“]{1,40})\s*:\s+(?=\S)"
)


LABEL_OK_WORDS = {"of", "the", "from", "a", "an", "on", "at", "in"}


DOC_ID_LABEL = re.compile(  # L2: a document label with its identifier ("Docket entry X", "Case number 12", "Document X")
    r"^((?:[A-Z][a-z]+)(?:\s+[a-z]+){0,3}?)\s+(?i:entry|document|page|number|exhibit|item|file|record|docket|folio|"
    r"annex|appendix|attachment|tab|section|paragraph)\s+(?:[A-Z]|\d+|#\d+|[IVX]+)\s*:\s+(?=\S)"
    r"|^((?i:document|exhibit|docket|file|record|item|annex|appendix|attachment))\s+(?:[A-Z]|\d+|#\d+|[IVX]+)\s*:\s+(?=\S)"
)


def layout_label(s: str, known=frozenset()) -> str:
    """A log line's time stamp and place ("15:05 hrs, Interview Room B: ") or a label of plain words ("Field
    notes: ", "Judge's Ruling: ", "Objection: ") before the testimony; a person's label ("Bo: ...") stays. After a
    list mark too ("* 10:45 hrs, Station Log: ..."), and labels such as "Formal Courtroom Register:"."""
    m = LIST_MARK.match(s)
    if m and m.end() < len(s):
        rest = _layout_label(s[m.end() :], known)
        return s[: m.end()] + rest if rest != s[m.end() :] else s
    return _layout_label(s, known)


def _plain_label(words: list[str]) -> bool:
    """Label words: dictionary words that are no first names; a first name followed by a lower-case word ("Case file
    addendum") is a word."""
    return all(
        w.lower() in LABEL_OK_WORDS
        or w.isdigit()
        or w in people.MONTHS
        or w in people.NAME_MONTHS
        or (
            people.dict_word(w)
            and (
                (not people.is_first_name(w.capitalize()) and w.capitalize() not in pool_set())
                or (k + 1 < len(words) and words[k + 1][:1].islower())
            )
        )
        for k, w in enumerate(words)
    )


def _doc_label(words: list[str]) -> bool:
    """L2: the words of a document label before its identifier: an opening dictionary word that is no known name (or
    one a lower-case word follows: "Case number"), then lower-case dictionary words ("Minute book page")."""
    return (
        bool(words)
        and people.dict_word(words[0])
        and words[0].capitalize() not in pool_set()
        and (len(words) > 1 or not people.is_first_name(words[0].capitalize()))
        and all(w.islower() and people.dict_word(w) for w in words[1:])
    )


def _layout_label(s: str, known=frozenset()) -> str:
    frame = rules_reader.speech_frame(s)
    if (
        frame
        and re.search(r"\bwitness\s+$", s[: frame.start("name")], re.I)
        and rules_reader.speech_names(s, known=known)
    ):
        return s  # an explicit witness identity outranks documentary layout vocabulary
    t = TIME_STAMP.sub("", s, count=1)
    if t != s:
        return PLACE_LABEL.sub("", t, count=1)
    m = WORD_LABEL.match(s)
    if m and not KEEP_LABEL.match(s):
        words = re.sub(r"['’]s\b", "", m.group(1)).split()
        if all(
            w.lower() in ("of", "the")
            or (people.dict_word(w) and not people.is_first_name(w.capitalize()) and w.capitalize() not in pool_set())
            for w in words
        ):
            return s[m.end() :]
    m = WORD_LABEL2.match(s)
    if m and not KEEP_LABEL.match(s) and _plain_label(re.sub(r"['’]s\b", "", m.group(1)).split()[:-1]):
        return s[m.end() :]
    m = DOC_ID_LABEL.match(s)  # L2: "Docket entry X: Ann states ...", "Minute book page 4: ...": a document's label
    if (
        m
        and _doc_label(m.group(0).split(":")[0].split()[:-1])
        and (
            own_statement(s[m.end() :])
            or re.match(
                rf"\W*(?:(?i:witness)\s+)?[A-Z][\w'’.\u2010\u2011-]+(?:\s+[A-Z][\w'’.\u2010\u2011-]+){{0,2}}\s+(?:\w+ly\s+)?(?:{TESTIFY}|{rules_reader.SPEECH}|"
                r"attests?|attested|swears?|swore|avers?|averred)\b",
                s[m.end() :],
            )
        )
    ):
        return s[m.end() :]
    m = re.match(r"^((?:[A-Z][\w'’]*\s+){0,3}[A-Z][\w'’]*)\s*:\s+(?=\S)", s)  # "Forensic Expert: Analysis
    if (
        m
        and not KEEP_LABEL.match(s)
        and _plain_label(re.sub(r"['’]s\b", "", m.group(1)).split())  # confirms Callista
        and not any(people.TITLE_RE.match(w) for w in m.group(1).split())
        and own_statement(s[m.end() :])  # testified"
        and (len(m.group(1).split()) > 1 or own_statement(re.split(r"(?<=[.!?])\s+", s[m.end() :], maxsplit=1)[0]))
    ):
        return s[m.end() :]  # a one-word label ("Justice: Kamara is not truthful. Witness Kamara says ...") is a
    # speaker's unless its own first sentence names a speaker of its own ("Analysis: Callista testified that ...")
    return s


INLINE_ITEM = re.compile(  # an item marker inside a line that holds several statements of a flattened list
    r"(?<=[\w.!?\"”'’])\s+(?:[-*•–]\s+(?=[\"“'‘]?[A-Z])|(?:\[\d+\]|\(\d+\)|(?i:statement|item|fact)\s+#?\d+\s*[:.)-])\s+"
    r"(?=[\"“'‘]?[A-Za-z]))(?=[^\n]{12})"
)


ITEM_START = re.compile(r"^(?:[-*•–·]|\(?\d+[.)]|\[\d+\])\s+(?=\S)")  # "- Kyrah said ...", "(44) At ..."


OWN_STATEMENT = re.compile(  # a capitalised name, then a verb of speech and "that" or a quotation
    rf"(?:^|[\s,])[A-Z][\w'’.\u2010\u2011-]+(?:\s+[A-Z][\w'’.\u2010\u2011-]+){{0,2}}?\s+(?i:{TESTIFY}|{rules_reader.SPEECH}|proclaimed|complained|"
    r"recalled|observed|answered|replied|warned|announced|acknowledged|conceded|emphasi[sz]ed|stressed|"
    r"[a-z]{3,}ed)\s+(?:that\b|[\"“])"
)


OWN_STATEMENT2 = re.compile(  # "It was X's testimony that", "The statement made by X was that"
    r"(?i:it\s+(?:was|is)\s+)?(?-i:[A-Z])[\w'’.\u2010\u2011-]+(?:\s+[A-Z][\w'’.\u2010\u2011-]+){0,2}['’][sS]\s+(?i:testimony|claim|contention|"
    r"statement|position|account|assertion|view)\s+(?i:was|is)?\s*(?i:that|tht)\b|(?i:the\s+(?:statement|claim|"
    r"testimony|account)\s+(?:made|given|offered)\s+by)\s+[A-Z][\w'’.\u2010\u2011-]+"
)


def own_statement(s: str) -> bool:
    """A line that holds a statement of its own (a named speaker, a verb of speech, "that" or a quotation), in
    mixed case; an all-capitals line is read in title case."""
    frame = rules_reader.speech_frame(s)
    if (
        frame
        and rules_reader.speech_names(s)
        and (frame.re is not rules_reader.TRAILING_SPEECH or rules_reader._complete_clause(frame.group("content")))
    ):
        return True
    letters = [c for c in s if c.isalpha()]
    caps = len(letters) > 3 and sum(c.isupper() for c in letters) > 0.8 * len(letters)  # "dURING THE TRIAL, ..."
    t = re.sub(r"[^\W\d_]+", lambda m: m.group(0).capitalize(), s) if caps else s
    t = re.sub(r"(?<=\s)(?:That|THAT)\b", "that", t)
    historical = OWN_STATEMENT.search(t) or OWN_STATEMENT2.search(t)
    if not rules_reader.Q_JOIN:
        return bool(historical)
    return bool(historical or rules_reader.FRAME_NOUN.search(t) or rules_reader.ATTRIBUTION.search(t))


_STOP_END = re.compile(
    r"(?i)\b(?:in|of|the|an?|to|is|was|are|were|and|or|that|with|from|by|for|at|on|about|be|been|"
    r"not|as|his|her|their|its|very|than|into|onto|over|under|who|which|whose|because|while|"
    r"some|any|no|this|these|those|my|our|your|had|has|have|did|does|could|would|should|will|can)$"
)


_DONE_REPORT = re.compile(
    r"(?i)\b(?:t[ah]{1,2}t|tht|thta|taht|thaat)\s+(?:[\w'’.\u2010\u2011-]+\s+){1,4}?"
    r"(?:is|was|are|were|has|had|have|did|does|could|can|cannot|would|lied|\w+ed|\w+s)\s+\S+"
)


def complete_then_new(prev: str, s: str) -> bool:
    """`prev` already holds a whole report ("Rylan declared that Eva is unreliable": a "that" clause with a
    subject, a verb and more, and no word that cannot end a sentence), and `s` opens one of its own: a later
    capitalised word ("in open court, Mackenzie gave testimony that ...", "it was Raina's testimony ...") or an
    all-capitals line. A trailing tag ("as Elle Malia pointed out") and a clause on "and"/"but" go on the line before."""
    if re.search(r"[\"“”]", prev) or not _DONE_REPORT.search(prev) or _STOP_END.search(prev.rstrip(" ,")):
        return False
    if re.match(r"(?i)\W*(?:and|but|or|so|which|who|whom|whose|because|while|whereas|though|although|nor|then)\b", s):
        return False
    if re.match(r"\W*[Aa]s\s+[A-Z]", s):
        return False
    if len(s.split()) < 4:  # "it was" + "Raina's testimony that ...": a short opener that dangles starts the next line
        return s[:1].islower() and bool(_STOP_END.search(s.rstrip()))
    letters = [c for c in s if c.isalpha()]
    caps = sum(c.isupper() for c in letters) > 0.8 * len(letters)
    return caps or bool(re.search(r"(?<=\s)[A-Z][\w'’\u2010\u2011-]+", s))
