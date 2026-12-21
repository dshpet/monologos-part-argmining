"""Whether a testimony predicate is the rule's own relation P in another surface form.

    verbal(P, rest) -> int | None

rest is the text after the accused person ("is not a total liar", "made the whole thing up", "keeps pulling my leg",
"lies through her teeth"). The answer is the number of negations the predicate carries relative to P's own (even:
it asserts P; odd: it denies P), or None when rest does not state P. A predicate states P when, after an auxiliary
chain (copula, perfect, progressive, "keeps", "continues to", "does"), adverbs and negations, it is one of:
  - P's own words, each word in any inflection (verb forms, noun number), with British and American spellings,
    hyphen, space and closed compounds counted equal, determiners free ("a liar", "the liar", "liars");
  - the same with the slots of P open: a possessive pronoun ("their teeth": his, her, our, your, my, one's, a name's),
    an object pronoun ("us": them, him, me, you, everyone, the court, the jury ...), and the object of a phrasal verb
    ("making it up": the whole thing, stories, everything), also with the particle before it ("making up stories");
  - up to two modifiers inside the phrase ("a total liar", "pulling our collective leg"), never a modifier that
    reverses or hedges it (former, alleged, so-called, would-be ...);
  - for a one-word P, a member of its derivational family (litforms.json, from WordNet derivations): the verb
    ("lies", "lied", "deceives"), the agent noun ("a liar", "a deceiver"), the adjective ("deceitful", "deceptive"),
    and "telling" a communication noun ("telling lies", "told a lie").
A trailing phrase after the predicate must be one that keeps it (an adverb, "about ...", "to <someone>", "under
oath", "in court", "again"); "lying on the floor" is not "lying". Negations are "not", "n't", "never", "no", "no
longer" and the prefixes un-, in-, im-, ir-, il-, dis-, non- when the other side has the bare word. Hedges ("might",
"may", "could", "seems", "sort of") make the predicate unread (None).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

_F = json.loads(Path(__file__).with_name("litforms.json").read_text(encoding="utf-8"))
VLEMMA, PLURAL, FAMILY = _F["vlemma"], _F["plural"], _F["family"]
SINGULAR = {v: k for k, v in PLURAL.items()}

NEG = {"not", "n't", "never", "no"}
DET = {"a", "an", "the", "one", "some", "such"}
POSS = {
    "their",
    "his",
    "her",
    "our",
    "your",
    "my",
    "its",
    "one's",
    "someone's",
    "somebody's",
    "everyone's",
    "everybody's",
    "people's",
    "thy",
}
OBJ = {
    "us",
    "them",
    "him",
    "her",
    "me",
    "you",
    "everyone",
    "everybody",
    "people",
    "someone",
    "somebody",
    "anyone",
    "anybody",
    "folks",
    "others",
}
OBJ_NP = r"(?:the (?:court|jury|judge|police|investigators?|detectives?|prosecution|defen[cs]e|lawyers?|public|whole \w+)|all of (?:us|them|you)|every(?:one|body) else)"
THING_NP = (
    r"(?:it|this|that|things|stuff|everything|something|all (?:of )?(?:it|this|that)|it all|(?:the|this|that|their|his|her|"
    r"a|an|some|these|those|whole|entire)(?: \w+){0,3}?|stories|lies|excuses|tales|facts|details|evidence|"
    r"accounts?|claims?|\w+ stories)"
)
THING_WORDS = {"it", "things", "stuff", "everything", "something", "stories", "lies", "tales", "excuses"}
PARTICLES = {
    "up",
    "on",
    "out",
    "off",
    "around",
    "along",
    "over",
    "about",
    "down",
    "in",
    "away",
    "across",
    "through",
    "by",
    "back",
    "aside",
    "forth",
}
AUX = (
    r"(?:is|was|are|were|am|'s|'re|be|been|being|has|have|had|'ve|'d|does|do|did|will|shall|remains?|remained|"
    r"becomes?|became|become|keeps?|kept|keep on|keeps on|kept on|continues?|continued|goes on|went on|"
    r"has gone on|ends? up|ended up|tends? to|tended to|got|gets|has got|has become|to|is still|still)"
)
ADV = (
    r"(?:\w+ly|just|really|so|such|always|still|also|too|totally|completely|simply|clearly|obviously|absolutely|"
    r"downright|outright|basically|actually|literally|again|constantly|forever|even|quite|very|pretty|rather|"
    r"utterly|plain|plainly|all along|all the time|once again|yet again|now|then|here|there|certainly|definitely|"
    r"indeed|in fact|undoubtedly|surely|evidently|apparently|everywhere|deliberately|knowingly|blatantly|"
    r"shamelessly|habitually|repeatedly|currently|presently|already|ever|often|frequently|routinely|"
    r"stark|flat|flat out|flat-out|nothing but|nothing more than|no more than|no less than|little more than|"
    r"every bit|truly|genuinely|wholly|entirely|fully|thoroughly|purely|merely|only|both|all|each|equally|"
    r"likewise|as well|either|without (?:a )?doubt|beyond (?:a|any) doubt|for sure|of course|on purpose)"
)
HEDGE = re.compile(
    r"(?i)\b(?:might|may|maybe|perhaps|possibly|could|would|should|seems?|seemed|appears?|appeared|"
    r"sort of|kind of|kinda|somewhat|probably|likely|allegedly|supposedly|reportedly|if|whether|"
    r"unless|suspect\w*|wonder\w*|think|thinks|thought|believe[sd]?|guess\w*|doubt\w*|rumou?r\w*)\b"
)
BAD_MOD = {
    "former",
    "ex",
    "reformed",
    "alleged",
    "supposed",
    "so-called",
    "would-be",
    "possible",
    "potential",
    "suspected",
    "fake",
    "pretend",
    "fictional",
    "fictitious",
    "non",
    "anti",
    "not",
    "no",
    "never",
    "imaginary",
    "accused",
    "presumed",
    "purported",
    "apparent",
    "seeming",
    "aspiring",
    "wannabe",
    "unlikely",
    "bad",
    "poor",
    "terrible",
    "lousy",
    "hopeless",
    "awful",
    "useless",
    "so",
    "called",
    "self",
    "styled",
    "proclaimed",
    "would",
    "be",
    "wanna",
    "mock",
    "pseudo",
    "quasi",
    "semi",
    "half",
    "part",
    "occasional",
    "reluctant",
    "unwitting",
    "unwilling",
    "innocent",
    "honest",
    "truthful",
}
NEG_PREFIX = ("un", "in", "im", "ir", "il", "dis", "non")
TAIL_OK = re.compile(  # what may follow the predicate and keep it
    rf"^(?:\s*(?:{ADV}|about (?:\w+ ?){{0,8}}|regarding (?:\w+ ?){{0,6}}|concerning (?:\w+ ?){{0,6}}|"
    rf"to (?:{OBJ_NP}|us|them|him|her|me|you|everyone|everybody|the \w+|investigators|police|people)|under oath|on oath|"
    rf"in court|in (?:their|his|her|its|the|this|that|every|each|all|her own|his own|their own) (?:testimony|testimonies|"
    rf"statement|statements|account|accounts|evidence|deposition|story|stories|answers?|interviews?|claims?|case|trial|"
    rf"matter|reports?|version|words?)|on the stand|on the witness stand|at trial|under questioning|"
    rf"before the (?:court|jury|judge)|throughout(?: \w+){{0,3}}|(?:{OBJ_NP}|us|them|him|me|you|everyone|everybody|people|others)|"
    rf"through (?:their|his|her|our|your|my|its) teeth|to (?:their|his|her|our|your|my) (?:face|faces)|"
    rf"when (?:\w+ ){{0,4}}(?:spoke|speaks|testified|testifies|said|says|talked|talks)|"
    rf"like (?:a|an) \w+(?: \w+)?|"
    rf"and (?:always|still|everyone|everybody|we|you|they|nobody|no one|the court|the jury)? ?(?:has|have|had|is|was|"
    rf"are|were|knows?|knew)(?: \w+){{0,4}}|"
    rf"as (?:usual|always|ever)|for (?:years|ages|a long time|some time|weeks|months|days)|"
    rf"(?:here|there|again|today|yesterday|now|then)|"
    rf"[,;:]?\s*(?:(?:{OBJ_NP}|the \w+|[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*)?|witness [A-Z][\w'’.-]*|she|he|they) )?"
    rf"(?:says|said|adds|added|claims|claimed|insists|insisted|states|stated|notes|noted|maintains|maintained|"
    rf"testifies|testified|declares|declared|asserts|asserted|swears|swore|told \w+(?: \w+)?|tells \w+(?: \w+)?)"
    rf"(?: \w+){{0,3}})\s*)*[.!;,\"”'’)]*\s*$",
    re.I,
)


def canon(w: str) -> str:
    """Lower case, straight apostrophe, American spelling (applied to both sides alike: honour/honor, -ise/-ize)."""
    w = w.lower().replace("’", "'")
    if len(w) > 5 and w not in ("contour", "devour", "troubadour", "detour", "paramour", "glamour"):
        w = re.sub(r"our(s|ed|ing|able|ful|less|er|ers)?$", r"or\1", w)
    w = re.sub(r"(?<=\w{3})is(e|es|ed|ing|ation|ations|er|ers)$", r"iz\1", w)
    w = re.sub(r"(?<=\w{2})ys(e|es|ed|ing)$", r"yz\1", w)
    w = re.sub(r"(?<=\w{3})ogue$", "og", w)
    return w


def toks(s: str) -> list[str]:
    s = re.sub(r"(?i)\b(can)not\b", r"\1 not", s.replace("’", "'"))
    s = re.sub(r"(?i)(\w)n't\b", r"\1 n't", s)
    s = re.sub(r"(?i)\bwo n't\b", "will n't", s)
    s = re.sub(r"(?i)\bca n't\b", "can n't", s)
    s = re.sub(r"(?<=\w)-(?=\w)", " - ", s)
    return [canon(t) for t in re.findall(r"[A-Za-z]+(?:'[a-z]+)?|n't|-|'s|[^\sA-Za-z]", s)]


def lemmas(t: str) -> set[str]:
    out = {t}
    out |= set(VLEMMA.get(t, ()))
    if t in SINGULAR:
        out.add(SINGULAR[t])
    for a, b in (("ies", "y"), ("es", ""), ("s", "")):
        if t.endswith(a) and len(t) > len(a) + 2:
            out.add(t[: len(t) - len(a)] + b)
    return out


@lru_cache(maxsize=4096)
def regular_forms(b: str) -> frozenset[str]:
    """The regular verb forms of P's word b, generated from b (never b read back from a testimony word): -s, -ing, -ed
    with the spelling rules (e dropped, ie to y, y to ie, a final consonant doubled, British -ll-). It lets a rule verb
    outside the inflection table count in its verbal forms ("they begab": "is begabbing", "has begabbed"; "they
    caffle": "was caffling"; "they lie": "is lying")."""
    if len(b) < 3 or not re.fullmatch(r"[a-z]+", b):
        return frozenset()
    stem_e = b[:-1] if b.endswith("e") and not b.endswith(("ee", "ye", "oe")) else b
    out = {b + "s", b + "es", stem_e + "ing", stem_e + "ed", b + "d", b + b[-1] + "ing", b + b[-1] + "ed"}
    if b.endswith("ie"):
        out |= {b[:-2] + "ying", b + "d"}
    if b.endswith("y") and b[-2:-1] not in ("a", "e", "o", "u"):
        out |= {b[:-1] + "ies", b[:-1] + "ied", b + "ing"}
    return frozenset(out)


def same_word(a: str, b: str) -> bool:
    """Testimony word a is P's word b in another inflection or spelling."""
    if a == b:
        return True
    if VERB_FORMS and a in regular_forms(b):
        return True
    la, lb = lemmas(a), lemmas(b)
    return bool(la & lb) and not (len(a) <= 3 and a != b and not (set(VLEMMA.get(a, ())) & lb))


VERB_FORMS = os.environ.get("PART_VERB_FORMS", "1") != "0"  # regular verb forms of the words of P


@lru_cache(maxsize=4096)
def parse_p(P: str) -> tuple[int, tuple[str, ...]]:
    """(negations, core words) of the rule phrase: leading not/never, "to be X" kept as the core."""
    ws = [w for w in toks(P) if w not in (".", ",")]
    n = 0
    if len(ws) >= 3 and ws[0] in ("can", "could", "should", "must", "will") and ws[1] in NEG and ws[2] == "be":
        ws, n = ["to"] + ws[2:], 1  # "cannot be trusted" ~ "not to be trusted"
    while ws and ws[0] in NEG:
        ws, n = ws[1:], n + 1
    return n, tuple(ws)


def family(word: str) -> list[tuple[str, str]]:
    """Derivational family of a head word (litforms.json), closed once over its verbs."""
    base = set()
    for lem in lemmas(word):
        for m, r in FAMILY.get(lem, ()):
            base.add((m, r))
    for m, r in list(base):
        if r == "verb":
            base |= {(x, y) for x, y in FAMILY.get(m, ())}
    return sorted(base)


class _M:
    """A backtracking matcher of P's core words against testimony words."""

    def __init__(self, core: tuple[str, ...]):
        self.core = core

    def run(self, ts: list[str], i: int, j: int, neg: int, ins: int, first: bool) -> list[tuple[int, int]]:
        """(end index in ts, negations) of every way core[j:] matches ts[i:]."""
        core = self.core
        if j == len(core):
            return [(i, neg)]
        out: list[tuple[int, int]] = []
        p = core[j]
        t = ts[i] if i < len(ts) else None
        # hyphen in P: optional in testimony
        if p == "-":
            out += self.run(ts, i, j + 1, neg, ins, first)
            if t == "-":
                out += self.run(ts, i + 1, j + 1, neg, ins, first)
            return out
        if t == "-":  # hyphen in the testimony only
            out += self.run(ts, i + 1, j, neg, ins, first)
        # determiner in P: any determiner or none
        if p in DET:
            out += self.run(ts, i, j + 1, neg, ins, False)
            if t in DET:
                out += self.run(ts, i + 1, j + 1, neg, ins, False)
            return out
        if t is None:
            return out
        if t in DET and (j == 0 or core[j - 1] in DET):  # "the liar" for P "liar"? only at an NP start
            out += self.run(ts, i + 1, j, neg, ins, False)
        if p in POSS:
            if t in POSS or re.fullmatch(r"[a-z][\w'.-]*'s|[a-z]+s'", t):
                out += self.run(ts, i + 1, j + 1, neg, ins, False)
            if t in ("the", "a", "every", "each") and i + 1 < len(ts) and re.fullmatch(r"[a-z]+'s|[a-z]+s'", ts[i + 1]):
                out += self.run(ts, i + 2, j + 1, neg, ins, False)  # "pulling the jury's leg"
            if i + 1 < len(ts) and ts[i + 1] == "'s":  # "Ann 's" split
                out += self.run(ts, i + 2, j + 1, neg, ins, False)
            return out
        if p in OBJ or (
            p in THING_WORDS
            and ((j + 1 < len(core) and core[j + 1] in PARTICLES) or (j > 0 and core[j - 1] in PARTICLES))
        ):
            words = ts[i:]
            rx = OBJ_NP if p in OBJ else THING_NP
            alts = OBJ if p in OBJ else set()
            for k in range(1, 5):
                seg = " ".join(words[:k])
                if (
                    seg in alts
                    or re.fullmatch(rx, seg)
                    or (p in OBJ and re.fullmatch(r"[a-z]", seg) is None and k == 1 and seg in OBJ)
                ):
                    out += self.run(ts, i + k, j + 1, neg, ins, False)
            return out
        # negation inside the phrase: "telling no tales", "not on the level" read against "on the level"
        if t in NEG and not first:
            out += self.run(ts, i + 1, j, neg + 1, ins, False)
        if t == "no" and i + 1 < len(ts) and ts[i + 1] == "longer":
            out += self.run(ts, i + 2, j, neg + 1, ins, False)
        # same word
        if same_word(t, p):
            out += self.run(ts, i + 1, j + 1, neg, ins, False)
        # closed or split compounds: "conartist" ~ "con artist", "two faced" ~ "twofaced"
        if j + 1 < len(core) and same_word(t, p + core[j + 1]):
            out += self.run(ts, i + 1, j + 2, neg, ins, False)
        if j + 2 < len(core) and core[j + 1] == "-" and same_word(t, p + core[j + 2]):
            out += self.run(ts, i + 1, j + 3, neg, ins, False)
        if i + 1 < len(ts) and same_word(t + ts[i + 1], p):
            out += self.run(ts, i + 2, j + 1, neg, ins, False)
        # negative prefix on one side only: "untrustworthy" ~ "not trustworthy"
        for pre in NEG_PREFIX:
            if t == pre + p or (t.startswith(pre) and same_word(t[len(pre) :], p)):
                out += self.run(ts, i + 1, j + 1, neg + 1, ins, False)
            if p.startswith(pre) and same_word(t, p[len(pre) :]) and len(p) - len(pre) >= 4:
                out += self.run(ts, i + 1, j + 1, neg + 1, ins, False)
        # an inserted modifier (at most two, never at the start, never one that reverses the phrase)
        if (
            ins < 2
            and not first
            and j > 0
            and t not in BAD_MOD
            and t not in NEG
            and t not in PARTICLES
            and p not in PARTICLES
            and p not in ("of", "to", "with", "for", "at", "by", "from", "as", "like")
            and re.fullmatch(r"[a-z]+", t)
            and t not in ("and", "or", "but", "that", "who", "which", "of", "to")
        ):
            out += self.run(ts, i + 1, j, neg, ins + 1, False)
        return out


def _prefix(ts: list[str]) -> list[tuple[int, int, bool]]:
    """(index after the auxiliary chain, negations, copular) for every reading of the predicate's opening words."""
    text = " ".join(ts)
    out = []
    aux_rx = re.compile(rf"^(?:(?:{AUX}|{ADV}|not|n't|never|no longer|can|will|must|shall)\s+)*")
    m = aux_rx.match(text + " ")
    if not m:
        return [(0, 0, False)]
    # every cut point inside the matched chain
    words = m.group(0).split()
    for k in range(len(words), -1, -1):
        pre = words[:k]
        neg = sum(w in ("not", "n't", "never") for w in pre) + sum(
            1 for a, b in zip(pre, pre[1:]) if (a, b) == ("no", "longer")
        )
        cop = any(
            w
            in (
                "is",
                "was",
                "are",
                "were",
                "am",
                "'s",
                "'re",
                "be",
                "been",
                "being",
                "remains",
                "remain",
                "remained",
                "become",
                "became",
                "becomes",
            )
            for w in pre
        )
        if any(w in ("can", "will", "must", "shall") for w in pre) and not any(
            (a, b) in (("can", "n't"), ("can", "not"), ("must", "not"), ("will", "not"), ("will", "n't"))
            for a, b in zip(pre, pre[1:])
        ):
            continue  # a bare modal ("will lie", "can lie") is no statement of P
        out.append((k, neg, cop))
    return out


def _variants(P: str) -> list[tuple[int, tuple[str, ...]]]:
    """(negations, core) readings of P: its words; the particle moved before the object; for a one-word head, the
    members of its derivational family."""
    n, core = parse_p(P)
    out = [(n, core)]
    if not core:
        return out
    if core[0] == "to" and len(core) >= 3 and core[1] == "be":  # "not to be trusted" ~ "cannot be trusted"
        out.append((n, core[1:]))
    # particle movement: making it up ~ making up it(NP); putting us on ~ putting on us
    for k in range(1, len(core) - 1):
        if (core[k] in THING_WORDS or core[k] in OBJ) and core[k + 1] in PARTICLES:
            mv = core[:k] + (core[k + 1], core[k]) + core[k + 2 :]
            out.append((n, mv))
    heads = [w for w in core if w not in DET]
    if len(heads) == 1 or (len(heads) == 2 and heads[0] in ("telling", "tell", "tells", "told")):
        h = heads[-1]
        for m, role in family(h):
            if role == "agent":
                out.append((n, ("a", m)))
            elif role == "adj" or role == "verb":
                out.append((n, (m,)))
            elif role == "said":
                out.append((n, ("telling", "a", m)))
    return list(dict.fromkeys(out))


def verbal(P: str, rest: str) -> int | None:
    """Negations of rest's predicate relative to P's, when rest states P (module doc); else None."""
    if not P or not rest:
        return None
    own = {lm for w in toks(P) for lm in lemmas(w)}
    if any(not (lemmas(canon(h.group(0))) & own) for h in HEDGE.finditer(rest.split(",")[0])):
        return None  # a hedge outside P's own words ("believed" in "not to be believed" is P's)
    ts = toks(rest)
    if not ts:
        return None
    best = None
    for pn, core in _variants(P):
        m = _M(core)
        for k, neg, cop in _prefix(ts):
            for end, n2 in m.run(ts, k, 0, 0, 0, True):
                tail = rest_after(rest, ts, end)
                if tail is None or not TAIL_OK.match(tail):
                    continue
                if core and core[0] in ("a", "an") and not cop and not _np_ok(ts, k):
                    continue
                cand = neg + n2 - pn
                if best is None or (end, -abs(cand)) > best[0]:
                    best = ((end, -abs(cand)), cand)
    return None if best is None else best[1] % 2


def _np_ok(ts: list[str], k: int) -> bool:
    return True


def rest_after(rest: str, ts: list[str], end: int) -> str | None:
    """The original text after the first `end` words of toks(rest)."""
    if end >= len(ts):
        return ""
    src = rest.replace("’", "'")
    pieces = re.finditer(
        r"[A-Za-z]+(?:'[a-z]+)?|n't|-|'s|[^\sA-Za-z]",
        re.sub(
            r"(?i)\b(can)not\b", r"\1 not", re.sub(r"(?i)(\w)n't\b", r"\1 n't", re.sub(r"(?<=\w)-(?=\w)", " - ", src))
        ),
    )
    norm = re.sub(
        r"(?i)\b(can)not\b", r"\1 not", re.sub(r"(?i)(\w)n't\b", r"\1 n't", re.sub(r"(?<=\w)-(?=\w)", " - ", src))
    )
    for k, m in enumerate(pieces):
        if k == end:
            return norm[m.start() :]
    return ""


def states(P: str, rest: str) -> bool | None:
    """True: rest asserts P; False: rest denies P (odd negations); None: rest is not P."""
    v = verbal(P, rest)
    return None if v is None else v == 0
