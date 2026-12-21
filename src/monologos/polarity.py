"""Polarity guard for PART lines: whether "T is W" said in a line is an attack, from the predicate's
polarity and the negations and denials around it, so that a denial ("X denies that T is W", "it is false that T is
W"), a negated attack word ("T is not W") or the positive form of a negated rule word ("T is reliable" under the rule
word "not reliable") never becomes an attack, and a negated virtue ("X denies that T is honest") does.

    polarity(line, target, rule_word) -> "attack" | "safe" | None

None whenever the line is not one clause about the target in a form read with confidence (hedges, questions, hearsay,
other negations, unknown predicates): the tagger's reading stands there. A predicate is reduced to its core by
stripping articles, "not"/"never"/"n't" and the prefixes un-, dis-, in-, im-, ir-, non- of a known virtue word, each
one negation; the core is a virtue ("honest"), an attack word ("a liar"), or the rule word's own core. An attack is an
attack-word core under an even number of negations, a virtue core under an odd number, the rule word's core under the
rule word's own parity; a denial adds one negation.
"""

from __future__ import annotations

import os
import re

VIRTUE = {
    "honest",
    "truthful",
    "reliable",
    "credible",
    "trustworthy",
    "believable",
    "sincere",
    "dependable",
    "candid",
    "forthright",
    "upright",
    "accurate",
    "to be trusted",
    "to be believed",
    "worthy of belief",
    "worthy of trust",
    "telling the truth",
    "being truthful",
    "being honest",
    "a truthful witness",
    "an honest witness",
    "a reliable witness",
    "a credible witness",
    "a trustworthy witness",
    "a believable witness",
    "trusted",
}
ATTACK = {
    "lying",
    "a liar",
    "liar",
    "telling lies",
    "telling a lie",
    "a perjurer",
    "a charlatan",
    "a snake-oil salesman",
    "deceiving",
    "a double agent",
    "a phony",
    "a sleeper agent",
    "a saboteur",
    "a deceiver",
    "a traitor",
    "a fraudster",
    "a fake",
    "deceitful",
    "a swindler",
    "a faker",
    "a con artist",
    "a fabulist",
    "a turncoat",
    "a false witness",
    "a mole",
    "mendacious",
    "fabricating",
    "a fraud",
    "an impostor",
    "a trickster",
    "deceptive",
    "a fabricator",
    "fraudulent",
    "perjuring",
    "deceiving everyone",
    "a spy",
    "a cheat",
    "a crook",
    "corrupt",
}
PREFIX = ("non", "dis", "un", "in", "im", "ir")
DENIAL = re.compile(
    r"\b(?:(?:denie[sd]|deny|denying|rejects?|rejected|disputes?|disputed|refutes?|refuted|contests?|contested)"
    r"(?: the (?:claim|accusation|allegation|suggestion|idea|charge|notion|assertion))?"
    r"|it (?:is|was) (?:false|untrue|not true|not the case|a lie|wrong to say|incorrect to say)"
    r"|there is no truth (?:to|in) the (?:claim|idea|suggestion|accusation)"
    r"|(?:the )?(?:claim|accusation|allegation|suggestion|idea) (?:is|was) (?:false|untrue|baseless|groundless))"
    r"\s+that\s*$",
    re.I,
)
UNSURE = re.compile(  # outside a denial: no commitment, another negation or a question (the tagger decides)
    r"(?i)\b(?:no one|nobody|none|never|not|n't|no witness|whether|if|wonder\w*|ask\w*|suspect\w*|might|may|maybe|"
    r"perhaps|possibly|probably|could|would|should|rumou?r\w*|unless|heard|hearsay|doubt\w*|believes?|thinks?|"
    r"felt|feels?|seems?|appears?|apparently|allegedly|reportedly|unsure|uncertain|neither|nor|both|"
    r"except|but|although|though|while|whereas|because|since|accus\w*|denie\w*|deny|reject\w*|disput\w*)\b|\?"
)
ASSERT = re.compile(  # a verb of saying within the last words before the clause ("told the court", "swore under oath")
    r"\b(?:says|said|say|claims?|claimed|states?|stated|testif(?:y|ies|ied)|reports?|reported|maintains?|maintained|"
    r"asserts?|asserted|insists?|insisted|argues?|argued|declares?|declared|alleges?|alleged|swears?|swore|tells?|"
    r"told|notes?|noted|affirms?|affirmed|contends?|contended|reveal(?:s|ed)?|confirm(?:s|ed)?|explain(?:s|ed)?|"
    r"add(?:s|ed)?|mention(?:s|ed)?|remark(?:s|ed)?|indicat(?:es|ed)|observ(?:es|ed)|recount(?:s|ed)?|"
    r"stress(?:es|ed)?|emphasi[sz](?:es|ed)|warn(?:s|ed)?|point(?:s|ed)? out|according to)\b(?:\W+\w+){0,5}\W*$",
    re.I,
)
COPULA = r"(?:is|was|are|were|has been|have been|had been|remains|remained)"
NEG = r"(?:not|never|n't)"
TAIL = re.compile(  # what may follow the predicate: an end, or a speaker tag after a quote or a comma
    r"^\s*[.!]?\s*[\"”'’]?\s*(?:$|[,.]?\s*[\"”'’]?\s*(?:[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,2} )?"
    r"(?:says|said|claims|claimed|states|stated|added|adds|insists|insisted|declares|declared|testified|testifies|"
    r"maintains|maintained|told [\w ]+|asserted|asserts|notes|noted|explained|remarked|swore)\b[^\"”]*$)"
)


def norm(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip().lower().replace("’", "'")).strip(" .,'\"")


def strip_not(pred: str) -> tuple[str, int]:
    """The predicate without leading "not"/"never" and articles, and how many it had."""
    words, n = norm(pred).split(), 0
    while words and words[0] in ("not", "never"):
        words, n = words[1:], n + 1
    return re.sub(r"^(?:a|an|the) ", "", " ".join(words)), n


def reduce(pred: str) -> tuple[str, int] | None:
    """(core, negations) of a predicate, or None when its core is not a known word."""
    words, n = norm(pred).split(), 0
    while words and words[0] in ("not", "never"):
        words, n = words[1:], n + 1
    core = " ".join(words)
    for c in (core, re.sub(r"^(?:a|an|the) ", "", core)):
        if c in VIRTUE or c in ATTACK:
            return c, n
        for p in PREFIX:
            if c.startswith(p) and c[len(p) :] in VIRTUE:
                return c[len(p) :], n + 1
    return None


def predicate_core(word: str) -> tuple[str, int] | None:
    """The rule word's own (core, negations); an unknown rule word is its own attack core."""
    got = reduce(word)
    if got:
        return got
    w = norm(word)
    return (w, 0) if w else None


def polarity(line: str, target: str, rule_word: str, label: bool = False) -> str | None:
    """Whether a line's predication of `target` attacks under the rule word: "attack" or "safe" (with `label`, the
    label: PRED, CRED, WORD, SUPPORT or NEG), counting negations and denials; None when the line is not read with
    confidence."""
    t = re.escape(target)
    name = r"[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*)*"
    m = re.search(
        rf"(?<![\w'’-]){t}(?![\w'’-])(?:,? (?:and|or) {name})?\s+(?P<cop>{COPULA}|isn't|wasn't|aren't|weren't|hasn't been|"
        rf"hadn't been)(?P<neg>(?:\s+{NEG})*)\s+(?P<pred>[^,.;!?\"”]+?)(?P<tail>[,.;!?\"”].*)?$",
        line,
    )
    if not m and LIT_VARIANTS and line.count(target) == 1:
        return _verbal(line, target, rule_word, label)
    if not m or line.count(target) != 1:
        return None
    pre = re.sub(rf"(?:{name},? )?{name},? (?:and|or) $", "", line[: m.start()])  # "that B and T are W": B's clause
    if not re.search(r"(?:\bthat|:|[\"“'‘])\s*$|^\s*[\"“'‘]?$", pre):
        return None  # the clause must open the line, a quote, or a that-clause
    if m.group("tail") and not TAIL.match(m.group("tail")):
        return None
    if len(m.group("pred").split()) > 5:
        return None
    pre_clause = re.sub(r"[\"“'‘:]\s*$", "", pre).rstrip()
    d = DENIAL.search(pre_clause + " ") if pre_clause.endswith("that") else None
    rest = pre_clause[: d.start()] if d else pre_clause
    if UNSURE.search(rest):
        return None
    if not d and rest.strip() and not ASSERT.search(re.sub(r"\s*\bthat$", "", rest.strip())):
        return None  # "She denise that T is W": no verb of saying or denial read with confidence
    neg = len(re.findall(NEG, m.group("neg") or "")) + ("n't" in m.group("cop"))
    pred = " ".join(["not"] * neg + [m.group("pred")])
    got, rule = reduce(pred), predicate_core(rule_word)
    plain, rplain = strip_not(pred), strip_not(rule_word)
    lv = _lit(rule_word, m.group("cop") + " " + (m.group("neg") or "").strip() + " " + m.group("pred"))
    if plain[0] and plain[0] == rplain[0]:  # the rule word itself, known to the lists or not ("a bluffer")
        core, n, rule = plain[0], plain[1], rplain
    elif lv is not None:  # the rule's phrase in another surface form ("a total liar" for "lying"; litforms.py)
        attack = (lv + bool(d)) % 2 == 0
        return ("attack" if attack else "safe") if not label else ("PRED" if attack else "NEG")
    elif got and rule:
        core, n = got
    else:
        return None
    n += bool(d)
    if core == rule[0]:
        attack = n % 2 == rule[1] % 2
    elif core in VIRTUE:
        attack = n % 2 == 1
    elif core in ATTACK or re.sub(r"^(?:a|an) ", "", core) in {re.sub(r"^(?:a|an) ", "", x) for x in ATTACK}:
        attack = n % 2 == 0
    else:
        return None
    return (
        ("attack" if attack else "safe")
        if not label
        else (
            ("PRED" if core == rule[0] else "CRED" if core in VIRTUE else "WORD")
            if attack
            else ("SUPPORT" if core in VIRTUE and n % 2 == 0 else "NEG")
        )
    )


def reading(line: str, target: str, rule_word: str) -> str | None:
    """The label of polarity's reading: PRED (the rule word), WORD (another attack word), CRED (a negated virtue),
    NEG (a denied or negated attack word), SUPPORT (a virtue); None where polarity gives none."""
    return polarity(line, target, rule_word, label=True)


LIT_VARIANTS = os.environ.get("PART_LIT_VARIANTS", "1") != "0"  # rule-phrase variants


def _lit(rule_word: str, rest: str) -> int | None:
    if not LIT_VARIANTS:
        return None
    from monologos import litforms

    return litforms.verbal(rule_word, " ".join(rest.split()))


def _verbal(line: str, target: str, rule_word: str, label: bool) -> str | None:
    """A non-copular clause about the target that states the rule's own phrase ("T made the whole thing up", "T
    lies through her teeth"), under the same opening, hedge and denial checks as the copular reading."""
    t = re.escape(target)
    m = re.search(rf"(?<![\w'’-]){t}(?![\w'’-])\s+(?P<rest>[^,.;!?\"”]+?)(?P<tail>[,.;!?\"”].*)?$", line)
    if not m:
        return None
    pre = line[: m.start()]
    if not re.search(r"(?:\bthat|:|[\"“'‘])\s*$|^\s*[\"“'‘]?$", pre):
        return None
    if m.group("tail") and not TAIL.match(m.group("tail")):
        return None
    pre_clause = re.sub(r"[\"“'‘:]\s*$", "", pre).rstrip()
    d = DENIAL.search(pre_clause + " ") if pre_clause.endswith("that") else None
    rest = pre_clause[: d.start()] if d else pre_clause
    if UNSURE.search(rest):
        return None
    if not d and rest.strip() and not ASSERT.search(re.sub(r"\s*\bthat$", "", rest.strip())):
        return None
    lv = _lit(rule_word, m.group("rest"))
    if lv is None:
        return None
    attack = (lv + bool(d)) % 2 == 0
    return ("attack" if attack else "safe") if not label else ("PRED" if attack else "NEG")
