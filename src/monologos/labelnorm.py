"""Phrase-level label normaliser for the open models' sentence lists (data/wording/), applied when a wording file is
loaded (ladder.levels.load_w; generator renders with the same call), so that one meaning carries one label in every family.

The wording models wrote sentences per label and a judge of another family kept those it read as their label; the
same phrase still ended up under different labels across families ("X's account is false" as CONTRA in one list, CRED
in another), and the label decides gold under R1/R2 (CONTRA is no attack under R1 and R2, COMP none under R2). The table
below moves a sentence whose phrase has a clear reading to that reading's label. It is conservative: a rule fires only
on the phrases it names and only from the labels it lists; everything else keeps the list's label.

RULES (first match wins; checked on the template text, {A} the speaker, {B} the person spoken about):
    deliberate falsehood -> SINC   from CRED, CONTRA, COMP
        lie/lies/lied/liar, lying (not "lying down"), fabricate(d)/fabricating, made up / making it up,
        misrepresent*, deceive/deceit*/deceptive, dishonest, untruthful, perjur*, "(trying|attempting|...) to mislead",
        "to mislead/deceive", "misleading the court/us/everyone/...", deliberately/intentionally/knowingly/purposefully
        followed within three words by false, inaccurate, mislead, deceive, distort, twist or misstate
    explicit distrust -> CRED   from CONTRA, COMP
        "{B} (or {B}'s testimony/account/...) cannot/should not be trusted/believed/relied on",
        "{B} is not reliable/credible/trustworthy/believable", "{B} is unreliable/untrustworthy",
        "do not trust/believe {B}"
    content falsity of the testimony -> CONTRA   from SINC, CRED
        "{B}'s testimony/statement/account/claim/assertion/story/version/words/description is false/untrue/not true/
        incorrect/inaccurate/wrong/a falsehood" (also "the claim made by {B} ...", "what {B} said ..."),
        "{B} is wrong about ...", "{B} got it wrong", "contradicts the facts"
    A sentence of a two-target list (SINC2, CRED2) or a negated-form list (SINC~, CRED~) moves to the same kind of
    list of its new label; where that list does not exist (CONTRA2) the sentence is dropped.

UNCERTAIN (label kept; a row that renders such a sentence gets row["label_uncertain"] = True):
    a rhetorical question with a condition in an attack list: "?" together with "if" ("If {B} wasn't actually there,
    how could they report what they saw?"): it may or may not assert the competence defeater.

DROPPED (any sentence list; the sentence misreads under every label):
    a testimony adjective predicated of the person: "{B} is false", "{B} and {D} were fabricated" (false,
    fabricated, untrue, unverifiable, spurious)

Also: backslash-escaped quotes left by the models' JSON ("{B}\\"s") become plain quotes ("{B}'s").

Not normalised (left for the author): "{B} gave/provided/made a false statement/testimony/information" stands under
SINC and CONTRA (lying or a mistaken statement); BIAS and INCONS sentences are never moved (their reason is an attack
under every policy whatever falsity word they also use).

    normalise(w)                      -> a copy of the wording dict with the lists normalised; w["_uncertain"] lists the
                                         uncertain templates, w["_labelnorm"] what moved or was dropped
    normalise(w, drop_uncertain=True) -> uncertain templates dropped instead (training data without the flag)
"""

from __future__ import annotations

import re

ATTACK = ("SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA")
SAFE = ("WEAK", "SUPPORT", "NEG", "OTHER")
VARIANT_KEYS = {"2": {"SINC2", "CRED2"}, "~": {"SINC~", "CRED~", "SUPPORT~"}}  # list kinds that exist
IGN = re.I

_SUBJ = r"\{B\}(?:['’]s\s+(?:\w+\s+)?(?:testimony|account|statement|statements|word|words|story|claims?|version))?"
_TESTI = (
    r"(?:\{B\}['’]s\s+(?:\w+\s+){0,2}?(?:testimony|testimonies|account|statement|statements|claim|claims|"
    r"assertion|assertions|story|version|words|description|report)"
    r"|(?:testimony|testimonies|account|statement|claim|assertion|story|version|report|description|words)s?\s+"
    r"(?:\w+\s+)?(?:by|of|from)\s+(?:witness\s+)?\{B\}"
    r"|what\s+(?:witness\s+)?\{B\}\s+(?:said|stated|claimed|reported|testified|says|claims|states|told\s+\w+))"
)
RULES: list[tuple[str, str, frozenset, re.Pattern]] = [
    (
        "deliberate falsehood",
        "SINC",
        frozenset({"CRED", "CONTRA", "COMP"}),
        re.compile(
            r"\b(?:lie|lies|lied|liar|liars)\b|\blying\b(?!\s+(?:down|on|in|asleep|still|unconscious|awake))"
            r"|\bfabricat\w*|\bmade[- ]up\b|\bmak(?:e|es|ing) (?:stuff|things|it|everything|that) up\b"
            r"|\bmisrepresent\w*|\bdeceiv\w*|\bdeceptive\b|\bdeceit\w*|\bdishonest\w*|\buntruthful\w*|\bperjur\w*"
            r"|\b(?:try|tries|tried|trying|attempt|attempts|attempted|attempting|sought|seeks|meant|intends?|intended) "
            r"to (?:mislead|deceive)\b|\bto (?:mislead|deceive)\b"
            r"|\bmislead(?:s|ing)? (?:the|us|everyone|everybody|anyone|others|people|investigators|police|jurors?)\b"
            r"|\b(?:deliberately|intentionally|knowingly|purposefully|purposely|wilfully|willfully|consciously)\s+"
            r"(?:\w+\s+){0,3}?(?:false|inaccurate|mislead\w*|deceiv\w*|distort\w*|twist\w*|misstat\w*)",
            IGN,
        ),
    ),
    (
        "explicit distrust",
        "CRED",
        frozenset({"CONTRA", "COMP"}),
        re.compile(
            rf"{_SUBJ}\s+(?:cannot|can't|can not|could not|couldn't|should not|shouldn't|must not|mustn't)\s+be\s+"
            rf"(?:trusted|believed|relied\s+(?:up)?on)"
            rf"|{_SUBJ}\s+(?:is|was|are|were)\s+(?:not\s+(?:reliable|credible|trustworthy|believable|to be "
            rf"(?:trusted|believed))|unreliable|untrustworthy|unbelievable)\b"
            rf"|\b(?:do not|don't|cannot|can't|should not|shouldn't) (?:trust|believe)\s+{_SUBJ}"
            r"(?!\s+(?:would|could|did|had|was|is|were)\b)",
            IGN,
        ),
    ),
    (
        "content falsity",
        "CONTRA",
        frozenset({"SINC", "CRED"}),
        re.compile(
            rf"{_TESTI}(?:[^.?!]{{0,60}}?)\s+(?:is|was|were|are)\s+(?:\w+\s+)?"
            r"(?:false|untrue|not true|incorrect|inaccurate|wrong|a falsehood)\b"
            r"|\{B\}\s+(?:is|was)\s+(?:\w+\s+)?wrong about\b|\{B\}\s+got (?:it|that|this|the \w+) wrong\b"
            r"|\bcontradicts? the facts\b",
            IGN,
        ),
    ),
]
UNCERTAIN: list[tuple[str, re.Pattern]] = [
    ("rhetorical conditional question", re.compile(r"\bif\b[^?]*\?|\?[^?]*\bif\b", IGN)),
]
DROP: list[tuple[str, re.Pattern]] = [
    (
        "testimony adjective of a person",
        re.compile(  # {B} the subject, not "the claims made by {B} were false"
            r"(?<!by )(?<!of )(?<!from )(?<!and )(?<!witness )\{[BD]\}(?:\s+and\s+\{[BD]\})?\s+(?:is|was|are|were)\s+"
            r"(?:\w+ly\s+)?"
            r"(?:false|fabricated|untrue|unverifiable|spurious)\b(?!\s+about)",
            IGN,
        ),
    ),
]


def unescape(t: str) -> str:
    """Backslash-escaped quotes of the models' JSON: '{B}\\"s' -> "{B}'s", '\\"' -> '"', "\\'" -> "'"."""
    t = re.sub(r'\\"(?=s\b)', "'", t)
    return t.replace('\\"', '"').replace("\\'", "'")


def split_key(key: str) -> tuple[str, str]:
    """ "SINC2" -> ("SINC", "2"), "CRED~" -> ("CRED", "~"), "COMP" -> ("COMP", "")."""
    if key.endswith(("2", "~")):
        return key[:-1], key[-1]
    return key, ""


def decide(template: str, label: str) -> tuple[str | None, str, bool]:
    """(new label or None to drop, the rule that decided or "", uncertain) for one template of a list of `label`."""
    for name, rx in DROP:
        if rx.search(template):
            return None, name, False
    if label not in ATTACK:
        return label, "", False
    new, why = label, ""
    if label not in ("BIAS", "INCONS"):
        for name, lab, src, rx in RULES:
            if rx.search(template):
                if label in src:
                    new, why = lab, name
                break
    unc = any(rx.search(template) for _, rx in UNCERTAIN)
    return new, why, unc


def normalise(w: dict, drop_uncertain: bool = False) -> dict:
    """A copy of the wording dict with escaped quotes undone and every sentence list normalised by the table above."""
    out: dict = {}
    for k, v in w.items():
        if isinstance(v, list) and not k.startswith("_"):
            out[k] = [unescape(x) if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    keys = [k for k in out if split_key(k)[0] in ATTACK + SAFE and not k.startswith("_")]
    new: dict[str, list[str]] = {k: [] for k in keys}
    log: list[dict] = list(out.get("_labelnorm", []))
    uncertain: list[str] = list(out.get("_uncertain", []))
    for k in keys:
        base, suf = split_key(k)
        for t in out[k]:
            lab, why, unc = decide(t, base)
            if unc and drop_uncertain:
                log.append({"text": t, "from": k, "to": None, "rule": "uncertain (dropped)"})
                continue
            if lab is None:
                log.append({"text": t, "from": k, "to": None, "rule": why})
                continue
            to = lab + suf
            if suf and to not in VARIANT_KEYS[suf]:
                log.append({"text": t, "from": k, "to": None, "rule": f"{why}: no {to} list"})
                continue
            if to != k:
                log.append({"text": t, "from": k, "to": to, "rule": why})
            new.setdefault(to, [])
            if t not in new[to]:
                new[to].append(t)
            if unc and t not in uncertain:
                uncertain.append(t)
    for k, v in new.items():
        out[k] = v
    out["_uncertain"] = uncertain
    out["_labelnorm"] = log
    return out
