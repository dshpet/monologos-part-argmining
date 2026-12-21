"""Rule-based structural rewrites of witness-sentence templates that keep speaker, targets and label (no model).

A template has {A} (the speaker) and {B} (the person spoken about), as in the wording lists. Each transform parses
the template with spaCy (placeholders filled with sample names), rebuilds the sentence in another construction and
returns None when the parse is not the shape it needs, so an unsure parse gives no variant. Every variant keeps the
placeholders of its input and is parsed again (one sentence per line, speaker and target still present).

    cleft      "{A} said that {B} lied."          -> "It was {A} who said that {B} lied."
    front      "{A} insisted that {B} lied."      -> "That {B} lied, {A} insisted."
    relative   "{A} said that {B} lied."          -> "{A}, who had been sitting near the door, said that {B} lied."
    passive    "{A} does not trust {B}."          -> "{B} is not trusted by {A}."
               "{A} claimed that {B} lied."       -> "It was claimed by {A} that {B} lied."
    active     "{B} was accused by {A} of lying." -> "{A} accused {B} of lying."  (also "It was stated by {A} that")
    nominal    "{A} claimed that {B} lied."       -> "{A}'s claim was that {B} lied."
    direct     "{A} said that {B} lied."          -> '{A} said: "{B} lied."'
    reported   '{A} said: "{B} lied."'            -> "{A} said that {B} lied."
    according  "According to {A}, {B} lied."      -> "{A} said that {B} lied."  (and back)
    split      "{A} said that {B} lied and that {B} was paid." -> "{A} said that {B} lied. {A} also said that {B} was paid."
    merge(t1, l1, t2, l2)                          one line with two testimonies: one speaker about {B} and {D}
                                                   ("{A} said that {B} lied and that {D} was drunk"), or two speakers
                                                   ("{A} said that {B} lied, and {C} said that {D} was drunk")

API (for the ladder generator, ladder.levels, and the wording lists):
    variants(template, label, kinds=None, seed=0) -> [{"template", "label", "transform", "source"}]
    merge(t1, l1, t2, l2, two_speakers=False)     -> {"template", "targets": {"{B}": l1, "{D}": l2},
                                                      "speakers": {"{B}": "{A}", "{D}": "{A}" or "{C}"}, ...} or None
    TRANSFORMS                                     the transform names; PILOT_OK the ones the pilot check passed

Pilot and its check: `python tests/fixtures/rewrite.py pilot`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILL = {"{A}": "Kim", "{B}": "Lee", "{C}": "Max", "{D}": "Sam"}
BACK = {v: k for k, v in FILL.items()}
SPEECH = set("""say claim state insist testify allege suggest assert maintain argue report tell admit explain add declare
think believe find conclude swear complain mention note concede contend stress indicate deny doubt suspect observe
point emphasize emphasise remark acknowledge""".split())
FRONT_OK = set("""say claim state insist testify allege suggest assert maintain argue admit concede swear believe think
doubt suspect contend declare""".split())
IT_PASSIVE = set("""claim allege suggest assert state report argue maintain say contend""".split())
DIRECT_OK = set("""say state claim insist testify tell add explain declare maintain allege assert""".split())
NOM = {"claim": "claim", "allege": "allegation", "assert": "assertion", "state": "statement", "suggest": "suggestion",
       "testify": "testimony", "argue": "argument", "report": "report", "complain": "complaint", "believe": "belief",
       "conclude": "conclusion", "find": "finding", "explain": "explanation", "admit": "admission",
       "concede": "concession", "contend": "contention", "insist": "insistence", "say": "account",
       "maintain": "position", "suspect": "suspicion", "think": "view", "declare": "declaration"}
REL_A = ["who had been sitting near the door", "who was questioned after the others", "who had arrived early that day",
         "who had worked at the depot for years", "who was the first to be called", "who lives two streets away",
         "who had come forward on the second day", "who was interviewed at the station"]
QUOTE1 = re.compile(r"(?:^|[\s,:])['‘]|['’](?:[\s.,!?]|$)")  # a single-quoted span (not an apostrophe)
PRON_DIRECT = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|you|your|he|him|his|she|her|hers|himself|herself)\b",
                         re.I)
TRANSFORMS = ("cleft", "front", "relative", "passive", "active", "nominal", "direct", "reported", "according", "split")
PILOT_OK: tuple[str, ...] = ()  # set from the pilot check (rewrite-check.md, written by `report`)

_NLP = None


def nlp():
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def fill(t: str) -> str | None:
    """The template with sample names; None when a sample name already occurs in it."""
    if any(re.search(rf"\b{n}\b", t) for n in FILL.values()):
        return None
    for k, v in FILL.items():
        t = t.replace(k, v)
    return t


def unfill(s: str) -> str:
    for v, k in BACK.items():
        s = re.sub(rf"\b{v}\b", k, s)
    return s


def txt(toks) -> str:
    """Text of a token run with its own spacing."""
    toks = list(toks)
    return "".join(t.text + t.whitespace_ for t in toks).strip()


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def low(s: str) -> str:
    """Lower-case the first letter unless it starts a name, a placeholder name or 'I'."""
    w = s.split(" ", 1)[0].strip('"“,')
    if w in BACK or w == "I" or (w[:1].isupper() and w.lower() not in _COMMON):
        return s
    return s[:1].lower() + s[1:]


_COMMON = {"the", "a", "an", "it", "this", "that", "there", "his", "her", "their", "no", "nobody", "none", "every",
           "all", "some", "according", "in", "on", "at", "during", "after", "before", "when", "while", "if", "as",
           "both", "neither", "either", "what", "whatever", "someone", "everyone", "anyone"}


def end(s: str) -> str:
    s = s.strip().rstrip(",;:")
    return s if s.endswith((".", "!", "?", '"', "”", "'", "’")) else s + "."


def frame(doc):
    """The speaker frame "Kim [aux] [neg] VERB [obj] (that) CLAUSE." : (subject token, root, clause head, mark or
    None) when the sentence opens with Kim as the root verb's only subject word and ends with the clause."""
    if len(list(doc.sents)) != 1 or doc[0].text != "Kim" or re.search(r'[:"“”;]', doc.text) or QUOTE1.search(doc.text):
        return None
    root = next(t for t in doc if t.dep_ == "ROOT")
    subj = [c for c in root.children if c.dep_ == "nsubj"]
    if not subj or subj[0].i != 0 or list(subj[0].subtree) != [doc[0]] or root.pos_ != "VERB":
        return None
    comps = [c for c in root.children if c.dep_ == "ccomp" and c.i > root.i]
    if len(comps) != 1:
        return None
    cl = comps[0]
    last = max(t.i for t in cl.subtree)
    if any(t.dep_ != "punct" for t in doc[last + 1:]):
        return None
    mark = next((c for c in cl.children if c.dep_ == "mark" and c.lower_ == "that" and c.i == cl.left_edge.i), None)
    if any(t.dep_ not in ("aux", "neg", "advmod", "dobj", "dative", "prep", "pobj", "det", "compound", "amod",
                          "poss", "case") for t in doc[1:root.i]) or \
            any(t.i > root.i and t.i < cl.left_edge.i and t.dep_ in ("ccomp", "xcomp", "advcl", "conj")
                for t in doc):
        return None
    return doc[0], root, cl, mark


def clause_text(doc, cl, mark) -> str:
    start = (mark.i + 1) if mark is not None else cl.left_edge.i
    last = max(t.i for t in cl.subtree)
    return txt(doc[start:last + 1])


# ------------------------------------------------------------------ transforms (doc of the filled sentence -> str)

def t_cleft(doc):
    if len(list(doc.sents)) != 1 or doc[0].text != "Kim" or doc[0].dep_ != "nsubj":
        return None
    root = doc[0].head
    if root.dep_ != "ROOT" or root.pos_ not in ("VERB", "AUX"):
        return None
    group = [c for c in root.children if c.dep_ in ("aux", "auxpass") and c.i < root.i] or [root]
    tense = group[0].tag_
    be = {"VBD": "was", "VBZ": "is", "VBP": "is", "MD": "was"}.get(tense)
    if be is None or (tense == "MD" and group[0].lower_ not in ("would", "could", "might")):
        return None
    return f"It {be} Kim who {txt(doc[1:])}"


def t_front(doc):
    f = frame(doc)
    if f is None:
        return None
    _, root, cl, mark = f
    if root.lemma_.lower() not in FRONT_OK or any(t.dep_ == "neg" for t in root.children):
        return None
    group = txt(doc[0:(mark.i if mark is not None else cl.left_edge.i)]).rstrip(",")
    clause = clause_text(doc, cl, mark)
    if "," in clause or '"' in clause or len(clause.split()) > 10:  # a long fronted clause reads stilted
        return None
    return f"That {low(clause)}, {group}."


def t_relative(doc, seed: int = 0):
    if doc[0].text != "Kim" or doc[0].dep_ not in ("nsubj", "nsubjpass") or len(list(doc.sents)) != 1:
        return None
    if doc[1].text in (",", "'s", "’s"):
        return None
    rel = REL_A[seed % len(REL_A)]
    return f"Kim, {rel}, {txt(doc[1:])}"


def _vbn(lemma: str) -> str | None:
    from lemminflect import getInflection

    f = getInflection(lemma, "VBN")
    return f[0] if f else None


def _vfin(lemma: str, tag: str) -> str | None:
    from lemminflect import getInflection

    f = getInflection(lemma, tag)
    return f[0] if f else None


def t_passive(doc):
    if len(list(doc.sents)) != 1 or doc[0].text != "Kim" or doc[0].dep_ != "nsubj":
        return None
    root = doc[0].head
    if root.dep_ != "ROOT" or root.pos_ != "VERB" or root.lemma_.lower() in ("be", "have", "seem"):
        return None
    if list(doc[0].subtree) != [doc[0]]:
        return None
    auxes = [c for c in root.children if c.dep_ in ("aux", "neg") and c.i < root.i]
    negs = [c for c in auxes if c.dep_ == "neg"]
    neg = bool(negs)
    neg_w = "not" if not negs or negs[0].lower_ in ("n't", "not") else negs[0].lower_
    aux = [c for c in auxes if c.dep_ == "aux"]
    if any(t.i not in [c.i for c in auxes] + [0, root.i] and t.dep_ != "advmod" for t in doc[:root.i]):
        return None
    vbn = _vbn(root.lemma_)
    if vbn is None:
        return None
    objs = [c for c in root.children if c.dep_ == "dobj"]
    comps = [c for c in root.children if c.dep_ == "ccomp"]
    prt = [c for c in root.children if c.dep_ == "prt"]
    adv = [c for c in root.children if c.dep_ == "advmod" and c.i < root.i]

    def be_group(plural: bool) -> str | None:
        n = f" {neg_w}" if neg else ""
        ad = (" " + " ".join(a.text for a in adv)) if adv else ""
        if not aux:
            if root.tag_ == "VBD":
                return ("were" if plural else "was") + n + ad
            if root.tag_ in ("VBZ", "VBP"):
                return ("are" if plural else "is") + n + ad
            return None
        a = aux[0].lower_
        if a in ("did", "does", "do") and len(aux) == 1:
            return {"did": "were" if plural else "was", "does": "are" if plural else "is",
                    "do": "are" if plural else "is"}[a] + n + ad
        if a in ("has", "have", "had") and len(aux) == 1:
            return ("have" if plural and a != "had" else a) + n + ad + " been"
        if aux[0].tag_ == "MD" and len(aux) == 1:
            return aux[0].text + n + ad + " be"
        return None

    if objs and not comps:
        if any(c.dep_ in ("advcl", "xcomp", "conj", "parataxis") for c in root.children):
            return None  # a participle or second verb after the object would dangle from the new subject
        o = objs[0]
        if not any(t.text == "Lee" for t in o.subtree) or o.i < root.i:
            return None
        o_start, o_end = o.left_edge.i, o.right_edge.i
        plural = o.tag_ in ("NNS", "NNPS") or any(c.dep_ == "cc" for c in o.children)
        bg = be_group(plural)
        if bg is None:
            return None
        rest = [t for t in doc if t.i > root.i and not (o_start <= t.i <= o_end) and t not in prt
                and not (t.is_punct and t.i == len(doc) - 1)]
        if any(t.i < o_start for t in rest):  # something between verb and object (dative, adverb): unsure
            return None
        p = " " + " ".join(x.text for x in prt) if prt else ""
        r = txt(rest)
        return cap(f"{txt(doc[o_start:o_end + 1])} {bg} {vbn}{p} by Kim{(' ' + r) if r else ''}.")
    if comps and not objs and root.lemma_.lower() in IT_PASSIVE and not neg and not aux and not adv:
        cl = comps[0]
        mark = next((c for c in cl.children if c.dep_ == "mark" and c.lower_ == "that"), None)
        if mark is None or root.tag_ not in ("VBD", "VBZ", "VBP") or any(
                t.i > root.i and t.i < mark.i for t in doc):
            return None
        be = "was" if root.tag_ == "VBD" else "is"
        return f"It {be} {vbn} by Kim {txt(doc[mark.i:])}"
    return None


def t_active(doc):
    if len(list(doc.sents)) != 1:
        return None
    root = next(t for t in doc if t.dep_ == "ROOT")
    agent = [c for c in root.children if c.dep_ == "agent"]
    if not agent:
        return None
    pobj = [c for c in agent[0].children if c.dep_ == "pobj"]
    if not pobj or pobj[0].text != "Kim" or list(pobj[0].subtree) != [pobj[0]]:
        return None
    aux = [c for c in root.children if c.dep_ in ("auxpass", "aux", "neg") and c.i < root.i]
    subj = [c for c in root.children if c.dep_ in ("nsubjpass", "expl")]
    if not subj or root.tag_ != "VBN":
        return None
    if any(c.dep_ == "prep" and not any(g.dep_ in ("pobj", "pcomp") for g in c.children) for c in root.children):
        return None  # a stranded preposition ("was testified to by")
    if subj[0].lower_ == "it" and any(c.dep_ == "ccomp" for c in root.children):
        subj[0].dep_ = "expl"
    neg = any(c.dep_ == "neg" for c in aux)
    words = [c.lower_ for c in aux if c.dep_ != "neg"]
    lemma = root.lemma_
    if words == ["was"] or words == ["were"]:
        verb = ("did not " + lemma) if neg else _vfin(lemma, "VBD")
    elif words in (["is"], ["are"]):
        verb = ("does not " + lemma) if neg else _vfin(lemma, "VBZ")
    elif len(words) == 2 and words[0] in ("has", "have", "had") and words[1] == "been":
        verb = ("has" if words[0] != "had" else "had") + (" not " if neg else " ") + root.text
    elif len(words) == 2 and words[1] == "be" and aux[0].tag_ == "MD":
        verb = aux[0].text + (" not " if neg else " ") + lemma
    else:
        return None
    if verb is None:
        return None
    if subj[0].dep_ == "expl":  # It was stated by Kim that ...
        comp = [c for c in root.children if c.dep_ == "ccomp"]
        if subj[0].i != 0 or not comp or comp[0].i < agent[0].i:
            return None
        after = [t for t in doc if t.i > pobj[0].i]
        return f"Kim {verb} {txt(after)}"
    s = subj[0]
    s_start, s_end = s.left_edge.i, s.right_edge.i
    if s_start != 0 or not any(t.text == "Lee" for t in s.subtree):
        return None
    rest = [t for t in doc if t.i > root.i and not (agent[0].i <= t.i <= pobj[0].i)
            and not (t.is_punct and t.i == len(doc) - 1)]
    between = [t for t in doc if s_end < t.i < root.i and t not in aux]
    if between:
        return None
    r = txt(rest)
    return f"Kim {verb} {low(txt(doc[s_start:s_end + 1]))}{(' ' + r) if r else ''}."


def t_nominal(doc):
    f = frame(doc)
    if f is None:
        return None
    _, root, cl, mark = f
    noun = NOM.get(root.lemma_.lower())
    if noun is None or root.i != 1 or root.tag_ not in ("VBD", "VBZ", "VBP"):
        return None
    be = "was" if root.tag_ == "VBD" else "is"
    clause = clause_text(doc, cl, mark)
    return f"Kim's {noun} {be} that {clause}"


def t_direct(doc):
    f = frame(doc)
    if f is None:
        return None
    _, root, cl, mark = f
    if root.lemma_.lower() not in DIRECT_OK or any(t.dep_ == "neg" for t in root.children):
        return None
    clause = clause_text(doc, cl, mark).rstrip(".")
    if PRON_DIRECT.search(clause) or '"' in clause or "“" in clause or re.search(r",\s+\w+ing\b", clause) or re.search(r"\b(?:and|or|but) that\b", clause):
        return None
    group = txt(doc[0:(mark.i if mark is not None else cl.left_edge.i)]).rstrip(",")
    return f'{group}: "{cap(clause)}."'


def t_reported(doc):
    s = doc.text
    m = re.fullmatch(r'Kim ((?:\w+ ){0,3}?(?:said|stated|claimed|insisted|testified|told [\w ]{1,20}?|added|explained|'
                     r'declared|says|states|claims|insists|testifies|maintained|alleged))[,:]? ["“]([^"“”]+)["”]\.?',
                     s.strip())
    if m:
        verb, q = m.group(1), m.group(2)
    else:
        m = re.fullmatch(r'["“]([^"“”]+?)[,.!]?["”],? (?:Kim (said|stated|claimed|insisted|added|explained)|'
                         r'(said|stated|claimed|insisted|added|explained) Kim)\.?', s.strip())
        if not m:
            return None
        q, verb = m.group(1), m.group(2) or m.group(3)
    q = q.strip().rstrip(".!")
    if PRON_DIRECT.search(q) or "?" in q or re.search(r"[.!;]\s", q) or "Lee" not in q:
        return None
    return f"Kim {verb} that {low(q)}."


def t_according(doc):
    s = doc.text.strip()
    m = re.fullmatch(r"According to Kim, (.+)", s)
    if m:
        body = m.group(1)
        if PRON_DIRECT.search(body) or "Kim" in body:
            return None
        return f"Kim said that {low(body)}" if body.endswith((".", "!")) else f"Kim said that {low(body)}."
    f = frame(doc)
    if f is None:
        return None
    _, root, cl, mark = f
    if root.lemma_.lower() not in ("say", "state", "claim", "testify") or root.i != 1:
        return None
    clause = clause_text(doc, cl, mark)
    if "Kim" in clause:
        return None
    return f"According to Kim, {clause}"


def t_split(doc):
    """Coordinated that-clauses or coordinated clauses inside the clause, or a because-clause, as two sentences."""
    f = frame(doc)
    if f is None:
        return None
    _, root, cl, mark = f
    group = txt(doc[1:(mark.i if mark is not None else cl.left_edge.i)]).rstrip(",")
    verb_words = group.split()
    also = "Kim also " + " ".join(verb_words)
    conj = [c for c in cl.children if c.dep_ == "conj" and c.i > cl.i]
    because = [c for c in cl.children if c.dep_ == "advcl" and any(m.lower_ in ("because", "since") and m.dep_ ==
                                                                     "mark" for m in c.children)]
    start = (mark.i + 1) if mark is not None else cl.left_edge.i
    if len(conj) == 1 and not because:
        c2 = conj[0]
        cc = [t for t in cl.children if t.dep_ == "cc" and cl.i < t.i < c2.i]
        if not cc or cc[0].lower_ != "and":
            return None
        first = txt(doc[start:cc[0].i]).rstrip(",")
        c2_start = c2.left_edge.i
        m2 = doc[c2_start]
        second_toks = doc[c2_start + 1 if m2.lower_ == "that" else c2_start:c2.right_edge.i + 1]
        if not any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in c2.children):  # shared subject
            subj = [c for c in cl.children if c.dep_ in ("nsubj", "nsubjpass")]
            if not subj or c2.tag_ not in ("VBD", "VBZ", "VBP") or any(c.dep_ in ("aux", "auxpass") for c in
                                                                         cl.children):
                return None
            second = txt(subj[0].subtree) + " " + txt(second_toks)
        else:
            second = txt(second_toks)
        if "Lee" not in first or "Lee" not in second:
            return None
        return f"Kim {group} that {low(first)}. {also} that {low(second)}."
    if len(because) == 1 and not conj:
        b = because[0]
        bm = next(m for m in b.children if m.dep_ == "mark")
        if b.i < cl.i:
            return None
        first = txt(t for t in doc[start:b.left_edge.i]).rstrip(",")
        reason = txt(doc[bm.i + 1:b.right_edge.i + 1])
        if "Lee" not in first:
            return None
        return f"Kim {group} that {low(first)}. Kim explained that {low(reason)}."
    return None


FUNCS = {"cleft": t_cleft, "front": t_front, "relative": t_relative, "passive": t_passive, "active": t_active,
         "nominal": t_nominal, "direct": t_direct, "reported": t_reported, "according": t_according,
         "split": t_split}


def placeholders(t: str) -> list[str]:
    return sorted(set(re.findall(r"\{[A-Z][0-9]?\}", t)))


def sound(src: str, out: str) -> bool:
    """The variant keeps the placeholders and parses as sentences with the speaker and the target in them."""
    if placeholders(src) != placeholders(out) or out.strip() == src.strip():
        return False
    if out.count("{A}") < 1 or out.count("{B}") < 1 or re.search(r"\s[,.]|,,|\.\.(?!\.)|\s{2}", out):
        return False
    f = fill(out)
    if f is None:
        return False
    doc = nlp()(f)
    roots = [t for t in doc if t.dep_ == "ROOT"]
    return 1 <= len(roots) <= 2 and len(list(doc.sents)) <= 2


def variants(template: str, label: str, kinds: tuple[str, ...] | list[str] | None = None, seed: int = 0) -> list[dict]:
    """Every transform of `kinds` (default all) that applies to the template: [{template, label, transform,
    source}]; the label is the input's (the transforms keep meaning)."""
    f = fill(template)
    if f is None or "{A}" not in template or "{B}" not in template:
        return []
    doc = nlp()(f)
    h = int(hashlib.md5(f"{seed}:{template}".encode()).hexdigest()[:8], 16)
    out = []
    for k in kinds or TRANSFORMS:
        fn = FUNCS[k]
        try:
            r = fn(doc, h) if k == "relative" else fn(doc)
        except (StopIteration, IndexError, ValueError):
            r = None
        if not r:
            continue
        v = unfill(end(r))
        if sound(template, v):
            out.append({"template": v, "label": label, "transform": k, "source": template})
    return out


def merge(t1: str, l1: str, t2: str, l2: str, two_speakers: bool = False) -> dict | None:
    """Two testimonies in one line. One speaker: both templates in the frame "{A} VERB that ..." (the second's {B}
    becomes {D}); two speakers: any two one-sentence templates, the second with {C} and {D}."""
    if any(p not in ("{A}", "{B}") for p in placeholders(t1) + placeholders(t2)):
        return None
    s2 = t2.replace("{B}", "{D}")
    if two_speakers:
        s2 = s2.replace("{A}", "{C}")
        a, b = end(t1).rstrip("."), end(s2)
        if a.endswith(('"', "?", "!", "'", "’", "”")) or len(re.findall(r"[.!?]\s", a + " " + b)) > 1:
            return None
        out = f"{a}, and {low(b)}" if not b.startswith("{") else f"{a}, and {b}"
        return {"template": out, "targets": {"{B}": l1, "{D}": l2}, "speakers": {"{B}": "{A}", "{D}": "{C}"},
                "transform": "merge2", "sources": [t1, t2]}
    f1, f2 = fill(t1), fill(s2)
    if f1 is None or f2 is None:
        return None
    d1, d2 = nlp()(f1), nlp()(f2)
    g1, g2 = frame(d1), frame(d2)
    if g1 is None or g2 is None:
        return None
    _, r1, c1, m1 = g1
    _, r2, c2, m2 = g2
    if "Kim" in clause_text(d1, c1, m1) or "Kim" in clause_text(d2, c2, m2):
        return None
    grp1 = txt(d1[1:(m1.i if m1 is not None else c1.left_edge.i)]).rstrip(",")
    grp2 = txt(d2[1:(m2.i if m2 is not None else c2.left_edge.i)]).rstrip(",")
    cl1 = clause_text(d1, c1, m1).rstrip(".")
    cl2 = clause_text(d2, c2, m2).rstrip(".")
    if grp1 == grp2:
        out = f"Kim {grp1} that {cl1} and that {low(cl2)}."
    else:
        out = f"Kim {grp1} that {cl1} and {grp2} that {low(cl2)}."
    return {"template": unfill(out), "targets": {"{B}": l1, "{D}": l2}, "speakers": {"{B}": "{A}", "{D}": "{A}"},
            "transform": "merge1", "sources": [t1, t2]}


# ------------------------------------------------------------------ pilot

def pilot(out: Path, n_per_label: int, families: list[str]) -> None:
    """Variants of a sample of judged wording templates (labelnorm applied), n per label over the families."""
    import random

    sys.path.insert(0, str(HERE))
    from monologos import labelnorm

    rng = random.Random(0)
    labels = ["SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK", "SUPPORT", "NEG", "OTHER"]
    pool: dict[str, list[tuple[str, str]]] = {k: [] for k in labels}
    for fam in families:
        p = HERE / f"wording2/{fam}.judged.json"
        w = labelnorm.normalise(json.loads(p.read_text()), drop_uncertain=True)
        for k in labels:
            pool[k] += [(t, fam) for t in w.get(k, [])]
    rows = []
    for k in labels:
        rng.shuffle(pool[k])
        # prefer templates some transform applies to, so the pilot measures the transforms
        got = 0
        for t, fam in pool[k]:
            vs = variants(t, k)
            if not vs:
                continue
            rows += [{**v, "family": fam} for v in vs]
            got += 1
            if got >= n_per_label:
                break
    sources = [(r["source"], r["label"]) for r in rows]
    uniq = list(dict.fromkeys(sources))
    for i in range(0, len(uniq) - 1, 2):  # merges of pairs of sources
        (t1, l1), (t2, l2) = uniq[i], uniq[i + 1]
        for two in (False, True):
            m = merge(t1, l1, t2, l2, two_speakers=two)
            if m:
                rows.append({"template": m["template"], "label": f"{l1}+{l2}", "transform": m["transform"],
                             "source": f"{t1} || {t2}", "targets": m["targets"], "speakers": m["speakers"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter

    print(f"pilot: {len(rows)} variants of {len(uniq)} templates -> {out}; "
          f"{dict(Counter(r['transform'] for r in rows))}", file=sys.stderr)


CHECK = """Below are a sentence from a witness statement in a court case and a rewrite of it. Answer each question with
yes or no.
speaker: In the rewrite, is the same person making each statement as in the original?
target: Is each statement in the rewrite about the same person as in the original?
meaning: Does the rewrite say the same thing about that person as the original (the same accusation, doubt, support or
neutral fact, with the same negation)?
natural: Is the rewrite natural, grammatical English that a court report or a witness could use?
Return JSON {{"speaker": "yes" or "no", "target": "yes" or "no", "meaning": "yes" or "no", "natural": "yes" or "no"}}.

Original: {src}
Rewrite: "{out}\""""
YN = {"type": "string", "enum": ["yes", "no"]}


def _named(t: str) -> str:
    for k, v in FILL.items():
        t = t.replace(k, v)
    return t


def check(pilot_path: Path, model: str, workers: int) -> None:
    """One judge over the pilot: the preservation and naturalness questions for every variant, and the ten-way label
    reading (generator.vote) of every one-target variant and of its source. Writes rewrite-votes.<model>.json."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parents[1] / "workbench"))
    from monologos import generator
    from monologos import llm

    rows = [json.loads(x) for x in pilot_path.open()]
    prompts = []
    for r in rows:
        if " || " in r["source"]:
            a, b = r["source"].split(" || ")
            b = b.replace("{B}", "{D}")
            if r["transform"] == "merge2":
                b = b.replace("{A}", "{C}")
            src = f'"{_named(a)}" and "{_named(b)}"'
        else:
            src = f'"{_named(r["source"])}"'
        prompts.append(CHECK.format(src=src, out=_named(r["template"])))
    schema = {"type": "object", "required": ["speaker", "target", "meaning", "natural"],
              "properties": {k: YN for k in ("speaker", "target", "meaning", "natural")}}
    got = llm.ask_many("ollama", prompts, "argpart-rewrite-check", workers=workers, parse=True, schema=schema,
                       model=model, timeout=1800)
    temps = sorted({t for r in rows if " || " not in r["source"] for t in (r["template"], r["source"])})
    labels = generator.vote({"OTHER": temps}, model, workers=workers).get("OTHER", {})
    out = {"model": model, "check": {f"{r['transform']}\t{r['template']}": g for r, g in zip(rows, got)
                                     if isinstance(g, dict)}, "labels": labels}
    p = pilot_path.parent / f"rewrite-votes.{model.replace('/', '_').replace(':', '_')}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(f"check {model}: {len(out['check'])} checks, {len(labels)} label readings -> {p}", file=sys.stderr)


def report(pilot_path: Path) -> None:
    """Failure rate per transform over the judges' votes (and Claude's review, rewrite-claude.tsv, when present):
    a variant fails when a judge answers no to speaker, target or meaning, or reads another label for it than for
    its source; unnatural is counted apart. Writes rewrite-check.md."""
    from collections import defaultdict

    d = pilot_path.parent
    rows = [json.loads(x) for x in pilot_path.open()]
    votes = [json.loads(p.read_text()) for p in sorted(d.glob("rewrite-votes.*.json"))]
    stat: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for v in votes:
        m = v["model"]
        for r in rows:
            g = v["check"].get(f"{r['transform']}\t{r['template']}")
            if g:
                st = stat[r["transform"]]
                bad = any(g.get(k) == "no" for k in ("speaker", "target", "meaning"))
                st[f"{m} fail"][0] += bad
                st[f"{m} fail"][1] += 1
                st[f"{m} unnatural"][0] += g.get("natural") == "no"
                st[f"{m} unnatural"][1] += 1
            if " || " not in r["source"]:
                a, b = v["labels"].get(r["template"]), v["labels"].get(r["source"])
                if a and b:
                    st[f"{m} label changed"][0] += a != b
                    st[f"{m} label changed"][1] += 1
    cl = d / "rewrite-claude.tsv"
    if cl.exists():
        for line in cl.read_text().splitlines()[1:]:
            tr, verdict = line.split("\t")[:2]
            st = stat[tr]
            st["claude fail"][0] += verdict == "fail"
            st["claude fail"][1] += 1
            st["claude unnatural"][0] += verdict == "stilted"
            st["claude unnatural"][1] += 1
    cols = sorted({c for st in stat.values() for c in st})
    lines = ["# Rewrite pilot check", "", f"Pilot: {pilot_path.name}, {len(rows)} variants. Cells: failures / checked.",
             "", "| transform | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    from collections import Counter

    n = Counter(r["transform"] for r in rows)
    for tr in sorted(stat):
        cells = [f"{stat[tr][c][0]}/{stat[tr][c][1]}" if c in stat[tr] else "" for c in cols]
        lines.append(f"| {tr} | {n[tr]} | " + " | ".join(cells) + " |")
    (d / "rewrite-check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def passing(check_md: Path, max_fail: float = 0.05) -> list[str]:
    """Transforms whose failure share is at most max_fail for every judge column of rewrite-check.md ("fail" and
    "label changed"; naturalness is reported, not gated)."""
    ok = []
    for line in check_md.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3 or cells[0] in ("transform", "---") or not cells[1].isdigit():
            continue
        head = [c.strip() for c in check_md.read_text().splitlines()[4].strip("|").split("|")]
        bad = False
        for h, c in zip(head, cells):
            if ("fail" in h or "label changed" in h) and "/" in c:
                a, b = map(int, c.split("/"))
                bad |= b > 0 and a / b > max_fail
        if not bad:
            ok.append(cells[0])
    return ok


def scale(out: Path, kinds: list[str], families: list[str]) -> None:
    """Variants by the passing transforms of every judged wording2 template (labelnorm applied, uncertain dropped)
    and of the kept real-text templates: rows {template, label, transform, source, family}."""
    sys.path.insert(0, str(HERE))
    from monologos import labelnorm

    labels = ["SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK", "SUPPORT", "NEG", "OTHER"]
    n = 0
    with out.open("w") as f:
        for fam in families:
            w = labelnorm.normalise(json.loads((HERE / f"wording2/{fam}.judged.json").read_text()),
                                    drop_uncertain=True)
            for k in labels:
                for t in w.get(k, []):
                    for v in variants(t, k, kinds=[x for x in kinds if not x.startswith("merge")]):
                        f.write(json.dumps({**v, "family": fam}, ensure_ascii=False) + "\n")
                        n += 1
        rt = HERE / "runs/realtext/templates.jsonl"
        if rt.exists():
            for r in map(json.loads, rt.open()):
                if r.get("kept"):
                    for v in variants(r["template"], r["label"], kinds=[x for x in kinds if not x.startswith("merge")]):
                        f.write(json.dumps({**v, "family": "realtext", "label_dist": r["label_dist"]},
                                           ensure_ascii=False) + "\n")
                        n += 1
    print(f"scale: {n} variants ({', '.join(kinds)}) -> {out}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--out", type=Path, default=HERE / "runs/realtext/rewrite-pilot.jsonl")
    p.add_argument("--n", type=int, default=20, help="source templates per label")
    p.add_argument("--families", default="gemma4,phi4,glm47,mistral32")
    c = sub.add_parser("check")
    c.add_argument("--pilot", type=Path, default=HERE / "runs/realtext/rewrite-pilot.jsonl")
    c.add_argument("--model", required=True)
    c.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("report")
    r.add_argument("--pilot", type=Path, default=HERE / "runs/realtext/rewrite-pilot.jsonl")
    sc = sub.add_parser("scale")
    sc.add_argument("--out", type=Path, default=HERE / "runs/realtext/rewrites.jsonl")
    sc.add_argument("--families", default="gemma4,phi4,glm47,mistral32,gptoss,qwen36")
    sc.add_argument("--max-fail", type=float, default=0.05)
    s = sub.add_parser("show")
    s.add_argument("template")
    s.add_argument("--label", default="SINC")
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot(a.out, a.n, a.families.split(","))
    elif a.cmd == "check":
        check(a.pilot, a.model, a.workers)
    elif a.cmd == "report":
        report(a.pilot)
    elif a.cmd == "scale":
        kinds = passing(HERE / "runs/realtext/rewrite-check.md", a.max_fail)
        scale(a.out, kinds, a.families.split(","))
    else:
        for v in variants(a.template, a.label):
            print(f"{v['transform']:10} {v['template']}")


if __name__ == "__main__":
    main()
